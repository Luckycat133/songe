"""Native LoRA routing keeps Store versions and existing model switching."""
import asyncio
import contextvars
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from songe.dual_engine import (
    DualEngine,
    OwnedSplash,
    native_status_matches,
    read_bindings,
    select_artifact,
)


class Learner:
    def __init__(self, base, current):
        self.base, self.current = base, current

    def version(self):
        return dict(self.current)

    def versions(self):
        return [self.base, self.current]

    def set(self, *args):
        pass

    def get(self, key):
        return None

    def nights(self):
        return []


@pytest.fixture
def profile(tmp_path):
    base, adapter = tmp_path / 'base', tmp_path / 'served'
    base.mkdir()
    adapter.mkdir()
    (base / 'config.json').write_text(json.dumps(dict(model_type='qwen4_moe_text', hidden_size=4,
        num_attention_heads=2, head_dim=2, num_key_value_heads=1, num_hidden_layers=2,
        linear_num_key_heads=1, linear_key_head_dim=2, linear_num_value_heads=2,
        linear_value_head_dim=2, layer_types=['linear_attention', 'full_attention'])), encoding='utf-8')
    (adapter / 'adapter_config.json').write_text(json.dumps(dict(fine_tune_type='lora',
        lora_parameters=dict(rank=2, scale=2.0))), encoding='utf-8')
    tensors = {'model.layers.0.linear_attn.out_proj.lora_a': dict(dtype='F32', shape=[4, 2], data_offsets=[0, 32]),
               'model.layers.0.linear_attn.out_proj.lora_b': dict(dtype='F32', shape=[2, 4], data_offsets=[32, 64])}
    h = json.dumps(tensors).encode()
    (adapter / 'adapters.safetensors').write_bytes(len(h).to_bytes(8, 'little') + h + bytes(64))
    base_version = dict(id='base', kind='mlx-fused', artifact=str(base), adapter=None)
    current = dict(id='night-30', kind='mlx-adapter', artifact=str(base), base=str(base),
                   adapter=str(adapter), training_adapter='/different/unserved/training-adapter', night=30)
    binding = dict(model='splash/qwen4', artifact=str(base), draft=str(base), port=17744,
                   native_lora=True, burst_edit=True, splash_binary='/usr/bin/true')
    return binding, Learner(base_version, current)


def test_current_served_adapter_and_base_are_used_without_fusion(profile, tmp_path):
    binding, learner = profile
    # The binding's untrained base must not substitute the accepted version's base.
    selected = select_artifact('qwen4', {**binding, 'artifact': str(tmp_path)}, learner.version(), learner, '/unused')
    assert selected['artifact'] == learner.current['base']
    assert selected['lora_adapter'] == learner.current['adapter']
    assert selected['learned'] and selected['revision'] == 'night-30'
    command = OwnedSplash(None, tmp_path, '/old/splash', None)._command(selected)
    assert command[0] == '/usr/bin/true'
    assert command[command.index('--lora-adapter') + 1] == learner.current['adapter']
    assert command[-2:] == ['--burst-edit', 'on']
    assert command[command.index('--weights') + 1] == 'original'
    assert learner.version()['training_adapter'] == '/different/unserved/training-adapter'


def test_adapter_change_invalidates_cached_digest_and_route(profile):
    binding, learner = profile
    first = select_artifact('qwen4', binding, learner.version(), learner, binding['artifact'])
    p = Path(learner.current['adapter']) / 'adapters.safetensors'
    p.write_bytes(p.read_bytes()[:-4] + b'\x00\x00\x80?')
    second = select_artifact('qwen4', binding, learner.version(), learner, binding['artifact'])
    assert second['lora']['weights_sha256'] != first['lora']['weights_sha256']
    assert second['splash_revision'] != first['splash_revision']


def test_version_change_during_inspection_returns_to_the_callers_retry(profile, monkeypatch):
    import songe.splash_lora as native
    binding, learner = profile
    real = native.inspect_adapter

    def inspect(*args):
        result = real(*args)
        learner.current = {**learner.current, 'id': 'night-31'}
        return result

    monkeypatch.setattr(native, 'inspect_adapter', inspect)
    assert select_artifact('qwen4', binding, learner.version(), learner, binding['artifact']) is None
    assert learner.version()['id'] == 'night-31'


@pytest.mark.parametrize('field', ['model', 'text_config', 'adapter', 'params', 'header', 'tensor'])
def test_nonmapping_future_metadata_falls_back_to_native(profile, field):
    binding, learner = profile
    root = Path(learner.current['adapter'])
    if field in {'model', 'text_config'}:
        p = Path(binding['artifact']) / 'config.json'
        p.write_text(json.dumps([] if field == 'model' else {'text_config': []}), encoding='utf-8')
    elif field in {'adapter', 'params'}:
        p = root / 'adapter_config.json'
        p.write_text(json.dumps([] if field == 'adapter' else {'lora_parameters': []}), encoding='utf-8')
    else:
        p = root / 'adapters.safetensors'
        h = json.dumps([] if field == 'header' else {'model.layers.0.linear_attn.out_proj.lora_a': []}).encode()
        p.write_bytes(len(h).to_bytes(8, 'little') + h + bytes(64))
    assert select_artifact('qwen4', binding, learner.version(), learner, binding['artifact']) is None


@pytest.mark.parametrize('mutation', ['rank', 'dtype', 'incomplete', 'unknown', 'shape'])
def test_unsupported_future_adapter_falls_back_to_native(profile, mutation):
    binding, learner = profile
    root = Path(learner.current['adapter'])
    if mutation == 'rank':
        data = json.loads((root / 'adapter_config.json').read_text(encoding='utf-8'))
        data['lora_parameters']['rank'] = 512
        (root / 'adapter_config.json').write_text(json.dumps(data), encoding='utf-8')
    else:
        p = root / 'adapters.safetensors'
        raw = p.read_bytes()
        h = json.loads(raw[8:8 + int.from_bytes(raw[:8], 'little')])
        key = next(iter(h))
        if mutation == 'dtype':
            h[key]['dtype'] = 'BF16'
        elif mutation == 'shape':
            h[key]['shape'] = [8, 2]
        elif mutation == 'incomplete':
            del h[key]
        else:
            h['model.layers.0.mlp.lora_a'] = h.pop(key)
        header = json.dumps(h).encode()
        p.write_bytes(len(header).to_bytes(8, 'little') + header + bytes(64))
    assert select_artifact('qwen4', binding, learner.version(), learner, binding['artifact']) is None
    assert learner.version()['id'] == 'night-30'


def test_native_readiness_requires_real_loaded_adapter_receipt(profile):
    binding, learner = profile
    selected = select_artifact('qwen4', binding, learner.version(), learner, binding['artifact'])
    status = dict(model_timing=dict(lora=dict(applied=True, **selected['lora']), burst=dict(enabled=True)))
    assert native_status_matches(status, selected)
    status['model_timing']['lora']['weights_sha256'] = '0' * 64
    assert not native_status_matches(status, selected)
    assert not native_status_matches({}, selected)
    assert native_status_matches({}, dict(model='other'))


def test_per_model_options_do_not_change_other_binding(profile, tmp_path):
    binding, _ = profile
    path = tmp_path / 'binding.json'
    path.write_text(json.dumps(dict(schema=1, splash_binary='/usr/bin/true', gpu_lock_file=str(tmp_path / 'lock'),
        bindings=dict(qwen4=binding, other={k: v for k, v in binding.items() if k not in {'native_lora', 'burst_edit', 'splash_binary'}}))), encoding='utf-8')
    path.chmod(0o600)
    doc = json.loads(path.read_text(encoding='utf-8'))
    doc['bindings']['other']['port'] += 1
    path.write_text(json.dumps(doc), encoding='utf-8')
    _, _, rows = read_bindings(path, 'http://127.0.0.1:17613')
    assert rows['qwen4']['native_lora']
    assert 'native_lora' not in rows['other'] and 'splash_binary' not in rows['other']


def test_offline_historical_base_keeps_local_current_lora_route(profile, tmp_path):
    binding, learner = profile
    external = tmp_path / 'external-base'
    external.mkdir()
    historical = str(external)
    external.rename(tmp_path / 'unmounted-base')
    learner.base = {**learner.base, 'artifact': historical}
    binding = {**binding, 'artifact': historical}
    ordinary = {k: v for k, v in binding.items()
                if k not in {'native_lora', 'burst_edit', 'splash_binary'}}
    ordinary['port'] += 1
    path = tmp_path / 'binding.json'
    path.write_text(json.dumps(dict(schema=1, splash_binary='/usr/bin/true',
        gpu_lock_file=str(tmp_path / 'lock'), bindings=dict(qwen4=binding, other=ordinary))), encoding='utf-8')
    path.chmod(0o600)

    _, _, rows = read_bindings(path, 'http://127.0.0.1:17613')
    assert 'other' not in rows
    assert rows['qwen4']['artifact'] == historical
    selected = select_artifact('qwen4', rows['qwen4'], learner.version(), learner,
                               learner.current['artifact'])
    assert selected['artifact'] == learner.current['artifact']
    assert selected['lora_adapter'] == learner.current['adapter']
    assert selected['learned'] and selected['revision'] == 'night-30'
    assert learner.base['artifact'] == historical

    # Keeping the historical identity must not make its missing base usable.
    learner.current = learner.base
    with pytest.raises(FileNotFoundError):
        select_artifact('qwen4', rows['qwen4'], learner.version(), learner, historical)


def test_native_lora_still_requires_local_draft_and_boolean_opt_in(profile, tmp_path):
    binding, _ = profile
    path = tmp_path / 'binding.json'
    doc = dict(schema=1, splash_binary='/usr/bin/true', gpu_lock_file=str(tmp_path / 'lock'),
               bindings=dict(qwen4={**binding, 'artifact': str(tmp_path / 'offline-base'),
                                    'draft': str(tmp_path / 'offline-draft')}))
    path.write_text(json.dumps(doc), encoding='utf-8')
    path.chmod(0o600)
    assert read_bindings(path, 'http://127.0.0.1:17613')[2] == {}
    doc['bindings']['qwen4']['native_lora'] = 'true'
    path.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(ValueError, match='native_lora must be a boolean'):
        read_bindings(path, 'http://127.0.0.1:17613')


@pytest.mark.parametrize('field', ['artifact', 'base', 'adapter'])
def test_current_lora_missing_source_never_substitutes_historical_base(profile, tmp_path, field):
    binding, learner = profile
    learner.current[field] = str(tmp_path / 'missing-current-source')
    assert select_artifact('qwen4', binding, learner.version(), learner, binding['artifact']) is None
    assert learner.version()['id'] == 'night-30'


def test_switching_and_cold_load_race_resolve_current_store_version(profile):
    async def run():
        binding, learner = profile
        calls = []

        class Native:
            url, process = 'http://127.0.0.1:17613/v1', None

            async def park(self):
                self.process = None

            async def ensure(self, version):
                calls.append(('native', version['id']))
                self.process = SimpleNamespace(returncode=None)

        class Serving:
            process, binding = None, None
            change = False

            async def ensure(self, selected):
                calls.append(('splash', selected['revision'], selected.get('lora_adapter')))
                self.binding, self.process = selected, SimpleNamespace(returncode=None)
                if self.change:
                    learner.current = {**learner.current, 'id': 'night-31'}
                    self.change = False

            async def stop(self):
                self.process, self.binding = None, None

        class Lease:
            fd = None

            async def acquire(self, timeout):
                self.fd = 1

            def release(self):
                self.fd = None

        dual = object.__new__(DualEngine)
        dual.bindings, dual.native, dual.splash, dual.lease = {'qwen4': binding}, Native(), Serving(), Lease()
        dual.transition, dual.chat_slot = asyncio.Lock(), asyncio.Lock()
        dual.available = asyncio.Event()
        dual.available.set()
        dual.active, dual.engine_key, dual.native_active = 0, None, False
        dual.frontend_native = contextvars.ContextVar('test-native', default=False)
        dual._artifact_cache = {}
        config = SimpleNamespace(model=binding['artifact'], upstream_timeout=1)
        dual.splash.change = True
        first = await dual.chat('qwen4', None, learner, config)
        assert first['revision'] == 'night-31' and first['learned'] and first['kind'] == 'splash'
        assert calls[:2] == [('splash', 'night-30', learner.current['adapter']), ('splash', 'night-31', learner.current['adapter'])]
        dual.finish_chat()
        # Returning to base uses existing Store selection and no adapter flag.
        learner.current = learner.base
        second = await dual.chat('qwen4', None, learner, config)
        assert not second['learned'] and 'lora_adapter' not in second
        dual.finish_chat()
        # Another model's learned route stays native.
        learner.current = {**learner.base, 'id': 'other-night', 'kind': 'mlx-adapter', 'adapter': '/other/adapter'}
        third = await dual.chat('other', None, learner, config)
        assert third['kind'] == 'native' and third['adapter'] == '/other/adapter'
        dual.finish_chat()
        assert not dual.chat_slot.locked() and dual.active == 0
    asyncio.run(run())


def test_chat_skips_clear_when_splash_export_pending_already_none(profile):
    async def run():
        binding, learner = profile
        set_calls = []
        learner.get = lambda key: None
        learner.set = lambda *args: set_calls.append(args)

        class Native:
            url, process = 'http://127.0.0.1:17613/v1', None

            async def park(self):
                pass

            async def ensure(self, version):
                pass

        class Serving:
            process, binding = SimpleNamespace(returncode=None), None

            async def ensure(self, selected):
                self.binding = selected

            async def stop(self):
                pass

        class Lease:
            fd = None

            async def acquire(self, timeout):
                self.fd = 1

            def release(self):
                self.fd = None

        dual = object.__new__(DualEngine)
        dual.bindings, dual.native, dual.splash, dual.lease = {'qwen4': binding}, Native(), Serving(), Lease()
        dual.transition, dual.chat_slot = asyncio.Lock(), asyncio.Lock()
        dual.available = asyncio.Event()
        dual.available.set()
        dual.active, dual.engine_key, dual.native_active = 0, None, False
        dual.frontend_native = contextvars.ContextVar('test-native', default=False)
        dual._artifact_cache = {}
        config = SimpleNamespace(model=binding['artifact'], upstream_timeout=1)
        route = await dual.chat('qwen4', None, learner, config)
        assert route['kind'] == 'splash' and route['learned']
        assert set_calls == []
        dual.finish_chat()
    asyncio.run(run())


def test_chat_tolerates_sqlite_locked_on_export_pending_get_and_set(profile):
    async def run():
        binding, learner = profile
        learner.nights = lambda: [
            {'id': 'night-30', 'status': 'accepted', 'record': {'accepted': True}},
        ]
        learner.current = {**learner.base, 'id': 'night-30', 'kind': 'mlx-fused', 'artifact': binding['artifact'], 'night': 'night-30'}

        def fail_locked(*args):
            raise sqlite3.OperationalError('database is locked')

        learner.get = fail_locked
        learner.set = fail_locked

        class Native:
            url, process = 'http://127.0.0.1:17613/v1', None

            async def park(self):
                pass

            async def ensure(self, version):
                pass

        class Serving:
            process, binding = None, None

            async def ensure(self, selected):
                pass

            async def stop(self):
                pass

        class Lease:
            fd = None

            async def acquire(self, timeout):
                self.fd = 1

            def release(self):
                self.fd = None

        dual = object.__new__(DualEngine)
        dual.bindings, dual.native, dual.splash, dual.lease = {'qwen4': binding}, Native(), Serving(), Lease()
        dual.transition, dual.chat_slot = asyncio.Lock(), asyncio.Lock()
        dual.available = asyncio.Event()
        dual.available.set()
        dual.active, dual.engine_key, dual.native_active = 0, None, False
        dual.frontend_native = contextvars.ContextVar('test-native', default=False)
        dual._artifact_cache = {}
        config = SimpleNamespace(model=binding['artifact'], upstream_timeout=1)
        route = await dual.chat('qwen4', None, learner, config)
        assert route['kind'] == 'splash'
        dual.finish_chat()
    asyncio.run(run())
