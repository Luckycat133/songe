"""Explicit dual-engine full-VLM fusion, using the official Deep quality gate."""
import importlib.util
import json
import re
from pathlib import Path
import sys
import threading
import uuid

_IMPORT_LOCK = threading.RLock()


def raw_model_key(config):
    return (getattr(config, 'model_key', None)
            or (getattr(config, 'model_ref', None) or {}).get('serving_id')
            or config.base_identifier)


def profile(config):
    filename = getattr(config, 'splash_bindings_file', '')
    if not filename:
        return None
    from ..dual_engine import read_bindings
    _, _, bindings = read_bindings(filename, config.upstream_url)
    binding = bindings.get(raw_model_key(config))
    row = binding.get('fusion') if binding else None
    if not row or row.get('enabled') is not True:
        return None
    if config.upstream != 'mlx':
        raise ValueError('dual-engine full-VLM fusion requires the native MLX backend')
    if Path(binding['artifact']).resolve() != Path(config.model).resolve():
        raise ValueError('fusion binding differs from the selected original native base')
    if (type(row.get('memory_limit_bytes')) is not int or row['memory_limit_bytes'] <= 0
            or row.get('dtype') not in {'fp16', 'native'}):
        raise ValueError('invalid full-VLM fusion memory/dtype declaration')
    for key in ('worker', 'python'):
        value = row.get(key)
        if not isinstance(value, str) or not Path(value).is_absolute() or not Path(value).is_file():
            raise ValueError('full-VLM fusion requires explicit existing worker and runtime Python')
    # Keep the configured venv Python spelling; resolving that symlink loses its venv.
    return dict(row)


def command(config, adapter, staging, destination):
    row = profile(config)
    if row is None:
        return None
    request = staging / 'songe_pre_gate_request.json'
    record = {'mode':'songe-pre-gate', 'model_id':raw_model_key(config),
              'candidate_id':'pre-gate-' + uuid.uuid4().hex,
              'base_path':str(Path(config.model).resolve()),
              'adapter_path':str(Path(adapter).resolve()),
              'staging':str(Path(staging).resolve()),
              'official_destination':str(Path(destination).resolve())}
    from ..storage import write_json
    write_json(request, record)
    return [row['python'], row['worker'], '--pre-gate', '--pre-gate-record', str(request),
            '--pre-gate-destination', str(staging), '--output-root', str(staging / '.native-export'),
            '--memory-limit-bytes', str(row['memory_limit_bytes']), '--fusion-dtype', row['dtype'],
            '--execute-gpu']


def publish_accepted(config, store, version):
    """CPU-only post-accept hook. Never starts a model or re-evaluates quality."""
    row = profile(config)
    if row is None or not version or version.get('kind') != 'mlx-fused':
        return None
    from ..dual_engine import read_bindings
    _, _, bindings = read_bindings(config.splash_bindings_file, config.upstream_url)
    manifest = bindings[raw_model_key(config)].get('fused_manifest')
    if not manifest:
        raise ValueError('enabled fusion binding requires an external ready manifest path')
    if not isinstance(version.get('id'), str) or not re.fullmatch(r'night-[1-9][0-9]*', version['id']):
        raise ValueError('full-VLM publication requires an official accepted night ID')
    requested = Path(manifest)
    # Per-version immutable manifests; the configured index is the only small pointer.
    version_file = requested.parent / (requested.stem + '-' + version['id'] + '.json')
    worker_root = Path(row['worker']).parent
    module_file = worker_root / 'fused_artifact.py'
    if not module_file.is_file():
        raise ValueError('fused artifact publisher is missing beside configured worker')
    with _IMPORT_LOCK:
        previous_path = None
        current = json.loads(requested.read_text()) if requested.is_file() else None
        # External helper is stdlib-only; load only this explicit operator-owned path.
        previous_sys_path = list(sys.path)
        sys.path.insert(0, str(worker_root))
        try:
            spec = importlib.util.spec_from_file_location('fused_artifact', module_file)
            publisher = importlib.util.module_from_spec(spec)
            old = sys.modules.get('fused_artifact')
            old_provenance = sys.modules.pop('adapter_provenance', None)
            sys.modules['fused_artifact'] = publisher
            try:
                spec.loader.exec_module(publisher)
                if current and current.get('accepted_version_id') != version['id']:
                    old_id = current.get('accepted_version_id')
                    if not isinstance(old_id, str) or not re.fullmatch(r'night-[1-9][0-9]*', old_id):
                        raise ValueError('existing ready pointer has an invalid accepted version')
                    old_file = requested.parent / (requested.stem + '-' + old_id + '.json')
                    if not old_file.exists():
                        publisher.atomic_json_new(old_file, current)
                    elif json.loads(old_file.read_text()) != current:
                        raise ValueError('immutable previous receipt differs from active pointer')
                    previous_path = str(old_file.resolve())
                if not version_file.exists():
                    publisher.publish_existing_from_store(store, version['id'], version_file, previous_path)
                ready = json.loads(version_file.read_text())
                if (ready.get('status') != 'ready' or ready.get('canPublish') is not True
                        or ready.get('qa_only') is True or ready.get('accepted_version_id') != version['id']):
                    raise ValueError('immutable fused receipt does not match accepted version')
                # Revalidate immutable source/artifact hashes and current Store.
                accepted = publisher.accepted_record_from_store(store, version['id'])
                publisher.ready_manifest({**ready, 'status':'staged'}, accepted,
                                         ready['verification'], ready.get('rollback', {}).get('previous_manifest'))
                publisher.accepted_record_from_store(store, version['id'])
                from ..storage import write_json
                write_json(requested, ready)
                return requested
            finally:
                sys.modules.pop('adapter_provenance', None)
                if old_provenance is not None:sys.modules['adapter_provenance'] = old_provenance
                if old is None:sys.modules.pop('fused_artifact', None)
                else:sys.modules['fused_artifact'] = old
        finally:
            sys.path[:] = previous_sys_path
