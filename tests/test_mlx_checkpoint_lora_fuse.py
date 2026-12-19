"""CPU-only unit tests for MLX frozen cache checkpointing, LoRA targeting,
teacher head context, and 4-bit MoE/unquantized high-precision fusion."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)
nn = pytest.importorskip("mlx.nn", exc_type=ImportError)
pytest.importorskip("mlx_lm", exc_type=ImportError)

from mlx_lm.models.cache import ArraysCache, CacheList, KVCache  # noqa: E402
from mlx_lm.tuner.lora import (  # noqa: E402
    LoRALinear,
    LoRASwitchLinear,
    QuantizedSwitchLinear,
    SwitchLinear,
)
from mlx_lm.tuner.trainer import grad_checkpoint  # noqa: E402
from mlx_lm.tuner.utils import linear_to_lora_layers  # noqa: E402

from songe.backends.mlx import Backend, lora_keys  # noqa: E402
from songe.sleep import fuse_worker  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        yield
    finally:
        mx.set_default_device(previous)


def _bare_backend(model=None):
    backend = object.__new__(Backend)
    backend.mx = mx
    backend.nn = nn
    backend.model = model
    backend.check = lambda: None
    backend.wrappers = []
    backend.config = SimpleNamespace(
        teacher_chunk=4,
        token_chunk=4,
        max_sequence=8,
        loss="forward_kl",
        beta=0.5,
        teacher_top_k=0,
        vocab_clip=0.0,
    )
    return backend


# ---------------------------------------------------------------------------
# 1. Gradient checkpointing with Frozen KVCache, FrozenArrays, and CacheList
# ---------------------------------------------------------------------------


def test_frozen_kv_cache_matches_uncheckpointed_gradients():
    class OffsetAttnLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)
            self.offsets_seen = []

        def __call__(self, x, cache=None):
            offset = cache.offset if cache is not None else 0
            self.offsets_seen.append(offset)
            # Simulate RoPE depending on cache.offset
            scale = mx.array(float(offset + 1))
            k = self.proj(x) * scale
            if cache is not None:
                k, _ = cache.update_and_fetch(k, k)
                # Mirror qwen4_exp Attention attaching mx.depends to cache.keys
                cache.keys = mx.depends(cache.keys, (k,))
            return (k * k).mean(axis=2, keepdims=True)

    mx.random.seed(11)
    ref = OffsetAttnLayer()
    cp = OffsetAttnLayer()
    cp.proj.weight = mx.array(ref.proj.weight)

    kv = KVCache()
    prefix = mx.random.normal((1, 1, 5, 4))
    kv.update_and_fetch(prefix, prefix)
    mx.eval(kv.state)

    backend = _bare_backend()
    x = mx.random.normal((1, 1, 3, 4))

    def run_loss(layer):
        frozen = backend.frozen([kv])[0]
        return layer(x, cache=frozen).sum()

    v_ref, g_ref = nn.value_and_grad(ref, run_loss)(ref)
    mx.eval(v_ref, g_ref)

    grad_checkpoint(cp)
    v_cp, g_cp = nn.value_and_grad(cp, run_loss)(cp)
    mx.eval(v_cp, g_cp)

    assert ref.offsets_seen == [5]
    assert cp.offsets_seen == [5, 5]
    assert abs(float(v_ref) - float(v_cp)) < 1e-5
    diff = float(mx.max(mx.abs(g_ref["proj"]["weight"] - g_cp["proj"]["weight"])))
    assert diff < 1e-5


def test_frozen_empty_kv_cache_handles_zero_offset():
    backend = _bare_backend()
    empty = KVCache()
    frozen = backend.frozen([empty])[0]
    assert frozen.offset == 0
    assert frozen.keys is None
    k = mx.ones((1, 1, 2, 4))
    out_k, out_v = frozen.update_and_fetch(k, k)
    assert out_k.shape == (1, 1, 2, 4)
    assert out_v.shape == (1, 1, 2, 4)
    assert frozen.offset == 0


def test_frozen_arrays_cache_matches_uncheckpointed_gradients():
    class RecurrentLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)

        def __call__(self, x, cache=None):
            conv_state = cache[0] if cache is not None else mx.zeros_like(x)
            rec_state = cache[1] if cache is not None else mx.zeros_like(x)
            y = self.proj(x) + conv_state + 0.5 * rec_state
            if cache is not None:
                cache[0] = y
                cache[1] = y * 2.0
                cache.advance(x.shape[1])
            return (y * y).sum()

    mx.random.seed(23)
    ref = RecurrentLayer()
    cp = RecurrentLayer()
    cp.proj.weight = mx.array(ref.proj.weight)

    ac = ArraysCache(2, left_padding=[1])
    ac.cache = [mx.random.normal((1, 2, 4)), mx.random.normal((1, 2, 4))]
    ac.lengths = mx.array([2])
    mx.eval(ac.state)

    backend = _bare_backend()
    x = mx.random.normal((1, 2, 4))

    def run_loss(layer):
        frozen = backend.frozen([ac])[0]
        assert frozen.make_mask(2) is not None
        return layer(x, cache=frozen).sum()

    v_ref, g_ref = nn.value_and_grad(ref, run_loss)(ref)
    mx.eval(v_ref, g_ref)

    grad_checkpoint(cp)
    v_cp, g_cp = nn.value_and_grad(cp, run_loss)(cp)
    mx.eval(v_cp, g_cp)

    assert abs(float(v_ref) - float(v_cp)) < 1e-5
    diff = float(mx.max(mx.abs(g_ref["proj"]["weight"] - g_cp["proj"]["weight"])))
    assert diff < 1e-5


def test_prefix_state_and_frozen_support_cache_list():
    class HybridBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4, bias=False)

        def __call__(self, x, cache=None):
            kv, idx_kv = cache[0], cache[1]
            s = x.shape[1]
            raw_k = self.proj(x)[:, None, :, :] * float(kv.offset + 1)
            k, _ = kv.update_and_fetch(raw_k, raw_k)
            idx_k, _ = idx_kv.update_and_fetch(raw_k, raw_k)
            n = idx_k.shape[2]
            # Mirror qwen4_exp QSAIndexer writing into cache.values tail and reading back.
            idx_kv.values[..., n - s : n, :] = raw_k * 2.0
            return (k + idx_kv.values[..., :n, :]).mean(axis=1)

    class HybridInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 4)
            self.layers = [HybridBlock()]

        def __call__(self, ids, cache=None):
            h = self.embed(ids)
            for layer, c in zip(self.layers, cache, strict=True):
                h = layer(h, cache=c)
            return h

    class HybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = HybridInner()

        @property
        def layers(self):
            return self.model.layers

        def make_cache(self):
            return [CacheList(KVCache(), KVCache())]

    mx.random.seed(31)
    model_ref = HybridModel()
    model_cp = HybridModel()
    model_cp.model.embed.weight = mx.array(model_ref.model.embed.weight)
    model_cp.model.layers[0].proj.weight = mx.array(model_ref.model.layers[0].proj.weight)
    mx.eval(model_ref.parameters(), model_cp.parameters())

    backend_ref = _bare_backend(model_ref)
    state_ref = backend_ref.prefix_state([1, 2, 3, 4, 5])
    assert state_ref is not None and isinstance(state_ref[0], CacheList)

    tail = mx.array([[6, 7, 8]])

    def loss_fn(model, backend, state):
        return model.model(tail, cache=backend.frozen(state)).sum()

    v_ref, g_ref = nn.value_and_grad(
        model_ref, lambda m: loss_fn(m, backend_ref, state_ref)
    )(model_ref)
    mx.eval(v_ref, g_ref)

    backend_cp = _bare_backend(model_cp)
    backend_cp.prepare()
    state_cp = backend_cp.prefix_state([1, 2, 3, 4, 5])
    assert state_cp is not None and isinstance(state_cp[0], CacheList)
    v_cp, g_cp = nn.value_and_grad(
        model_cp, lambda m: loss_fn(m, backend_cp, state_cp)
    )(model_cp)
    mx.eval(v_cp, g_cp)

    assert abs(float(v_ref) - float(v_cp)) < 1e-5
    diff = float(
        mx.max(
            mx.abs(
                g_ref["model"]["layers"][0]["proj"]["weight"]
                - g_cp["model"]["layers"][0]["proj"]["weight"]
            )
        )
    )
    assert diff < 1e-5


def test_prepare_checkpoints_all_distinct_layer_classes_once():
    class LinearLayer(nn.Module):
        def __call__(self, x):
            return x

    class FullLayer(nn.Module):
        def __call__(self, x):
            return x

    model = SimpleNamespace(layers=[LinearLayer(), FullLayer(), LinearLayer()])
    b1 = _bare_backend(model)
    b1.prepare()
    wrapped_linear = LinearLayer.__call__
    wrapped_full = FullLayer.__call__
    assert getattr(wrapped_linear, "__songe_checkpointed__", False) is True
    assert getattr(wrapped_full, "__songe_checkpointed__", False) is True

    # Second Backend instance must not double-wrap already checkpointed classes.
    b2 = _bare_backend(model)
    b2.prepare()
    assert LinearLayer.__call__ is wrapped_linear
    assert FullLayer.__call__ is wrapped_full


# ---------------------------------------------------------------------------
# 2. Safe LoRA targeting (dense, small MoE, large MoE, hybrid Qwen4-like)
# ---------------------------------------------------------------------------


def test_lora_keys_qwen4_hybrid_moe_excludes_routers_gates_embeddings_and_experts():
    class FakeIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.index_qk_proj = nn.Linear(16, 8, bias=False)

    class FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(16, 16, bias=False)
            self.k_proj = nn.Linear(16, 8, bias=False)
            self.v_proj = nn.Linear(16, 8, bias=False)
            self.o_proj = nn.Linear(16, 16, bias=False)
            self.indexer = FakeIndexer()

    class FakeLinearAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkv = nn.Linear(16, 32, bias=False)
            self.in_proj_z = nn.Linear(16, 16, bias=False)
            self.in_proj_a = nn.Linear(16, 4, bias=False)
            self.in_proj_b = nn.Linear(16, 4, bias=False)
            self.out_proj = nn.Linear(16, 16, bias=False)

    class FakeMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(16, 32, bias=False)
            self.up_proj = nn.Linear(16, 32, bias=False)
            self.down_proj = nn.Linear(32, 16, bias=False)

    class FakeSwitchGLU(nn.Module):
        def __init__(self, experts):
            super().__init__()
            self.gate_proj = SwitchLinear(16, 32, experts, bias=False)
            self.up_proj = SwitchLinear(16, 32, experts, bias=False)
            self.down_proj = SwitchLinear(32, 16, experts, bias=False)

    class FakeMoE(nn.Module):
        def __init__(self, experts=256):
            super().__init__()
            self.gate = nn.Linear(16, experts, bias=False)
            self.switch_mlp = FakeSwitchGLU(experts)
            self.shared_expert = FakeMLP()
            self.shared_expert_gate = nn.Linear(16, 1, bias=False)

    class FakeHyper(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_mix_weight_up = nn.Linear(4, 16, bias=False)
            self.input_mix_weight_down = nn.Linear(16, 4, bias=False)

    class FakeNGram(nn.Module):
        def __init__(self):
            super().__init__()
            self.ngram_embedding = [nn.Embedding(64, 8), nn.Embedding(67, 8)]

    class FakePLE(nn.Module):
        def __init__(self):
            super().__init__()
            self.ple_embedding = FakeNGram()
            self.key_proj = nn.Linear(16, 32, bias=False)
            self.value_proj = nn.Linear(16, 16, bias=False)

    class FakeDecoderLayer(nn.Module):
        def __init__(self, linear=False):
            super().__init__()
            if linear:
                self.linear_attn = FakeLinearAttn()
                self.ple = FakePLE()
            else:
                self.self_attn = FakeAttn()
            self.mlp = FakeMoE(experts=256)
            self.attn_hyper_connection = FakeHyper()
            self.mlp_hyper_connection = FakeHyper()

    class FakeQwen4(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [FakeDecoderLayer(linear=True), FakeDecoderLayer(linear=False)]

    model = FakeQwen4()
    keys = lora_keys(model)
    assert keys == sorted(
        [
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
            "mlp.shared_expert.down_proj",
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "self_attn.k_proj",
            "self_attn.o_proj",
            "self_attn.q_proj",
            "self_attn.v_proj",
        ]
    )

    # Applying linear_to_lora_layers with these keys wraps only the safe targets.
    model.freeze()
    linear_to_lora_layers(
        model, len(model.layers), {"rank": 4, "scale": 1.0, "dropout": 0.0, "keys": keys}
    )
    wrapped = {
        name for name, m in model.named_modules() if hasattr(m, "lora_a")
    }
    assert any("shared_expert.gate_proj" in n for n in wrapped)
    assert not any("switch_mlp" in n for n in wrapped)
    assert not any("ngram_embedding" in n for n in wrapped)
    assert not any("in_proj_a" in n or "in_proj_b" in n for n in wrapped)
    assert not any(n.endswith(".gate") or "shared_expert_gate" in n for n in wrapped)
    assert not any("hyper_connection" in n or "indexer" in n or ".ple." in n for n in wrapped)


def test_lora_keys_preserves_dense_and_small_moe_but_skips_large_moe_experts():
    class SmallMoELayer(nn.Module):
        def __init__(self, experts):
            super().__init__()
            self.self_attn = SimpleNamespace()
            self.q_proj = nn.Linear(16, 16, bias=False)
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(16, experts, bias=False)
            self.mlp.switch_mlp = nn.Module()
            self.mlp.switch_mlp.gate_proj = SwitchLinear(16, 32, experts, bias=False)

    small = SimpleNamespace(layers=[SmallMoELayer(experts=8)])
    large = SimpleNamespace(layers=[SmallMoELayer(experts=128)])

    small_keys = lora_keys(small)
    large_keys = lora_keys(large)

    assert "q_proj" in small_keys
    assert "mlp.switch_mlp.gate_proj" in small_keys
    assert "mlp.gate" not in small_keys

    assert "q_proj" in large_keys
    assert "mlp.switch_mlp.gate_proj" not in large_keys
    assert "mlp.gate" not in large_keys


# ---------------------------------------------------------------------------
# 3. high_precision_fuse with 4-bit LoRASwitchLinear & unquantized layers
# ---------------------------------------------------------------------------


def test_high_precision_fuse_handles_4bit_moe_and_unquantized_layers(monkeypatch, tmp_path):
    class MixedMoEModel(nn.Module):
        def __init__(self):
            super().__init__()
            # 4-bit dense projection -> should fuse to 8-bit QuantizedLinear
            self.q_proj = nn.Linear(64, 64, bias=False).to_quantized(
                group_size=64, bits=4
            )
            # 4-bit MoE experts -> should fuse to 8-bit QuantizedSwitchLinear
            self.switch_proj = SwitchLinear(64, 64, 4, bias=False).to_quantized(
                group_size=64, bits=4
            )
            # Unquantized router/narrow gate -> must stay unquantized nn.Linear
            self.router = nn.Linear(64, 12, bias=False)
            # Already 8-bit layer -> stays 8-bit
            self.high_proj = nn.Linear(64, 64, bias=False).to_quantized(
                group_size=64, bits=8
            )

    mx.random.seed(42)
    model = MixedMoEModel()
    model.q_proj = LoRALinear.from_base(model.q_proj, r=4, scale=1.0)
    model.switch_proj = LoRASwitchLinear.from_base(model.switch_proj, r=4, scale=1.0)
    model.router = LoRALinear.from_base(model.router, r=4, scale=1.0)
    model.high_proj = LoRALinear.from_base(model.high_proj, r=4, scale=1.0)
    # Set nonzero lora_b so fusion actually merges the adapter delta.
    for _, m in model.named_modules():
        if hasattr(m, "lora_b"):
            m.lora_b = mx.random.normal(m.lora_b.shape) * 0.05
    mx.eval(model.parameters())

    x = mx.random.normal((2, 64))
    idx = mx.array([0, 2])
    expected_q = model.q_proj(x)
    expected_sw = model.switch_proj(x[:, None, :], idx)
    expected_router = model.router(x)
    expected_high = model.high_proj(x)
    mx.eval(expected_q, expected_sw, expected_router, expected_high)

    saved = {}
    config = {
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
        "quantization_config": {"group_size": 64, "bits": 4, "mode": "affine"},
    }

    import mlx_lm.utils as mlx_utils

    monkeypatch.setattr(
        mlx_utils,
        "load",
        lambda *_a, **_kw: (model, SimpleNamespace(), config),
    )
    monkeypatch.setattr(
        mlx_utils,
        "save",
        lambda save_path, model_path, m, tok, cfg, donate_model=False: saved.update(
            model=m, config=cfg
        ),
    )

    assert fuse_worker.high_precision_fuse("base", "adapter", str(tmp_path / "out")) is True

    fused = saved["model"]
    out_quant = saved["config"]["quantization"]
    assert isinstance(fused.q_proj, nn.QuantizedLinear) and fused.q_proj.bits == 8
    assert isinstance(fused.switch_proj, QuantizedSwitchLinear) and fused.switch_proj.bits == 8
    assert isinstance(fused.router, nn.Linear) and not isinstance(fused.router, nn.QuantizedLinear)
    assert isinstance(fused.high_proj, nn.QuantizedLinear) and fused.high_proj.bits == 8
    assert out_quant["q_proj"]["bits"] == 8
    assert out_quant["switch_proj"]["bits"] == 8
    assert "router" not in out_quant
    assert "high_proj" not in out_quant

    actual_q = fused.q_proj(x)
    actual_sw = fused.switch_proj(x[:, None, :], idx)
    actual_router = fused.router(x)
    actual_high = fused.high_proj(x)
    mx.eval(actual_q, actual_sw, actual_router, actual_high)

    assert float(mx.max(mx.abs(actual_q - expected_q))) < 0.05
    assert float(mx.max(mx.abs(actual_sw - expected_sw))) < 0.05
    assert float(mx.max(mx.abs(actual_router - expected_router))) < 1e-5
    assert float(mx.max(mx.abs(actual_high - expected_high))) < 0.05


# ---------------------------------------------------------------------------
# 4. Non-streaming teacher head uses teacher() instead of base()
# ---------------------------------------------------------------------------


def test_compare_and_train_step_use_teacher_context_for_adapted_head():
    contexts_entered = []

    class AdaptedHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = mx.ones((4, 4))
            self.lora_a = mx.zeros((4, 2))

        def __call__(self, h):
            return h @ self.weight

    class TinyText(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = AdaptedHead()
            self.args = SimpleNamespace(tie_word_embeddings=False)
            self.model = SimpleNamespace()

    backend = _bare_backend(TinyText())

    @contextlib.contextmanager
    def fake_base():
        contexts_entered.append("base")
        yield

    @contextlib.contextmanager
    def fake_teacher():
        contexts_entered.append("teacher")
        yield

    backend.base = fake_base
    backend.teacher = fake_teacher
    backend.teacher_hidden = lambda prompt, y, ctx=None: (
        ctx.__enter__(),
        ctx.__exit__(None, None, None),
        mx.ones((1, len(y), 4)),
    )[2]
    backend.hidden = lambda ids: mx.ones((1, len(ids), 4))

    val = backend.compare([1, 2], [1, 2, 3], [4, 5])
    assert abs(val) < 1e-6
    # Both teacher_hidden and head() inside compare() must use teacher, never base.
    assert contexts_entered == ["teacher", "teacher"]


@pytest.mark.parametrize("has_hindsight,expected_ctx", [(True, "teacher"), (False, "base")])
def test_train_step_non_streaming_head_uses_teacher_for_hindsight_and_base_for_anchor(
    monkeypatch, has_hindsight, expected_ctx
):
    from songe.backends import mlx as mlx_mod

    class TinyInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(16, 4)

        def __call__(self, ids, cache=None):
            return self.embed(ids)

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyInner()
            self.lm_head = LoRALinear.from_base(nn.Linear(4, 16, bias=False), r=2, scale=1.0)
            self.args = SimpleNamespace(tie_word_embeddings=False)

    monkeypatch.setattr(
        mlx_mod,
        "paired_prompts",
        lambda tok, step, cfg: ([1, 2, 3], [1, 2, 3, 4]),
    )

    contexts_entered = []
    model = TinyModel()
    mx.eval(model.parameters())
    backend = _bare_backend(model)
    backend.tokenizer = SimpleNamespace()
    backend.sample = lambda prompt, seed=None: ([5, 6], "ok", None)
    backend.prefix_state = lambda ids: None

    @contextlib.contextmanager
    def fake_base():
        contexts_entered.append("base")
        yield

    @contextlib.contextmanager
    def fake_teacher():
        contexts_entered.append("teacher")
        yield

    backend.base = fake_base
    backend.teacher = fake_teacher

    def fake_teacher_hidden(prompt, y, ctx=None):
        with ctx:
            return mx.ones((1, len(y), 4))

    backend.teacher_hidden = fake_teacher_hidden
    step = (
        {"hindsight": [{"role": "user", "content": "fix"}]}
        if has_hindsight
        else {"hindsight": []}
    )
    val, grads, count = backend.train_step(step, optimizer=None)
    assert count == 2 and val >= 0.0
    assert contexts_entered == [expected_ctx, expected_ctx]


def test_prefix_state_and_frozen_work_with_stubbed_cache_module(monkeypatch):
    """Regression for CI environments (e.g. test_training_batches) that inject
    only sys.modules['mlx_lm.models.cache'] without installing parent mlx_lm."""
    import sys
    import types

    class StubKVCache:
        def __init__(self):
            self.keys = None
            self.values = None
            self.offset = 0

        @property
        def state(self):
            return self.keys, self.values

    class StubArraysCache:
        def __init__(self, size):
            self.cache = [None] * size

        @property
        def state(self):
            return self.cache

    stub_cache = types.ModuleType("mlx_lm.models.cache")
    stub_cache.KVCache = StubKVCache
    stub_cache.ArraysCache = StubArraysCache
    stub_cache.make_prompt_cache = lambda model: [StubKVCache()]

    # Hide parent mlx_lm packages just like Linux CPU CI without mlx_lm installed.
    for mod_name in [k for k in list(sys.modules) if k == "mlx_lm" or k.startswith("mlx_lm.")]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.cache", stub_cache)
    # Prevent importing real mlx_lm from disk even if installed locally.
    monkeypatch.setitem(sys.modules, "mlx_lm", None)

    class TinyInner(nn.Module):
        def __call__(self, x, cache=None):
            if cache is not None:
                c = cache[0]
                t = x.shape[1]
                k = mx.ones((1, 1, t, 4))
                c.keys = k if c.keys is None else mx.concatenate([c.keys, k], axis=2)
                c.values = k if c.values is None else mx.concatenate([c.values, k], axis=2)
                c.offset += t
            return mx.zeros((1, x.shape[1], 4))

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = TinyInner()

    backend = _bare_backend(TinyModel())
    state = backend.prefix_state([1, 2, 3])
    assert state is not None and len(state) == 1 and state[0].offset == 3
    frozen_cache = backend.frozen(state)
    assert len(frozen_cache) == 1 and frozen_cache[0].offset == 3


