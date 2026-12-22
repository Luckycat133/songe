import sys
import types

import pytest

mx = pytest.importorskip("mlx.core", exc_type=ImportError)

from songe.sleep import compat  # noqa: E402

mx.set_memory_limit(512 * 1024 * 1024)


def tensors(heads=4, kv_heads=4, length=12, source=12, dim=32, seed=0):
    mx.random.seed(seed)
    q = mx.random.normal((1, heads, length, dim))
    k = mx.random.normal((1, kv_heads, source, dim))
    v = mx.random.normal((1, kv_heads, source, dim))
    sinks = mx.random.normal((heads,))
    return q, k, v, sinks


@pytest.mark.parametrize("kv_heads", [4, 2])
@pytest.mark.parametrize("mask_kind", ["causal", "bool", "additive", "none"])
def test_sinks_attention_matches_fused_kernel(kv_heads, mask_kind):
    q, k, v, sinks = tensors(kv_heads=kv_heads)
    length = source = q.shape[2]
    causal = mx.arange(length)[:, None] >= mx.arange(source)[None, :]
    mask = {
        "causal": "causal",
        "bool": causal,
        "additive": mx.where(causal, 0.0, -1e9).astype(mx.float32),
        "none": None,
    }[mask_kind]
    expected = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=0.125, mask=mask, sinks=sinks
    )
    actual = compat.sdpa_with_sinks(q, k, v, 0.125, mask, sinks)
    assert mx.allclose(expected, actual, atol=1e-4).item()


def test_sinks_attention_is_differentiable():
    q, k, v, sinks = tensors(kv_heads=2)

    def loss(q, k, v, sinks):
        return compat.sdpa_with_sinks(q, k, v, 0.125, "causal", sinks).sum()

    grads = mx.grad(loss, argnums=(0, 1, 2, 3))(q, k, v, sinks)
    mx.eval(grads)
    assert all(mx.all(mx.isfinite(g)).item() for g in grads)
    assert grads[3].shape == sinks.shape


def test_patches_only_touch_loaded_modules(monkeypatch):
    calls = []

    def original(queries, keys, values, cache, scale, mask, sinks=None):
        calls.append(sinks is None)
        return queries

    fake = types.ModuleType("mlx_lm.models.fake_sinks")
    fake.scaled_dot_product_attention = original
    monkeypatch.setitem(sys.modules, "mlx_lm.models.fake_sinks", fake)
    compat.apply()
    q, k, v, sinks = tensors()
    # Without sinks the original fused kernel is still used.
    fake.scaled_dot_product_attention(q, k, v, None, 0.125, "causal")
    assert calls == [True]
    # With sinks the differentiable implementation takes over.
    out = fake.scaled_dot_product_attention(q, k, v, None, 0.125, "causal", sinks)
    assert calls == [True] and out.shape == q.shape
    # Applying twice does not wrap twice.
    patched = fake.scaled_dot_product_attention
    compat.apply()
    assert fake.scaled_dot_product_attention is patched


def test_patches_cover_mlx_lm_layers_layout(monkeypatch):
    calls = []

    def original_sdpa(queries, keys, values, cache, scale, mask, sinks=None):
        calls.append(sinks is None)
        return queries

    fake_attn = types.ModuleType("mlx_lm.layers.attention")
    fake_attn.scaled_dot_product_attention = original_sdpa
    monkeypatch.setitem(sys.modules, "mlx_lm.layers.attention", fake_attn)

    fake_rec = types.ModuleType("mlx_lm.layers.recurrent")
    fake_rec.gated_delta_ops = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "mlx_lm.layers.recurrent", fake_rec)

    compat.apply()

    q, k, v, sinks = tensors()
    out = fake_attn.scaled_dot_product_attention(q, k, v, None, 0.125, "causal", sinks)
    assert not calls and out.shape == q.shape
    if hasattr(mx.fast, "gated_delta_update"):
        assert getattr(fake_rec.gated_delta_ops, "__songe__", False) is True


def test_gated_delta_patch_matches_reference():
    try:
        import mlx_lm.layers.recurrent as gated_delta
    except ImportError:
        gated_delta = pytest.importorskip("mlx_lm.models.gated_delta")
    if not hasattr(mx.fast, "gated_delta_update"):
        pytest.skip("MLX without the gated delta primitive")
    reference = gated_delta.gated_delta_ops
    if getattr(reference, "__songe__", False):
        pytest.skip("already patched in this process")
    mx.random.seed(1)
    b, t, hk, hv, dk, dv = 1, 16, 2, 4, 128, 128
    q = mx.random.normal((b, t, hk, dk)) * 0.1
    k = mx.random.normal((b, t, hk, dk)) * 0.1
    v = mx.random.normal((b, t, hv, dv))
    g = mx.random.uniform(0.8, 1.0, (b, t, hv))
    beta = mx.random.uniform(0, 1, (b, t, hv))
    state = mx.zeros((b, hv, dv, dk), dtype=mx.float32)
    expected = reference(q, k, v, g, beta, state, None)
    compat.apply()
    actual = gated_delta.gated_delta_ops(q, k, v, g, beta, state, None)
    assert gated_delta.gated_delta_ops is not reference
    for e, a in zip(expected, actual, strict=True):
        assert mx.allclose(e, a, atol=1e-4).item()


def test_mlx_optimizer_accepts_float_schedule_past_warmup():
    pytest.importorskip("mlx.core")
    import math
    from types import SimpleNamespace

    import mlx.core as mx
    import mlx.optimizers as optim

    from songe.backends.mlx import Backend as MLXBackend

    backend = SimpleNamespace(mx=mx, optim=optim)
    optimizer = MLXBackend.optimizer(
        backend, lambda step: 1e-3 * (1 + math.cos(math.pi * 0.5)) / 2
    )
    params = {"w": mx.ones((2,))}
    optimizer.update(params, {"w": mx.ones((2,), dtype=mx.bfloat16)})
    mx.eval(params)


def test_qwen4_exp_compat_stops_gradient_on_ngram_ids(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace

    from songe.sleep import compat

    stopped = []
    fake_mx = SimpleNamespace(
        stop_gradient=lambda v: (stopped.append(v), ("stopped", v))[1]
    )
    monkeypatch.setattr(compat, "mx", fake_mx)

    class FakeNGram:
        def __call__(self, ids, cache=None, *, extra=None):
            return ("ngram", ids, cache, extra)

    fake_mod = ModuleType("mlx_lm.models.qwen4_exp.layers")
    fake_mod.NGramEmbedding = FakeNGram
    monkeypatch.setitem(sys.modules, "mlx_lm.models.qwen4_exp.layers", fake_mod)

    assert compat._qwen4_exp() is True
    assert FakeNGram()("ids-val", "c", extra=1) == ("ngram", ("stopped", "ids-val"), "c", 1)
    assert compat._qwen4_exp() is False


def test_qwen4_exp_real_model_grad_checkpoint_parity():
    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from mlx.utils import tree_flatten

    qwen4_exp = pytest.importorskip("mlx_lm.models.qwen4_exp")
    q4cfg = pytest.importorskip("mlx_lm.models.qwen4_exp.config")
    q4layers = pytest.importorskip("mlx_lm.models.qwen4_exp.layers")
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers

    from songe.sleep import compat

    text_cfg = {
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 256,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
        },
        "eos_token_id": 0,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "shared_expert_intermediate_size": 64,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 16,
        "linear_value_head_dim": 16,
        "linear_conv_kernel_dim": 4,
        "hc_count": 2,
        "hc_lowrank": 8,
        "indexer_n_heads": 2,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 16,
        "indexer_budget": 8,
        "indexer_compress_ratio": 4,
        "ngram_size": 2,
        "heads_per_ngram": 2,
        "ngram_vocab_size_base": 64,
        "ple_embed_dim": 16,
        "ple_layer_ids": [0, 1],
        "layer_types": ["linear_attention", "full_attention"],
        "sparse_attention": True,
        "sparse_prefill_min_context": 8,
    }

    def build(checkpoint):
        mx.random.seed(0)
        args = q4cfg.ModelArgs.from_dict(
            {"model_type": "qwen4_exp", "text_config": text_cfg}
        )
        model = qwen4_exp.Model(args)
        mx.eval(model.parameters())
        model.freeze()
        linear_to_lora_layers(model, 2, {"rank": 4, "scale": 2.0, "dropout": 0.0})
        if checkpoint:
            for layer in model.layers:
                grad_checkpoint(layer)
        return model

    ids = mx.array([list(range(1, 17))])
    original_ngram = q4layers.NGramEmbedding.__call__
    try:
        ref = build(checkpoint=False)
        ref_loss, ref_grads = nn.value_and_grad(ref, lambda m: m(ids).sum())(ref)
        mx.eval(ref_loss, ref_grads)

        unpatched = build(checkpoint=True)
        with pytest.raises(ValueError, match="Cannot calculate VJP with respect to indices"):
            val, grads = nn.value_and_grad(unpatched, lambda m: m(ids).sum())(unpatched)
            mx.eval(val, grads)

        assert compat._qwen4_exp() is True
        patched = build(checkpoint=True)
        loss, grads = nn.value_and_grad(patched, lambda m: m(ids).sum())(patched)
        mx.eval(loss, grads)

        assert abs(float(loss) - float(ref_loss)) < 1e-5
        max_diff = max(
            float(mx.max(mx.abs(a - b)))
            for (_, a), (_, b) in zip(
                tree_flatten(ref_grads), tree_flatten(grads), strict=True
            )
        )
        assert max_diff < 1e-5
    finally:
        q4layers.NGramEmbedding.__call__ = original_ngram


def test_inkling_compat_patches_depth_attention_and_query_blocks(monkeypatch):
    import sys
    from types import ModuleType

    from songe.sleep import compat

    fake_mod = ModuleType("mlx_lm.models.inkling2.layers")
    called = []

    def orig_use_kernels():
        return True

    def orig_depth(b, p, q):
        called.append("orig_depth")
        return b

    def orig_attn(q, k, v, bias, sinks, *, scale, window, query_positions, key_positions):
        return q

    fake_mod._use_kernels = orig_use_kernels
    fake_mod._depth_attention = orig_depth
    fake_mod._attention_reference = orig_attn
    monkeypatch.setitem(sys.modules, "mlx_lm.models.inkling2.layers", fake_mod)

    assert compat._inkling() is True
    assert fake_mod._use_kernels() is False
    assert getattr(fake_mod._depth_attention, "__songe__", False) is True
    assert getattr(fake_mod._attention_reference, "__songe_query_blocks__", False) is True


def test_depth_attention_metal_vjp_matches_reference():
    mx = pytest.importorskip("mlx.core")
    if mx.default_device() != mx.gpu or not mx.metal.is_available():
        pytest.skip("Metal GPU required")
    from songe.sleep import compat

    mx.random.seed(0)
    K, B, L, D, Q = 3, 1, 8, 64, 2
    blocks = mx.random.normal((K, B, L, D)).astype(mx.float32) * 0.5
    partial = mx.random.normal((B, L, D)).astype(mx.float32) * 0.5
    queries = mx.random.normal((Q, D)).astype(mx.float32) * 0.5
    cot = mx.random.normal((B, L, Q, D)).astype(mx.float32) * 0.5
    scale = D ** -0.5

    def ref(b, p, q):
        stacked = mx.moveaxis(mx.concatenate([b, p[None]], axis=0), 0, -2)
        weights = mx.softmax((stacked @ q.T) * scale, axis=-2, precise=True)
        return weights.swapaxes(-1, -2) @ stacked

    ref_out, ref_grads = mx.vjp(ref, [blocks, partial, queries], [cot])
    met_out, met_grads = mx.vjp(compat.depth_attention_with_vjp, [blocks, partial, queries], [cot])
    mx.eval(ref_out, ref_grads, met_out, met_grads)

    assert float(mx.max(mx.abs(ref_out[0] - met_out[0])).item()) < 1e-5
    for rg, mg in zip(ref_grads, met_grads, strict=True):
        assert float(mx.max(mx.abs(rg - mg)).item()) < 1e-5

