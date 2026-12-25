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
    assert getattr(fake_mod._depth_attention, "__songe__", False) is True
    assert getattr(fake_mod._attention_reference, "__songe_query_blocks__", False) is True

    # Inference / training=False keeps fast path.
    assert fake_mod._use_kernels() is True
    q = mx.zeros((1, 2, 4, 8))
    k = mx.zeros((1, 2, 4, 8))
    v = mx.zeros((1, 2, 4, 8))
    bias = mx.zeros((1, 4, 4))
    sinks = mx.zeros((1, 4))
    qpos = mx.arange(4)
    kpos = mx.arange(4)
    out = fake_mod._attention_reference(
        q, k, v, bias, sinks, scale=0.25, window=4, query_positions=qpos, key_positions=kpos
    )
    assert out.shape == q.shape

    # Training scope forces reference kernels off and restores cleanly on exit.
    token = compat._INKLING_TRAINING.set(True)
    try:
        assert fake_mod._use_kernels() is False
    finally:
        compat._INKLING_TRAINING.reset(token)
    assert fake_mod._use_kernels() is True


def test_inkling_attention_reference_128_block_parity_non_multiple(monkeypatch):
    from types import ModuleType

    from songe.sleep import compat

    seen_lens = []

    def orig_attn(q, k, v, bias, sinks, *, scale, window, query_positions, key_positions):
        # Match mlx_lm.models.inkling2.layers._attention_reference:
        # takes query (B, Hq, L, D) and returns (B, L, Hq, D).
        seen_lens.append(q.shape[2])
        q_pos = query_positions.astype(mx.float32)[None, None, :, None]
        return (q * scale + bias[:, None, :, :1] + sinks[:, None, :, None] + q_pos * 1e-3).transpose(
            0, 2, 1, 3
        )

    fake_mod = ModuleType("mlx_lm.models.inkling2.layers")
    fake_mod._use_kernels = lambda: True
    fake_mod._attention_reference = orig_attn
    monkeypatch.setitem(sys.modules, "mlx_lm.models.inkling2.layers", fake_mod)

    assert compat._inkling() is True

    seq_len = 160
    mx.random.seed(7)
    q = mx.random.normal((1, 2, seq_len, 8))
    k = mx.random.normal((1, 2, seq_len, 8))
    v = mx.random.normal((1, 2, seq_len, 8))
    bias = mx.random.normal((1, seq_len, 4))
    sinks = mx.random.normal((1, seq_len))
    qpos = mx.arange(seq_len)
    kpos = mx.arange(seq_len)

    expected = orig_attn(
        q, k, v, bias, sinks, scale=0.5, window=160, query_positions=qpos, key_positions=kpos
    )
    # Inference stays unwrapped (single full call).
    seen_lens.clear()
    eval_out = fake_mod._attention_reference(
        q, k, v, bias, sinks, scale=0.5, window=160, query_positions=qpos, key_positions=kpos
    )
    mx.eval(expected, eval_out)
    assert seen_lens == [160]
    assert eval_out.shape == (1, seq_len, 2, 8)
    assert mx.allclose(expected, eval_out, atol=1e-5).item()

    # Training splits into 128-query checkpointed blocks and concatenates along axis=1.
    seen_lens.clear()
    token = compat._INKLING_TRAINING.set(True)
    try:
        actual = fake_mod._attention_reference(
            q, k, v, bias, sinks, scale=0.5, window=160, query_positions=qpos, key_positions=kpos
        )
    finally:
        compat._INKLING_TRAINING.reset(token)
    mx.eval(actual)
    assert seen_lens == [128, 32]
    assert actual.shape == (1, seq_len, 2, 8)
    assert mx.allclose(expected, actual, atol=1e-5).item()


def test_inkling_folded_run_loop_matches_original_two_passes(monkeypatch):
    from types import ModuleType, SimpleNamespace

    from songe.sleep import compat

    layers_mod = ModuleType("mlx_lm.models.inkling2.layers")
    layers_mod._use_kernels = lambda: True
    layers_mod.unweighted_rms_norm = lambda x: x
    kernel_flags = []

    class FakeLayer:
        def __init__(self, delta):
            self.delta = delta

        def trainable_parameters(self):
            return {"delta": self.delta}

        def update(self, params):
            self.delta = params["delta"]

        def __call__(self, h, bs, cache=None, conv_mask=None, messages=None):
            kernel_flags.append(layers_mod._use_kernels())
            next_h = h + self.delta + (0.0 if messages is None else messages * 0.1)
            next_bs = mx.concatenate([bs, next_h[:1]], axis=0) if bs is not None else next_h[:1]
            return next_h, next_bs

    layers_mod.DecoderLayer = FakeLayer

    def orig_run_loop(model, hidden_states, cache, conv_mask):
        core = model.args.loop_core
        caches = iter(cache)

        def run(layers, h, bs, bank=None):
            for i, layer in enumerate(layers):
                c = next(caches)
                msgs = None if bank is None else model.message_input(bank, i)
                h, bs = layer(h, bs, cache=c, conv_mask=conv_mask, messages=msgs)
            return h, bs

        prelude = run(model.layers[: core.start], hidden_states, None)
        h, bs = prelude
        for loop_pass in range(model.args.loop_config["num_passes"]):
            bank = None
            if loop_pass > 0:
                bank = (
                    bs[prelude[1].shape[0] + 1 :],
                    layers_mod.unweighted_rms_norm(h.astype(mx.float32)),
                )
                h, bs = prelude
            h, bs = run(model.layers[core.start : core.stop], h, bs, bank)
        return run(model.layers[core.stop :], h, bs)

    class FakeTextModel:
        def __init__(self, training):
            self.training = training
            self.args = SimpleNamespace(
                loop_core=SimpleNamespace(start=1, stop=2),
                loop_config={"num_passes": 2},
            )
            self.layers = [FakeLayer(0.1), FakeLayer(0.2), FakeLayer(0.3)]

        def message_input(self, bank, layer_idx):
            return bank[1] * (layer_idx + 1)

        _run_loop = staticmethod(orig_run_loop)

    model_mod = ModuleType("mlx_lm.models.inkling2.model")
    model_mod.TextModel = FakeTextModel

    monkeypatch.setitem(sys.modules, "mlx_lm.models.inkling2.layers", layers_mod)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.inkling2.model", model_mod)

    assert compat._inkling() is True

    h0 = mx.ones((2, 4))
    cache = [None, None, None, None]

    ref_train = FakeTextModel(training=True)
    expected_train = orig_run_loop(ref_train, h0, list(cache), None)
    kernel_flags.clear()
    actual_train = FakeTextModel(training=True)._run_loop(h0, list(cache), None)
    mx.eval(expected_train[0], actual_train[0])
    assert kernel_flags == [False, False, False, False]
    assert mx.allclose(expected_train[0], actual_train[0], atol=1e-5).item()

    ref_eval = FakeTextModel(training=False)
    expected_eval = orig_run_loop(ref_eval, h0, list(cache), None)
    kernel_flags.clear()
    actual_eval = FakeTextModel(training=False)._run_loop(h0, list(cache), None)
    mx.eval(expected_eval[0], actual_eval[0])
    assert kernel_flags == [True, True, True, True]
    assert mx.allclose(expected_eval[0], actual_eval[0], atol=1e-5).item()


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

    # Compute the float32 reference on CPU so Apple M5 NAX reduced-precision matmul
    # does not introduce ~7e-4 noise into the reference VJP.
    with mx.stream(mx.cpu):
        ref_out, ref_grads = mx.vjp(ref, [blocks, partial, queries], [cot])
        mx.eval(ref_out, ref_grads)
    met_out, met_grads = mx.vjp(compat.depth_attention_with_vjp, [blocks, partial, queries], [cot])
    mx.eval(met_out, met_grads)

    assert float(mx.max(mx.abs(ref_out[0] - met_out[0])).item()) < 1e-5
    for rg, mg in zip(ref_grads, met_grads, strict=True):
        assert float(mx.max(mx.abs(rg - mg)).item()) < 1e-5

