"""Make architectures that mlx-lm can run also trainable.

Some mlx-lm models call GPU kernels that only implement the forward pass, so
gradients either fail or fall back to a path that is too slow to use. Each
patch below replaces a forward-only op VJP or attaches training-only memory/loop
hooks, and is applied only to modules that are already loaded. All three
original patches were verified numerically against the original on 2026-11-10
(see docs/evidence).

- Gated DeltaNet (Qwen3.5 / 3.6 / 3.8, Qwen3-Next, Ling, Kimi linear layers):
  in training mode mlx-lm uses a token-by-token Python loop. MLX >= 0.32.4
  ships ``mx.fast.gated_delta_update`` with a Metal gradient kernel.
- Attention sinks (gpt-oss, DeepSeek V4.1, MiMo V2 Flash): MLX's fused
  attention has no gradient when sinks are present. Compute it with plain ops.
- DeepSeek V4.1 sinkhorn: a forward-only kernel runs on the GPU even when
  training; its pure-ops fallback is differentiable.
- Inkling-2: forward-only Metal ``depth_attention`` VJP plus training-only
  query-block checkpointing, kernel gating, and folded loop hooks.
"""

import contextvars
import sys

import mlx.core as mx

_applied = set()


def _gated_delta():
    if not hasattr(mx.fast, "gated_delta_update"):
        return False
    patched = False
    for name in ("mlx_lm.models.gated_delta", "mlx_lm.layers.recurrent"):
        module = sys.modules.get(name)
        if module is None or not hasattr(module, "gated_delta_ops"):
            continue
        if getattr(module.gated_delta_ops, "__songe__", False):
            patched = True
            continue

        def gated_delta_ops(q, k, v, g, beta, state=None, mask=None):
            y, final_state = mx.fast.gated_delta_update(
                q, k, v, g, beta, state, mask
            )[:2]
            return y, final_state

        gated_delta_ops.__songe__ = True
        module.gated_delta_ops = gated_delta_ops
        patched = True
    return patched


def sdpa_with_sinks(queries, keys, values, scale, mask, sinks):
    """Softmax attention with one extra per-head "sink" logit in the
    denominator, written in differentiable MLX ops. Shapes follow
    mx.fast.scaled_dot_product_attention: (B, H, L, D) queries and
    (B, H_kv, S, D) keys and values."""
    heads, length = queries.shape[1], queries.shape[2]
    kv_heads, source = keys.shape[1], keys.shape[2]
    if heads != kv_heads:
        repeats = heads // kv_heads
        keys = mx.repeat(keys, repeats, axis=1)
        values = mx.repeat(values, repeats, axis=1)
    scores = (queries.astype(mx.float32) * scale) @ keys.astype(mx.float32).swapaxes(
        -1, -2
    )
    floor = mx.array(mx.finfo(mx.float32).min, mx.float32)
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"Unsupported attention mask: {mask}")
        rows = mx.arange(source - length, source)[:, None]
        cols = mx.arange(source)[None, :]
        scores = mx.where(rows >= cols, scores, floor)
    elif mask is not None:
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, floor)
        else:
            scores = scores + mask.astype(mx.float32)
    sink = mx.broadcast_to(
        sinks.astype(mx.float32).reshape(1, heads, 1, 1),
        (*scores.shape[:-1], 1),
    )
    weights = mx.softmax(mx.concatenate([sink, scores], axis=-1), axis=-1)[..., 1:]
    return (weights @ values.astype(mx.float32)).astype(queries.dtype)


def _sinks():
    patched = False
    for name, module in list(sys.modules.items()):
        if (
            not name.startswith(("mlx_lm.models.", "mlx_lm.layers."))
            or module is None
        ):
            continue
        original = getattr(module, "scaled_dot_product_attention", None)
        if original is None or getattr(original, "__songe__", False):
            continue

        def scaled_dot_product_attention(
            queries, keys, values, cache, scale, mask, sinks=None, _original=original
        ):
            if sinks is None or hasattr(cache, "bits"):
                return _original(queries, keys, values, cache, scale, mask, sinks)
            return sdpa_with_sinks(queries, keys, values, scale, mask, sinks)

        scaled_dot_product_attention.__songe__ = True
        module.scaled_dot_product_attention = scaled_dot_product_attention
        patched = True
    return patched


def _sinkhorn():
    module = sys.modules.get("mlx_lm.models.deepseek_v41")
    if module is None or getattr(module, "_sinkhorn_kernel", None) is None:
        return False
    module._sinkhorn_kernel = None
    return True


_DEPTH_ATTENTION_FWD_SOURCE = """
    constexpr int N = K + 1;
    uint row = threadgroup_position_in_grid.x;
    uint rows = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    float acc[N * Q];
    for (int i = 0; i < N * Q; i++) {
        acc[i] = 0.0f;
    }
    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int j = 0; j < Q; j++) {
            float qv = queries[j * D + d];
            for (int i = 0; i < N; i++) {
                acc[i * Q + j] += x[i] * qv;
            }
        }
    }

    threadgroup float buf[N * Q][TG / 32];
    for (int i = 0; i < N * Q; i++) {
        float v = simd_sum(acc[i]);
        if (lane == 0) {
            buf[i][sg] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[N * Q];
    for (int i = 0; i < N * Q; i++) {
        float t = 0.0f;
        for (int s = 0; s < TG / 32; s++) {
            t += buf[i][s];
        }
        w[i] = t * scale;
    }
    for (int j = 0; j < Q; j++) {
        float m = -INFINITY;
        for (int i = 0; i < N; i++) {
            m = max(m, w[i * Q + j]);
        }
        float z = 0.0f;
        for (int i = 0; i < N; i++) {
            w[i * Q + j] = metal::exp(w[i * Q + j] - m);
            z += w[i * Q + j];
        }
        for (int i = 0; i < N; i++) {
            w[i * Q + j] /= z;
        }
    }

    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int j = 0; j < Q; j++) {
            float o = 0.0f;
            for (int i = 0; i < N; i++) {
                o += w[i * Q + j] * x[i];
            }
            out[(size_t(row) * Q + j) * D + d] = o;
        }
    }
"""

_DEPTH_ATTENTION_BWD_SOURCE = """
    constexpr int N = K + 1;
    uint row = threadgroup_position_in_grid.x;
    uint rows = threadgroups_per_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;

    float score_acc[N * Q];
    float dp_acc[N * Q];
    for (int i = 0; i < N * Q; i++) {
        score_acc[i] = 0.0f;
        dp_acc[i] = 0.0f;
    }
    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int j = 0; j < Q; j++) {
            float qv = queries[j * D + d];
            float go = grad_out[(size_t(row) * Q + j) * D + d];
            for (int i = 0; i < N; i++) {
                score_acc[i * Q + j] += x[i] * qv;
                dp_acc[i * Q + j] += go * x[i];
            }
        }
    }

    threadgroup float buf_s[N * Q][TG / 32];
    threadgroup float buf_dp[N * Q][TG / 32];
    for (int i = 0; i < N * Q; i++) {
        float vs = simd_sum(score_acc[i]);
        float vp = simd_sum(dp_acc[i]);
        if (lane == 0) {
            buf_s[i][sg] = vs;
            buf_dp[i][sg] = vp;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float w[N * Q];
    float dw[N * Q];
    float ds[N * Q];
    for (int j = 0; j < Q; j++) {
        float m = -INFINITY;
        for (int i = 0; i < N; i++) {
            float t = 0.0f;
            for (int s = 0; s < TG / 32; s++) {
                t += buf_s[i * Q + j][s];
            }
            w[i * Q + j] = t * scale;
            m = max(m, w[i * Q + j]);
        }
        float z = 0.0f;
        for (int i = 0; i < N; i++) {
            float e = metal::exp(w[i * Q + j] - m);
            w[i * Q + j] = e;
            z += e;
        }
        float dot_wd = 0.0f;
        for (int i = 0; i < N; i++) {
            w[i * Q + j] /= z;
            float dp = 0.0f;
            for (int s = 0; s < TG / 32; s++) {
                dp += buf_dp[i * Q + j][s];
            }
            dw[i * Q + j] = dp;
            dot_wd += w[i * Q + j] * dp;
        }
        for (int i = 0; i < N; i++) {
            ds[i * Q + j] = w[i * Q + j] * (dw[i * Q + j] - dot_wd) * scale;
        }
    }

    for (int d = tid; d < D; d += TG) {
        float x[N];
        for (int i = 0; i < K; i++) {
            x[i] = blocks[(size_t(i) * rows + row) * D + d];
        }
        x[K] = partial[size_t(row) * D + d];
        for (int i = 0; i < N; i++) {
            float g = 0.0f;
            for (int j = 0; j < Q; j++) {
                g += w[i * Q + j] * grad_out[(size_t(row) * Q + j) * D + d];
                g += ds[i * Q + j] * queries[j * D + d];
            }
            if (i < K) {
                grad_blocks[(size_t(i) * rows + row) * D + d] = g;
            } else {
                grad_partial[size_t(row) * D + d] = g;
            }
        }
        for (int j = 0; j < Q; j++) {
            float dq = 0.0f;
            for (int i = 0; i < N; i++) {
                dq += ds[i * Q + j] * x[i];
            }
            grad_queries_rows[(size_t(row) * Q + j) * D + d] = dq;
        }
    }
"""

_depth_attn_fwd = None
_depth_attn_bwd = None


def _depth_row_threads(dim: int) -> int:
    if dim <= 64:
        return 32
    if dim <= 256:
        return 128
    return 256


def _depth_attention_kernels():
    global _depth_attn_fwd, _depth_attn_bwd
    if _depth_attn_fwd is None:
        _depth_attn_fwd = mx.fast.metal_kernel(
            name="songe_depth_attention_fwd",
            input_names=["blocks", "partial", "queries", "scale"],
            output_names=["out"],
            source=_DEPTH_ATTENTION_FWD_SOURCE,
        )
        _depth_attn_bwd = mx.fast.metal_kernel(
            name="songe_depth_attention_bwd",
            input_names=["blocks", "partial", "queries", "grad_out", "scale"],
            output_names=["grad_blocks", "grad_partial", "grad_queries_rows"],
            source=_DEPTH_ATTENTION_BWD_SOURCE,
        )
    return _depth_attn_fwd, _depth_attn_bwd


@mx.custom_function
def depth_attention_with_vjp(blocks, partial, queries):
    """Differentiable Metal depth_attention for Inkling-2 (forward + custom Metal VJP)."""
    fwd_kernel, _ = _depth_attention_kernels()
    D = partial.shape[-1]
    Q = queries.shape[0]
    K = blocks.shape[0]
    TG = _depth_row_threads(D)
    rows = partial.size // D
    scale = mx.array(D ** -0.5, dtype=mx.float32)
    return fwd_kernel(
        inputs=[
            mx.contiguous(blocks.astype(mx.float32)),
            mx.contiguous(partial.astype(mx.float32)),
            mx.contiguous(queries.astype(mx.float32)),
            scale,
        ],
        template=[("K", K), ("D", D), ("Q", Q), ("TG", TG)],
        grid=(rows * TG, 1, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[partial.shape[:-1] + (Q, D)],
        output_dtypes=[mx.float32],
    )[0]


@depth_attention_with_vjp.vjp
def _depth_attention_vjp(primals, cotangent, output):
    blocks, partial, queries = primals
    _, bwd_kernel = _depth_attention_kernels()
    D = partial.shape[-1]
    Q = queries.shape[0]
    K = blocks.shape[0]
    TG = _depth_row_threads(D)
    rows = partial.size // D
    scale = mx.array(D ** -0.5, dtype=mx.float32)
    grad_blocks, grad_partial, grad_q_rows = bwd_kernel(
        inputs=[
            mx.contiguous(blocks.astype(mx.float32)),
            mx.contiguous(partial.astype(mx.float32)),
            mx.contiguous(queries.astype(mx.float32)),
            mx.contiguous(cotangent.astype(mx.float32)),
            scale,
        ],
        template=[("K", K), ("D", D), ("Q", Q), ("TG", TG)],
        grid=(rows * TG, 1, 1),
        threadgroup=(TG, 1, 1),
        output_shapes=[blocks.shape, partial.shape, (rows, Q, D)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    grad_queries = mx.sum(grad_q_rows, axis=0)
    return (
        grad_blocks.astype(blocks.dtype),
        grad_partial.astype(partial.dtype),
        grad_queries.astype(queries.dtype),
    )


_INKLING_TRAINING: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_inkling_training", default=False
)


def _inkling():
    """Make Inkling-2 trainable with Metal depth_attention VJP and training-only hooks.

    Optional import: ``mlx_lm.models.inkling2`` is only looked up from
    ``sys.modules`` here as a safe no-op on ``mlx-lm 0.32.x`` until upstream
    ``mlx-lm`` ships ``inkling2``.
    """
    module = sys.modules.get("mlx_lm.models.inkling2.layers")
    if module is None or not hasattr(module, "_use_kernels"):
        return False
    orig_depth = getattr(module, "_depth_attention", None)
    if orig_depth is not None and not getattr(orig_depth, "__songe__", False):
        def differentiable_depth_attention(block_states, partial_block_states, query, _orig=orig_depth):
            if mx.default_device() == mx.gpu and mx.metal.is_available():
                return depth_attention_with_vjp(
                    block_states, partial_block_states, query.astype(mx.float32)
                )
            return _orig(block_states, partial_block_states, query)

        differentiable_depth_attention.__songe__ = True
        module._depth_attention = differentiable_depth_attention

    orig_use_kernels = module._use_kernels
    if not getattr(orig_use_kernels, "__songe__", False):
        def reference_kernels(*args, _orig=orig_use_kernels, **kwargs):
            if not _INKLING_TRAINING.get():
                return _orig(*args, **kwargs)
            return False

        reference_kernels.__songe__ = True
        module._use_kernels = reference_kernels

    original = getattr(module, "_attention_reference", None)
    if original is not None and not getattr(original, "__songe_query_blocks__", False):
        def attention_reference(query, key, value, position_bias, sinks, *,
                                scale, window, query_positions, key_positions,
                                _orig=original):
            if not _INKLING_TRAINING.get():
                return _orig(
                    query, key, value, position_bias, sinks,
                    scale=scale, window=window,
                    query_positions=query_positions, key_positions=key_positions,
                )

            def block(q, k, v, bias, sink, qpos, kpos):
                return _orig(q, k, v, bias, sink, scale=scale, window=window,
                             query_positions=mx.stop_gradient(qpos),
                             key_positions=mx.stop_gradient(kpos))

            checkpointed = mx.checkpoint(block)
            return mx.concatenate([
                checkpointed(query[:, :, start:start + 128], key, value,
                             position_bias[:, start:start + 128],
                             sinks[:, start:start + 128],
                             query_positions[..., start:start + 128], key_positions)
                for start in range(0, query.shape[2], 128)
            ], axis=1)

        attention_reference.__songe_query_blocks__ = True
        module._attention_reference = attention_reference

    model_mod = sys.modules.get("mlx_lm.models.inkling2.model")
    text_cls = getattr(model_mod, "TextModel", None)
    orig_run_loop = getattr(text_cls, "_run_loop", None)
    if orig_run_loop is not None and not getattr(orig_run_loop, "__songe_folded_msg__", False):
        orig_decoder_call = module.DecoderLayer.__call__

        def _folded_run_loop(self, hidden_states, cache, conv_mask):
            if not self.training:
                return orig_run_loop(self, hidden_states, cache, conv_mask)
            token = _INKLING_TRAINING.set(True)
            try:
                core = self.args.loop_core
                caches = iter(cache)

                def run(layers, hidden_states, block_states, bank=None):
                    for i, layer in enumerate(layers):
                        c = next(caches)
                        if bank is None:
                            hidden_states, block_states = layer(
                                hidden_states, block_states, cache=c, conv_mask=conv_mask, messages=None,
                            )
                        else:
                            b0, b1 = bank

                            def inner(params, h, bs, rb0, rb1, _layer=layer, _i=i, _c=c):
                                _layer.update(params)
                                msgs = self.message_input((rb0, rb1), _i)
                                return orig_decoder_call(
                                    _layer, h, bs, cache=_c, conv_mask=conv_mask, messages=msgs,
                                )

                            hidden_states, block_states = mx.checkpoint(inner)(
                                layer.trainable_parameters(), hidden_states, block_states, b0, b1,
                            )
                    return hidden_states, block_states

                prelude = run(self.layers[: core.start], hidden_states, None)
                hidden_states, block_states = prelude
                for loop_pass in range(self.args.loop_config["num_passes"]):
                    bank = None
                    if loop_pass > 0:
                        bank = (
                            block_states[prelude[1].shape[0] + 1 :],
                            module.unweighted_rms_norm(hidden_states.astype(mx.float32)),
                        )
                        hidden_states, block_states = prelude
                    hidden_states, block_states = run(
                        self.layers[core.start : core.stop], hidden_states, block_states, bank,
                    )
                return run(self.layers[core.stop :], hidden_states, block_states)
            finally:
                _INKLING_TRAINING.reset(token)

        _folded_run_loop.__songe_folded_msg__ = True
        text_cls._run_loop = _folded_run_loop
    return True


def _qwen4_exp():
    """Stop gradients on integer token ids passed into Qwen4 NGramEmbedding under mx.checkpoint.

    When a Qwen4 DecoderLayer with PLE (`ple_layer_ids`) is wrapped by MLX's
    `grad_checkpoint`, the integer token `ids` passed into `NGramEmbedding` are
    traced as checkpoint inputs and trigger `ValueError: [gather] Cannot
    calculate VJP with respect to indices` during backward.
    """
    module = sys.modules.get("mlx_lm.models.qwen4_exp.layers")
    if module is None:
        return False
    ngram_cls = getattr(module, "NGramEmbedding", None)
    if ngram_cls is None:
        return False
    original = ngram_cls.__dict__.get("__call__")
    if original is None or getattr(original, "__songe__", False):
        return False

    def ngram_call(self, ids, *args, _original=original, **kwargs):
        return _original(self, mx.stop_gradient(ids), *args, **kwargs)

    ngram_call.__songe__ = True
    ngram_cls.__call__ = ngram_call
    return True


def apply():
    """Patch whatever the loaded model uses. Safe to call more than once."""
    for name, patch in (
        ("gated_delta", _gated_delta),
        ("attention_sinks", _sinks),
        ("sinkhorn", _sinkhorn),
        ("inkling_metal_vjp", _inkling),
        ("qwen4_exp_stop_gradient", _qwen4_exp),
    ):
        if patch():
            _applied.add(name)
    return sorted(_applied)
