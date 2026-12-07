"""Make architectures that mlx-lm can run also trainable.

Some mlx-lm models call GPU kernels that only implement the forward pass, so
gradients either fail or fall back to a path that is too slow to use. Each
patch below replaces exactly one such call with a differentiable equivalent
and is applied only to modules that are already loaded. All three were
verified numerically against the original on 2026-11-10 (see docs/evidence).

- Gated DeltaNet (Qwen3.5 / 3.6 / 3.8, Qwen3-Next, Ling, Kimi linear layers):
  in training mode mlx-lm uses a token-by-token Python loop. MLX >= 0.32.4
  ships ``mx.fast.gated_delta_update`` with a Metal gradient kernel.
- Attention sinks (gpt-oss, DeepSeek V4.1, MiMo V2 Flash): MLX's fused
  attention has no gradient when sinks are present. Compute it with plain ops.
- DeepSeek V4.1 sinkhorn: a forward-only kernel runs on the GPU even when
  training; its pure-ops fallback is differentiable.
"""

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
            y, final_state = mx.fast.gated_delta_update(q, k, v, g, beta, state, mask)[:2]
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
        if not name.startswith("mlx_lm.models.") or module is None:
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


def _inkling():
    # Only the isolated learner imports this compatibility module. The VLM
    # serving environment remains independent and keeps its native kernels.
    module = sys.modules.get("mlx_lm.models.inkling2.layers")
    if module is None or not hasattr(module, "_use_kernels"):
        return False
    if not getattr(module._use_kernels, "__songe__", False):
        def reference_kernels():
            return False

        reference_kernels.__songe__ = True
        module._use_kernels = reference_kernels

    original = module._attention_reference
    if not getattr(original, "__songe_query_blocks__", False):
        def attention_reference(query, key, value, position_bias, sinks, *,
                                scale, window, query_positions, key_positions):
            # The upstream reference allocates float32 [B,H,L,S] matrices.
            # Attention is independent across query positions. Recompute each
            # bounded query block in backward, keeping every key/value and its
            # gradient, absolute positions, sinks, GQA and window semantics.
            def block(q, k, v, bias, sink, qpos, kpos):
                return original(q, k, v, bias, sink, scale=scale, window=window,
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
            core = self.args.loop_core
            caches = iter(cache)

            def run(layers, hidden_states, block_states, bank=None):
                for i, layer in enumerate(layers):
                    c = next(caches)
                    if bank is None:
                        hidden_states, block_states = layer(
                            hidden_states,
                            block_states,
                            cache=c,
                            conv_mask=conv_mask,
                            messages=None,
                        )
                    else:
                        # Fold message_input(bank, i) inside each looped layer's
                        # checkpoint boundary so the (B, L, 4, D) float32 messages
                        # tensor is recomputed instead of retained 24x across backward.
                        b0, b1 = bank

                        def inner(params, h, bs, rb0, rb1, _layer=layer, _i=i, _c=c):
                            _layer.update(params)
                            msgs = self.message_input((rb0, rb1), _i)
                            return orig_decoder_call(
                                _layer,
                                h,
                                bs,
                                cache=_c,
                                conv_mask=conv_mask,
                                messages=msgs,
                            )

                        hidden_states, block_states = mx.checkpoint(inner)(
                            layer.trainable_parameters(),
                            hidden_states,
                            block_states,
                            b0,
                            b1,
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
                    self.layers[core.start : core.stop], hidden_states, block_states, bank
                )
            return run(self.layers[core.stop :], hidden_states, block_states)

        _folded_run_loop.__songe_folded_msg__ = True
        text_cls._run_loop = _folded_run_loop
    return True


def _qwen4_exp():
    """Stop gradient on integer indices inside Qwen4 layers under mx.checkpoint.

    mlx_lm's Qwen4 DecoderLayer passes integer token `ids` into NGramEmbedding
    (gather) and returns non-stopped `tok` from QSAIndexer. Under MLX's
    grad_checkpoint wrapper, tracing those integer arrays as checkpoint inputs
    raises `ValueError: [gather] Cannot calculate VJP with respect to indices`.
    """
    module = sys.modules.get("mlx_lm.models.qwen4_exp.layers")
    if module is None:
        return False
    patched = False
    ngram_cls = getattr(module, "NGramEmbedding", None)
    if ngram_cls is not None:
        original_ngram = getattr(ngram_cls, "__call__", None)
        if original_ngram is not None and not getattr(original_ngram, "__songe__", False):
            def ngram_call(self, ids, cache=None, _original=original_ngram):
                return _original(self, mx.stop_gradient(ids), cache)

            ngram_call.__songe__ = True
            ngram_cls.__call__ = ngram_call
            patched = True
    qsa_cls = getattr(module, "QSAIndexer", None)
    if qsa_cls is not None:
        original_qsa = getattr(qsa_cls, "__call__", None)
        if original_qsa is not None and not getattr(original_qsa, "__songe__", False):
            def qsa_call(self, x, cache=None, positions=None, _original=original_qsa):
                result = _original(self, x, cache, positions)
                if result is None:
                    return None
                tok, valid = result
                return mx.stop_gradient(tok), mx.stop_gradient(valid)

            qsa_call.__songe__ = True
            qsa_cls.__call__ = qsa_call
            patched = True
    return patched


def apply():
    """Patch whatever the loaded model uses. Safe to call more than once."""
    for name, patch in (
        ("gated_delta", _gated_delta),
        ("attention_sinks", _sinks),
        ("sinkhorn", _sinkhorn),
        ("inkling_reference_kernels", _inkling),
        ("qwen4_exp_stop_gradient", _qwen4_exp),
    ):
        if patch():
            _applied.add(name)
    return sorted(_applied)
