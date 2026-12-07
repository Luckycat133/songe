"""MLX backend: mlx-lm models, generation, adapters, and checkpointing.

Only this module imports MLX; importing or running the proxy never touches Metal.
The frozen teacher shares the original quantized weights with the LoRA student.
"""

import contextlib
import json
import math
import os
import uuid

from ..sleep.prompts import paired_prompts, response_positions
from ..steps import tool_outcome
from ..storage import private_dir, write_json
from .objective import divergence, view_key


def _qwen_frozen_prefill(text, ids, positions, chunk, *, check, release):
    import mlx.core as mx
    try:
        from mlx_lm.models.qwen3_5 import TextModel, Qwen3_5TextModel, DecoderLayer, GatedDeltaNet, Attention, MLP, SparseMoeBlock
        from mlx_lm.models.base import create_attention_mask, create_ssm_mask
    except ImportError:
        try:
            from mlx_lm.models.qwen3_5.model import Model as TextModel, Qwen3_5TextModel
            from mlx_lm.models.qwen3_5.layers import DecoderLayer, GatedDeltaNet
            from mlx_lm.layers.attention import create_attention_mask
            from mlx_lm.layers.recurrent import create_ssm_mask
            Attention = MLP = SparseMoeBlock = None
        except ImportError:
            return None
    from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache

    model = text.model if type(getattr(text, "model", None)) is Qwen3_5TextModel else getattr(getattr(text, "model", None), "language_model", None)
    if type(text) is not TextModel or type(model) is not Qwen3_5TextModel:
        return None
    text_args = getattr(text.args, "text", text.args)
    if (text.training or model.training or text.sharding_group is not None
            or model.pipeline_size != 1 or model.pipeline_rank != 0
            or model.start_idx != 0 or model.end_idx not in (None, len(model.layers))
            or ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] == 0
            or type(chunk) is not int or chunk <= 0
            or not isinstance(positions, slice) or positions.step not in (None, 1)):
        return None
    interval = text_args.full_attention_interval
    if (interval <= 1 or len(model.layers) != text_args.num_hidden_layers
            or len(model.layers) < interval or model.ssm_idx != 0
            or model.fa_idx != interval - 1
            or any(type(layer) is not DecoderLayer
                   or layer.is_linear != ((index + 1) % interval != 0)
                   for index, layer in enumerate(model.layers))):
        return None
    for layer in model.layers:
        attention = layer.linear_attn if layer.is_linear else layer.self_attn
        if Attention is not None and (
            type(attention) is not (GatedDeltaNet if layer.is_linear else Attention)
            or type(layer.mlp) not in (MLP, SparseMoeBlock)
        ):
            return None
        if (
            layer.training
            or getattr(attention, "sharding_group", None) is not None
            or getattr(layer.mlp, "sharding_group", None) is not None
        ):
            return None
    length = ids.shape[1]
    first, last, _ = positions.indices(length)
    if first >= last:
        return None
    caches = make_prompt_cache(text)
    if (len(caches) != len(model.layers)
            or any(type(c) is not (ArraysCache if l.is_linear else KVCache)
                   for l, c in zip(model.layers, caches))):
        return None
    hidden = output = cache = block = None
    try:
        check()
        hidden = mx.stop_gradient(model.embed_tokens(ids))
        mx.eval(hidden)
        for index, layer in enumerate(model.layers):
            check()
            cache = caches[index]
            caches[index] = None  # Every other layer still has only empty metadata.
            if type(cache) is KVCache:
                cache.step = ((length + cache.step - 1) // cache.step) * cache.step
            output = None
            for start in range(0, length, chunk):
                check()
                end = min(length, start + chunk)
                block = hidden[:, start:end]
                mask = (create_ssm_mask(block, cache) if layer.is_linear
                        else create_attention_mask(block, cache))
                block = mx.stop_gradient(layer(block, mask=mask, cache=cache))
                mx.eval(block, cache.state)
                if output is None:
                    # Mixed-precision projections may promote a layer output;
                    # never cast it back to the previous layer's input dtype.
                    output = mx.zeros((1, length, block.shape[-1]), dtype=block.dtype)
                    mx.eval(output)
                output[:, start:end] = block
                mx.eval(output)
                block = None
                release()
            # All output is materialized; no earlier-layer KV/state is needed.
            hidden = output
            output = cache = None
            release()
        # Gather allocates only response rows, without retaining a full hidden view.
        result = mx.stop_gradient(model.norm(mx.take(hidden, mx.arange(first, last), axis=1)))
        mx.eval(result)
        return result
    finally:
        block = hidden = output = cache = None
        caches.clear()
        release()


class Backend:
    kind = "mlx"
    # TorchBackend reads in bigger chunks in the gate; MLX keeps
    # teacher_chunk: Metal running out of memory ends the process rather
    # than raising, so a chunk cannot be tried and halved.
    read_chunk = None

    def prompt_state(self, prompt):
        """No shared prompt read on MLX (TorchBackend.prompt_state): each
        user reads the prompt itself."""
        return None

    def __init__(self, config, check=lambda: None, train=True, *, share_from=None):
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx_lm import load
        from mlx_lm.tuner.utils import linear_to_lora_layers

        self.mx, self.nn, self.optim = mx, nn, optim
        self.config, self.check = config, check
        from ..schedule import probe

        from .mlx_memory_budget import budget_after_cache_release

        # MLX's limit is process-wide, including other resident Backends.
        # Clear only unused buffers before measuring additional OS headroom.
        self.memory_budget = budget_after_cache_release(mx, probe, config.memory_fraction)
        if self.memory_budget is not None:
            mx.set_memory_limit(self.memory_budget["limit_bytes"])
        mx.random.seed(7613)
        self.shared_parameters = None
        if share_from is None:
            from .mlx_weight_io import load_eager_bounded, uncached_weight_reads

            with uncached_weight_reads(mx, config.model) as self.weight_io:
                self.model, self.tokenizer = load_eager_bounded(mx, load, config.model)
        else:
            if train:
                raise ValueError("Shared checkpoint loading is evaluation-only")
            from mlx.utils import tree_flatten, tree_unflatten
            from .mlx_weight_io import prepare_text_only_model
            from .shared_weights import share_verified_parameters

            self.model, self.tokenizer = load(config.model, lazy=True)
            prepare_text_only_model(mx, self.model, config.model)
            self.shared_parameters = share_verified_parameters(
                self.model, share_from.model, mx=mx,
                flatten=tree_flatten, unflatten=tree_unflatten, check=self.check,
            )
        from ..inkling_protocol import configure_tokenizer

        configure_tokenizer(self.model, self.tokenizer)
        from ..sleep.compat import apply as make_trainable

        # Replace forward-only kernels the loaded architecture uses with
        # differentiable equivalents (Qwen3.5 family, attention sinks, ...).
        self.patches = make_trainable()
        self.model.eval()
        self.wrappers = []
        if train:
            self.model.freeze()
            self.adapter_config = {
                "fine_tune_type": "lora",
                "num_layers": len(self.model.layers),
                "lora_parameters": {
                    "rank": config.rank,
                    "scale": config.lora_scale,
                    "dropout": 0.0,
                },
            }
            if getattr(self._text_model(), "model_type", None) == "inkling2_loop":
                # Opt-in identity for the separate strict attention serving view.
                self.adapter_config["model_type"] = "inkling2_loop"
            if getattr(config, "lora_targets", []):
                self.adapter_config["lora_parameters"]["keys"] = list(config.lora_targets)
            linear_to_lora_layers(
                self.model,
                len(self.model.layers),
                self.adapter_config["lora_parameters"],
            )
            self.wrappers = [
                m for _, m in self.model.named_modules() if hasattr(m, "lora_a")
            ]
            if not self.wrappers:
                raise ValueError("This architecture has no supported LoRA layers")
        # Check the output head optimization against the official model forward
        # on a real tensor before ever using it in training.
        self._validate_head()

    def boundary(self):
        """A unit boundary (a training step, a gate row). The worker gives
        each backend its own version that also checks the slice deadline,
        which check() inside a unit leaves out."""
        self.check()

    @contextlib.contextmanager
    def base(self):
        was_training = self.model.training
        self.model.eval()
        scales = [m.scale for m in self.wrappers]
        for m in self.wrappers:
            m.scale = 0.0
        try:
            yield
        finally:
            for m, scale in zip(self.wrappers, scales, strict=False):
                m.scale = scale
            self.model.train(was_training)

    def snapshot_teacher(self):
        """The teacher for this cycle is the version it starts from (DESIGN 3.3).
        Before any adapter exists it is the original base."""
        from mlx.utils import tree_flatten

        self.teacher_weights = [
            (k, self.mx.array(v))
            for k, v in tree_flatten(self.model.trainable_parameters())
        ]

    @contextlib.contextmanager
    def teacher(self):
        weights = getattr(self, "teacher_weights", None)
        if not weights:
            with self.base():
                yield
            return
        from mlx.utils import tree_flatten

        was_training = self.model.training
        current = [(k, v) for k, v in tree_flatten(self.model.trainable_parameters())]
        self.model.eval()
        self.model.load_weights(weights, strict=False)
        try:
            yield
        finally:
            self.model.load_weights(current, strict=False)
            self.model.train(was_training)

    def _text_model(self):
        return getattr(self.model, "language_model", self.model)

    def _inkling_hidden(self):
        """Inkling keeps its callable text stack inside a non-callable wrapper.

        Keep _text_model() as the top model: its make_cache() allocates one
        CacheList per loop visit, rather than one per physical layer.
        """
        model = self._text_model()
        if getattr(model, "model_type", None) in {"inkling2", "inkling2_loop"}:
            return model.model.language_model
        return None

    def _hidden_forward(self, ids, **kwargs):
        inkling = self._inkling_hidden()
        if inkling is not None:
            # sleep.compat.apply() selected differentiable reference kernels
            # before head validation and keeps them for this learner process.
            return inkling(ids, **kwargs)
        inner = self._text_model().model
        if not callable(inner) and callable(getattr(inner, "language_model", None)):
            return inner.language_model(ids, **kwargs)
        return inner(ids, **kwargs)

    def prefix_state(self, ids):
        """Read ids with no gradient, in chunks; keep only the model state.

        Returns None when the model's cache kinds cannot be frozen this way;
        the caller then backpropagates through the whole prompt."""
        from mlx_lm.models.cache import (
            ArraysCache, CacheList, KVCache, RotatingKVCache, make_prompt_cache,
        )

        if not ids:
            return None
        cache = make_prompt_cache(self._text_model())
        cache_list_ok = getattr(self._text_model(), "model_type", None) in {
            "inkling2_loop",
            "qwen4_moe",
            "qwen4_exp",
        }

        def supported(c, nested=False):
            if type(c) is CacheList:
                return cache_list_ok and all(supported(child, True) for child in c.caches)
            return type(c) in ((KVCache, ArraysCache, RotatingKVCache)
                               if nested else (KVCache, ArraysCache))

        if not all(supported(c) for c in cache):
            return None
        was_training = self.model.training
        self.model.eval()
        try:
            for start in range(0, len(ids), self.config.teacher_chunk):
                self.check()
                self._hidden_forward(
                    self.mx.array([ids[start : start + self.config.teacher_chunk]]),
                    cache=cache,
                )
                self.mx.eval([c.state for c in cache])
                self.release()  # Return unused prefill buffers, retaining live cache arrays.
        finally:
            self.model.train(was_training)
        return cache

    def frozen(self, cache):
        """A fresh copy of a prefix state whose arrays are constants."""
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

        mx = self.mx

        def constant(x):
            return None if x is None else mx.stop_gradient(x)

        def clone(c):
            if type(c) is CacheList or isinstance(c, FrozenList):
                return FrozenList(*(clone(child) for child in c.caches))
            if type(c) is KVCache:
                copy = KVCache()
                copy.state = (constant(c.keys), constant(c.values), c.offset)
            elif type(c) is RotatingKVCache:
                copy = RotatingKVCache(c.max_size, c.keep)
                copy.state = (constant(c.keys), constant(c.values), c.offset,
                              c.keep, c.max_size, c._idx)
            elif type(c) is ArraysCache:
                copy = ArraysCache(len(c.cache))
                copy.state = ([constant(x) for x in c.cache],
                              constant(c.left_padding), constant(c.lengths))
            else:
                raise TypeError(f"Unsupported prefix cache: {type(c).__name__}")
            return copy

        class FrozenList(CacheList):
            # Inkling allocates one CacheList per layer visit. A checkpointed
            # decoder reads its KV and convolution leaves on every execution,
            # including backward recomputation. Return fresh mutable leaves
            # from the same constant prefix each time, never the leaves that
            # a previous execution advanced. Arrays are detached too; copying
            # only the Python container would alias mutable MLX array objects.
            def __getitem__(self, idx):
                return clone(self.caches[idx])

        class Frozen:
            def __init__(self, c):
                self.keys = mx.stop_gradient(c.keys[..., : c.offset, :])
                self.values = mx.stop_gradient(c.values[..., : c.offset, :])
                self.offset = c.offset

            def update_and_fetch(self, keys, values):
                self.offset += keys.shape[2]
                return (
                    mx.concatenate([self.keys, keys], axis=2),
                    mx.concatenate([self.values, values], axis=2),
                )

            def make_mask(self, *args, **kwargs):
                return KVCache.make_mask(self, *args, **kwargs)

            @property
            def state(self):
                return self.keys, self.values

        out = []
        for c in cache:
            if type(c) is CacheList:
                out.append(clone(c))
            elif isinstance(c, KVCache):
                out.append(Frozen(c))
            else:
                copy = ArraysCache(len(c.cache))
                copy.cache = [
                    None if x is None else mx.stop_gradient(x) for x in c.cache
                ]
                out.append(copy)
        return out

    def hidden(self, ids):
        return self._hidden_forward(self.mx.array([ids]))

    def teacher_hidden(self, prompt, y, teacher=None):
        """Frozen, cached prefill; keep hidden states only for response positions.
        teacher: the context that selects the teacher's weights (default base)."""
        mx = self.mx
        ids = prompt + y[:-1]
        positions = response_positions(prompt, y)
        with teacher if teacher is not None else self.base():
            if len(ids) <= self.config.teacher_chunk:
                result = mx.stop_gradient(self.hidden(ids)[:, positions])
                mx.eval(result)
                self.release()
                return result
            result = _qwen_frozen_prefill(
                self._text_model(), mx.array([ids]), positions,
                self.config.teacher_chunk, check=self.check, release=self.release,
            )
            if result is not None:
                return result
            from mlx_lm.models.cache import KVCache, make_prompt_cache

            cache = make_prompt_cache(self._text_model())
            # This frozen forward knows its complete sequence length. Reserve
            # standard KV caches once instead of concatenating their entire
            # history at every prefill chunk. Offset and visible KV stay exact.
            for item in cache:
                if type(item) is KVCache:
                    item.step = ((len(ids) + item.step - 1) // item.step) * item.step
            parts = []
            for start in range(0, len(ids), self.config.teacher_chunk):
                self.check()
                end = min(len(ids), start + self.config.teacher_chunk)
                hidden = self._hidden_forward(
                    mx.array([ids[start:end]]), cache=cache
                )
                mx.eval(hidden, [c.state for c in cache])
                if end > positions.start:
                    part = mx.stop_gradient(
                        hidden[:, max(0, positions.start - start) :]
                    )
                    parts.append(part)
                del hidden
                self.release()  # Keep only live KV and selected response hidden states.
            result = mx.concatenate(parts, axis=1)
            mx.eval(result)
            del parts, cache
            self.release()
            return result

    def head(self, hidden):
        model = self._text_model()
        if self._inkling_hidden() is not None:
            if getattr(model, "sharding_group", None) is not None:
                raise ValueError("Sharded Inkling output heads are not supported for Songe training")
            text = model.args.text
            logits = model.lm_head(hidden).astype(self.mx.float32)
            logits = self.mx.tanh(logits / text.final_logit_softcapping) * text.final_logit_softcapping
            return logits[..., : text.unpadded_vocab_size]
        # All supported families use a tied embedding or an explicit lm_head.
        text_args = getattr(model.args, "text", model.args)
        tied = getattr(
            model,
            "tie_word_embeddings",
            getattr(text_args, "tie_word_embeddings", not hasattr(model, "lm_head")),
        )
        inner = model.model
        embed = getattr(inner, "embed_tokens", None) or getattr(
            getattr(inner, "language_model", None), "embed_tokens", None
        )
        logits = (
            embed.as_linear(hidden)
            if tied
            else model.lm_head(hidden)
        )
        if hasattr(model, "logits_scaling"):
            logits = logits / model.logits_scaling
        cap = getattr(model, "final_logit_softcapping", None)
        if cap:
            logits = self.mx.tanh(logits / cap) * cap
        return logits

    def _validate_head(self):
        mx = self.mx
        ids = self.tokenizer.encode("Hello", add_special_tokens=True)
        official = self.model(mx.array([ids]))[:, -1:]
        chunked = self.head(self.hidden(ids)[:, -1:])
        difference = mx.max(
            mx.abs(official.astype(mx.float32) - chunked.astype(mx.float32))
        )
        mx.eval(difference)
        if float(difference) > 0.01:
            raise ValueError("Model output head differs from mlx-lm; training refused")

    def sample_full_length(self, prompt, seed=None):
        original = self.tokenizer.eos_token_ids
        try:
            self.tokenizer.eos_token_ids = set()
            return type(self).sample(self, prompt, seed)
        finally:
            self.tokenizer.eos_token_ids = original

    def sample(self, prompt, seed=None, *, deterministic=False, max_tokens=None):
        # A preceding train() can release its last optimizer/gradient references
        # only after apply() already cleared the unused allocator cache. Return
        # those now-unused buffers before the next generation, retaining every
        # live model, adapter and prompt-cache array.
        self.release()
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.models.cache import KVCache, make_prompt_cache

        if seed is not None:
            self.mx.random.seed(seed)
        tokens, text, last = [], [], None
        self.model.eval()
        cache = make_prompt_cache(self.model)
        budget = self.config.response_tokens if max_tokens is None else max_tokens
        length = len(prompt) + (budget if type(budget) is int and budget > 0 else 0)
        for item in cache:
            if type(item) is KVCache and length > 0:
                item.step = ((length + item.step - 1) // item.step) * item.step
        for result in stream_generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=self.config.response_tokens
            if max_tokens is None
            else max_tokens,
            sampler=make_sampler(temp=0.0 if deterministic else 0.8, top_p=0.95),
            prompt_cache=cache,
        ):
            self.check()
            tokens.append(result.token)
            text.append(result.text)
            last = result
        if not tokens:
            raise ValueError("Model generated no tokens")
        return tokens, "".join(text), last

    def compare(self, student_prompt, teacher_prompt, y, kind="forward_kl"):
        mx = self.mx
        teacher_h = self.teacher_hidden(teacher_prompt, y, self.teacher())
        mx.eval(teacher_h)
        # Frozen evaluation keeps the currently selected candidate weights.
        student_h = self.teacher_hidden(student_prompt, y, contextlib.nullcontext())
        mx.eval(student_h)
        total = 0.0
        for start in range(0, len(y), self.config.token_chunk):
            self.check()
            with self.base():
                teacher = self.head(
                    teacher_h[:, start : start + self.config.token_chunk]
                )
                mx.eval(teacher)
            student = self.head(student_h[:, start : start + self.config.token_chunk])
            # Measurement uses the true divergence; the clip is for training.
            value = divergence(mx, student, teacher, kind)
            mx.eval(value)
            total += float(value) * student.shape[1]
        return total / len(y)

    def teacher_gain(self, steps):
        """Later successful actions are evidence, not labels. No success inference
        from arbitrary tool output: require an explicit exit_code=0 observation.
        """
        wins, count = 0, 0
        for step in steps:
            if not step.get("answer_hint") or not any(
                tool_outcome(m) == "success"
                for m in step.get("hindsight", [])
                if m.get("role") == "tool"
            ):
                continue
            student, teacher = paired_prompts(
                self.tokenizer,
                step,
                self.config,
                check_length=False,
            )
            import copy

            action = copy.deepcopy(step["answer_hint"])
            for call in action.get("tool_calls", []):
                args = call["function"].get("arguments")
                if isinstance(args, str):
                    call["function"]["arguments"] = json.loads(args)
            full = self.tokenizer.apply_chat_template(
                step["context"] + [action],
                tools=step.get("tools") or None,
                tokenize=True,
                return_dict=False,
                add_generation_prompt=False,
            )
            if full[: len(student)] != student:
                continue  # Cannot score a mismatched/truncated action prefix.
            y = full[len(student) :][: self.config.response_tokens]
            if not y:
                continue
            scores = []
            with self.base():
                for prompt in (student, teacher):
                    h = self.teacher_hidden(prompt, y, contextlib.nullcontext())
                    scores.append(self.token_logprob(h, y))
            wins += scores[1] > scores[0]
            count += 1
        return {
            "rate": wins / count if count else None,
            "examples": count,
            "reason": "Explicit successful logged actions only",
        }

    def kl_from(self, base, prompt, teacher_prompt, y, *, hindsight=False, views=None):
        return self.measure(base, prompt, teacher_prompt, y, hindsight=hindsight, views=views)["kl"]

    def measure(self, base, prompt, teacher_prompt, y, *, hindsight=False, views=None):
        """This version against the reference along y, per answer token: the
        KL, and what a mean KL does not show: each side's entropy (nats) and
        how often their most likely token is the same. From the logits the
        KL is computed on, so it costs no forward pass. views: as
        TorchBackend.measure (the reference's view, read once)."""
        reference = base.teacher if hindsight else base.base
        mx = self.mx

        def entropy(logits):
            logits = logits.astype(mx.float32)
            log_p = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            p = mx.exp(log_p)
            # A token with no probability adds nothing (0 * -inf is not 0).
            return -float(mx.where(p > 0, p * log_p, 0.0).sum())

        key = view_key(hindsight, teacher_prompt, y) if views is not None else None
        teacher_h = views.get(key) if key is not None else None
        if teacher_h is None:
            # Passed in, not entered here: teacher_hidden reads with the
            # original base unless it is given the context that selects the
            # weights (and it evaluates the result before leaving that context).
            teacher_h = base.teacher_hidden(teacher_prompt, y, reference())
            if key is not None:
                views[key] = teacher_h
        chunk = getattr(getattr(self, "config", None), "teacher_chunk", float("inf"))
        if len(prompt) + len(y) - 1 <= chunk:
            candidate_h = self.hidden(prompt + y[:-1])[:, response_positions(prompt, y)]
        else:
            candidate_h = self.teacher_hidden(prompt, y, contextlib.nullcontext())
        mx.eval(candidate_h)
        total = {"kl": 0.0, "entropy": 0.0, "reference_entropy": 0.0, "agreement": 0.0}
        for start in range(0, len(y), base.config.token_chunk):
            self.check()
            with reference():
                teacher = base.head(
                    teacher_h[:, start : start + base.config.token_chunk]
                )
                mx.eval(teacher)
            student = self.head(candidate_h[:, start : start + base.config.token_chunk])
            value = divergence(mx, student, teacher)
            mx.eval(value)
            total["kl"] += float(value) * student.shape[1]
            total["entropy"] += entropy(student)
            total["reference_entropy"] += entropy(teacher)
            total["agreement"] += float(
                (mx.argmax(student, axis=-1) == mx.argmax(teacher, axis=-1)).sum()
            )
        return {k: v / len(y) for k, v in total.items()}

    def token_logprob(self, h, tokens):
        mx, total = self.mx, 0.0
        for start in range(0, len(tokens), self.config.token_chunk):
            self.check()
            logits = self.head(h[:, start : start + self.config.token_chunk]).astype(
                mx.float32
            )
            lp = logits - mx.logsumexp(logits, -1, keepdims=True)
            value = mx.take_along_axis(
                lp,
                mx.array(tokens[start : start + self.config.token_chunk])[
                    None, :, None
                ],
                -1,
            ).sum()
            mx.eval(value)
            total += float(value)
        return total / len(tokens)

    def save(self, path):
        from mlx.utils import tree_flatten

        private_dir(path)
        # A directory is published only after all checkpoint files are durable.
        temporary = path / (".adapters-" + uuid.uuid4().hex + ".safetensors")
        try:
            self.mx.save_safetensors(
                str(temporary), dict(tree_flatten(self.model.trainable_parameters()))
            )
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, path / "adapters.safetensors")
        finally:
            temporary.unlink(missing_ok=True)
        config = dict(self.adapter_config)
        config["lora_parameters"] = dict(config["lora_parameters"])
        if self.wrappers:
            a = self.wrappers[0].lora_a
            config["lora_parameters"]["rank"] = (
                a.shape[-1] if a.ndim == 2 else a.shape[-2]
            )
        write_json(path / "adapter_config.json", config)

    def restore(self, path):
        weights = self.mx.load(str(path / "adapters.safetensors"))
        self.model.load_weights(list(weights.items()), strict=False)

    def train_step(self, step, optimizer, seed=None):
        """One fresh on-policy rollout scored by the frozen hindsight teacher
        (DESIGN 3.3-3.4). The gradient covers the longest tail of the context
        plus the response that fits max_sequence; the context before it is read
        with no gradient and kept only as model state. Only the output head and
        divergence run per chunk, under checkpointing.
        """
        mx = self.mx
        config = self.config
        prompt, teacher_prompt = paired_prompts(self.tokenizer, step, config)
        self.last_training_rollout = None
        y, text, last = self.sample(prompt, seed=seed)
        try:
            from .training import rollout_metadata

            self.last_training_rollout = rollout_metadata(
                self.tokenizer, prompt, y, text, last, step.get("tools"), config.response_tokens
            )
        except Exception:
            pass  # Observability must never change sampling or gradient success.
        chunk = config.token_chunk
        spans = [(s, min(s + chunk, len(y))) for s in range(0, len(y), chunk)]
        # Hindsight steps learn from this cycle's teacher; general anchors keep
        # the original base as teacher, with no hindsight.
        teacher_context = self.teacher() if step.get("hindsight") else self.base()
        teacher_h = mx.stop_gradient(self.teacher_hidden(teacher_prompt, y, teacher_context))
        # When the output head is frozen (standard attention-only LoRA), keep
        # only compact teacher hidden states (~1-2 MB) and compute teacher
        # logits chunk-by-chunk inside checkpointed head_divergence instead of
        # retaining full (response_tokens x vocab_size) float32 logits (~380 MB).
        text_model = self._text_model()
        head_modules = [
            getattr(text_model, "lm_head", None),
            getattr(getattr(text_model, "model", None), "embed_tokens", None),
            getattr(
                getattr(getattr(text_model, "model", None), "language_model", None),
                "embed_tokens",
                None,
            ),
        ]
        stream_teacher = not any(
            m is not None and hasattr(m, "lora_a") for m in head_modules
        )
        if not stream_teacher:
            with self.base():
                teacher_logits = [
                    mx.stop_gradient(self.head(teacher_h[:, s:e])) for s, e in spans
                ]
                mx.eval(teacher_logits)
            del teacher_h
        self.check()

        split = min(
            len(prompt) - 1, max(0, len(prompt) - max(1, config.max_sequence - len(y)))
        )
        state = self.prefix_state(prompt[:split]) if split else None
        tail = prompt[split:] if state is not None else prompt
        positions = response_positions(tail, y)
        ids_arr = mx.array([tail + y[:-1]])

        def hidden():
            cache = self.frozen(state) if state is not None else None
            return self._hidden_forward(ids_arr, cache=cache)[:, positions]

        def head_divergence(hidden_chunk, teacher_chunk):
            teacher = (
                mx.stop_gradient(self.head(teacher_chunk))
                if stream_teacher
                else teacher_chunk
            )
            return divergence(
                mx,
                self.head(hidden_chunk),
                teacher,
                config.loss,
                config.beta,
                config.teacher_top_k,
                clip=config.vocab_clip,
            )

        checkpointed = mx.checkpoint(head_divergence)

        def loss_fn(model):
            states = hidden()
            total = 0.0
            if stream_teacher:
                for s, e in spans:
                    total = total + checkpointed(states[:, s:e], teacher_h[:, s:e]) * (
                        (e - s) / len(y)
                    )
            else:
                for (s, e), teacher in zip(spans, teacher_logits, strict=True):
                    total = total + checkpointed(states[:, s:e], teacher) * (
                        (e - s) / len(y)
                    )
            return total

        # Recurrent architectures select differentiable operations only in
        # training mode. Sampling and the frozen teacher always use eval.
        from .mlx_weight_io import precompute_ngram_embeddings

        pre_cache = self.frozen(state) if state is not None else None
        with precompute_ngram_embeddings(mx, self.model, ids_arr, pre_cache):
            self.model.train()
            try:
                value, grads = self.nn.value_and_grad(self.model, loss_fn)(self.model)
                mx.eval(value, grads)
            finally:
                self.model.eval()
        # The shared loop weights this sample mean by its response-token count.
        return float(value), grads, len(y)

    def prepare(self):
        from mlx_lm.tuner.trainer import grad_checkpoint

        if not getattr(self, "_prepared", False):
            # Official checkpointing patches the layer's class, not only the
            # supplied instance. Mixed stacks (Inkling Sliding/Full) need each
            # actual class once; homogeneous stacks retain their single patch.
            checkpointed = set()
            for layer in self.model.layers:
                cls = type(layer)
                if cls not in checkpointed:
                    grad_checkpoint(layer)
                    checkpointed.add(cls)
            self._prepared = True

    def peak_memory(self):
        return self.mx.get_peak_memory()

    def reset_peak_memory(self):
        self.mx.reset_peak_memory()

    def optimizer(self, schedule):
        # MLX optimizers cast the learning rate with astype; schedules may
        # return Python floats (math.cos), so keep every value an mx.array.
        rate = (
            (lambda step: self.mx.array(schedule(step), self.mx.float32))
            if callable(schedule)
            else schedule
        )
        return self.optim.AdamW(learning_rate=rate)

    def apply(self, grads, optimizer):
        optimizer.update(self.model, grads)
        self.mx.eval(self.model.parameters(), optimizer.state)
        self.release()

    def release(self):
        # MLX keeps freed buffers in its own cache; the process then looks (and
        # is) much larger than the live working set, which the guard rightly
        # reads as pressure. Return them after each heavy phase.
        clear = getattr(self.mx, "clear_cache", None) or getattr(
            getattr(self.mx, "metal", None), "clear_cache", None
        )
        if clear:
            clear()

    def adapter_weights(self):
        from mlx.utils import tree_flatten

        return {
            k: self.mx.array(v)
            for k, v in tree_flatten(self.model.trainable_parameters())
        }

    def scale_delta(self, baseline, trained, scale):
        """Scale effective weight changes, recompress to the configured rank.

        QR/SVD operates on rank-sized factors. Compression happens before gate
        evaluation, so any approximation is tested rather than assumed safe.
        """
        mx, weights = self.mx, dict(trained)
        for key, value in trained.items():
            if not key.endswith("lora_a"):
                continue
            bkey = key[:-6] + "lora_b"
            if scale in (0, 1):
                source = baseline if scale == 0 else trained
                weights[key], weights[bkey] = source[key], source[bkey]
                continue
            a0, a1, b0, b1 = baseline[key], value, baseline[bkey], trained[bkey]
            # Standard LoRA: x @ A @ B. Switch LoRA stores transposed factors.
            right0, right1 = (
                (a0, a1)
                if value.ndim == 2
                else (a0.swapaxes(-1, -2), a1.swapaxes(-1, -2))
            )
            left0, left1 = (b0.T, b1.T) if value.ndim == 2 else (b0, b1)
            left = mx.concatenate([(1 - scale) * left0, scale * left1], axis=-1).astype(
                mx.float32
            )
            right = mx.concatenate([right0, right1], axis=-1).astype(mx.float32)
            ql, rl = mx.linalg.qr(left, stream=mx.cpu)
            qr, rr = mx.linalg.qr(right, stream=mx.cpu)
            u, singular, vh = mx.linalg.svd(rl @ rr.swapaxes(-1, -2), stream=mx.cpu)
            rank = min(self.config.rank, singular.shape[-1])
            root = mx.sqrt(singular[..., :rank])
            left_factor = (ql @ u[..., :rank]) * root[..., None, :]
            right_factor = (qr @ vh.swapaxes(-1, -2)[..., :rank]) * root[..., None, :]
            # Narrow layers (Qwen3.5 in_proj_a/b: 16 outputs) compress below the
            # configured rank. Zero columns keep every layer at one rank, which
            # adapter_config.json and mlx_lm.fuse require; the product is unchanged.
            if rank < self.config.rank:
                pad = [(0, 0)] * (left_factor.ndim - 1) + [(0, self.config.rank - rank)]
                left_factor = mx.pad(left_factor, pad)
                right_factor = mx.pad(right_factor, pad)
            weights[key] = (
                right_factor if value.ndim == 2 else right_factor.swapaxes(-1, -2)
            ).astype(value.dtype)
            weights[bkey] = (left_factor.T if value.ndim == 2 else left_factor).astype(
                b1.dtype
            )
        self.model.load_weights(list(weights.items()), strict=False)

    def train(self, pool, anchors, work, progress=lambda *a: None):
        return train(self, pool, anchors, work, progress)

    def layer_deltas(self, baseline=None):
        mx = self.mx
        names = {id(module): name for name, module in self.model.named_modules()}
        changes = []
        for layer in self.model.layers:
            squared = 0.0
            for _, m in layer.named_modules():
                if not hasattr(m, "lora_a"):
                    continue
                # Frobenius norm using rank-sized Gram matrices, including MoE.
                a, b = m.lora_a.astype(mx.float32), m.lora_b.astype(mx.float32)
                if baseline is not None:
                    prefix = names[id(m)]
                    old_a, old_b = (
                        baseline[prefix + ".lora_a"],
                        baseline[prefix + ".lora_b"],
                    )
                    a = mx.concatenate(
                        [old_a.astype(mx.float32), a], axis=-1 if a.ndim == 2 else -2
                    )
                    b = mx.concatenate(
                        [-old_b.astype(mx.float32), b], axis=-2 if b.ndim == 2 else -1
                    )
                if a.ndim == 2:
                    value = ((a.T @ a) * (b @ b.T)).sum() * m.scale**2
                else:
                    value = (
                        (a @ a.swapaxes(-1, -2)) * (b.swapaxes(-1, -2) @ b)
                    ).sum() * m.scale**2
                mx.eval(value)
                squared += max(0, float(value))
            changes.append(math.sqrt(squared))
        return changes


def train(backend, pool, anchors, work, progress=lambda *a: None):
    from .training import train as run

    return run(backend, pool, anchors, work, progress)
