"""Conservative CPU-only identities for calibration's existing samples metadata."""

import hashlib
import importlib
import importlib.metadata
import inspect
import json
from pathlib import Path


def fingerprint(value):
    # steps.digest intentionally normalizes conversation fields; lengths must
    # instead distinguish every supplied byte, including reasoning, nulls and
    # mapping order: a supported Jinja template may iterate message.items().
    return hashlib.sha256(json.dumps(
        value, sort_keys=False, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode()).hexdigest()


def _sources(cls):
    return {
        f"{base.__module__}.{base.__qualname__}": hashlib.sha256(
            Path(inspect.getfile(base)).read_bytes()
        ).hexdigest()
        for base in cls.__mro__ if base is not object
    }


def tokenizer_identity(tokenizer):
    """Return no identity for slow/custom/opaque tokenizer implementations.

    Never infer identity from a model path or vocabulary alone. The complete
    actual fast engine, template, special tokens, rendering settings and code matter.
    No tokenizer/model is constructed, downloaded or saved here.
    """
    try:
        wrapper = None
        cls = type(tokenizer)
        if (cls.__module__, cls.__name__) == ("mlx_lm.tokenizer_utils", "TokenizerWrapper"):
            if tokenizer._chat_template is not None or any(
                callable(v) for k, v in vars(tokenizer).items()
                if k not in {"_tokenizer", "_tool_parser"}
            ):
                return None  # arbitrary callable renderers are not serializable
            wrapper = {"sources": _sources(cls), "thinking_kwarg": tokenizer._thinking_kwarg,
                       "has_thinking": tokenizer.has_thinking}
            tokenizer = tokenizer._tokenizer
            cls = type(tokenizer)
        if (cls.__module__, cls.__name__) not in {
            ("transformers.tokenization_utils_fast", "PreTrainedTokenizerFast"),
            ("transformers.tokenization_utils_tokenizers", "TokenizersBackend"),
            ("transformers.models.qwen3_5.tokenization_qwen3_5", "Qwen3_5Tokenizer"),
        }:
            return None
        if cls.__module__ == "transformers.models.qwen3_5.tokenization_qwen3_5":
            # This official class only initializes the inherited Rust backend;
            # rendering/encode/decode remain in the source-hashed MRO. Never
            # extend eligibility to subclasses or module/name lookalikes.
            official = importlib.import_module(cls.__module__).Qwen3_5Tokenizer
            if cls is not official:
                return None
        engine = tokenizer.backend_tokenizer
        if (type(engine).__module__, type(engine).__name__) != ("tokenizers", "Tokenizer"):
            return None
        serialized_engine = json.loads(engine.to_str())
        # BPE dropout randomizes each encoding; no durable length can be reused.
        model = serialized_engine.get("model")
        if not isinstance(model, dict) or model.get("dropout") not in (None, 0):
            return None
        # Instance-level method overrides/custom renderers are not supported.
        if any(callable(v) for v in vars(tokenizer).values()):
            return None
        template = tokenizer.chat_template
        templates = template.values() if type(template) is dict else [template]
        if any(type(t) is not str or "strftime_now" in t or "random" in t for t in templates):
            return None  # nondeterministic templates cannot have a durable hit
        versions = {name: importlib.metadata.version(name)
                    for name in ("transformers", "tokenizers", "jinja2")}
        if wrapper is not None:
            versions["mlx-lm"] = importlib.metadata.version("mlx-lm")
        template_module = importlib.import_module("transformers.utils.chat_template_utils")
        return fingerprint({
            "format": 1, "versions": versions, "sources": _sources(cls),
            "template_source": hashlib.sha256(Path(template_module.__file__).read_bytes()).hexdigest(),
            "engine": serialized_engine,
            "chat_template": template, "special_tokens": tokenizer.special_tokens_map,
            "settings": {name: getattr(tokenizer, name, None) for name in (
                "split_special_tokens", "clean_up_tokenization_spaces",
                "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output",
                "padding_side", "truncation_side", "model_max_length", "model_input_names",
                "chat_control_tokens", "add_prefix_space", "add_bos_token", "add_eos_token",
            )},
            "wrapper": wrapper,
        })
    except Exception:
        # An identity is an optimization, never a reason to reject a sample.
        return None


def measurement_identity(config, tokenizer):
    from . import prompts
    from .. import steps
    from . import calibration_state

    identity = tokenizer_identity(tokenizer)
    if identity is None:
        return None
    try:
        return fingerprint({
            "format": 1, "tokenizer": identity, "policy": calibration_state.policy_key(config),
            "implementation": {
                name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
                for name, path in (("prompts", prompts.__file__), ("steps", steps.__file__),
                                   ("measurement", calibration_state.__file__),
                                   ("identity", __file__))
            },
        })
    except Exception:
        return None


def sample_identity(step, measurement):
    if measurement is None:
        return None
    from .prompts import review_note

    try:
        return fingerprint({"measurement": measurement, "sample": step,
                            "review_note": review_note(step)})
    except Exception:
        return None


def reusable(row, identity, response_tokens, step):
    from ..steps import revision_id

    return (
        identity is not None and type(row) is dict
        and row.get("length_identity") == identity
        and type(row.get("id")) is str and type(row.get("revision")) is int
        and row.get("id") == step["id"] and row.get("revision") == revision_id(step)
        and all(type(row.get(k)) is int and row[k] > response_tokens
                for k in ("required_sequence", "teacher_sequence"))
    )
