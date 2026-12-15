"""Tests for MLX backend hidden-model resolution across mlx-lm layouts."""

from types import SimpleNamespace

from songe.backends.mlx import Backend


class _FakeEmbed:
    def as_linear(self, hidden):
        return ("tied", hidden)


class _CallableBackbone:
    def __init__(self):
        self.embed_tokens = _FakeEmbed()
        self.calls = []

    def __call__(self, ids, **kwargs):
        self.calls.append((ids, kwargs))
        return ("hidden", ids, kwargs)


class _NonCallableContainer:
    """Matches mlx_lm >= 0.32.3 Qwen3_5Model wrapping Qwen3_5TextModel."""

    def __init__(self):
        self.language_model = _CallableBackbone()


class _FakeMX:
    @staticmethod
    def array(value):
        return value


def _backend(model):
    learner = object.__new__(Backend)
    learner.model = model
    learner.mx = _FakeMX()
    return learner


def test_hidden_model_and_head_unwrap_nested_language_model():
    untied = SimpleNamespace(
        args=SimpleNamespace(text=SimpleNamespace(tie_word_embeddings=False)),
        model=_NonCallableContainer(),
        lm_head=lambda hidden: ("untied", hidden),
    )
    learner = _backend(untied)
    assert learner.hidden([1, 2, 3]) == ("hidden", [[1, 2, 3]], {})
    assert learner.head("h") == ("untied", "h")

    tied = SimpleNamespace(
        args=SimpleNamespace(text=SimpleNamespace(tie_word_embeddings=True)),
        model=_NonCallableContainer(),
    )
    learner_tied = _backend(tied)
    assert learner_tied.head("h") == ("tied", "h")


def test_hidden_model_and_head_preserve_flat_layout():
    flat = SimpleNamespace(
        args=SimpleNamespace(tie_word_embeddings=True),
        model=_CallableBackbone(),
    )
    learner = _backend(flat)
    assert learner.hidden([4, 5]) == ("hidden", [[4, 5]], {})
    assert learner.head("h") == ("tied", "h")


def test_hidden_model_unwraps_vlm_wrapping_nested_language_model():
    vlm = SimpleNamespace(
        language_model=SimpleNamespace(
            args=SimpleNamespace(text=SimpleNamespace(tie_word_embeddings=False)),
            model=_NonCallableContainer(),
            lm_head=lambda hidden: ("vlm-untied", hidden),
        )
    )
    learner = _backend(vlm)
    assert learner.hidden([7, 8]) == ("hidden", [[7, 8]], {})
    assert learner.head("h") == ("vlm-untied", "h")
