"""Tests for ORPO and KL-anchored ORPO preference objectives."""

from __future__ import annotations

import math

import pytest

from songe.backends.objective import anchored_orpo_loss, orpo_loss


class _NumpyLikeMX:
    """Minimal pure-NumPy array-API shim so objective tests run without MLX GPU."""

    import numpy as _np

    float32 = _np.float32

    @classmethod
    def array(cls, v, dtype=None):
        return cls._np.array(v, dtype=dtype or cls._np.float32)

    @classmethod
    def minimum(cls, a, b):
        return cls._np.minimum(a, b)

    @classmethod
    def maximum(cls, a, b):
        return cls._np.maximum(a, b)

    @classmethod
    def where(cls, cond, a, b):
        return cls._np.where(cond, a, b)

    @classmethod
    def exp(cls, x):
        return cls._np.exp(x)

    @classmethod
    def expm1(cls, x):
        return cls._np.expm1(x)

    @classmethod
    def log(cls, x):
        return cls._np.log(x)

    @classmethod
    def log1p(cls, x):
        return cls._np.log1p(x)

    @classmethod
    def logaddexp(cls, a, b):
        return cls._np.logaddexp(a, b)

    @classmethod
    def logsumexp(cls, x, axis=-1, keepdims=False):
        m = cls._np.max(x, axis=axis, keepdims=True)
        out = m + cls._np.log(cls._np.sum(cls._np.exp(x - m), axis=axis, keepdims=True))
        return out if keepdims else cls._np.squeeze(out, axis=axis)

    @classmethod
    def stop_gradient(cls, x):
        return x


def _closed_form_orpo(c: float, r: float, beta: float = 0.1, lam: float = 0.1) -> float:
    pc, pr = math.exp(c), math.exp(r)
    odds_ratio = (pc / (1.0 - pc)) / (pr / (1.0 - pr))
    margin = beta * math.log(odds_ratio)
    return -c + lam * math.log1p(math.exp(-margin))


def test_orpo_loss_matches_closed_form_and_prefers_higher_chosen_margin():
    mx = _NumpyLikeMX
    c, r = -0.8, -1.6
    got = float(orpo_loss(mx, mx.array(c), mx.array(r), beta=0.2, orpo_lambda=0.15))
    expected = _closed_form_orpo(c, r, beta=0.2, lam=0.15)
    assert got == pytest.approx(expected, abs=1e-5)

    # Higher chosen logp / lower rejected logp strictly lowers the loss.
    better = float(orpo_loss(mx, mx.array(-0.5), mx.array(-2.0), beta=0.2, orpo_lambda=0.15))
    worse = float(orpo_loss(mx, mx.array(-0.5), mx.array(-0.4), beta=0.2, orpo_lambda=0.15))
    assert better < worse


def test_orpo_loss_is_finite_near_zero_logp():
    mx = _NumpyLikeMX
    val = float(orpo_loss(mx, mx.array(-1e-9), mx.array(-10.0), beta=0.1, orpo_lambda=0.1))
    assert math.isfinite(val)


def test_anchored_orpo_loss_adds_exact_kl_penalty():
    mx = _NumpyLikeMX
    base = float(orpo_loss(mx, mx.array(-1.0), mx.array(-1.5)))
    same_logits = mx.array([[1.0, 0.2, -0.5, 0.0]])
    shifted_logits = mx.array([[0.1, 1.4, -0.2, 0.3]])

    zero_kl = float(
        anchored_orpo_loss(
            mx, mx.array(-1.0), mx.array(-1.5), same_logits, same_logits, kl_weight=0.5, kl_top_k=0
        )
    )
    with_kl = float(
        anchored_orpo_loss(
            mx, mx.array(-1.0), mx.array(-1.5), shifted_logits, same_logits, kl_weight=0.5, kl_top_k=0
        )
    )
    assert zero_kl == pytest.approx(base, abs=1e-5)
    assert with_kl > base + 0.1
