"""Array-API divergence reference shared by backends and CPU-only tests."""

import math


def divergence(
    mx,
    student,
    teacher,
    kind="forward_kl",
    beta=0.5,
    top_k=0,
    reduction="mean",
    clip=0.0,
):
    """KL(teacher || student) (OPSD/SDFT default), KL(student || teacher), or
    beta*KL(teacher||mix)+(1-beta)*KL(student||mix).

    clip > 0 bounds each vocabulary entry's forward-KL contribution,
    sum_v min(p_t(v) * (log p_t(v) - log p_s(v)), clip), as OPSD does.

    Optional top-k retains the teacher's top tokens AND one exact aggregate tail
    bucket; omitting the tail would silently change the objective.
    """
    s = student.astype(mx.float32)
    t = mx.stop_gradient(teacher.astype(mx.float32))
    s = s - mx.logsumexp(s, axis=-1, keepdims=True)
    t = t - mx.logsumexp(t, axis=-1, keepdims=True)
    if top_k and top_k < t.shape[-1]:
        idx = mx.argpartition(t, kth=t.shape[-1] - top_k, axis=-1)[..., -top_k:]
        s_top, t_top = (
            mx.take_along_axis(s, idx, axis=-1),
            mx.take_along_axis(t, idx, axis=-1),
        )
        s_tail = mx.log(mx.maximum(1 - mx.exp(s_top).sum(-1, keepdims=True), 1e-12))
        t_tail = mx.log(mx.maximum(1 - mx.exp(t_top).sum(-1, keepdims=True), 1e-12))
        s, t = mx.concatenate([s_top, s_tail], -1), mx.concatenate([t_top, t_tail], -1)
    if kind == "forward_kl":
        terms = mx.exp(t) * (t - s)
        if clip > 0:
            terms = mx.minimum(terms, clip)
        value = terms.sum(-1)
        return value if reduction == "none" else value.mean()
    if kind == "reverse_kl":
        value = (mx.exp(s) * (s - t)).sum(-1)
        return value if reduction == "none" else value.mean()
    mix = mx.logaddexp(math.log(beta) + t, math.log(1 - beta) + s)
    value = (beta * mx.exp(t) * (t - mix) + (1 - beta) * mx.exp(s) * (s - mix)).sum(-1)
    return value if reduction == "none" else value.mean()


def view_key(hindsight, teacher_prompt, y):
    """Which reference view of a moment a kept one is (kl_from's views):
    whose weights read it (the teacher, or the frozen base), the context and
    the answer."""
    return (bool(hindsight), len(teacher_prompt), hash(tuple(teacher_prompt)), tuple(y))


def _log1mexp(mx, neg_logp):
    """Numerically stable log(1 - exp(x)) for x <= 0 (clamped away from 0)."""
    x = mx.minimum(neg_logp.astype(mx.float32), mx.array(-1e-6, dtype=mx.float32))
    half = mx.array(-math.log(2.0), dtype=mx.float32)
    return mx.where(
        x < half,
        mx.log1p(-mx.exp(x)),
        mx.log(mx.maximum(-mx.expm1(x), mx.array(1e-12, dtype=mx.float32))),
    )


def orpo_loss(
    mx,
    chosen_mean_logp,
    rejected_mean_logp,
    *,
    beta=0.1,
    orpo_lambda=0.1,
):
    """Odds Ratio Preference Optimization (ORPO) loss without a reference model.

    Combines masked SFT NLL on the chosen trajectory with a log-odds preference
    margin against the rejected trajectory:

        log_odds(p) = log(p) - log(1 - p)
        L_orpo = -chosen_mean_logp - orpo_lambda * log(sigmoid(beta * (log_odds_c - log_odds_r)))

    Accepts scalar or 1-D arrays of per-example mean log-probabilities (<= 0).
    Returns a scalar mean loss.
    """
    c = chosen_mean_logp.astype(mx.float32)
    r = rejected_mean_logp.astype(mx.float32)
    log_odds_c = c - _log1mexp(mx, c)
    log_odds_r = r - _log1mexp(mx, r)
    margin = beta * (log_odds_c - log_odds_r)
    # -log(sigmoid(m)) == softplus(-m) == logaddexp(0, -m)
    zero = mx.array(0.0, dtype=mx.float32)
    pref_loss = mx.logaddexp(zero, -margin)
    total = -c + float(orpo_lambda) * pref_loss
    return total.mean()


def anchored_orpo_loss(
    mx,
    chosen_mean_logp,
    rejected_mean_logp,
    anchor_student=None,
    anchor_teacher=None,
    *,
    beta=0.1,
    orpo_lambda=0.1,
    kl_weight=0.5,
    kl_top_k=32,
):
    """ORPO preference loss anchored by exact top-k + tail-bucket forward KL on
    held-out general prompts to prevent catastrophic forgetting / loop drift."""
    loss = orpo_loss(
        mx,
        chosen_mean_logp,
        rejected_mean_logp,
        beta=beta,
        orpo_lambda=orpo_lambda,
    )
    if anchor_student is not None and anchor_teacher is not None and kl_weight > 0:
        kl = divergence(
            mx,
            anchor_student,
            anchor_teacher,
            kind="forward_kl",
            top_k=kl_top_k,
        )
        loss = loss + float(kl_weight) * kl
    return loss
