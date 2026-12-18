"""Focused unit tests for the check-speedup improvements:

- sleep/judged.py: batched() for HTTP APIs, concurrent asked_up_front,
  outcome() skipping the redundant local judge, summary() disagreed count,
  follows() cloud offload with local fallback.
- sleep/evaluate.py: measure_row() prefilled text, evaluate() prefilled_texts
  and sequential drift early stopping.
"""

import contextlib
import json
import re

from songe import cloud
from songe.sleep import judged, evaluate


class Reply:
    """A cloud reply stand-in."""

    def __init__(self, text):
        self.text = text


class FakeConfig:
    min_drift = 2
    general_drift_limit = 0.05
    gate_confidence = 0.9
    repetition_ngram = 4


def _cloud_on(monkeypatch, agent=False):
    """Turn cloud learning on (no real provider or keychain)."""
    settings = cloud.CloudSettings(
        enabled=True,
        provider="claude-code" if agent else "openrouter",
        model="claude" if agent else "x/y",
        budget_calls=10,
    )
    monkeypatch.setattr(cloud, "load", lambda s: settings)
    monkeypatch.setattr(cloud, "available", lambda s: cloud.Availability(True))
    return settings


# ---- judged: batched ----


def test_batched_true_for_http_api(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    assert judged.batched(store) is True


def test_batched_true_for_agent_cli(store, monkeypatch):
    _cloud_on(monkeypatch, agent=True)
    assert judged.batched(store) is True


def test_batched_false_when_cloud_off(store, monkeypatch):
    monkeypatch.setattr(cloud, "load", lambda s: cloud.CloudSettings())
    assert judged.batched(store) is False


# ---- judged: asked_up_front concurrency ----


def _step():
    return {"id": "m1", "conversation": "c1",
            "context": [{"role": "user", "content": "commit it"}],
            "hindsight": [{"role": "user", "content": "Subjects at most 50 characters."}]}


def _old():
    return {"text": "", "tool_calls": [{"name": "bash", "arguments": {"command": "git commit -m 'a long subject'"}}]}


def _new():
    return {"text": "", "tool_calls": [{"name": "bash", "arguments": {"command": "git commit -m 'fix: short'"}}]}


def test_asked_up_front_dispatches_multiple_batches(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    # Many moments so they split into several batches.
    steps = [_step() | {"id": f"m{i}", "conversation": f"c{i}"} for i in range(12)]
    before = {s["id"]: _old() for s in steps}
    after = {s["id"]: _new() for s in steps}

    calls = []

    def fake_complete(s, messages, **kw):
        calls.append(messages[0]["content"])
        content = messages[0]["content"]
        items = re.split(r"^### Item (\d+)\n", content, flags=re.M)
        out = []
        for n, body in zip(items[1::2], items[2::2], strict=True):
            say = "yes" if "GOOD" in body else "no"
            out.append({"id": int(n), "follows": say})
        text = "Here you go:\n```json\n" + json.dumps(out) + "\n```"
        return Reply(text)

    monkeypatch.setattr(cloud, "complete", fake_complete)
    asked = judged.asked_up_front(store, steps, before, after)
    assert len(calls) > 1  # several batches dispatched
    assert all(isinstance(v, tuple) for v in asked.values())  # every moment resolved


def test_asked_up_front_unavailable_keeps_reason(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    steps = [_step() | {"id": f"m{i}"} for i in range(12)]
    before = {s["id"]: _old() for s in steps}
    after = {s["id"]: _new() for s in steps}

    monkeypatch.setattr(
        cloud, "complete", lambda s, m, **kw: (_ for _ in ()).throw(cloud.Unavailable("budget exhausted"))
    )
    asked = judged.asked_up_front(store, steps, before, after)
    assert all(v == "budget exhausted" for v in asked.values())


def test_asked_up_front_empty_when_cloud_off(store, monkeypatch):
    monkeypatch.setattr(cloud, "load", lambda s: cloud.CloudSettings())
    assert judged.asked_up_front(store, [_step()], {"m1": _old()}, {"m1": _new()}) == {}


# ---- judged: outcome skips local judge when cloud decides ----


class LocalBackend:
    """Local judge stand-in that records every sample (does()) call."""

    def __init__(self):
        self.samples = []
        self.tokenizer = FakeTokenizer()

    def base(self):
        return contextlib.nullcontext()

    def sample(self, prompt, seed=None, *, deterministic=False, max_tokens=None):
        self.samples.append(prompt)
        return [], '{"follows": "yes"}', None


def test_outcome_skips_local_when_cloud_decides(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    backend = LocalBackend()
    step, before, after = _step(), _old(), _new()

    replies = iter([Reply('{"follows": "no"}'), Reply('{"follows": "yes"}')])
    monkeypatch.setattr(cloud, "complete", lambda s, m, **kw: next(replies))

    result = judged.outcome(backend, step, before, after, store=store)
    assert result == ("win", "judge", {"judge": "cloud"})
    # The redundant local does() calls were not run.
    assert backend.samples == []


def test_outcome_falls_back_to_local_on_unreadable_cloud(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    backend = LocalBackend()
    step, before, after = _step(), _old(), _new()
    monkeypatch.setattr(judged, "render", lambda tok, messages, tools=None, **kw: messages[0]["content"])

    monkeypatch.setattr(cloud, "complete", lambda s, m, **kw: Reply("I think it mostly does."))

    result = judged.outcome(backend, step, before, after, store=store)
    assert result[0] == "tie"  # local fallback decides
    assert result[2] == {"judge": "local", "cloud_unavailable": "a cloud verdict couldn't be read"}
    # Local judge ran as fallback.
    assert backend.samples


# ---- judged: summary disagreed count ----


def test_summary_disagreed_only_counts_cloud_rows_with_local(store):
    rows = [{"outcome": "win", "judge": "cloud"}]  # no local key: not counted
    assert judged.summary(rows)["judges"]["disagreed"] == 0

    rows = [{"outcome": "win", "judge": "cloud", "local": "loss"}]  # disagrees
    assert judged.summary(rows)["judges"]["disagreed"] == 1

    rows = [{"outcome": "win", "judge": "cloud", "local": "win"}]  # agrees
    assert judged.summary(rows)["judges"]["disagreed"] == 0


# ---- judged: follows cloud offload + fallback ----


class FollowsBackend:
    """Backend for follows(): records sample calls (local two-order check).

    sample() returns what the model writes after the `{"follows": "`
    prefill, so `both"` yields the readable verdict `{"follows": "both"}`.
    """

    def __init__(self):
        self.samples = []
        self.tokenizer = FakeTokenizer()

    def base(self):
        return contextlib.nullcontext()

    def sample(self, prompt, seed=None, *, deterministic=False, max_tokens=None):
        self.samples.append(prompt)
        return [], 'both"', None


def test_follows_offloads_to_cloud(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    backend = FollowsBackend()
    cloud_calls = []
    monkeypatch.setattr(
        cloud, "complete", lambda s, m, **kw: cloud_calls.append(m) or Reply('{"follows": "B"}')
    )
    monkeypatch.setattr(judged, "render", lambda tok, messages, tools=None, **kw: messages[0]["content"])

    step = _step() | {"teacher_answer": {"content": "the teacher's answer"}}
    answer = {"text": "the candidate's answer", "tool_calls": []}

    # Cloud replies "B" which verdict_of maps to "after" -> True.
    assert judged.follows(backend, step, answer, store=store) is True
    assert len(cloud_calls) == 1  # exactly one cloud call
    assert backend.samples == []  # local two-order check skipped


def test_follows_cloud_says_before_is_false(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    backend = FollowsBackend()
    monkeypatch.setattr(
        cloud, "complete", lambda s, m, **kw: Reply('{"follows": "A"}')
    )
    monkeypatch.setattr(judged, "render", lambda tok, messages, tools=None, **kw: messages[0]["content"])

    step = _step() | {"teacher_answer": {"content": "the teacher's answer"}}
    answer = {"text": "the candidate's answer", "tool_calls": []}

    # Cloud replies "A" which verdict_of maps to "before" -> False.
    assert judged.follows(backend, step, answer, store=store) is False


def test_follows_falls_back_to_local_on_cloud_unavailable(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    backend = FollowsBackend()
    monkeypatch.setattr(
        cloud, "complete", lambda s, m, **kw: (_ for _ in ()).throw(cloud.Unavailable("offline"))
    )
    monkeypatch.setattr(judged, "render", lambda tok, messages, tools=None, **kw: messages[0]["content"])

    step = _step() | {"teacher_answer": {"content": "the teacher's answer"}}
    answer = {"text": "the candidate's answer", "tool_calls": []}

    assert judged.follows(backend, step, answer, store=store) is True
    assert backend.samples  # local two-order check ran as fallback


def test_follows_falls_back_to_local_on_unreadable_cloud(store, monkeypatch):
    _cloud_on(monkeypatch, agent=False)
    backend = FollowsBackend()
    monkeypatch.setattr(cloud, "complete", lambda s, m, **kw: Reply("unreadable"))
    monkeypatch.setattr(judged, "render", lambda tok, messages, tools=None, **kw: messages[0]["content"])

    step = _step() | {"teacher_answer": {"content": "the teacher's answer"}}
    answer = {"text": "the candidate's answer", "tool_calls": []}

    assert judged.follows(backend, step, answer, store=store) is True
    assert backend.samples  # local fallback on unreadable verdict


# ---- evaluate: prefilled text skips sampling ----


class FakeTokenizer:
    def __init__(self):
        self.tool_parser = None
        self.chat_template = ""


class EvalCandidate:
    """Candidate stand-in for evaluate()/measure_row()."""

    def __init__(self, kl=0.01):
        self.config = FakeConfig()
        self.tokenizer = FakeTokenizer()
        self.measure_calls = 0
        self.sample_calls = []
        self.kl = kl

    def boundary(self):
        pass

    def check(self):
        pass

    def kl_from(self, base, prompt, teacher_prompt, y, **kw):
        return self.kl

    def prompt_state(self, prompt):
        return None

    def sample(self, prompt, seed=None, **kw):
        self.sample_calls.append(prompt)
        return [], "sampled answer", None

    def measure(self, base, p1, p2, y, **kw):
        self.measure_calls += 1
        return {"kl": self.kl, "reference_entropy": 1.0, "entropy": 1.0, "agreement": 1.0}


def test_measure_row_skips_sample_when_text_given():
    base = object()
    candidate = EvalCandidate()
    r = {"id": "r1", "conversation": "c1", "prompt": "p", "teacher": "t", "y": [1, 2],
         "tools": [], "tool_step": False}
    row = evaluate.measure_row(base, candidate, r, None, text="prefilled answer")
    assert candidate.sample_calls == []  # no sampling when text is given
    assert row["empty"] == 0  # prefilled text counts as non-empty

    row = evaluate.measure_row(base, candidate, r, None)  # text None -> samples
    assert len(candidate.sample_calls) == 1


def test_evaluate_prefilled_texts_skip_sampling():
    base = object()
    candidate = EvalCandidate()
    r1 = {"id": "r1", "conversation": "c1", "prompt": "p1", "teacher": "t", "y": [1], "tools": [], "tool_step": False}
    r2 = {"id": "r2", "conversation": "c2", "prompt": "p2", "teacher": "t", "y": [2], "tools": [], "tool_step": False}

    rows = evaluate.evaluate(
        base, candidate, [r1, r2], [],
        prefilled_texts={"r1": "prefilled for r1"},
    )
    # r1 prefilled (not sampled), r2 sampled.
    assert candidate.sample_calls == ["p2"]
    assert rows[0]["id"] == "r1" and rows[1]["id"] == "r2"


def test_evaluate_drift_early_stopping():
    base = object()
    candidate = EvalCandidate(kl=0.01)
    # 20 drift refs across 4 conversations, all with the same small KL so the
    # interval collapses to a point and early stopping triggers at 16.
    refs = [{"id": f"d{i}", "conversation": f"c{i % 4}", "prompt": "p", "teacher": "t", "y": [1],
             "tools": [], "tool_step": False} for i in range(20)]

    drift = evaluate.evaluate(base, candidate, [], [], drift_refs=refs, rows=False)
    # Early stopping: only 16 of the 20 drift rows measured.
    assert candidate.measure_calls == 16
    assert isinstance(drift, float)
