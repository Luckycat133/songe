"""The cloud judge on a coding-agent CLI (sleep/judged.py): many answers in
one call, each judged on its own. A fake agent CLI answers; nothing here
reaches a real CLI or provider."""

import json
import re

import pytest

from songe import cloud
from songe.cloud import agents, ledger
from songe.cloud.client import Reply
from songe.sleep import judged


class Agent:
    """A fake agent CLI: a single judge question (the probe) gets one
    verdict; a batch gets a JSON list, yes for every answer saying GOOD.
    `drop`: item ids left out of the reply; `garble`: ids answered "maybe"."""

    def __init__(self):
        self.prompts, self.drop, self.garble = [], set(), set()

    def chat(self, provider, model, messages, *, timeout=None, path=""):
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        items = re.split(r"^### Item (\d+)\n", prompt, flags=re.M)
        if len(items) == 1:
            text = '{"follows": "%s"}' % ("no" if "# Load the data" in prompt else "yes")
        else:
            out = []
            for n, body in zip(items[1::2], items[2::2], strict=True):
                n = int(n)
                if n in self.drop:
                    continue
                answer = body.split("Answer:\n", 1)[1]
                say = "maybe" if n in self.garble else ("yes" if "GOOD" in answer else "no")
                out.append({"id": n, "follows": say})
            text = "Here you go:\n```json\n" + json.dumps(out) + "\n```"
        return Reply(text=text, prompt_tokens=5000, completion_tokens=40, cost_usd=0.0,
                     cost_source="subscription", model="fake")


@pytest.fixture
def agent(monkeypatch):
    fake = Agent()
    monkeypatch.setattr(agents, "chat", fake.chat)
    monkeypatch.setattr(agents, "detect", lambda provider, **kw: {"found": True, "path": "/fake/claude",
                                                                    "version": "1.0"})
    monkeypatch.setattr(judged, "render", lambda tok, messages, tools, **kw: messages[0]["content"])
    return fake


class LocalJudge:
    """The local base model as judge: says `say` to every question."""

    tokenizer = config = None

    def __init__(self, say):
        self.say = say

    def base(self):
        import contextlib

        return contextlib.nullcontext()

    def sample(self, prompt, seed=None, *, deterministic=False, max_tokens=None):
        return [], '{"follows": "%s"}' % self.say, None


class Journal:
    def __init__(self):
        self.saved = {}

    def load(self, name, default):
        return self.saved.get(name, default)

    def unit(self, name, make):
        if name not in self.saved:
            self.saved[name] = make()
        return self.saved[name]


def bash(command):
    return {"text": "", "tool_calls": [{"name": "bash", "arguments": {"command": command}}]}


def moments(n):
    """n moments: the answer in use repeats the mistake, the candidate's follows."""
    steps = [{"id": f"m{i}", "conversation": f"c{i}", "context": [{"role": "user", "content": f"commit change {i}"}],
              "hindsight": [{"role": "user", "content": "Conventional Commits, please."}]} for i in range(n)]
    before = {s["id"]: bash(f"git commit -m 'stuff {s['id']}'") for s in steps}
    after = {s["id"]: bash(f"git commit -m 'fix: GOOD {s['id']}'") for s in steps}
    return steps, before, after


def turn_on(store, **extra):
    return cloud.update(store, {"accept_disclaimer": True, "provider": "claude-code", "model": "", "enabled": True}
                        | extra)


def judge(store, steps, before, after, journal=None):
    return judged.judge(LocalJudge("yes"), journal or Journal(), steps, before, after, "scale-1.0", lambda: None,
                        store=store)


def judge_calls(store):
    return [c for c in ledger.calls(store, limit=1000) if c["purpose"] == "judge" and c["sent"]]


def test_a_dreams_answers_go_in_one_call_and_each_moment_gets_its_own_verdicts(store, agent):
    turn_on(store)
    agent.prompts.clear()
    steps, before, after = moments(5)
    rows = judge(store, steps, before, after)
    assert len(agent.prompts) == 1 and agent.prompts[0].count("### Item ") == 10
    assert [r["outcome"] for r in rows] == ["win"] * 5
    assert all(r["judge"] == "cloud" for r in rows)
    # One ledger row, one call counted against the night's budget.
    assert len(judge_calls(store)) == 1 and ledger.counted(store) == 1


def test_a_moments_two_answers_are_never_side_by_side(store, agent):
    turn_on(store)
    agent.prompts.clear()
    steps, before, after = moments(12)
    judge(store, steps, before, after)
    assert len(agent.prompts) == 2  # 24 answers, BATCH a call
    for prompt in agent.prompts:
        shown = re.findall(r"stuff (m\d+)|GOOD (m\d+)", prompt)
        ids = [a or b for a, b in shown]
        # With BATCH moments or more, a moment's two answers are in separate calls.
        assert len(ids) == len(set(ids)) == judged.BATCH
        # And the version that wrote it is not given by position: both kinds in each call.
        assert {bool(a) for a, _ in shown} == {True, False}


def test_a_few_moments_keep_their_two_answers_apart(store, agent):
    turn_on(store)
    agent.prompts.clear()
    steps, before, after = moments(3)
    judge(store, steps, before, after)
    ids = [a or b for a, b in re.findall(r"stuff (m\d+)|GOOD (m\d+)", agent.prompts[0])]
    assert ids == ["m0", "m1", "m2", "m0", "m1", "m2"]


def test_a_long_batch_is_cut_by_size(store, agent, monkeypatch):
    turn_on(store)
    agent.prompts.clear()
    steps, before, _ = moments(1)
    item = len(judged.item_for(1, steps[0], before["m0"]))
    monkeypatch.setattr(judged, "BATCH_CHARS", 2 * item + 10)
    steps, before, after = moments(3)
    rows = judge(store, steps, before, after)
    assert [p.count("### Item ") for p in agent.prompts] == [2, 2, 2]
    assert [r["outcome"] for r in rows] == ["win"] * 3


def test_a_missing_or_garbled_item_leaves_that_moment_to_the_local_judge(store, agent):
    turn_on(store)
    agent.drop, agent.garble = {1}, {6}  # m0's first answer, m2's second (3 moments: items m0 m1 m2 m0 m1 m2)
    steps, before, after = moments(3)
    rows = judge(store, steps, before, after)
    unread = {"judge": "local", "cloud_unavailable": "a cloud verdict couldn't be read"}
    assert rows[0] == {"id": "m0", "conversation": "c0", "outcome": "tie", "by": "both", **unread}
    assert rows[1]["judge"] == "cloud" and rows[1]["outcome"] == "win"
    assert rows[2] == {"id": "m2", "conversation": "c2", "outcome": "tie", "by": "both", **unread}


def test_verdicts_are_read_by_id_and_anything_doubtful_is_left_out():
    text = ('<think>[{"id": 9, "follows": "yes"}]</think> Sure: [{"follows": "no", "id": 2}, {"id": "1", "follows": "YES"},'
            ' {"id": 3, "follows": "yes"}, {"id": 3, "follows": "no"}, {"id": 4, "follows": "nope"},'
            ' {"id": 7, "follows": "yes"}]')
    assert judged.verdicts(text, 5) == {1: True, 2: False}
    assert judged.verdicts("", 3) == {} and judged.verdicts(None, 3) == {}


def test_paid_verdicts_count_after_the_last_call_and_the_rest_fall_back(store, agent):
    turn_on(store, budget_calls=2)  # room for both concurrent batches
    agent.prompts.clear()
    steps, before, after = moments(12)  # two calls' worth
    rows = judge(store, steps, before, after)
    # Both batches are dispatched concurrently and both fit the budget.
    assert len(agent.prompts) == 2 and ledger.counted(store) == 2
    assert all(r["judge"] == "cloud" for r in rows)


def test_the_last_batch_is_used_even_if_it_spent_the_nights_last_call(store, agent):
    turn_on(store, budget_calls=1)
    steps, before, after = moments(4)
    rows = judge(store, steps, before, after)
    assert ledger.counted(store) == 1 and cloud.calls_left(store) == 0
    assert all(r["judge"] == "cloud" and r["outcome"] == "win" for r in rows)


def test_a_resumed_dream_pays_once(store, agent):
    turn_on(store)
    agent.prompts.clear()
    steps, before, after = moments(4)
    journal = Journal()
    first = judge(store, steps, before, after, journal)
    second = judge(store, steps, before, after, journal)
    assert first == second and len(agent.prompts) == 1


def test_a_stopped_dream_does_not_pay_for_its_batch_again(store, agent):
    turn_on(store)
    agent.prompts.clear()
    steps, before, after = moments(4)
    journal, stops = Journal(), iter([None, None, KeyboardInterrupt])

    def check():
        stop = next(stops, None)
        if stop:
            raise stop

    with pytest.raises(KeyboardInterrupt):
        judged.judge(LocalJudge("yes"), journal, steps, before, after, "scale-1.0", check, store=store)
    rows = judge(store, steps, before, after, journal)
    assert len(agent.prompts) == 1 and all(r["judge"] == "cloud" for r in rows)


def test_identical_answers_are_not_asked(store, agent):
    turn_on(store)
    agent.prompts.clear()
    steps, before, after = moments(3)
    after["m1"] = before["m1"]
    rows = judge(store, steps, before, after)
    assert agent.prompts[0].count("### Item ") == 4
    assert rows[1]["outcome"] == "tie" and rows[1]["by"] == "same"


def test_with_cloud_learning_off_nothing_is_sent(store, agent):
    steps, before, after = moments(3)
    rows = judge(store, steps, before, after)
    assert agent.prompts == [] and all(r["judge"] == "local" for r in rows)
