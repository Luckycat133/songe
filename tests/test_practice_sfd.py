"""A cloud model's reference answer in the teacher's note (practice/sfd):
only for kept agent scenes, only with cloud learning on; the local model
rewrites it in its own words; a vLLM server also gets the hand-off. The
cloud and the model are faked; nothing in a scene is ever run."""

import asyncio
import json
from types import SimpleNamespace

import httpx

from songe import cloud
from songe.practice import pool, sfd, walk
from songe.practice import store as practice
from tests.test_practice import corrected_twice
from tests.test_practice_multistep import Acting

CLOUD = '{"say": "Committing.", "tool": "shell", "arguments": {"command": "git commit -am \'fix: round VAT\'"}}'


def cloud_on(monkeypatch, replies=None):
    """Cloud learning on; complete() answers CLOUD (or each of `replies`,
    an exception raised), and records what it was asked."""
    asked = []
    queue = list(replies or [])

    def complete(store, messages, *, purpose, max_tokens=1024, temperature=0.0, dream=None):
        asked.append({"messages": messages, "purpose": purpose})
        answer = queue.pop(0) if queue else CLOUD
        if isinstance(answer, Exception):
            raise answer
        return SimpleNamespace(text=answer)

    monkeypatch.setattr(sfd, "enabled", lambda store: True)
    monkeypatch.setattr(cloud, "complete", complete)
    return asked


def written(store, writer, per_signal=1):
    corrected_twice(store)
    asyncio.run(practice.write(store, writer, per_signal))
    return practice.practice(store)


def test_a_kept_scene_gets_the_rewritten_reference_in_its_teachers_note(store, monkeypatch):
    asked = cloud_on(monkeypatch)
    writer = Acting()
    (row,) = written(store, writer)
    assert row["drop"] is None
    # Asked once, for SFD, with the lesson and the tools as text (no function tools).
    (call,) = asked
    assert call["purpose"] == "sfd"
    last = call["messages"][-1]["content"]
    assert "The user expects this in all their work:" in last and "- shell:" in last
    # The kind of action due is named, so an agent model does not look around first.
    intended = row["scene"]["right_steps"][-1]
    assert sfd.DUE.format(step=walk.due(intended)) in last and walk.due(intended)
    assert all(m["role"] in ("system", "user", "assistant") for m in call["messages"])
    # The local model rewrites the cloud answer (rewrite-only off vLLM), and
    # the teacher's note carries that rewrite.
    rewrite_asks = [m for m, _ in writer.replied if "A draft of your next response" in str(m[-1].get("content"))]
    assert rewrite_asks and "git commit -am 'fix: round VAT'" in rewrite_asks[0][-1]["content"]
    assert row["sfd"]["version"] == "rewrite" and "kept_share" not in row["sfd"]
    assert row["teacher_note"].endswith(sfd.REFERENCE.format(answer=row["sfd"]["text"]))
    # Training's teacher sees it.
    (step,) = pool.practice_steps(store, "train") + pool.practice_steps(store, "held_out")
    assert step["hindsight"][0]["content"] == row["teacher_note"]
    assert practice.counts(store)["sfd"] == 1 and practice.counts(store)["sfd_by"] == {"rewrite": 1}


def test_cloud_learning_off_asks_nothing_and_leaves_the_note(store, monkeypatch):
    asked = []
    monkeypatch.setattr(cloud, "complete", lambda *a, **k: asked.append(1))
    (row,) = written(store, Acting())
    assert asked == [] and "sfd" not in row
    assert row["teacher_note"].startswith("The user expects this in all their work:")
    assert "stronger model" not in row["teacher_note"] and practice.counts(store)["sfd"] == 0


def test_once_the_cloud_is_unavailable_the_other_scenes_keep_their_plain_note(store, monkeypatch):
    asked = cloud_on(monkeypatch, [cloud.Unavailable("the nightly budget is spent")])
    rows = written(store, Acting(), per_signal=2)
    assert len(rows) == 2 and all(r["drop"] is None for r in rows)
    assert len(asked) == 1  # not asked again for the second scene
    assert all("sfd" not in r and "stronger model" not in r["teacher_note"] for r in rows)


def test_a_vllm_server_gets_the_hand_off(store, monkeypatch):
    cloud_on(monkeypatch)
    head, answer, end = [1, 2, 3], list(range(100, 140)), 99
    seen = []

    def server(request):
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        if request.url.path == "/tokenize":
            tokens = head if body["add_generation_prompt"] else head + answer + [end]
            return httpx.Response(200, json={"tokens": tokens})
        if request.url.path == "/detokenize":
            return httpx.Response(200, json={"prompt": "<|im_end|>" if body["tokens"] == [end] else "fix: "})
        if body.get("prompt_logprobs"):
            # Unsure over the first half of the answer, sure over the rest.
            dists = [None] * len(head) + [
                {str(t): {"logprob": -3.0}} | {str(9000 + j): {"logprob": -3.0} for j in range(19)}
                if i < 10 else {str(t): {"logprob": -0.01}}
                for i, t in enumerate(answer)]
            return httpx.Response(200, json={"choices": [{"text": "", "prompt_logprobs": dists}]})
        return httpx.Response(200, json={"choices": [{"text": "round VAT to the cent"}]})

    writer = Acting()
    writer.server, writer.url, writer.model = "vllm", "http://x/v1", "m"
    writer.client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    (row,) = written(store, writer)
    assert row["sfd"]["version"] == "handoff"
    k = round(row["sfd"]["kept_share"] * len(answer))
    assert 0 < k < len(answer)
    # The local model wrote on from the hand-off (the end-of-turn token left out).
    continued = [b for p, b in seen if p == "/v1/completions" and not b.get("prompt_logprobs")]
    assert continued[0]["prompt"] == head + answer[:k]
    scored = next(b for p, b in seen if b.get("prompt_logprobs"))
    assert scored["prompt"] == head + answer
    # The draft it rewrote is the hybrid.
    drafts = [m for m, _ in writer.replied if "A draft of your next response" in str(m[-1].get("content"))]
    assert "round VAT to the cent" in drafts[0][-1]["content"]


def test_the_hand_off_is_the_first_sure_stretch():
    sure, unsure = 0.1, 2.0
    assert sfd.handoff([sure] * 20, [3.0] * 20) == 0
    assert sfd.handoff([unsure] * 5 + [sure] * 30, [3.0] * 35) > 0
    assert sfd.handoff([unsure] * 20, [3.0] * 20) == 20


def test_a_hand_off_that_is_never_sure_rewrites_the_cloud_answer(store, monkeypatch):
    """Never confident: nothing is written on, the cloud answer is the draft."""
    cloud_on(monkeypatch)
    head, answer, end = [1, 2, 3], list(range(100, 140)), 99
    paths = []

    def server(request):
        body = json.loads(request.content)
        paths.append((request.url.path, body.get("max_tokens")))
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": head if body["add_generation_prompt"] else head + answer + [end]})
        if request.url.path == "/detokenize":
            return httpx.Response(200, json={"prompt": "<|im_end|>" if body["tokens"] == [end] else "x"})
        dists = [None] * len(head) + [{str(t): {"logprob": -3.0}} | {str(9000 + j): {"logprob": -3.0} for j in range(19)}
                                      for t in answer]
        return httpx.Response(200, json={"choices": [{"text": "", "prompt_logprobs": dists}]})

    writer = Acting()
    writer.server, writer.url, writer.model = "vllm", "http://x/v1", "m"
    writer.client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    (row,) = written(store, writer)
    assert row["sfd"] == row["sfd"] | {"version": "handoff", "kept_share": 1.0}  # all of it kept
    assert ("/v1/completions", sfd.CONTINUE_TOKENS) not in paths  # nothing written on
    drafts = [m for m, _ in writer.replied if "A draft of your next response" in str(m[-1].get("content"))]
    assert "shell({\"command\": \"git commit -am 'fix: round VAT'\"})" in drafts[0][-1]["content"]


def test_a_hand_off_sure_from_the_first_token_uses_the_cloud_answer_as_the_draft(store, monkeypatch):
    """Sure from the start, the local model would write the whole draft and
    nothing of the cloud answer would be kept: the cloud answer is the draft,
    as on servers without the hand-off."""
    cloud_on(monkeypatch)
    head, answer, end = [1, 2, 3], list(range(100, 140)), 99
    paths = []

    def server(request):
        body = json.loads(request.content)
        paths.append((request.url.path, body.get("max_tokens")))
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": head if body["add_generation_prompt"] else head + answer + [end]})
        if request.url.path == "/detokenize":
            return httpx.Response(200, json={"prompt": "<|im_end|>" if body["tokens"] == [end] else "x"})
        dists = [None] * len(head) + [{str(t): {"logprob": -0.01}} for t in answer]
        return httpx.Response(200, json={"choices": [{"text": "", "prompt_logprobs": dists}]})

    writer = Acting()
    writer.server, writer.url, writer.model = "vllm", "http://x/v1", "m"
    writer.client = httpx.AsyncClient(transport=httpx.MockTransport(server))
    (row,) = written(store, writer)
    assert row["sfd"]["version"] == "rewrite" and "kept_share" not in row["sfd"]
    assert ("/v1/completions", sfd.CONTINUE_TOKENS) not in paths  # the local model did not write alone
    drafts = [m for m, _ in writer.replied if "A draft of your next response" in str(m[-1].get("content"))]
    assert "git commit -am 'fix: round VAT'" in drafts[0][-1]["content"]


def test_the_due_step_is_named_at_the_grain_the_step_check_uses():
    def step(tool, **args):
        return {"tool": tool, "args": args}
    assert walk.due(step("bash", command="cd app && git commit -m 'fix: x'")) == "the `git commit` command"
    assert walk.due(step("shell", command="pytest -q")) == "the `pytest` command"
    assert walk.due(step("write", path="src/config.py")) == "writing config.py"
    assert walk.due(step("")) == "a reply to the user, with no tool call"
    assert walk.due(step("execute", code="print(1)")) == "running code"
    assert walk.due(step("web_search")) == "a call to the web_search tool"
    assert walk.due(step("bash", command="")) == ""  # too little to name: no hint


def test_a_continuation_s_tool_call_markup_is_read_back_as_a_call():
    tools = [{"type": "function", "function": {"name": "shell", "parameters": {
        "type": "object", "properties": {"command": {"type": "string"}}}}}]
    xml = "Committing.\n<tool_call>\n<function=shell>\n<parameter=command>\ngit commit -m 'fix: x'\n</parameter>\n</function>\n</tool_call>"
    assert sfd.drafted(xml, tools) == "Committing.\nshell({\"command\": \"git commit -m 'fix: x'\"})"
    hermes = '<think>hm</think>Ok.<tool_call>{"name": "shell", "arguments": {"command": "ls"}}</tool_call>'
    assert sfd.drafted(hermes, tools) == 'Ok.\nshell({"command": "ls"})'
    prefilled_text = "reasoning...\n</think>\nFinal answer"
    assert sfd.drafted(prefilled_text, tools) == "Final answer"
    prefilled_call = 'reasoning...\n</think>\n<tool_call>{"name":"read","arguments":{"path":"a.py"}}</tool_call>'
    assert sfd.drafted(prefilled_call, tools) == 'read({"path": "a.py"})'
    cut = "Ok.\n<tool_call>\n<function=shell>\n<parameter=command>\ngit comm"
    assert "<" not in sfd.drafted(cut, tools) and "git comm" in sfd.drafted(cut, tools)


def test_the_cloud_reply_s_json_is_found_even_with_braces_in_its_strings():
    reply = 'Sure: {"say": "use {name}", "tool": "write", "arguments": {"content": "a } b {"}} done'
    assert sfd.parsed(reply) == {"say": "use {name}", "tool": "write", "arguments": {"content": "a } b {"}}
    assert sfd.parsed("{not json} then {\"say\": \"ok\"}") == {"say": "ok"}
    assert sfd.parsed("nothing") == {}


def test_a_rewrite_that_looks_around_is_not_added(store, monkeypatch):
    """The rewrite runs git status where the lesson is about the commit: the
    teacher keeps its plain note, and the drop is counted."""
    cloud_on(monkeypatch)

    class LooksAround(Acting):
        async def reply(self, messages, *, max_tokens, temperature=0, think=None, tools=None):
            if "A draft of your next response" in str(messages[-1].get("content")):
                self.replied.append((messages, tools))
                return {"content": "", "tool_calls": [{"name": "shell", "arguments": json.dumps({"command": "git status"})}],
                        "finished": True, "reasoned": False}
            return await super().reply(messages, max_tokens=max_tokens, temperature=temperature, think=think, tools=tools)

    (row,) = written(store, LooksAround())
    assert row["drop"] is None
    assert row["sfd"]["dropped"] == "not at the step" and "git status" in row["sfd"]["text"]
    assert "stronger model" not in row["teacher_note"]
    counts = practice.counts(store)
    assert counts["sfd"] == 0 and counts["sfd_by"] == {"not at the step": 1}
