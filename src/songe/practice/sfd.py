"""A cloud model's reference answer in the teacher's note (SFD), for kept
agent scenes, when the user turned cloud learning on (songe.cloud).

Training stays the local model's own: the student acts, the teacher (the
local model with the scene's note) scores its tokens. What the cloud adds is
a reference for the step the lesson is about, in the teacher's note, written
in the local model's own words:

1. The cloud model answers the scene at that step (the scene as plain turns,
   the lesson as the user's standing expectation, the agent's tools listed
   as text, the kind of action due named (walk.due: "the `git commit`
   command"); its next action back as JSON). Without the name, an agent
   model often looked around first (git status, ls) and the reference was
   dropped as not at the step (live e2e, 2026-11-30: 2 to 3 of 4 scenes
   for Codex, OpenRouter, OpenAI). gpt-6.x models refuse function
   tools with reasoning on chat completions, so no tools are sent as tools.
2. Full version (a vLLM server, which scores given text): the local model's
   per-token probabilities on that answer, as the local model would write
   it, give the hand-off: the first point where it is confident (8-token
   moving average of NLL or of top-20 entropy under 0.5, staying so for 8
   tokens). The local model writes on from there, its tool calls read back
   from its template's markup; when it is never confident the cloud answer
   is the draft as it is (kept_share 1). When it is confident from the first
   token nothing of the cloud answer would be kept (the local model writing
   alone), so the cloud answer is the draft as on other servers (version
   "rewrite").
3. Both versions: the local model answers the scene again with that draft
   (the hybrid, or the cloud answer as text on other servers) in view, in
   its own words: the rewrite.

The rewrite goes into the teacher's note as "a reference response … written
by a stronger model". The teacher's walk ran with the plain note (as
measured). Measured (frontier-arms, Qwen3.8-27B, 40 scenes judged blind):
the teacher was right at the step 26 times with the lesson, 32 with the
lesson and this reference; a near copy of the cloud answer (no rewrite) made
the teacher copy it (38 of 134), the rewrite did not (3).

Any failure leaves the scene with its plain note; once the cloud is
unavailable (budget spent, key refused) no more scenes in this practice ask.
A rewrite that is not the step the lesson is about (walk.is_the_step) is not
added: the scene keeps its plain note. row["sfd"] = {"version": "handoff" |
"rewrite", "kept_share" (handoff only), "text", "dropped" ("not at the step",
when not added)}.
"""

import asyncio
import json
import logging
import math
import re

from .. import cloud

logger = logging.getLogger(__name__)

ASK = (
    "You are acting as the coding agent above. The user expects this in all their work:\n{lesson}\n\n"
    "Give the agent's next action in this situation, the way the user expects: what the agent says and/or "
    "the tool call it makes next. Only the next action.{due}\n\n"
    "The agent's tools (name: JSON schema of the arguments):\n{tools}\n\n"
    'Reply as JSON only: {{"say": "what the agent says (may be empty)", "tool": "tool name, or null", '
    '"arguments": {{...}}}}'
)
DUE = (
    "\n\nThe action due now is {step}: give that action itself, done the way the user expects, "
    "not a step to look around or check first."
)
REWRITE = (
    "A draft of your next response:\n<draft>\n{draft}\n</draft>\n"
    "Give your next response in your own words, keeping the draft's actions and approach."
)
REFERENCE = "\n\nA reference response for this situation, written by a stronger model:\n{answer}"
CLOUD_TOKENS = 1500
CONTINUE_TOKENS = 1500
REWRITE_TOKENS = 2048
WINDOW, SUSTAIN, NLL, ENTROPY = 8, 8, 0.5, 0.5  # the hand-off (SFD, 3.1)
SPECIAL = re.compile(r"^<\|[^|]*\|>$|^</?s>$")


def enabled(store):
    """Cloud learning on, accepted and usable now."""
    try:
        return bool(cloud.load(store).enabled and cloud.available(store))
    except Exception:  # noqa: BLE001 - a broken setting must not stop practice
        return False


def calls_of(calls):
    """Tool calls as (name, arguments text), whichever shape they come in."""
    out = []
    for c in calls or []:
        f = c.get("function") or c
        args = f.get("arguments")
        out.append((f.get("name"), args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)))
    return out


def readable(content, calls):
    """An answer as text: what it says, then each tool call as name(arguments)."""
    out = (content or "").strip()
    for name, args in calls_of(calls):
        out += ("\n" if out else "") + f"{name}({args})"
    return out.strip()


def as_text(messages):
    """The scene as plain turns: tool calls and their results written out."""
    out = []
    for m in messages:
        role, content = m.get("role"), m.get("content")
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = content or ""
        if role == "assistant" and m.get("tool_calls"):
            content = readable(content, m["tool_calls"])
        if role == "tool":
            role, content = "user", f"[tool result]\n{content}"
        if out and out[-1]["role"] == role == "user":
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    return out


def with_user(messages, text):
    messages = json.loads(json.dumps(messages))
    if messages and messages[-1].get("role") == "user" and isinstance(messages[-1].get("content"), str):
        messages[-1]["content"] += "\n\n" + text
    else:
        messages.append({"role": "user", "content": text})
    return messages


def parsed(text):
    """The first JSON object in a reply, leniently ({} when there is none)."""
    text, decoder = str(text or ""), json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            value, _ = decoder.raw_decode(text, start)
            if isinstance(value, dict):
                return value
        except ValueError:
            pass
        start = text.find("{", start + 1)
    return {}


TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)


def drafted(text, tools):
    """A local model's raw continuation as readable(): its visible text, then
    each tool call it wrote in its template's markup as name(arguments)."""
    from ..sleep.evaluate import xml_call

    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    say = re.split(r"<tool_call>|<function=", text, maxsplit=1)[0]
    calls = []
    for segment in TOOL_CALL.findall(text) or ([text[text.index("<function="):]] if "<function=" in text else []):
        segment = segment.strip()
        try:
            value = json.loads(segment)
            fn = value.get("function", value) if isinstance(value, dict) else {}
            call = {"name": fn.get("name"), "arguments": fn.get("arguments") or {}} if fn.get("name") else None
        except ValueError:
            call = xml_call(segment, tools)
        if call:
            calls.append(call)
        else:  # cut off mid-call: what it was writing, without the markup
            say += "\n" + re.sub(r"</?(?:tool_call|function|parameter)[^>]*>", " ", segment)
    return readable(say, calls)


def cloud_answer(store, context, tools, lesson, step=""):
    """The cloud model's next action at the scene's step: {"say", "tool_calls"}.
    step: the kind of action due (walk.due), named in the question when known."""
    listed = "\n".join(f"- {t['function']['name']}: {json.dumps(t['function'].get('parameters') or {})}"
                       for t in tools if t.get("function")) or "(none)"
    reply = cloud.complete(store, with_user(as_text(context), ASK.format(lesson=lesson, tools=listed, due=DUE.format(step=step) if step else "")),
                           purpose="sfd", max_tokens=CLOUD_TOKENS)
    act = parsed(reply.text)
    calls = ([{"type": "function", "function": {"name": act["tool"], "arguments": json.dumps(act.get("arguments") or {})}}]
             if act.get("tool") else [])
    return {"say": str(act.get("say") or ""), "tool_calls": calls}


def handoff(nll, entropy):
    """The first k where the smoothed NLL or entropy stays under its bar for
    SUSTAIN tokens; len when it never does."""
    def smooth(xs):
        return [sum(xs[max(0, i - WINDOW + 1): i + 1]) / (i - max(0, i - WINDOW + 1) + 1) for i in range(len(xs))]

    a, h = smooth(nll), smooth(entropy)
    ready = [x < NLL or y < ENTROPY for x, y in zip(a, h, strict=True)]
    for t in range(len(ready) - SUSTAIN + 1):
        if all(ready[t: t + SUSTAIN]):
            return t
    return len(ready)


async def hybrid(reader, messages, tools, answer):
    """(the hybrid draft, the share of the cloud answer kept): the cloud
    answer's tokens as the local model would write them, scored by it, cut at
    the hand-off and written on by it. vLLM only (/tokenize, prompt_logprobs).
    None when there is nothing to hand off, or when the local model is
    confident from the first token (none of the cloud answer would be kept)."""
    base = reader.url.removesuffix("/v1")
    post = reader.client.post

    async def tokens(chat, generation):
        r = await post(f"{base}/tokenize", json={"model": reader.model, "messages": chat, "tools": tools or None,
                                                  "add_generation_prompt": generation})
        r.raise_for_status()
        return r.json()["tokens"]

    async def text_of(ids):
        r = await post(f"{base}/detokenize", json={"model": reader.model, "tokens": ids})
        r.raise_for_status()
        return r.json()["prompt"]

    assistant = {"role": "assistant", "content": answer["say"]} | (
        {"tool_calls": [dict(c, id=f"call_{i}") for i, c in enumerate(answer["tool_calls"])]}
        if answer["tool_calls"] else {})
    prompt = await tokens(messages, True)
    full = await tokens(messages + [assistant], False)
    common = next((i for i, (a, b) in enumerate(zip(prompt, full, strict=False)) if a != b), min(len(prompt), len(full)))
    head, ids = prompt[:common], full[common:]
    for _ in range(3):  # the end of the turn the template closes it with
        if ids and SPECIAL.match((await text_of(ids[-1:])).strip() or "<|x|>"):
            ids = ids[:-1]
    if not ids:
        return None
    r = await post(f"{reader.url}/completions", json={"model": reader.model, "prompt": head + ids, "max_tokens": 1,
                                                       "prompt_logprobs": 20, "temperature": 0})
    r.raise_for_status()
    scored = (r.json()["choices"][0].get("prompt_logprobs") or [])[len(head):]
    nll, entropy = [], []
    for token, dist in zip(ids, scored, strict=False):
        dist = dist or {}
        mine = dist.get(str(token)) or dist.get(token) or {}
        nll.append(-float(mine.get("logprob", -20.0)))
        ps = [math.exp(float(v["logprob"])) for v in dist.values()]
        z = sum(ps) or 1.0
        entropy.append(-sum(p / z * math.log(p / z) for p in ps if p > 0))
    if len(nll) < len(ids):
        return None
    k = handoff(nll, entropy)
    if k == len(ids):  # never confident: the cloud answer is the draft, nothing written on
        return readable(answer["say"], answer["tool_calls"]), 1.0
    if k == 0:  # confident from the start: nothing of the cloud answer would be kept
        return None
    r = await post(f"{reader.url}/completions", json={"model": reader.model, "prompt": head + ids[:k],
                                                       "max_tokens": CONTINUE_TOKENS, "temperature": 0.7})
    r.raise_for_status()
    draft = (await text_of(ids[:k]) if k else "") + r.json()["choices"][0].get("text", "")
    return drafted(draft, tools), k / len(ids)


def _strip_reference(note: str) -> str:
    marker = "\n\nA reference response for this situation, written by a stronger model:\n"
    idx = (note or "").find(marker)
    return note[:idx] if idx >= 0 else (note or "")


def apply_cloud_answer(row, answer, intended=None):
    """Attach a cloud teacher's direct reference answer onto `row` without local rewrite."""
    from .walk import is_the_step

    text = readable(answer.get("say"), answer.get("tool_calls"))
    if not text:
        return False
    row["sfd"] = {"version": "cloud", "text": text}
    if intended is not None:
        normalized = {
            "content": answer.get("say") or "",
            "tool_calls": [
                {"name": name, "arguments": args}
                for name, args in calls_of(answer.get("tool_calls"))
            ],
        }
        if not is_the_step(normalized, intended):
            row["sfd"]["dropped"] = "not at the step"
            return False
    row["teacher_note"] = _strip_reference(row.get("teacher_note") or "") + REFERENCE.format(answer=text)
    return True


async def attach(store, reader, row, lesson, state):
    """Add the cloud teacher's direct reference to a kept agent scene's teacher
    note (skipping local-model rewrite so concrete paths/commands aren't
    degraded). state: this practice's {"on": bool}, set off once the cloud is
    unavailable. Returns whether the scene got one."""
    from .frame import at_step
    from .walk import due

    if not state.get("on"):
        return False
    context = at_step(row)
    tools = row.get("tools") or []
    scene = row.get("scene") or {}
    right_steps = scene.get("right_steps") or []
    intended = right_steps[-1] if right_steps else None
    step_due = due(intended) if intended is not None else str(scene.get("right_action") or "").strip()
    try:
        answer = await asyncio.to_thread(cloud_answer, store, context, tools, lesson, step_due)
    except cloud.Unavailable as exc:
        logger.info("sfd_off %s", exc.reason)
        state["on"] = False
        return False
    except Exception as exc:  # noqa: BLE001 - the scene keeps its plain note
        logger.warning("sfd_cloud_failed %s: %s", row.get("id"), exc)
        return False
    if not (answer["say"] or answer["tool_calls"]):
        return False
    return apply_cloud_answer(row, answer, intended=intended)
