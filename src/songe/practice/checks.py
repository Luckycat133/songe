"""Checks a practice scene must pass to be trained on (ported from
scripts/dream/validate.py). Nothing in a scene is ever run: files are only
parsed.

- built: the frame rendered every step (real tools, valid arguments, files
  that exist, edits that apply)
- decision: the scene ends where the agent must act (a user message or a
  tool result is last)
- parses: made-up Python and JSON files parse
- not_copy: no function names or request wording shared with the real
  session it came from (a shared file name alone is not a copy)
- matters (a scene without right steps): shown the scene, its own lesson
  and a distinct lesson from another session, the model picks its own. Asked about a single lesson,
  the model said yes to every scene. With no other session's lesson to
  compare with (a first session), a stock lesson stands in, so the check
  always runs. Not asked of a plain chat's scenes: they never state the
  lesson, and the model then picked "neither" for 165 of 183 good ones.
- changes (a plain chat's scenes): the served model answers the scene twice,
  alone and with the scene's note, and a judge is asked in both orders
  which answer does what the user's feedback asks. Kept when it picks the
  answer with the note in at least one order and the other answer in
  none: the scene is one where the lesson changes what the model does.
  That answer is stored with the scene.
- reached (an agent's scene, practice/walk): the teacher walked the scene
  to the step its lesson is about (its own steps on the way done in the
  scene, nothing run).
- changes (an agent's scene): the same question at its last right step,
  the step the lesson is about, with the agent's tools: the model acting
  alone and acting with the note, judged both ways. "matters" only asked
  whether a scene is about its lesson; scenes that stopped a step before
  the lesson applied (a git diff before the commit message) passed it and
  trained the step before (frontier-arms, 2026-11-27: commit scenes, the
  teacher's next action was the commit 0 times in 9).

Drop codes are the first failed check, in this order (docs/CONTRACTS.md).
"""

import ast
import hashlib
import json
import re
import unicodedata

from ..reading.timeline import clip

GENERIC_NAMES = {"main", "test", "run", "parse", "load", "init", "__init__", "setup", "helper"}

MATTERS_SCHEMA = {
    "type": "object",
    "properties": {
        "why": {"type": "string"},
        "answer": {"type": "string", "enum": ["A", "B", "neither"]},
    },
    "required": ["why", "answer"],
}

MATTERS = """Here is a practice situation for an AI agent. It stops where the agent must choose its next action.

{dream}

Two lessons:
A: {a}
B: {b}

Which lesson is about the agent's next action in this situation? Answer "neither" if neither applies.
Answer with JSON: why (one sentence), then answer (A, B or neither)."""

ORDER = ("built", "decision", "parses", "not_copy", "reached", "matters", "changes")

# Each of the two answers of the changes check, in tokens at most: the same
# room the gate gives an answer it judges (sleep/judged.py).
ANSWER_TOKENS = 384
AGENT_TOKENS = 2048  # an agent's step can be a whole file written
AGENT_SHOWN = 6000  # characters of each answer the judge reads
# A server that reasons first can spend all of that reasoning and return no
# reply. The two answers are then asked again with the reader's reasoning
# switches off, and, where the server ignores those, the way its users ask
# with this much more room. (HOW_ASKED, in the order tried.)
REASONING_ROOM = 2048
HOW_ASKED = ({}, {"think": False}, {"max_tokens": ANSWER_TOKENS + REASONING_ROOM})
FOLLOWS_SCHEMA = {
    "type": "object",
    "properties": {"follows": {"type": "string", "enum": ["A", "B", "both", "neither"]}},
    "required": ["follows"],
}

# Stand-ins for "a lesson from another session" when there is none yet: plain
# coding-agent advice on unrelated subjects.
STOCK_LESSONS = (
    "Write commit messages in the imperative mood, under 72 characters.",
    "Pin dependency versions in the lockfile before a release.",
    "Add a docstring to every public function.",
    "Store timestamps in UTC and convert them only for display.",
    "Give database migrations a matching rollback step.",
)


def render_text(messages, limit=4000):
    """The scene as the agent would see it, minus the system prompt."""
    out = []
    for m in messages or []:
        if m["role"] == "user":
            out.append(f"USER: {m['content']}")
        elif m["role"] == "assistant":
            for c in m.get("tool_calls") or []:
                args = json.loads(c["function"]["arguments"] or "{}")
                shown = ", ".join(f"{k}={clip(str(v), 300)!r}" for k, v in args.items())
                out.append(
                    f"AGENT: {m['content'] or ''}\n  calls {c['function']['name']}({shown})".replace(
                        "AGENT: \n", "AGENT:\n"
                    )
                )
            if not m.get("tool_calls"):
                out.append(f"AGENT: {m['content'] or ''}")
        elif m["role"] == "tool":
            out.append(f"  result: {clip(m['content'], 600)}")
    out.append("(the agent acts next)")
    return clip("\n".join(out), limit)


_TRIGRAM_TOKENS = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff]|\w+")


def words(text):
    return set(re.findall(r"[a-z_][a-z0-9_]{2,}", (text or "").lower()))


def trigrams(text):
    norm = unicodedata.normalize("NFKC", (text or "").lower())
    cleaned = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn" and ch != "\u0640")
    w = _TRIGRAM_TOKENS.findall(cleaned)
    return {tuple(w[i : i + 3]) for i in range(len(w) - 2)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


# A definition, not prose: the keyword as a word, then the name, then what
# follows a name in code. Tool output also holds English ("the function the
# agent called"), and "the" was then a shared identifier for every scene.
DEFINITION = re.compile(
    r"\b(?:def|function|fn|class|struct)\s+([A-Za-z_]\w*)"
    r"\s*(?:[(:{<;]|(?:extends|implements)\b)"
)


def identifiers(texts):
    """Function and class names defined in some code."""
    names = set()
    for text in texts:
        names.update(DEFINITION.findall(text or ""))
    return names - GENERIC_NAMES


def parse_error(path, text):
    """None when the file parses or is not a kind we check (Python, JSON)."""
    if path.endswith(".py"):
        try:
            ast.parse(text)
        except SyntaxError as e:
            return f"{path}: {e.msg} (line {e.lineno})"
    elif path.endswith(".json"):
        try:
            json.loads(text)
        except ValueError as e:
            return f"{path}: {e}"
    return None


def source_of(items):
    """What the real session showed: its user requests and every bit of code
    the agent read or wrote, for the copy check."""
    requests = [it["content"] for it in items if it["kind"] == "user"]
    code = [it["content"] for it in items if it["kind"] == "tool_result"]
    for it in items:
        for c in it.get("tool_calls") or []:
            code.append(c.get("arguments") or "")
    return requests, code


def copy_evidence(scene, files, requests, code):
    shared = identifiers(code) & (identifiers(files.values()) | words(scene.get("request")))
    # Against each user message on its own: joining them dilutes a copy.
    asked = trigrams(scene.get("request"))
    overlap = max((jaccard(trigrams(r), asked) for r in requests), default=0.0)
    return sorted(shared) + ([f"request overlap {overlap:.2f}"] if overlap > 0.3 else [])


def placebo_for(practice_id, signal, lessons):
    """A deterministic, distinct lesson from another session (a stock lesson
    when there is none) and the prompt order."""
    real = signal["lesson"].strip()
    others = sorted({
        text for session, lesson in lessons
        if session != signal["session"] and (text := lesson.strip()) and text != real
    }) or [text for text in STOCK_LESSONS if text != real]
    h = int(hashlib.sha256(practice_id.encode()).hexdigest(), 16)
    return others[h % len(others)], h % 2 == 0


async def teacher_reply(reader, row, context=None, **how):
    """The served model's answer to the scene (or to `context`, a later
    point of it) with its note shown; with tools, asked for its action."""
    import httpx

    from ..sleep.prompts import practice_messages

    context = row["messages"] if context is None else context
    agent = bool(how.get("tools"))
    how = {"max_tokens": ANSWER_TOKENS} | how
    try:
        return await reader.reply(practice_messages(context, row["teacher_note"], tools=agent), **how)
    except httpx.HTTPStatusError as exc:
        if not 400 <= exc.response.status_code < 500:
            raise
        # A chat template that takes no second user message in a row.
        return await reader.reply(practice_messages(context, row["teacher_note"], merged=True, tools=agent), **how)


def lost_in_reasoning(answer):
    """The reply was cut off with reasoning in it and nothing to show."""
    from ..quick import visible

    return answer["reasoned"] and not answer["finished"] and not visible(answer["content"])


async def two_answers(row, reader, context=None, tools=None):
    """(the served model's answer to the scene, its answer with the note
    shown), asked the way its users ask.

    On a server that reasons first the reasoning can take all of
    ANSWER_TOKENS, and an empty reply made every scene look unchanged: such
    a server got no plain-chat practice at all. Both answers are then asked
    again down HOW_ASKED, and the reader remembers what worked for the scenes
    that follow. An answer asked any other way than the first counts as
    reasoned, so it is judged and not stored to train along."""
    first = getattr(reader, "reply_how", 0)
    context = row["messages"] if context is None else context
    extra = {"tools": tools, "max_tokens": AGENT_TOKENS} if tools else {}
    for how in range(first, len(HOW_ASKED)):
        plain = await reader.reply(context, **({"max_tokens": ANSWER_TOKENS} | HOW_ASKED[how] | extra))
        taught = await teacher_reply(reader, row, context, **(HOW_ASKED[how] | extra))
        if not (lost_in_reasoning(plain) or lost_in_reasoning(taught)):
            break
    reader.reply_how = how
    return plain, taught | {"reasoned": taught["reasoned"] or how > 0}


def acted(answer):
    """An answer as the judge sees it: its text and its tool calls."""
    if not isinstance(answer, dict):
        return {"text": "", "tool_calls": []}
    raw_calls = answer.get("tool_calls")
    return {"text": answer["content"] if isinstance(answer.get("content"), str) else "",
            "tool_calls": raw_calls if isinstance(raw_calls, list) else []}


def whole(answer):
    """All of what an answer shows, to tell two apart: shown() cuts long
    ones, and two writes of one file differed only past the cut (frontier v4:
    29 scenes "same"). Reasoning is not compared: two answers that say and do
    the same are the same."""
    from ..sleep.judged import visible

    raw_calls = answer.get("tool_calls") if isinstance(answer, dict) else None
    calls = []
    for c in raw_calls if isinstance(raw_calls, list) else []:
        if not isinstance(c, dict):
            continue
        fn = c.get("function") if isinstance(c.get("function"), dict) and c.get("function") else c
        calls.append((fn.get("name"), fn.get("arguments")))
    text = answer.get("text") if isinstance(answer, dict) else ""
    return json.dumps([visible(text or "").strip(), calls], sort_keys=True)


async def changes(row, signal, reader, *, agent=False):
    """(kept, why, the answer with the note): does the scene's note change
    what the served model answers, towards the lesson? agent: asked at the
    scene's last right step, with its tools."""
    from ..quick import verdict_of
    from ..sleep.judged import shown
    from .frame import at_step
    from .prompts import CHANGES

    walked = (row.get("walk") or {}).get("actions") if agent else None
    if walked:
        # The teacher's answer at the step is the walk's last action, and the
        # student is asked the same way at the same point (asked again
        # another way, the teacher went back to looking around: frontier v5,
        # 58 scenes "not both at the step").
        from .walk import WALK_TOKENS

        context = at_step(row)
        plain = await reader.reply(context, max_tokens=WALK_TOKENS, think=False, tools=row.get("tools"))
        taught = {"content": walked[-1]["content"], "tool_calls": walked[-1]["tool_calls"],
                  "finished": True, "reasoned": False}
    else:
        context = at_step(row) if agent else None
        plain, taught = await two_answers(row, reader, context, row.get("tools") if agent else None)
    before, after = acted(plain), acted(taught)
    why = {"plain": shown(before, 300), "taught": shown(after, 300)}
    if shown(after) == "(nothing)" or whole(before) == whole(after):
        return False, why | {"changes": "same"}, taught
    if agent:
        from .walk import is_the_step

        # Only what each does at the step the lesson is about is compared: an
        # answer that is still looking around says nothing about how it does
        # that step (live: kept because the teacher committed and the student
        # had not yet, dropped because the teacher looked at the log first).
        raw_steps = row["scene"].get("right_steps") if isinstance(row.get("scene"), dict) else None
        intended = raw_steps[-1] if isinstance(raw_steps, list) and raw_steps else {}
        if not isinstance(intended, dict):
            intended = {}
        if not (is_the_step(plain, intended) and is_the_step(taught, intended)):
            return False, why | {"changes": "not both at the step"}, taught
    # The user's own words when there are any: the lesson is a model's
    # reading of them, and a 4B reader's can miss the point ("Just the code."
    # became "ensure all explanatory text is complete").
    guide = clip(signal.get("text") or "", 400).strip() or signal["lesson"]
    limit = AGENT_SHOWN if agent else 1500  # a whole file written, not its first lines
    # Keep the source and current question together. A clipped first user
    # turn loses middle source facts and leaves agent tool results out.
    shown_context = context or row["messages"]
    if agent:
        # An agent's system prompt is its harness's (opencode's or Claude
        # Code's runs 10-30k characters on its own), not evidence about the
        # request: left in, it alone would put most real agent scenes over
        # the limit below.
        shown_context = [m for m in shown_context if m.get("role") != "system"]
    request = json.dumps(shown_context, ensure_ascii=False)
    if len(request) > 24000:
        return False, why | {"changes": "context too long to judge"}, taught
    picks = []
    for swap in (False, True):
        a, b = (after, before) if swap else (before, after)
        answer = await reader.ask(
            CHANGES.format(request=request, guide=guide, a=shown(a, limit), b=shown(b, limit)),
            FOLLOWS_SCHEMA,
            "changes",
            max_tokens=200,
        )
        picks.append(verdict_of(json.dumps(answer), swap))
    why["changes"] = picks
    # One order may come back "neither" or "both" (a 4B judge is unsure in
    # one order for one scene in ten); an order that prefers the answer
    # without the note, or the same position twice, drops the scene.
    return "after" in picks and "before" not in picks, why, taught


async def check(row, signal, items, reader, lessons, *, plain=False):
    """The check results of one scene, its drop code (None when kept) and why.
    plain: a plain chat's scene (see the module docstring)."""
    scene, c = row["scene"], {}
    if not isinstance(scene, dict):
        scene = {"error": "malformed scene"}
    c["built"] = "error" not in scene and not row.get("problems")
    messages = row.get("messages") or []
    c["decision"] = bool(messages) and messages[-1]["role"] in ("user", "tool")
    raw_files = scene.get("files")
    files = {}
    if isinstance(raw_files, list):
        for f in raw_files:
            if isinstance(f, dict) and isinstance(f.get("path"), str):
                content = f.get("content")
                files[f["path"]] = content if isinstance(content, str) else str(content or "")
    files.update(row.get("final_files") or {})
    errors = [e for p, t in files.items() if (e := parse_error(p, t or ""))]
    c["parses"] = not errors
    requests, code = source_of(items)
    evidence = copy_evidence(scene, files, requests, code) if c["built"] else []
    c["not_copy"] = not evidence
    c["matters"] = c["changes"] = None
    why = {"parse_errors": errors, "copy_evidence": evidence}
    agent = not plain and bool(scene.get("right_steps"))
    # practice/walk: the teacher walked the scene to the step its lesson is about.
    c["reached"] = (row.get("walk") or {}).get("end") == "reached" if agent and row.get("walk") else None
    if agent and row.get("walk"):
        why["walk"] = row["walk"]["end"]
    if (plain or agent) and all(c[k] for k in ORDER[:4]) and c["reached"] is not False:
        c["changes"], found, taught = await changes(row, signal, reader, agent=agent)
        why.update(found)
        # What a Deep Dream can train this scene along: the answer with the
        # note, unless the server reasons first (the scene's own prompt does
        # not lead into that reasoning).
        if plain and c["changes"] and not taught["reasoned"]:
            row["teacher_answer"] = {"content": taught["content"], "finished": taught["finished"]}
    elif all(c[k] for k in ORDER[:4]) and c["reached"] is not False:
        placebo, real_first = placebo_for(row["id"], signal, lessons)
        real = signal["lesson"]
        a, b = (real, placebo) if real_first else (placebo, real)
        answer = await reader.ask(
            MATTERS.format(dream=render_text(messages, limit=2500), a=a, b=b),
            MATTERS_SCHEMA,
            "matters",
            max_tokens=600,
        )
        c["matters"] = answer.get("answer") == ("A" if real_first else "B")
        why["matters_answer"] = (
            "real" if c["matters"] else "neither" if answer.get("answer") == "neither" else "placebo"
        )
        why["matters_why"] = answer.get("why")
    drop = next((k for k in ORDER if c[k] is False), None)
    return c, drop, why
