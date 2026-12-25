"""Write practice scenes for a learner's signals, check them, and keep them.

Each signal with a lesson gets `practice_per_signal` scenes, written by the
learner's own loaded model (sampled, so variants differ) in idle gaps, the
same way reading runs. A scene is framed on the logged request at the
signal's responsible step: its real system prompt and tool schemas, with the
working directory moved to a sibling folder. A plain chat (a request with no
tools) gets new conversations instead: each opens with a message of the same
kind as the one the user sent there. Scenes are stored with their
check results; only kept ones are trained on. A signal that is replaced (its
session was read again) takes its scenes with it.
"""

import asyncio
import json
import logging
import re
import time

from ..reading import timeline
from ..reading.client import Stopped
from ..reading.views import shorten_paths
from ..redact import redact_secrets_value
from . import prompts as P
from .checks import check
from .frame import build_path, build_scene, frame_from_request, walked
from .walk import walk

logger = logging.getLogger(__name__)

# A scene that fails (the model server reloading after calibration, a
# timeout) is tried again after these waits, then skipped; this many failed
# scenes in a row stop the run.
RETRY_WAITS = (10, 30)
FAILED_IN_A_ROW = 3
TOOLS_SHOWN = 24  # tools a scene writer is shown, at most
AT_ONCE = 8  # scenes of one plain-chat lesson answered at the same time


class PracticeFailed(RuntimeError):
    """Practice writing stopped after repeated failures."""

# Signals that teach something. Approvals confirm work; successes are the
# drift set (never trained on).
LESSON_TYPES = ("correction", "retry", "tool_error", "failed_result", "outcome")


def clusters(signals, have=None):
    """Signals that teach the same thing, as lists (the one practised first).

    A rule the user stated groups only with the same sentence of theirs;
    other lessons group by word overlap, as Quick Dream's candidates do. The
    signal practised for a cluster is the one that already has the most
    scenes (so a newer look-alike does not start over), else the newest."""
    from ..quick import SimilarityIndex, normal
    from ..reading.rules import stated_sentence

    have = have or {}
    groups = []
    by_rule_norm = {}
    non_rule_idx = SimilarityIndex()
    for s in sorted(signals, key=lambda s: s.get("revision") or 0, reverse=True):
        rule = stated_sentence(s) if s.get("from") == "rules" and s.get("source") == "user" else None
        text = rule or s["lesson"].strip()
        if rule:
            home = by_rule_norm.get(normal(rule))
        else:
            home = non_rule_idx.first_match(text)
        if home:
            home["members"].append(s)
        else:
            group = {"text": text, "rule": bool(rule), "members": [s]}
            groups.append(group)
            if rule:
                by_rule_norm.setdefault(normal(text), group)
            else:
                non_rule_idx.add(text, group)
    out = []
    for g in groups:
        first = max(g["members"], key=lambda s: (have.get(s["id"], 0), s.get("revision") or 0))
        out.append([first] + [s for s in g["members"] if s is not first])
    return out


def lesson_pool(store):
    """The signals Deep Dream may practise, as read: those of LESSON_TYPES
    with the evidence a note needs, and no others (quick.admitted, one bar
    for both). A lesson that does not fit the prompt (one kind of task) is
    practised all the same."""
    from ..quick import admitted, evidenced
    from ..reading.store import signals

    allowed = {i for cluster in admitted(store, fits=evidenced) for i in cluster["signals"]}
    return [
        s for s in signals(store, types=LESSON_TYPES)
        if s.get("lesson") and s.get("exchanges") and s["id"] in allowed
    ]


def lesson_signals(store, *, with_off=False):
    """The signals Deep Dream practises (lesson_pool) with the user's choices
    (lessons.grouped): a lesson's wording is the user's when they edited it,
    and a lesson the user turned off is left out (with_off: kept)."""
    from .. import inherit, lessons

    # An imported lesson this model already follows (inherit.check_imported)
    # is not practised either, while it is only the other model's.
    known = inherit.already_known(store)
    return [s for group, off in lessons.grouped(store, lesson_pool(store))
            if (with_off or not off) and not all(m["id"] in known for m in group) for s in group]


def cluster_of(store):
    """{signal id: ids of every signal in its cluster}: training one
    cluster's scenes covers all of them (quick.absorb, trained bookkeeping)."""
    out = {}
    for group in clusters(lesson_signals(store)):
        ids = [s["id"] for s in group]
        for i in ids:
            out[i] = ids
    return out


def wanted(store, per_signal):
    """[(signal, variants still to write)] for this learner, oldest first:
    one set of scenes per cluster of signals that teach the same thing (live:
    six identical corrections wrote up to 18 scenes on one rule)."""
    with store.connect() as db:
        have = {}
        for signal_id, n in db.execute(
            "SELECT signal_id, COUNT(*) FROM practice WHERE model_id=? GROUP BY signal_id",
            (store.model_id,),
        ):
            have[signal_id] = n
    out = []
    for group in clusters(lesson_signals(store), have):
        s = group[0]
        written = max(have.get(m["id"], 0) for m in group)
        missing = [v for v in range(1, per_signal + 1) if v > written]
        if missing:
            out.append((s, missing))
    # The user's own rules first: a capped Dream must not leave them out.
    out.sort(key=lambda pair: pair[0].get("from") != "rules")
    return out


def practice(store, *, kept=None):
    with store.connect() as db:
        rows = db.execute(
            "SELECT payload FROM practice WHERE model_id=?"
            + ("" if kept is None else " AND kept=?")
            + " ORDER BY created",
            (store.model_id,) if kept is None else (store.model_id, int(kept)),
        ).fetchall()
    return [json.loads(r[0]) for r in rows]


def counts(store):
    with store.connect() as db:
        rows = db.execute(
            "SELECT kept, \"drop\", COUNT(*) FROM practice WHERE model_id=? GROUP BY kept, \"drop\"",
            (store.model_id,),
        ).fetchall()
        # Kept scenes with a cloud model's reference in the teacher's note
        # (practice/sfd), by version; a reference not added, by why.
        sfd = dict(db.execute(
            "SELECT COALESCE(json_extract(payload,'$.sfd.dropped'), json_extract(payload,'$.sfd.version')),"
            " COUNT(*) FROM practice"
            " WHERE model_id=? AND kept=1 AND json_extract(payload,'$.sfd.version') IS NOT NULL"
            " GROUP BY 1",
            (store.model_id,),
        ).fetchall())
    written = sum(n for _, _, n in rows)
    kept = sum(n for k, _, n in rows if k)
    dropped_by = {d: n for k, d, n in rows if not k and d}
    return {"written": written, "kept": kept, "dropped": written - kept, "dropped_by": dropped_by,
            "sfd": sum(n for k, n in sfd.items() if k in ("handoff", "rewrite")), "sfd_by": sfd}


def save(store, row):
    # A key or password from the conversation a scene was framed on (its
    # system prompt, the message it copies the kind of) is never trained on.
    row = redact_secrets_value(row)
    with store.connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO practice(id,model_id,signal_id,payload,kept,\"drop\",created) VALUES (?,?,?,?,?,?,?)",
            (
                row["id"],
                store.model_id,
                row["signal_id"],
                json.dumps(row, ensure_ascii=False),
                int(row["drop"] is None),
                row["drop"],
                time.time(),
            ),
        )
    if row["drop"] is None:
        from .pool import release_only_lesson

        release_only_lesson(store, row["signal_id"])


def source(store, signal):
    """The logged request at the earliest responsible step, and the session's
    timeline (for the copy check)."""
    step = min(int(n) for n in signal["exchanges"])
    exchange = signal["exchanges"][str(step)]
    from ..parts import request_of

    with store.connect() as db:
        request = request_of(db, exchange)
        ids = timeline.sessions(db).get(signal["session"], [])
        rows = timeline.load(db, ids) if ids else []
    return request, timeline.build(rows)


def project_name(scene):
    if not isinstance(scene, dict):
        return "project"
    name = re.sub(r"[^a-z0-9-]+", "-", str(scene.get("project") or "").lower()).strip("-")
    return name[:40] or "project"


async def write_one(store, reader, signal, variant, request, items, lessons, workdir):
    # Stable across runs (str hash() is salted per process).
    topic = P.TOPICS[(int(signal["id"][:8], 16) + variant) % len(P.TOPICS)]
    # Every tool the agent has: a mail agent's scenes call its mail tools
    # (persona run: 19 of 21 scenes called read or shell, which it lacks).
    tools = (request.get("tools") or [])[:TOOLS_SHOWN]
    prompt = P.DREAM.format(
        lesson=signal["lesson"],
        instance=timeline.clip(shorten_paths(signal.get("instance") or "", workdir), 600),
        distance=P.DISTANCE.get(signal.get("generality"), P.DISTANCE["kind"]).format(topic=topic),
        variant=variant,
        tools=P.tools_section(request.get("tools"), tools),
        examples=json.dumps(P.TEMPLATE),
    )
    scene = await reader.ask(prompt, P.scene_schema(request.get("tools"), tools), "dream", temperature=0.8, max_tokens=4000)
    if not isinstance(scene, dict):
        scene = {"error": "malformed scene"}
    row = {
        "id": f"{signal['id']}#v{variant}",
        "signal_id": signal["id"],
        "signal": {k: signal.get(k) for k in ("type", "source", "lesson", "generality", "session", "from")},
        "variant": variant,
        "topic": topic if signal.get("generality") == "always" else None,
        "scene": scene,
        "teacher_note": P.teacher_note(signal),
    }
    if "error" in scene:
        row["problems"] = [scene["error"]]
    else:
        frame = frame_from_request(request, project_name(scene))
        if frame["tools"] and scene.get("right_steps"):
            # The teacher walks the scene to the step its lesson is about;
            # its steps on the way are context for that step (practice/walk).
            messages, problems, ws = build_scene(scene, frame)
            later, actions, end = (
                await walk(reader, scene, P.teacher_note(signal), frame, messages, ws)
                if not problems else ([], [], "not built")
            )
            row.update(messages=messages, tools=frame["tools"], problems=problems, final_files=ws.files,
                       walk={"end": end, "actions": actions}, **walked(later))
        else:
            messages, problems, files, later = build_path(scene, frame)
            row.update(messages=messages, tools=frame["tools"], problems=problems, final_files=files,
                       **walked(later))
    row["checks"], row["drop"], row["why"] = await check(row, signal, items, reader, lessons)
    return row


def asked(request):
    """The user's last message in a logged request: what they asked for
    right before the answer their feedback is about."""
    from ..steps import CONTINUED

    raw_messages = request.get("messages") if isinstance(request, dict) else None
    for message in reversed(raw_messages) if isinstance(raw_messages, list) else []:
        if not isinstance(message, dict):
            continue
        said = timeline.text(message.get("content")).strip()
        if message.get("role") == "user" and said and not said.startswith(CONTINUED):
            return said
    return ""


LIKE_BATCH = 12


def answered(store, signal):
    """The answer the user's feedback was about: the logged response at the
    earliest responsible step ("" when it is gone or has no text)."""
    from ..parts import request_of

    step = min(int(n) for n in signal["exchanges"])
    with store.connect() as db:
        row = request_of(db, signal["exchanges"][str(step)], "*")
    try:
        response = json.loads((row or {}).get("response") or "null")
    except (TypeError, ValueError):
        return ""
    message = timeline.response_message(response) or {}
    if not isinstance(message, dict):
        message = {}
    return timeline.text(message.get("content")).strip()


async def like_messages(reader, request, count, answer=""):
    """`count` new user messages of the same kind as the one a plain chat's
    lesson came from, asked for twelve at a time (fewer when the model wrote
    fewer). With the answer the feedback was about, the writer sees it too."""
    seen, messages = set(), []
    for _ in range(-(-count // LIKE_BATCH) + 1):
        n = min(LIKE_BATCH, count - len(messages))
        if n <= 0:
            break
        said = timeline.clip(asked(request), 1200)
        prompt = (
            P.LIKE_ANSWER.format(asked=said, answer=answer[:1200], count=n)
            if answer
            else P.LIKE.format(asked=said, count=n)
        )
        if messages:
            # A second call with the same words would get the first call's
            # answer back (the reader caches by question): it is told what
            # is written already.
            prompt = prompt.replace(
                "\n\nAnswer with JSON only",
                "\n\nAlready written, write different ones:\n"
                + "\n".join(f"- {m}" for m in messages)
                + "\n\nAnswer with JSON only",
            )
        got = await reader.ask(
            prompt, P.LIKE_SCHEMA, "dream", temperature=0.8, max_tokens=300 + 150 * n
        )
        raw_messages = got.get("messages") if isinstance(got, dict) else None
        for text in raw_messages if isinstance(raw_messages, list) else []:
            text = text.strip() if isinstance(text, str) else ""
            if text and text.lower() not in seen:
                seen.add(text.lower())
                messages.append(text)
    return messages[:count]


async def write_like(store, reader, signal, variant, request, items, lessons, text):
    """One scene of a plain chat: a new conversation that opens with `text`,
    under the logged system prompt if there was one. An empty text (the
    model wrote fewer messages than asked) is a scene that did not build."""
    row = {
        "id": f"{signal['id']}#v{variant}",
        "signal_id": signal["id"],
        "signal": {k: signal.get(k) for k in ("type", "source", "lesson", "generality", "session", "from")},
        "variant": variant,
        "topic": None,
        "scene": {"request": text} if text else {"error": "no message written"},
        "teacher_note": P.teacher_note(signal),
    }
    if text:
        frame = frame_from_request(request, "chat")
        system = [{"role": "system", "content": frame["system"]}] if frame["system"] else []
        row.update(
            messages=system + [{"role": "user", "content": text}],
            tools=[],
            problems=[],
            final_files={},
        )
    else:
        row["problems"] = [row["scene"]["error"]]
    row["checks"], row["drop"], row["why"] = await check(
        row, signal, items, reader, lessons, plain=True
    )
    return row


async def scene_row(store, reader, signal, v, request, items, lessons, workdir, text):
    """One scene with its retries, as (row, None); (None, the last error)
    after the last retry; or (Stopped, None), returned and not raised so the
    scenes answered beside it are still saved. `text` is the new message of a
    plain chat's scene, None for a scene with tools."""
    for wait in (*RETRY_WAITS, None):
        try:
            if text is not None:
                return await write_like(store, reader, signal, v, request, items, lessons, text), None
            return await write_one(store, reader, signal, v, request, items, lessons, workdir), None
        except Stopped as stop:
            return stop, None
        except Exception as exc:
            logger.warning("practice_scene_failed %s#v%s: %s: %s", signal["id"], v, type(exc).__name__, exc)
            if wait is None:
                return None, exc
            await asyncio.sleep(wait)


async def write(store, reader, per_signal, *, limit=None):
    """Write missing scenes until done or the user returns. Returns how many
    scenes were written (kept or not)."""
    from .. import lessons
    from ..reading.extract import workdir_of
    from ..reading.store import signals
    from . import sfd

    # Scenes of a lesson the user reworded during a Deep Dream go now.
    await asyncio.to_thread(lessons.flush_rewrites, store)
    # Cloud learning on: kept agent scenes get a reference answer in the
    # teacher's note (practice/sfd); off for the rest once the cloud is not
    # available (budget spent, key refused).
    cloud_state = {"on": await asyncio.to_thread(sfd.enabled, store)}
    todo = await asyncio.to_thread(wanted, store, per_signal)
    lessons = [(s["session"], s["lesson"]) for s in await asyncio.to_thread(signals, store) if s.get("lesson")]
    done = 0
    failed, last = 0, None
    for signal, variants in todo[:limit] if limit else todo:
        request, items = await asyncio.to_thread(source, store, signal)
        if not request:
            continue
        workdir = workdir_of([(None, request, None, None)])
        # A plain chat (no tools): every missing scene is a new message of the
        # kind the user sent, all written in one answer.
        plain = not request.get("tools") and bool(asked(request))
        texts = None
        if plain:
            for wait in (*RETRY_WAITS, None):
                try:
                    texts = await like_messages(
                        reader, request, len(variants),
                        await asyncio.to_thread(answered, store, signal),
                    )
                    break
                except Stopped:
                    return done
                except Exception as exc:
                    logger.warning("practice_scene_failed %s: %s: %s", signal["id"], type(exc).__name__, exc)
                    last = exc
                    if wait is None:
                        break
                    await asyncio.sleep(wait)
            if texts is None:
                failed += 1
                if failed >= FAILED_IN_A_ROW:
                    raise PracticeFailed(f"{type(last).__name__}: {last}") from last
                continue

        # A plain chat's scenes do not share a workspace: AT_ONCE of them are
        # answered at the same time. Scenes with tools stay one at a time.
        step = AT_ONCE if plain else 1
        for start in range(0, len(variants), step):
            got = await asyncio.gather(
                *(
                    scene_row(
                        store, reader, signal, v, request, items, lessons, workdir,
                        (texts[variants.index(v)] if variants.index(v) < len(texts) else "") if plain else None,
                    )
                    for v in variants[start : start + step]
                )
            )
            stopped = False
            for row, error in got:
                if isinstance(row, Stopped):
                    stopped = True
                elif row is None:
                    failed += 1
                    last = error
                else:
                    failed = 0
                    if (cloud_state["on"] and row.get("drop") is None and row.get("tools")
                            and (row.get("scene") or {}).get("right_steps")):
                        await sfd.attach(store, reader, row, signal["lesson"], cloud_state)
                    await asyncio.to_thread(save, store, row)
                    done += 1
            if stopped:
                return done
            if failed >= FAILED_IN_A_ROW:
                raise PracticeFailed(f"{type(last).__name__}: {last}") from last
    return done
