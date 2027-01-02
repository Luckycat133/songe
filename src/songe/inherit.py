"""Import Previous Lessons: what the user's other models learned, for this one.

A lesson is text about the user, their tools and their wishes, so it holds
for any model; trained weights do not (an adapter fits one base). When the
user switches models, the new one starts with no lessons. The Deep Dream
panel then offers the lessons of the user's other models (offer), and on
the user's press copies them to this model (import_lessons). Never on its
own: importing is the user's choice, for pressed and automatic Dreams alike.

What is offered: every lesson another model has (practised or already
trained into it), grouped by that model, newest model first. Left out: a
preference the user removed (on that model or this one), and a lesson this
model already has (the same moment, or the same lesson worded alike). A
lesson found on several models is offered once, from the newest. One the
user turned off there is offered too, and comes over off.

What importing copies, per lesson: its signals (marked `inherited_from`),
the user's wording and off choice, which notes reading found to be one wish
(reading.store.SAME), and its practice scenes (kept and dropped, so they are
not written again; the scene is only the situation, the new model still
writes its own answers when it trains), with which of them are held out.
Never versions or adapters. After importing, a lesson belongs to this model
like its own: listed in the panel, edited or turned off there.
"""

import json
import time

from . import lessons, quick
from .practice.pool import EXTRA_HELD_OUT, EXTRA_HELD_OUT_SCENES, release_only_lesson
from .reading import store as reading

FROM = "inherited_from"
HISTORY = "imported_lessons"  # per learner: [{at, from, lessons, signals}]


def sources(store):
    """The other models with lessons, as scoped stores, newest first (by
    their latest signal)."""
    with store.connect() as db:
        rows = db.execute(
            "SELECT model_id, MAX(rowid) FROM signals WHERE model_id!=? AND retired_at IS NULL"
            " AND json_extract(payload,'$.lesson') IS NOT NULL GROUP BY model_id ORDER BY MAX(rowid) DESC",
            (store.model_id,),
        ).fetchall()
    primary = store.get("primary_model")
    return [store.scoped(model_id or primary) for model_id, _ in rows]


def key_of(source):
    """The model a source store stands for (its models id)."""
    return source.model_key or source.model_id or ""


def importable(store):
    """[(source store, [(cluster, off)])]: what this model can import, by
    model (see the module docstring)."""
    with store.connect() as db:
        taken_ids = {r[0] for r in db.execute("SELECT id FROM signals WHERE model_id=?", (store.model_id,))}
    mine = reading.signals(store)
    edits = lessons.choices(store)["edits"]
    taken = [s["lesson"] for s in mine if s.get("lesson")] + list(edits.values())
    others = sources(store)
    # Removed on any model, never offered: not from another model either.
    gone = list(quick.state(store)["removed"]) + [r for source in others for r in quick.state(source)["removed"]]
    out, offered = [], []  # offered: [ids, texts, [cluster, off]]
    taken_idx = quick.SimilarityIndex()
    for other in taken + gone:
        taken_idx.add(other, True)
    offered_by_id = {}
    offered_idx = quick.SimilarityIndex()
    for source in others:
        found = []
        for group, off in lessons.lesson_groups(source, lessons.kept_scenes(source), trained=True):
            ids = {s["id"] for s in group}
            texts = {s["lesson"] for s in group} | {s.get("lesson_read") or s["lesson"] for s in group}
            if ids & taken_ids or any(taken_idx.any_match(t) for t in texts):
                continue
            best = None
            for sid in ids:
                hit = offered_by_id.get(sid)
                if hit is not None and (best is None or hit[0] < best[0]):
                    best = hit
            for t in texts:
                hit = offered_idx.first_match(t)
                if hit is not None and (best is None or hit[0] < best[0]):
                    best = hit
            same = best[1] if best is not None else None
            if same:
                # Offered once, from the newest model; turned off on any, it comes over off.
                same[2][1] = same[2][1] or off
                continue
            entry = [group, off]
            pos = len(offered)
            record = [ids, texts, entry]
            offered.append(record)
            for sid in ids:
                offered_by_id.setdefault(sid, (pos, record))
            for t in texts:
                offered_idx.add(t, (pos, record))
            found.append(entry)
        if found:
            out.append((source, found))
    return [(source, [tuple(entry) for entry in found]) for source, found in out]


_OFFERED = {}  # (root, learner) -> (fingerprint, offer)


def _fingerprint(store):
    """Changes whenever what offer() reads may have: signals, scenes and the
    lesson choices, removals and settings of every model."""
    with store.connect() as db:
        return (
            db.execute("SELECT COUNT(*), MAX(rowid), COUNT(retired_at) FROM signals").fetchone(),
            db.execute("SELECT COUNT(*), MAX(rowid) FROM practice").fetchone(),
            db.execute(
                "SELECT key, value FROM state WHERE key LIKE '%lesson_choices' OR key LIKE '%prompt_lessons'"
                " OR key LIKE '%same_notes' OR key LIKE '%trained_signals' OR key LIKE '%absorbed_signals'"
                " OR key LIKE '%import_dismissed'"
                " OR key='primary_model' ORDER BY key"
            ).fetchall(),
        )


def offer(store):
    """For the Deep Dream panel: {"lessons": n, "models": [{model, name,
    lessons: [panel lesson]}]}, or None when there is nothing to import.
    The dashboard asks often: the answer is kept until signals, scenes or
    choices change."""
    key = (str(store.root), store.model_id)
    fingerprint = _fingerprint(store)
    cached = _OFFERED.get(key)
    if cached and cached[0] == fingerprint:
        return cached[1]
    models = []
    dismissed = set(store.get(DISMISSED) or [])
    found_all = importable(store)
    # Not now: hidden while every lesson offered was offered then.
    if dismissed and all(any(s["id"] in dismissed for s in group) for _, found in found_all for group, _ in found):
        found_all = []
    for source, found in found_all:
        have = lessons.kept_scenes(source)
        listed = [lessons.entry(source, group, off, have) | {"from": lessons.model_label(key_of(source))}
                  for group, off in found]
        listed.sort(key=lambda lesson: (lesson["off"], -lesson["corrections"]))
        models.append({"model": key_of(source), "name": lessons.model_label(key_of(source)), "lessons": listed})
    result = {"lessons": sum(len(m["lessons"]) for m in models), "models": models} if models else None
    _OFFERED[key] = (fingerprint, result)
    return result


def import_lessons(store):
    """Copy every importable lesson to this model (see the module docstring).
    Returns {"lessons": n, "models": [names]}."""
    now = time.time()
    found = importable(store)
    history = list(store.get(HISTORY) or [])
    mine = lessons.choices(store)
    same = dict(store.get(reading.SAME) or {})
    extra = set(store.get(EXTRA_HELD_OUT) or [])
    extra_scenes = set(store.get(EXTRA_HELD_OUT_SCENES) or [])
    total, names = 0, []
    for source, groups in found:
        ids = [s["id"] for group, _ in groups for s in group]
        off = {s["id"] for group, is_off in groups if is_off for s in group}
        marks = "(" + ",".join("?" * len(ids)) + ")"
        theirs = lessons.choices(source)
        with store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute(
                f"SELECT id, session, revision, payload FROM signals WHERE model_id=? AND id IN {marks}",
                (source.model_id, *ids),
            ).fetchall()
            for sid, session, revision, payload in rows:
                payload = json.loads(payload) | {FROM: key_of(source), "imported_at": now}
                db.execute(
                    "INSERT OR IGNORE INTO signals(id,model_id,session,revision,payload) VALUES (?,?,?,?,?)",
                    (sid, store.model_id, session, revision, json.dumps(payload, ensure_ascii=False)),
                )
            scenes = [r[0] for r in db.execute(
                f"SELECT id FROM practice WHERE model_id=? AND signal_id IN {marks}", (source.model_id, *ids))]
            db.execute(
                'INSERT OR IGNORE INTO practice(id,model_id,signal_id,payload,kept,"drop",created)'
                f' SELECT id, ?, signal_id, payload, kept, "drop", created FROM practice WHERE model_id=? AND signal_id IN {marks}',
                (store.model_id, source.model_id, *ids),
            )
        wanted = set(ids)
        mine = {
            "off": sorted(set(mine["off"]) | off),
            "edits": mine["edits"] | {i: t for i, t in theirs["edits"].items() if i in wanted},
            "edited_at": mine["edited_at"] | {i: t for i, t in theirs["edited_at"].items() if i in wanted},
            "rewrite": sorted(set(mine["rewrite"]) | (set(theirs["rewrite"]) & wanted)),
        }
        same |= {k: v for k, v in (source.get(reading.SAME) or {}).items() if k in wanted}
        extra |= set(source.get(EXTRA_HELD_OUT) or []) & wanted
        extra_scenes |= set(source.get(EXTRA_HELD_OUT_SCENES) or []) & set(scenes)
        history.append({"at": now, "from": key_of(source), "lessons": len(groups), "signals": ids})
        total += len(groups)
        names.append(lessons.model_label(key_of(source)))
    if not total:
        return {"lessons": 0, "models": []}
    store.set(lessons.KEY, mine)
    store.set(reading.SAME, same)
    store.set(EXTRA_HELD_OUT, sorted(extra))
    store.set(EXTRA_HELD_OUT_SCENES, sorted(extra_scenes))
    # Copied rows bypass practice.store.save: an imported only lesson trains
    # here too, rather than sit held out whole with nothing to train.
    with store.connect() as db:
        practised = sorted({sig for (sig,) in db.execute(
            "SELECT DISTINCT signal_id FROM practice WHERE model_id=? AND kept=1", (store.model_id,))})
    for sig in practised:
        release_only_lesson(store, sig)
    store.set(HISTORY, history)
    return {"lessons": total, "models": names}


# ---- songe forget: imported lessons stay, turned off ----

# What an imported lesson keeps through `songe forget`: the lesson, never
# what quoted the conversation (the user's words, the evidence, where it was).
KEPT_FIELDS = ("id", "session", "type", "source", "lesson", "short", "generality", "from",
               "turn_kind", "preference", "about", "revision", FROM, "imported_at")


def through_forget(db):
    """Before forget deletes signals: the imported ones, stripped to
    KEPT_FIELDS, as rows to put back (restore_after_forget)."""
    rows = db.execute(
        "SELECT id, model_id, session, revision, payload FROM signals"
        f" WHERE json_extract(payload,'$.{FROM}') IS NOT NULL"
    ).fetchall()
    out = []
    for sid, model_id, session, revision, payload in rows:
        kept = {k: v for k, v in json.loads(payload).items() if k in KEPT_FIELDS} | {"forgotten": True}
        out.append((sid, model_id, session, revision, json.dumps(kept, ensure_ascii=False)))
    return out


def restore_after_forget(db, rows):
    """Put the imported lessons back, each turned off for its model (the
    user turns one on again in the Deep Dream panel). Their practice went
    with the conversations it was built from."""
    by_model = {}
    for row in rows:
        db.execute("INSERT OR REPLACE INTO signals(id,model_id,session,revision,payload) VALUES (?,?,?,?,?)", row)
        by_model.setdefault(row[1], set()).add(row[0])
    for model_id, ids in by_model.items():
        key = f"model:{model_id}:{lessons.KEY}" if model_id else lessons.KEY
        found = db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        saved = json.loads(found[0]) if found else {}
        saved["off"] = sorted(set(saved.get("off") or []) | ids)
        db.execute("INSERT OR REPLACE INTO state VALUES (?,?)", (key, json.dumps(saved)))
    return len(rows)


# ---- Not now: the offer hidden until another model has a new lesson ----

DISMISSED = "import_dismissed"  # per learner: signal ids offered when the user said Not now


def dismiss(store):
    """Hide the offer until it holds a lesson that was not in it now."""
    ids = {s["id"] for _, found in importable(store) for group, _ in found for s in group}
    store.set(DISMISSED, sorted(set(store.get(DISMISSED) or []) | ids))
    return len(ids)


# ---- Already does this: the imported lessons the new model already follows ----

CHECKS = "imported_checks"  # per learner: {lesson id: {verdict, scenes, already, at, signals}}
CHECK_SCENES = 10  # scenes asked per lesson, at most
# A lesson is "already" done when at least this share of its scenes say so,
# and at least MIN_ALREADY of them: 7 of 9 is, 3 of 5 is not, and one scene
# alone never decides (live, Qwen3.8-27B: 2 of 19 scenes the model needed
# were judged "already").
ALREADY_SHARE = 0.7
MIN_ALREADY = 2


def scene_verdict(kept, why):
    """One imported scene asked again of this model (practice.checks.changes):
    "needed" when its note still changes what the model does towards the
    lesson; "already" when the model's answer without the note is the same,
    or the judge finds it follows the lesson as well (never preferring the
    answer with the note); "unknown" otherwise (not at the step, nothing
    shown, the judge torn or finding neither)."""
    if kept:
        return "needed"
    picks = why.get("changes")
    if picks == "same":
        return "already"
    if isinstance(picks, list) and "after" not in picks and any(p in ("before", "both") for p in picks):
        return "already"
    return "unknown"


def lesson_verdict(verdicts):
    """A lesson is "already" done when at least ALREADY_SHARE of the scenes
    asked say so, and at least MIN_ALREADY; otherwise "needed" when a scene
    showed the note helps, else "unknown" (both trained, as any lesson is).
    An unsure scene counts against "already". Every scene had to agree at
    first; the judge often prefers the stored answer when both follow the
    lesson (live: 1 of 8 lessons the model followed was found, 3 of 8 by a
    share)."""
    already = verdicts.count("already")
    if already >= MIN_ALREADY and already >= ALREADY_SHARE * len(verdicts):
        return "already"
    if "needed" in verdicts:
        return "needed"
    return "unknown"


def checks(store):
    return dict(store.get(CHECKS) or {})


def already_known(store):
    """Signal ids of the imported lessons this model already follows. A
    lesson is left out of practice and training only while all its signals
    are here: a correction of this model's own on it joins the lesson and
    brings it back (the model did make that mistake)."""
    return {i for c in checks(store).values() if c.get("verdict") == "already" for i in c.get("signals", [])}


def to_check(store):
    """[(cluster, [scene rows])]: imported lessons, on, not checked yet, with
    scenes from the model they came from (only imported scenes: scenes this
    model writes itself are kept only where the note changes what it does,
    practice.checks.changes, which is this check already)."""
    from .practice import store as practice

    done = checks(store)
    out = []
    for group, off in lessons.grouped(store, practice.lesson_pool(store)):
        if off or not all(s.get(FROM) for s in group) or group[0]["id"] in done:
            continue
        ids = [s["id"] for s in group]
        with store.connect() as db:
            rows = db.execute(
                f"SELECT payload FROM practice WHERE model_id=? AND kept=1 AND signal_id IN ({','.join('?' * len(ids))})"
                " ORDER BY id",
                (store.model_id, *ids),
            ).fetchall()
        scenes = [r for r in (json.loads(p) for (p,) in rows) if r.get("messages") and r.get("teacher_note")]
        if scenes:
            out.append((group, scenes[:CHECK_SCENES]))
    return out


EXAMPLES = 2  # scenes kept per lesson as evidence for the panel
EXAMPLE_CHARS = 300  # of each answer (practice.checks.changes shows as much)


def judged(why):
    """What the judge found, in one word: "same" (the two answers are the
    same), "both" (both follow the lesson), "without" (the answer without
    the lesson follows it better), "with" (the answer with it does) or
    "unsure"."""
    picks = why.get("changes")
    if picks == "same":
        return "same"
    if not isinstance(picks, list):
        return "unsure"
    if "after" in picks and "before" not in picks:
        return "with"
    if "before" in picks and "after" not in picks:
        return "without"
    if picks and all(p == "both" for p in picks):
        return "both"
    return "unsure"


def example(row, verdict, why):
    """One checked scene as evidence: the request it opens with, this model's
    answer without the lesson and with it, and the judge's finding. Practice
    scenes are made up, but they reuse the agent's own prompt and tools, so
    forget deletes these with the scenes (log.Store.forget)."""
    from .reading.timeline import clip

    first = next((m for m in row.get("messages") or [] if m.get("role") == "user"), {})
    return {"scene": row.get("id"), "verdict": verdict, "judged": judged(why),
            "request": clip(str(first.get("content") or ""), 160),
            "without": clip(str(why.get("plain") or ""), EXAMPLE_CHARS),
            "with": clip(str(why.get("taught") or ""), EXAMPLE_CHARS)}


async def check_imported(store, reader, *, on_lesson=None):
    """Ask this model each imported lesson's scenes again, without and with
    the lesson's note, and keep the verdict per lesson (resumable: a lesson
    is saved as soon as it is checked). Returns how many lessons were
    checked."""
    import asyncio

    from .practice.checks import changes

    n = 0
    for group, scenes in await asyncio.to_thread(to_check, store):
        by_id = {s["id"]: s for s in group}
        verdicts, examples = [], []
        for row in scenes:
            signal = by_id.get(row["signal_id"], group[0])
            agent = bool((row.get("scene") or {}).get("right_steps"))
            kept, why, _ = await changes(row, signal, reader, agent=agent)
            verdicts.append(scene_verdict(kept, why))
            examples.append(example(row, verdicts[-1], why))
        verdict = lesson_verdict(verdicts)
        # The evidence the panel shows: scenes that agree with the verdict first.
        examples.sort(key=lambda e: e["verdict"] != ("already" if verdict == "already" else "needed"))
        saved = checks(store) | {group[0]["id"]: {
            "verdict": verdict, "scenes": len(verdicts), "already": verdicts.count("already"),
            "at": time.time(), "signals": [s["id"] for s in group], "examples": examples[:EXAMPLES]}}
        await asyncio.to_thread(store.set, CHECKS, saved)
        n += 1
        if on_lesson:
            on_lesson(n)
    return n
