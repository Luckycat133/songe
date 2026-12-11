"""The user's choices about lessons: which are off, and their own wording.

A lesson is a cluster of signals that teach the same thing (practice.store.
clusters for Deep Dream; a prompt lesson's signals for Quick Dream). The
user can

- turn one off: none of its signals is practised, trained or put in the
  prompt, in this Dream and every later one (automatic ones too), until it is
  turned on again. Unlike quick.remove, nothing is forgotten: on again, it
  takes part as before;
- write its wording: the edited text is the user's own words from then on,
  for the prompt and for practice (and the teacher's note written from it).
  Practice already written from the old wording is dropped, so it is written
  again; its short label derives from the full text without cutting
  specifics out (quick.shorten drops ", including …" qualifiers, which were
  sometimes the whole rule).

State per learner (store scoped to the model), key "lesson_choices":
{"off": [signal ids], "edits": {signal id: text}, "edited_at": {signal id:
t}, "rewrite": [signal ids whose scenes wait to be written again]}. An edit
or off applies to the whole lesson (the cluster), later joiners included
(grouped). Edits hold at most quick.LESSON_CHARS characters, what a prompt
lesson holds. Choices are kept by
signal id: re-reading a session keeps a signal's id when it finds the same
moment again, so a choice outlives a re-read.
"""

from .quick import LESSON_CHARS
from .reading import store as reading
from .reading.rules import SENTENCES

KEY = "lesson_choices"
LABEL = 160  # characters of a label before it is cut at a sentence or word (a full rule usually fits)
TEXT = LESSON_CHARS  # an edited lesson: what a prompt lesson may hold (quick.LESSON_CHARS)
UNDERWAY = {"running", "ready", "interrupted"}  # a Deep Dream night not done


def choices(store):
    saved = store.get(KEY) or {}
    return {"off": list(saved.get("off") or []), "edits": dict(saved.get("edits") or {}),
            "edited_at": dict(saved.get("edited_at") or {}), "rewrite": list(saved.get("rewrite") or [])}


def off_ids(store):
    return set(choices(store)["off"])


def label(text):
    """A short label for the full lesson: the whole text when it is short, else
    its first sentence when that is short, else cut at a word with an ellipsis.
    Never a part of a sentence passed off as a whole one."""
    text = " ".join(str(text).split())
    if len(text) <= LABEL:
        return text
    first = SENTENCES.split(text)[0]
    if len(first) <= LABEL:
        return first
    return text[:LABEL].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"


def grouped(store, signals, have=None):
    """[(cluster, off)]: `signals` clustered on their read wording (practice.
    clusters, as quick.admitted groups them for the prompt), then the user's
    choices applied to each whole cluster. Its newest edit is every member's
    wording, so a correction that joins the lesson later takes it too; it is
    off when any member is, so a new correction does not bring it back.
    Clustering on the edited text instead split a lesson from new corrections
    in its old wording, and the prompt and Deep Dream disagreed on it."""
    from .practice.store import clusters

    saved = choices(store)
    edits, at, off = saved["edits"], saved["edited_at"], set(saved["off"])
    out = []
    for group in clusters(signals, have):
        mine = [s["id"] for s in group if s["id"] in edits]
        if mine:
            text = edits[max(mine, key=lambda i: at.get(i, 0))]
            group = [s | {"lesson": text, "short": label(text), "edited": True, "lesson_read": s.get("lesson")}
                     for s in group]
        out.append((group, any(s["id"] in off for s in group)))
    return out


def lesson_groups(store, have=None, *, trained=False):
    """[(cluster, off)] of every lesson the user can see and choose: those a
    Deep Dream would practise (not trained by an adopted version yet), then
    any other lesson the user turned off (a prompt lesson whose signals a
    Deep Dream does not practise), so an off lesson can always be turned on
    again where it was turned off. trained: also the lessons an adopted
    version already learned (what another model can import, inherit.py)."""
    from .practice import store as practice

    trained = set() if trained else (
        set(store.get("trained_signals") or []) | set(store.get("absorbed_signals") or []))
    groups = grouped(store, [s for s in practice.lesson_pool(store) if s["id"] not in trained], have)
    listed = {s["id"] for group, _ in groups for s in group}
    off = off_ids(store)
    # Imported lessons kept through `songe forget` (inherit.py) are listed
    # too, on or off: practice cannot be built without their conversations.
    rest = [s for s in reading.signals(store)
            if (s["id"] in off or s.get("forgotten")) and s["id"] not in listed and s.get("lesson")]
    return groups + grouped(store, rest, have)


SOURCES = 6  # corrections shown per lesson, newest first
CONVERSATION = 60  # characters of a conversation's name (its first request)
SAID = 90  # characters of the user's own words
CHECKPOINT = "<conversation-checkpoint>"  # how a compacted session restarts
USER_KINDS = {"correction", "retry", "approval"}
TEST_WORDS = ("FAILED", "AssertionError", "assert ", "pytest", "failed,", "Error: expected")


def clip(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0].rstrip(" ,;:") + "…"


_FIRST = {}  # (store root, session) -> its first request, as clipped


def first_request(store, db, session, exchange_ids):
    """A conversation's name: its earliest request's first user message. After
    a compaction the request at a correction opens with the summary
    (CHECKPOINT); the session's earliest exchanges still hold the task."""
    from .parts import request_of
    from .reading.rules import summary_context, user_text
    from .reading.timeline import text
    from .steps import CONTINUED

    key = (str(store.root), session)
    if key not in _FIRST:
        name = ""
        for eid in exchange_ids[:20]:
            messages = (request_of(db, eid) or {}).get("messages") or []
            for m in messages:
                if m.get("role") != "user":
                    continue
                raw = text(m.get("content"))
                if summary_context(raw):
                    continue
                said = user_text(raw)
                if said and not said.startswith((CHECKPOINT, *CONTINUED)):
                    name = clip(said, CONVERSATION)
                    break
            if name:
                break
        _FIRST[key] = name
    return _FIRST[key]


def kind_of(signal):
    """What a correction was: the user's own words ("said"), or, for what the
    work itself showed, a short label the page words (never the raw output)."""
    if signal.get("type") in USER_KINDS and signal.get("source") == "user":
        return "said"
    if signal.get("type") == "outcome":
        return "outcome"
    said = str(signal.get("text") or "")
    return "test" if any(w in said for w in TEST_WORDS) else "tool"


def sources(store, group, *, linked=None):
    """Where a lesson comes from, newest first, at most SOURCES:
    [{conversation, at, said, kind}]: the conversation named by its first
    request, when the correction was made, and the user's own words (empty
    for a failing test or a tool error: the page says which)."""
    from .reading.timeline import sessions

    def step(s):
        return min((int(v) for v in (s.get("exchanges") or {}).values()), default=0)

    ordered = sorted(group, key=lambda s: (step(s), s.get("revision") or 0), reverse=True)[:SOURCES]
    out = []
    with store.connect() as db:
        if linked is None:
            linked = sessions(db)
        for s in ordered:
            ids = linked.get(s.get("session")) or []
            at_id = step(s) or (ids[-1] if ids else 0)
            row = db.execute("SELECT created FROM exchanges WHERE id=?", (at_id,)).fetchone() if at_id else None
            kind = kind_of(s)
            out.append({
                "conversation": first_request(store, db, s.get("session"), ids) if ids else "",
                "at": row[0] if row else None,
                "said": clip(s.get("text"), SAID) if kind == "said" else "",
                "kind": kind,
            })
    return out


def deep_lessons(store):
    """What a Deep Dream would practise and train, for the Dream panel and the
    lesson list, off ones included and marked, the user's wording applied.
    {"lessons": [{id, text, label, corrections, conversations, off, edited,
    scenes, sources, from, already, check}], "on": n, "unread": conversations not
    read yet,
    "importable": inherit.offer}."""
    have = kept_scenes(store)
    from . import inherit

    known = inherit.already_known(store)
    checked = inherit.checks(store)
    from .reading.timeline import sessions

    groups = lesson_groups(store, have)
    with store.connect() as db:
        linked = sessions(db) if groups else {}
    lessons = []
    for group, off in groups:
        already = all(s["id"] in known for s in group)
        lessons.append(entry(store, group, off, have, linked=linked) | {"already": already,
                                                         "check": already and check_of(checked, group) or None})
    lessons.sort(key=lambda lesson: (lesson["off"] or lesson["forgotten"], lesson["already"], -lesson["corrections"]))
    unread = len(reading.pending(store))
    on = [lesson for lesson in lessons if not (lesson["off"] or lesson["forgotten"] or lesson["already"])]
    return {"lessons": lessons, "on": len(on), "unread": unread, "importable": inherit.offer(store)}


def check_of(checked, group):
    """The "already does this" check behind a lesson (inherit.check_imported):
    {scenes, already, examples}, the evidence the panel shows on a click."""
    ids = {s["id"] for s in group}
    found = next((c for c in checked.values() if c.get("verdict") == "already" and ids & set(c.get("signals") or [])),
                 None)
    return found and {k: found.get(k) for k in ("scenes", "already", "examples")} | {
        "examples": list(found.get("examples") or [])}


def kept_scenes(store):
    """{signal id: kept practice scenes} of this learner."""
    with store.connect() as db:
        return dict(db.execute(
            "SELECT signal_id, COUNT(*) FROM practice WHERE model_id=? AND kept=1 GROUP BY signal_id",
            (store.model_id,),
        ).fetchall())


def entry(store, group, off, have, *, linked=None):
    """One lesson of the panel: a cluster with the user's choices applied.
    `from`: the model it was imported from (inherit.py), else None."""
    first = group[0]
    inherited = next((s["inherited_from"] for s in group if s.get("inherited_from")), None)
    return {
        "id": first["id"],
        "text": first["lesson"],
        "label": label(first["lesson"]),
        "corrections": len(group),
        "conversations": len({s.get("session") for s in group}),
        "off": off,
        "edited": any(s.get("edited") for s in group),
        "scenes": sum(have.get(s["id"], 0) for s in group),
        "sources": sources(store, group, linked=linked),
        "from": inherited and model_label(inherited),
        # Kept through `songe forget`: its conversations are gone, so it
        # cannot be practised (only a preference can still go in the prompt).
        "forgotten": all(s.get("forgotten") for s in group),
    }


def model_label(model):
    """A model's name as `songe models` shows it."""
    from .models.library import model_name

    return model_name(model) if model else "your earlier model"


def members(store, lesson_id):
    """Every signal id of the lesson `lesson_id` names: a prompt lesson's id
    (quick), or a signal id of a listed lesson (its whole cluster)."""
    from . import quick

    for lesson in quick.active(store):
        if lesson["id"] == lesson_id:
            return list(lesson["signals"])
    for group, _ in lesson_groups(store):
        ids = [s["id"] for s in group]
        if lesson_id in ids:
            return ids
    if any(s["id"] == lesson_id for s in reading.signals(store)):
        return [lesson_id]
    raise ValueError("Unknown lesson")


def set_off(store, lesson_id, off):
    """Turn a lesson off (or on again). Off, it also leaves the prompt now
    (not as removed: on again, a later Quick Dream can put it back).
    Returns how many signals it covers."""
    from . import quick

    ids = members(store, lesson_id)
    current = choices(store)
    kept = set(current["off"])
    kept = kept | set(ids) if off else kept - set(ids)
    store.set(KEY, current | {"off": sorted(kept)})
    if off:
        quick.drop_signals(store, ids)
    return len(ids)


def underway(store):
    """A Deep Dream night of this model not done: training on its scenes."""
    return any(n.get("status") in UNDERWAY for n in store.nights())


def edit(store, lesson_id, text):
    """The user's wording for a lesson: used by the prompt and by practice from
    now on. Its practice scenes are written again from it: dropped now, or,
    while a Deep Dream of this model is training on them (or paused partway),
    once it is done (flush_rewrites), so the scenes and held-out set do not
    change under it. Returns the label."""
    import time

    from . import quick

    text = " ".join(str(text or "").split())
    if not text:
        raise ValueError("text: the lesson's wording")
    if len(text) > TEXT:
        raise ValueError(f"text: at most {TEXT} characters (what a lesson in the prompt holds)")
    ids = members(store, lesson_id)
    current = choices(store)
    now = time.time()
    store.set(KEY, current | {"edits": current["edits"] | {i: text for i in ids},
                              "edited_at": current["edited_at"] | {i: now for i in ids},
                              "rewrite": sorted(set(current["rewrite"]) | set(ids))})
    flush_rewrites(store)
    quick.reword(store, ids, text)
    return label(text)


def flush_rewrites(store):
    """Drop the scenes of reworded lessons, so they are written again from the
    user's words, once no Deep Dream of this model is under way. Returns how
    many scenes went."""
    current = choices(store)
    ids = current["rewrite"]
    if not ids or underway(store):
        return 0
    with store.connect() as db:
        gone = db.execute(
            f"DELETE FROM practice WHERE model_id=? AND signal_id IN ({','.join('?' * len(ids))})",
            (store.model_id, *ids),
        ).rowcount
    store.set(KEY, current | {"rewrite": []})
    return gone
