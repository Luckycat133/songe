"""A learner's only lesson trains even when the one-in-five share would hold
it out; with another lesson to train on, the share holds as before."""

from songe.practice import pool
from songe.practice.store import save


def lesson(i, hashed_out):
    """A signal id the one-in-five share holds out (or not)."""
    while pool.held_out(f"sig{i}") != hashed_out:
        i += 1
    return f"sig{i}", i + 1


def scene(store, signal, n):
    save(store, {"id": f"{signal}#v{n}", "signal_id": signal, "tools": [], "teacher_note": "note",
                 "messages": [{"role": "user", "content": f"scene {n}"}], "drop": None})


def test_the_only_lesson_trains_and_a_later_one_is_held_out(store):
    only, i = lesson(0, True)
    for n in range(1, 13):
        scene(store, only, n)
    # Held out whole it left nothing to train (live: 12 kept, 0 to train).
    assert pool.held_out(only)
    assert len(pool.practice_steps(store)) == 12
    assert pool.practice_steps(store, split="held_out") == []
    # A second lesson in the held-out share: there is one to train now, so it tests.
    later, _ = lesson(i, True)
    scene(store, later, 1)
    assert store.get(pool.RELEASED) == [only]
    assert {s["signal_id"] for s in pool.practice_steps(store, split="held_out")} >= {later}
    assert later not in {s["signal_id"] for s in pool.practice_steps(store)}


def test_a_lesson_is_not_released_when_another_trains(store):
    trains, i = lesson(0, False)
    scene(store, trains, 1)
    out, _ = lesson(i, True)
    scene(store, out, 1)
    assert store.get(pool.RELEASED) is None
    assert [s["signal_id"] for s in pool.practice_steps(store)] == [trains]


def test_an_imported_only_lesson_trains_on_the_new_model(store):
    from songe import inherit
    from tests.test_inherit import NEW, OLD
    from tests.test_quick import add_signal

    old, new = store.scoped(OLD), store.scoped(NEW)
    only, _ = lesson(0, True)
    add_signal(old, only, "Indent Python with four spaces, never tabs.", exchanges={"1": 1}, session="s1")
    for n in range(1, 4):
        scene(old, only, n)
    assert len(pool.practice_steps(old)) == 3
    assert inherit.import_lessons(new)["lessons"] == 1
    assert len(pool.practice_steps(new)) == 3 and new.get(pool.RELEASED) == [only]


def test_a_released_lesson_keeps_scenes_out_for_its_note_and_never_trains_them(store):
    from songe import quick

    only, _ = lesson(0, True)
    for n in range(1, 7):
        scene(store, only, n)
    store.set(quick.KEY, {"version": 1, "updated_at": None, "removed": [], "lessons": [
        {"id": "l1", "text": "Use uv.", "signals": [only]}]})
    assert pool.ensure_note_heldout(store) == 3
    held = {s["id"] for s in pool.practice_steps(store, split="held_out")}
    train = {s["id"] for s in pool.practice_steps(store)}
    assert len(held) == 3 and len(train) == 3 and not held & train
