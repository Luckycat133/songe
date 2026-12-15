"""A repeated Dream with fully practised scenes finishes without a worker."""

import time
from types import SimpleNamespace

import pytest

from songe.models import registry
from songe.practice.pool import practice_steps, untrained
from songe.schedule import ModelScheduler
from songe.steps import revision_id
from tests.test_dreams_cycle import add_practice


@pytest.mark.parametrize("growth", [False, True])
async def test_repeat_dream_finishes_before_calibration_with_no_untrained_scenes(
    config, store, monkeypatch, growth,
):
    config.learning = "dreams"
    config.calibration_available = True
    config.min_train = config.min_heldout = config.min_new = 1
    registry.migrate(config, store)
    model = registry.entries(store)[0]["id"]
    registry.support(store, model, "trainable")
    registry.set_auto_dream(store, model, False)
    learner = store.scoped(model)
    add_practice(learner, 10)
    kept = practice_steps(learner)
    assert kept
    learner.set("learning_mode", "dreams")
    learner.set("practice_revisions", {s["id"]: revision_id(s) for s in kept})
    learner.night(None, status="accepted", record={"iterations": 40})
    assert untrained(learner) == []
    store.set("requested_model", model)
    store.set("requested_sleep", True)  # Re-armed after calibration completes.
    scheduler = ModelScheduler(config, store, SimpleNamespace())
    scheduler.last_traffic = time.monotonic() - 100
    scheduler.verdicts_rechecked = True

    async def no_background_work(*args, **kwargs):
        return 0

    for name in ("sync_served_contexts", "tidy_recordings", "review_replies",
                 "read_sessions", "discover_models"):
        monkeypatch.setattr(scheduler, name, no_background_work)
    monkeypatch.setattr("songe.sleep.calibration_state.needs_growth", lambda *a: growth)

    async def must_not_select_or_park():
        pytest.fail("An empty repeat Night reached calibration/model selection")

    monkeypatch.setattr(scheduler, "next_model", must_not_select_or_park)
    await scheduler.tick()

    assert store.get("requested_sleep") is False
    assert store.get("requested_model") is None
    assert learner.get("dream_stopped")["reason"] == "nothing_new"
    from songe.status import practice_wait
    from songe.wording import NOTHING_NEW_TONIGHT

    assert practice_wait(config, store, registry.summaries(config, store)) == NOTHING_NEW_TONIGHT
    assert scheduler.process is None
    assert len(learner.nights()) == 1
    assert untrained(learner) == []  # Never force retraining to make it finish.

    # Fresh practice, a requested rebuild, or a Night still under way must not
    # be mistaken for a completed repeat, even with the same trained pool.
    revisions = learner.get("practice_revisions")
    learner.set("practice_revisions", {})
    assert not scheduler.repeat_has_no_work(model)
    learner.set("practice_revisions", revisions)
    learner.set("deep_rebuild_requested", True)
    assert not scheduler.repeat_has_no_work(model)
    learner.set("deep_rebuild_requested", False)
    learner.night(None, status="interrupted", record={})
    assert not scheduler.repeat_has_no_work(model)


async def test_a_press_that_ends_elsewhere_still_respects_a_recent_cancel(config, store, monkeypatch):
    """A press for a model with nothing to start ends with its note; another
    model then starts only as it would unpressed, and an unpressed Deep Dream
    waits a full quiet period after a Cancel (deep_quiet), not just after the
    agent's last request."""
    config.learning = "dreams"
    config.calibration_available = True
    registry.migrate(config, store)
    registry.observe(config, store, "pressed")
    registry.observe(config, store, "other")
    registry.support(store, "other", "trainable")
    store.set("requested_model", "pressed")
    store.set("requested_sleep", True)
    scheduler = ModelScheduler(config, store, SimpleNamespace())
    now = time.monotonic()
    scheduler.last_traffic = now - config.deep_quiet_seconds - 100
    scheduler.deep_cancelled_at = now  # The user just cancelled a Dream.
    scheduler.verdicts_rechecked = True

    async def no_background_work(*args, **kwargs):
        return 0

    for name in ("sync_served_contexts", "tidy_recordings", "review_replies",
                 "read_sessions", "discover_models"):
        monkeypatch.setattr(scheduler, name, no_background_work)

    async def other():
        return "other"

    monkeypatch.setattr(scheduler, "next_model", other)
    await scheduler.tick()

    assert store.get("requested_sleep") is False  # The press ended here...
    assert store.scoped("pressed").get("dream_stopped")
    # ...and "other" did not start straight after the Cancel.
    assert scheduler.reason == "Waiting for a long quiet period"
    assert scheduler.process is None


async def test_a_press_after_a_turned_down_dream_with_nothing_new_ends_before_measuring(
    config, store, monkeypatch,
):
    """Live (Qwen3.8-27B, quick eval): Dream 1 was rejected; Dream 2 was
    pressed, read one conversation that gave no new scene, measured memory
    for 36 minutes and stopped "before training · Deep Dream · getting ready
    to train". The turned-down scenes alone wait (untrained), so the press
    ends with its note right after reading, before measuring parks the
    server, and the note says why."""
    from songe.practice.pool import keep_for_retry

    config.learning = "dreams"
    config.calibration_available = True
    config.min_train = config.min_heldout = config.min_new = 1
    registry.migrate(config, store)
    model = registry.entries(store)[0]["id"]
    registry.support(store, model, "trainable")
    registry.set_auto_dream(store, model, False)
    learner = store.scoped(model)
    add_practice(learner, 10)
    kept = practice_steps(learner)
    learner.set("learning_mode", "dreams")
    keep_for_retry(learner, {s["id"]: revision_id(s) for s in kept})
    learner.night(None, status="rejected", record={"iterations": 4})
    assert untrained(learner) == []  # turned-down scenes alone wait
    store.set("requested_model", model)
    store.set("requested_sleep", True)
    scheduler = ModelScheduler(config, store, SimpleNamespace())
    scheduler.last_traffic = time.monotonic() - 100
    scheduler.verdicts_rechecked = True

    async def no_background_work(*args, **kwargs):
        return 0

    for name in ("sync_served_contexts", "tidy_recordings", "review_replies",
                 "read_sessions", "discover_models"):
        monkeypatch.setattr(scheduler, name, no_background_work)
    monkeypatch.setattr("songe.sleep.calibration_state.needs_growth", lambda *a: True)

    async def must_not_measure():
        pytest.fail("A press with nothing new to train reached measuring")

    monkeypatch.setattr(scheduler, "next_model", must_not_measure)
    await scheduler.tick()

    assert store.get("requested_sleep") is False
    stopped = learner.get("dream_stopped")
    assert stopped["reason"] == "turned_down"
    assert "getting ready" not in stopped.get("detail", "")
    from songe.status import practice_wait
    from songe.wording import NOTHING_NEW_SINCE_TURNED_DOWN

    assert practice_wait(config, store, registry.summaries(config, store)) == NOTHING_NEW_SINCE_TURNED_DOWN
    assert scheduler.process is None

    # A new scene after the rejection is work: the turned-down ones train
    # again with it.
    add_practice(learner, 1, start=10)
    assert untrained(learner)
    assert not scheduler.repeat_has_no_work(model)


async def test_a_press_that_ends_elsewhere_never_names_its_own_next_step(config, store, monkeypatch):
    """The note of a press that ended because nothing could start was worded
    while the request was still named, so it read as the pressed Dream's
    next step ("stopped before training · Deep Dream · getting ready to
    train"). It says what is missing instead."""
    config.learning = "dreams"
    config.calibration_available = True
    config.min_train = config.min_heldout = config.min_new = 1
    registry.migrate(config, store)
    model = registry.entries(store)[0]["id"]
    registry.support(store, model, "trainable")
    learner = store.scoped(model)
    add_practice(learner, 10)
    learner.set("learning_mode", "dreams")
    kept = practice_steps(learner)
    learner.set("practice_revisions", {s["id"]: revision_id(s) for s in kept})
    from songe.practice import pool

    monkeypatch.setattr(pool, "heldout_units", lambda scoped: 5)  # it can be checked
    monkeypatch.setattr("songe.sleep.calibration_state.needs_growth", lambda *a: False)  # measured
    learner.record("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}, {"choices": []})
    store.set("requested_model", model)
    store.set("requested_sleep", True)
    scheduler = ModelScheduler(config, store, SimpleNamespace())

    assert scheduler.end_press_elsewhere(None)
    stopped = learner.get("dream_stopped")
    assert stopped["reason"] == "training"
    assert "Deep Dream ·" not in stopped["detail"]
    assert "getting ready" not in stopped["detail"]
