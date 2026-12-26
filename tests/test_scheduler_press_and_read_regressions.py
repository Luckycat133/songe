import asyncio
from types import SimpleNamespace

import pytest

from songe import schedule as schedule_mod
from songe.models import registry
from songe.schedule import ModelScheduler
from tests.test_reading import record_session, scheduler_for


def _make_model_scheduler(config, store):
    sched = ModelScheduler.__new__(ModelScheduler)
    sched.installation_config = SimpleNamespace(guard_min_interval=0.05)
    sched.config = config
    sched.store = store
    sched.active_model = None
    sched.in_flight = {}
    sched.pressing = set()
    sched.press_loads = {}
    sched.release_tasks = {}
    sched.reading_activity = {}
    sched.unreadable = {}
    sched.upstream = SimpleNamespace()
    return sched


@pytest.mark.asyncio
async def test_release_press_load_sleeps_on_false_and_cleans_task(monkeypatch):
    cfg = SimpleNamespace(guard_min_interval=0.05)
    store = SimpleNamespace()
    sched = _make_model_scheduler(cfg, store)

    sleep_calls = []

    async def fake_sleep(delay):
        sleep_calls.append(delay)

    monkeypatch.setattr(schedule_mod.asyncio, "sleep", fake_sleep)

    unload_calls = 0

    async def fake_unload(version, still=None):
        nonlocal unload_calls
        unload_calls += 1
        return False if unload_calls < 3 else True

    sched.upstream.unload = fake_unload
    model = "model-a"
    sched.press_loads[model] = {"used": False, "version": {"identifier": "m-a"}}

    task = asyncio.create_task(sched.release_press_load(model))
    sched.release_tasks[model] = task
    await task

    assert unload_calls == 3
    assert sleep_calls == [0.05, 0.05]
    assert model not in sched.release_tasks
    assert model not in sched.press_loads


@pytest.mark.asyncio
async def test_read_sessions_yield_check_restores_config_store_and_preserves_other_activity(
    config, store, monkeypatch
):
    config.learning = "dreams"
    registry.migrate(config, store)
    registry.observe(config, store, "learner")
    registry.set_learning(store, "learner", "all")
    record_session(store)

    scheduler, _ = scheduler_for(config, store, monkeypatch, loaded=["learner"])
    orig_config = scheduler.config
    orig_store = scheduler.store
    other_config = SimpleNamespace(name="other-cfg")
    other_store = SimpleNamespace(name="other-store")
    sentinel_activity = {"stage": "read", "other": True}
    scheduler.reading_activity = {"other-model": sentinel_activity}

    probed = []

    async def fake_next_model():
        probed.append(True)
        scheduler.config = other_config
        scheduler.store = other_store
        scheduler.active_model = "other-model"
        return None

    async def fake_write(learner, reader, per_signal):
        return 0

    async def fake_check_imported(learner, reader):
        return None

    from songe import inherit
    from songe.practice import store as practice_store

    monkeypatch.setattr(scheduler, "next_model", fake_next_model)
    monkeypatch.setattr(practice_store, "write", fake_write)
    monkeypatch.setattr(inherit, "check_imported", fake_check_imported)

    done = await scheduler.read_sessions(force=True, practice=True)

    assert done >= 1
    assert probed == [True]
    assert scheduler.active_model is None
    assert scheduler.config is orig_config
    assert scheduler.store is orig_store
    assert scheduler.reading_activity == {"other-model": sentinel_activity}
