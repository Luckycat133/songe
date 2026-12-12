"""A stopped rewind is resumable work, not an active Dream."""

import json
import time
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from songe import schedule
from songe.models import registry
from songe.platform import Power
from songe.proxy import create_app
from songe.sleep import calibration_state


@pytest.fixture
def interrupted_rewind(config, store, monkeypatch):
    config.learning = "dreams"
    config.calibration_available = True
    registry.migrate(config, store)
    registry.observe(config, store, "other")
    registry.support(store, "other", "trainable")
    # Bind this fixture learner to local weights, as an initialized model is.
    with store.connect() as db:
        row = json.loads(db.execute("SELECT config FROM models WHERE id='other'").fetchone()[0])
        row["model"] = config.model
        db.execute("UPDATE models SET config=? WHERE id='other'", (json.dumps(row),))
    scheduler = schedule.ModelScheduler(config, store, SimpleNamespace())
    learner = store.scoped("other")
    selected = scheduler.config_for("other")
    record = {
        "expected": learner.get("current"),
        "configuration": schedule.training_fingerprint(selected),
        "generation": learner.get("candidate_generation"),
        "base_fingerprint": schedule.base_fingerprint(selected),
        "environment": learner.get("environment_fingerprint"),
        "reason": "Waiting for memory: intact training samples deferred",
        "selected_revisions": {"practice:fixture": 1},
    }
    night = learner.night(None, status="interrupted", phase="rewind", record=record)
    monkeypatch.setattr(scheduler, "missing_packages", lambda model: None)
    monkeypatch.setattr(scheduler, "slow_kernels", lambda model: None)
    monkeypatch.setattr(calibration_state, "needs_growth", lambda config, store: False)
    probes = schedule.Probes(
        available=True, thermal=0, total_gb=64, free_gb=60, power=Power(ac=True)
    )
    monkeypatch.setattr(schedule, "probe", lambda platform: probes)
    scheduler.read_now = AsyncMock(side_effect=AssertionError("retry must not reread"))
    return scheduler, store, learner, night


@pytest.mark.parametrize("request_left", [None, "other"])
async def test_deep_rearms_an_interrupted_rewind_without_recreating_it(
    interrupted_rewind, request_left
):
    scheduler, store, learner, _ = interrupted_rewind
    store.set("requested_model", request_left)
    store.set("requested_sleep", False)
    before = deepcopy(learner.nights())
    assert schedule.resumable(before[0], learner, scheduler.config_for("other"))

    reply = await scheduler.dream("other")

    assert reply["started"] is True
    assert store.get("requested_model") == "other"
    assert store.get("requested_sleep") is True
    assert learner.nights() == before
    scheduler.read_now.assert_not_awaited()


async def test_interrupted_rewind_waits_for_the_normal_preflight(
    interrupted_rewind, monkeypatch
):
    scheduler, store, learner, _ = interrupted_rewind
    learner.set(
        "dream_stopped",
        {"kind": "deep", "at": time.time(), "reason": "training"},
    )
    learner.set(
        "memory_wait",
        {"at": time.time(), "try": 1, "tries": 3, "retry_after": 60},
    )
    before = deepcopy(learner.nights())
    probes = schedule.Probes(
        available=True, thermal=0, total_gb=64, free_gb=1,
        pressure="critical", power=Power(ac=True),
    )
    monkeypatch.setattr(schedule, "probe", lambda platform: probes)

    reply = await scheduler.dream("other")

    assert reply["started"] is False
    assert "memory" in reply["message"]
    assert "already running" not in reply["message"]
    assert store.get("requested_sleep") is not True
    assert store.get("requested_model") is None
    assert learner.get("dream_stopped") is not None
    assert learner.get("memory_wait") is not None
    assert learner.nights() == before
    scheduler.read_now.assert_not_awaited()


@pytest.mark.parametrize("phase", ["select", "score"])
async def test_interrupted_select_and_score_phases_can_also_be_retried(
    interrupted_rewind, phase
):
    scheduler, store, learner, night = interrupted_rewind
    learner.night(night, status="interrupted", phase=phase)
    learner.set(
        "dream_stopped",
        {"kind": "deep", "at": time.time(), "reason": "training"},
    )
    learner.set(
        "memory_wait",
        {"at": time.time(), "try": 1, "tries": 3, "retry_after": 60},
    )

    reply = await scheduler.dream("other")

    assert reply["started"] is True
    assert reply["message"] == "Deep Dream retry requested · continuing the saved Night"
    assert store.get("requested_model") == "other"
    assert store.get("requested_sleep") is True
    assert learner.get("dream_stopped") is None
    assert learner.get("memory_wait") is None
    scheduler.read_now.assert_not_awaited()


async def test_interrupted_retry_clears_the_stale_stopped_note(
    interrupted_rewind, monkeypatch
):
    """A press re-arming a stopped rewind clears the stale stopped note and any
    leftover memory wait instead of carrying them into the retry."""
    scheduler, store, learner, _ = interrupted_rewind
    learner.set(
        "dream_stopped",
        {"kind": "deep", "at": time.time(), "reason": "training"},
    )
    learner.set(
        "memory_wait",
        {"at": time.time(), "try": 1, "tries": 3, "retry_after": 60},
    )
    before = deepcopy(learner.nights())

    reply = await scheduler.dream("other")

    assert reply["started"] is True
    assert reply["message"] == "Deep Dream retry requested · continuing the saved Night"
    assert store.get("requested_model") == "other"
    assert store.get("requested_sleep") is True
    assert learner.get("dream_stopped") is None
    assert learner.get("memory_wait") is None
    assert learner.get("dream_memory_waits") is None
    assert learner.nights() == before
    scheduler.read_now.assert_not_awaited()


async def test_changed_interrupted_rewind_is_not_replaced(interrupted_rewind):
    scheduler, store, learner, night = interrupted_rewind
    record = learner.nights()[0]["record"] | {"configuration": "different-settings"}
    learner.night(night, record=record)
    before = deepcopy(learner.nights())

    reply = await scheduler.dream("other")

    assert reply["started"] is False
    assert "no longer matches" in reply["message"]
    assert store.get("requested_sleep") is not True
    assert learner.nights() == before
    scheduler.read_now.assert_not_awaited()


async def test_deep_control_rearms_the_same_interrupted_rewind(interrupted_rewind):
    scheduler, store, learner, _ = interrupted_rewind
    before = deepcopy(learner.nights())
    app = create_app(scheduler.installation_config, store, scheduler=scheduler)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://localhost"
    ) as client:
        response = await client.post("/api/control", json={
            "action": "dream", "kind": "deep", "model": "other"})

    assert response.status_code == 200
    assert response.json()["started"] is True
    assert store.get("requested_sleep") is True
    assert store.get("requested_model") == "other"
    assert learner.nights() == before
    scheduler.read_now.assert_not_awaited()
