import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from songe.memory import MemoryPressure
from songe.platform import Memory
from songe.schedule import ModelScheduler, Scheduler


def _make_scheduler(**overrides):
    sched = Scheduler.__new__(Scheduler)
    sched.stopping = False
    sched.runner = None
    sched.state = "sleeping"
    sched.cancelled_at = "2026-12-26T00:00:00Z"
    sched.interrupted_by = "user"
    sched.reason = None
    sched.process = SimpleNamespace(returncode=0, wait=AsyncMock(return_value=0))
    sched.worker_err = MagicMock()
    sched.caffeinate = MagicMock()
    sched.guard_stop = asyncio.Event()
    sched.guard_task = None
    sched.memory_stop_sample = None
    sched.memory_nights_before = 0
    sched.exporting = False
    sched.calibrating = False
    sched.root = MagicMock()
    sched.config = SimpleNamespace(
        model_key=None,
        idle_history_limit=10,
        calibrated_step_seconds=1.0,
        calibrated_score_seconds=1.0,
        slice_default_seconds=1.0,
        slice_max_seconds=60.0,
        idle_default_seconds=0.0,
        idle_min_seconds=0.0,
        idle_tail_min=1,
        idle_survival_probability=0.5,
    )
    sched.in_flight = {}
    sched.traffic_revision = 1
    sched.last_traffic = 0.0
    sched.returning = False
    sched.store = SimpleNamespace(
        get=lambda key, default=None: default,
        set=MagicMock(),
        event=MagicMock(),
        nights=lambda: [],
        slices=lambda: [],
        night=MagicMock(),
        slice=MagicMock(),
    )
    sched.upstream = SimpleNamespace(
        close=AsyncMock(),
        park=AsyncMock(),
    )
    sched.lease = MagicMock()
    sched.wake = AsyncMock()
    sched.restore = AsyncMock()
    sched.note_progress = MagicMock()
    for key, value in overrides.items():
        setattr(sched, key, value)
    return sched


@pytest.mark.asyncio
async def test_model_scheduler_close_drains_tasks_before_upstream_close():
    order = []
    sched = ModelScheduler.__new__(ModelScheduler)
    sched.stopping = False
    sched.runner = None
    sched.wake = AsyncMock(side_effect=lambda: order.append("wake"))
    sched.lease = MagicMock()
    sched.lease.close = MagicMock(side_effect=lambda: order.append("lease.close"))

    async def _close_upstream():
        order.append("upstream.close")

    sched.upstream = SimpleNamespace(close=AsyncMock(side_effect=_close_upstream))

    async def _bg():
        await asyncio.sleep(10)

    dream_task = asyncio.create_task(_bg())
    reading_task = asyncio.create_task(_bg())
    review_task = asyncio.create_task(_bg())
    release_task = asyncio.create_task(_bg())

    sched.dream_task = dream_task
    sched.reading_task = reading_task
    sched.review_task = review_task
    sched.release_tasks = {"m1": release_task}
    sched.pressing = {"m1": True}
    sched.press_loads = {"m1": 1}

    await sched.close()

    assert order.index("upstream.close") > order.index("wake")
    assert dream_task.done() and sched.dream_task is None
    assert reading_task.done() and sched.reading_task is None
    assert review_task.done() and sched.review_task is None
    assert release_task.done() and sched.release_tasks == {}
    sched.upstream.close.assert_awaited_once()
    sched.lease.close.assert_called_once()


@pytest.mark.asyncio
async def test_finish_restore_exception_cleans_up_state():
    sched = _make_scheduler(restore=AsyncMock(side_effect=RuntimeError("restore boom")))
    worker_err = sched.worker_err
    caffeinate = sched.caffeinate

    with pytest.raises(RuntimeError, match="restore boom"):
        await sched.finish()

    worker_err.close.assert_called_once()
    caffeinate.close.assert_called_once()
    assert sched.worker_err is None
    assert sched.caffeinate is None
    assert sched.state == "awake"
    assert sched.cancelled_at is None
    assert sched.interrupted_by is None


@pytest.mark.asyncio
async def test_finish_restore_cancelled_cleans_up_state():
    async def _cancel_restore():
        raise asyncio.CancelledError()

    sched = _make_scheduler(restore=AsyncMock(side_effect=_cancel_restore))
    worker_err = sched.worker_err
    caffeinate = sched.caffeinate

    with pytest.raises(asyncio.CancelledError):
        await sched.finish()

    worker_err.close.assert_called_once()
    caffeinate.close.assert_called_once()
    assert sched.worker_err is None
    assert sched.caffeinate is None
    assert sched.state == "awake"
    assert sched.cancelled_at is None
    assert sched.interrupted_by is None


@pytest.mark.asyncio
async def test_finish_cancelled_during_guard_task_preserves_interruption():
    guard_started = asyncio.Event()
    release_guard = asyncio.Event()

    async def _guard():
        guard_started.set()
        await release_guard.wait()

    guard_task = asyncio.create_task(_guard())
    sched = _make_scheduler(
        process=SimpleNamespace(returncode=None, wait=AsyncMock(return_value=None)),
        guard_task=guard_task,
        cancelled_at="2026-12-26T00:00:00Z",
        interrupted_by="user",
    )
    worker_err = sched.worker_err
    caffeinate = sched.caffeinate

    finish_task = asyncio.create_task(sched.finish())
    await guard_started.wait()
    finish_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await finish_task

    assert sched.process is not None
    assert sched.cancelled_at == "2026-12-26T00:00:00Z"
    assert sched.interrupted_by == "user"
    assert sched.state == "sleeping"
    worker_err.close.assert_called_once()
    caffeinate.close.assert_called_once()
    assert sched.worker_err is None
    assert sched.caffeinate is None

    release_guard.set()
    with pytest.raises(asyncio.CancelledError):
        await guard_task
    sched.process = SimpleNamespace(returncode=None, wait=AsyncMock(return_value=None))
    sched.guard_task = None
    await sched.finish()

    assert sched.store.event.call_count == 2
    assert all(call == (("stop", "paused · user"), {}) for call in sched.store.event.call_args_list)
    assert sched.process is None
    assert sched.cancelled_at is None
    assert sched.interrupted_by is None
    assert sched.state == "awake"


@pytest.mark.asyncio
async def test_accept_skips_load_after_park_when_traffic_revision_changes():
    sched = _make_scheduler(traffic_revision=1, last_traffic=0.0)
    store_data = {
        "current": "cur1",
        "candidate_generation": "g1",
        "environment_fingerprint": "env1",
        "calibration": {},
        "paused": False,
        "swap_durations": [],
    }
    sched.lock = asyncio.Lock()
    sched.store = SimpleNamespace(
        get=lambda key, default=None: store_data.get(key, default),
        set=lambda key, val: store_data.__setitem__(key, val),
        event=MagicMock(),
        night=MagicMock(),
        traffic_times=lambda limit: [],
    )

    async def _park(on_snapshot=None):
        if on_snapshot:
            on_snapshot(["m0"])
        sched.traffic_revision += 1

    sched.upstream = SimpleNamespace(
        close=AsyncMock(),
        park=AsyncMock(side_effect=_park),
    )

    calls = 0

    async def _install(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise MemoryPressure(Memory(total=1, available=0, pressure="critical"))
        return True

    record = {
        "generation": "g1",
        "configuration": "cfg1",
        "base_fingerprint": "base1",
        "environment": "env1",
        "watermark": 1,
        "candidate": {"id": "cand1"},
        "expected": "cur1",
    }
    night = {"id": "n1", "record": record}

    with (
        patch("songe.sleep.swap.install", side_effect=_install),
        patch("songe.sleep.swap.collect", new_callable=AsyncMock),
        patch("songe.schedule.training_fingerprint", return_value="cfg1"),
        patch("songe.schedule.base_fingerprint", return_value="base1"),
    ):
        await sched.accept(night)

    assert calls == 1
    sched.restore.assert_awaited_once()
