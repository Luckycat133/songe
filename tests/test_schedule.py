from dataclasses import replace
from types import SimpleNamespace

import pytest

from songe import schedule
from songe.schedule import Probes, Scheduler, reason
from songe.sleep.calibrate import derive


def good():
    return Probes(True, 1800, 0, 24, 16, True)


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("thermal", 2, "cool"),
        ("free_gb", 1, "memory"),
        ("pressure", "critical", "memory"),
        ("available", False, "probes"),
    ],
)
def test_hardware_conditions(config, field, value, expected):
    config.calibration_available = True
    config.calibrated_peak_gb = 2
    assert expected in reason(
        config, replace(good(), **{field: value}), enough=True, traffic_idle=1800
    )


def test_keyboard_activity_does_not_block_learning(config):
    # Product rule: learning waits on proxy traffic and memory, not on whether
    # someone is typing elsewhere on the machine.
    config.calibration_available = True
    probes = replace(good(), idle_seconds=1)
    assert (
        reason(config, probes, enough=True, traffic_idle=1800, now=100000)
        == "Will sleep when idle"
    )


def test_all_scheduler_conditions(config):
    config.calibration_available = True
    args = dict(enough=True, traffic_idle=1800, now=100000)
    assert reason(config, good(), **args) == "Will sleep when idle"
    assert reason(config, good(), **(args | {"paused": True})) == "Paused"
    assert "experience" in reason(config, good(), **(args | {"enough": False}))
    assert "traffic" in reason(config, good(), **(args | {"traffic_idle": 1}))
    assert (
        reason(config, good(), **(args | {"last_completed": 99000}))
        == "Will sleep when idle"
    )


def test_traffic_signals_child_without_wait(config, store, monkeypatch):
    from songe import schedule

    monkeypatch.setattr(
        schedule, "interrupt_group", lambda child: child.send_signal("interrupt group")
    )

    class Child:
        returncode = None
        signals = []

        def send_signal(self, s):
            self.signals.append(s)

    s = Scheduler(config, store, None)
    s.process = Child()
    s.traffic()
    assert len(s.process.signals) == 1
    s.traffic()
    assert len(s.process.signals) == 1


@pytest.mark.parametrize("failure", ["timeout", "exit", "missing"])
def test_a_probe_command_that_fails_is_a_failed_probe(failure):
    """macOS reads memory through vm_stat and sysctl with a 3 s limit. Slow
    or failing, they raise a SubprocessError, which is not an OSError."""
    import subprocess

    from songe.platform import Memory
    from songe.schedule import probe

    error = {
        "timeout": subprocess.TimeoutExpired(["vm_stat"], 3),
        "exit": subprocess.CalledProcessError(1, ["sysctl"]),
        "missing": FileNotFoundError("vm_stat"),
    }[failure]

    def memory():
        raise error

    platform = SimpleNamespace(
        memory=memory, idle_seconds=lambda: 0, thermal=lambda: 0, power=lambda: None
    )
    assert probe(platform) == Probes() and not probe(platform).available
    platform.memory = lambda: Memory(16 * 10**9, 8 * 10**9)
    assert probe(platform).available


async def test_a_failed_probe_stops_training_as_a_probe_failure_not_as_heat(config, store, monkeypatch):
    from songe import schedule

    monkeypatch.setattr(schedule, "interrupt_group", lambda child: None)
    monkeypatch.setattr(schedule, "probe", lambda platform: Probes())
    scheduler = Scheduler(config, store, None)
    scheduler.process = SimpleNamespace(pid=1, returncode=None)
    await scheduler.tick()
    assert scheduler.interrupted_by == "hardware probe failed"
    # A probe that works and reads hot is still heat.
    scheduler.cancelled_at = scheduler.interrupted_by = None
    monkeypatch.setattr(schedule, "probe", lambda platform: Probes(True, 1800, 2, 24, 16, True))
    await scheduler.tick()
    assert scheduler.interrupted_by == "thermal pressure"


def test_calibration_uses_generation_memory_and_training():
    rows = [
        {
            "sequence": 256,
            "step_seconds": 1,
            "generation_tps": 50,
            "forward_seconds": 0.1,
            "peak_memory_gb": 2,
        },
        {
            "sequence": 2048,
            "step_seconds": 4,
            "generation_tps": 10,
            "forward_seconds": 0.5,
            "peak_memory_gb": 15,
        },
    ]
    result = derive(rows, 10)
    assert result["max_sequence"] == 256
    assert result["calibrated_step_seconds"] == 4
    assert result["calibrated_score_seconds"] == pytest.approx(2.66)
    with pytest.raises(ValueError):
        derive(rows, 1)


async def test_proxy_restart_recovers_incomplete_night(config, store):
    class Upstream:
        async def close(self):
            pass

    store.night(None)
    assert store.nights()[0]["status"] == "running"
    scheduler = Scheduler(config, store, Upstream())
    await scheduler.start()
    await scheduler.close()
    assert store.nights()[0]["status"] == "interrupted"


@pytest.mark.parametrize("memory_released", [True, False])
async def test_llama_parking_rechecks_memory_on_macos(
    config, store, monkeypatch, memory_released
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from songe import schedule
    from songe.artifacts import storage
    from songe.memory import Snapshot
    from songe.sleep import calibration_state, sizing

    gb = 10**9
    busy, free = Snapshot(128 * gb, 66 * gb), Snapshot(128 * gb, 96 * gb)
    parked = False
    measurements = []

    async def park(on_snapshot):
        nonlocal parked
        parked = True
        on_snapshot([])

    def snapshot(_platform):
        if not parked:
            return busy
        sample = free if memory_released and measurements else busy
        measurements.append(sample)
        return sample

    def fit(_config, _calibration, sample, _history):
        if sample.available < 91 * gb:
            return None
        return {
            "max_sequence": config.max_sequence,
            "host_bytes": 77 * gb,
            "device_bytes": 0,
            "prediction_error_bytes": 0,
            "device_prediction_error_bytes": 0,
        }

    config.upstream = "llamacpp"
    config.server_owned = True
    config.calibration_available = True
    config.guard_min_interval = 0.001
    config.guard_grace_seconds = 1 if memory_released else 0.02
    store.set("calibration", {"rows": [{"sequence": 256, "host_peak_bytes": 77 * gb}]})
    store.set("requested_sleep", True)
    platform = SimpleNamespace(name="darwin", keep_awake=lambda _pid: None)
    upstream = SimpleNamespace(park=park, loaded_bytes=AsyncMock(return_value=30 * gb))
    scheduler = Scheduler(config, store, upstream, platform)
    monkeypatch.setattr(scheduler, "enough", AsyncMock(return_value=True))
    restore = AsyncMock()
    monkeypatch.setattr(scheduler, "restore", restore)
    spawn = AsyncMock(return_value=SimpleNamespace(pid=1, returncode=None))
    monkeypatch.setattr(schedule.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(schedule, "probe", lambda _platform: good())
    monkeypatch.setattr(schedule, "snapshot", snapshot)
    monkeypatch.setattr(schedule, "capture_baseline", lambda *args, **kwargs: free)
    monkeypatch.setattr(schedule, "guard", lambda *args, **kwargs: None)
    monkeypatch.setattr(calibration_state, "needs_growth", lambda *args: False)
    monkeypatch.setattr(sizing, "choose_size", fit)
    monkeypatch.setattr(storage, "admit_storage", lambda *args, **kwargs: None)

    await scheduler.tick()

    assert measurements and measurements[0] == busy
    if memory_released:
        assert measurements == [busy, free]
        spawn.assert_awaited_once()
        restore.assert_not_awaited()
        await scheduler.guard_task
        scheduler.worker_err.close()
    else:
        spawn.assert_not_awaited()
        restore.assert_awaited_once()
        assert "Waiting for memory" in scheduler.reason


async def test_pending_adapter_export_waits_for_disk_and_skips_training_sizing(
    config, store, monkeypatch
):
    import asyncio
    from types import SimpleNamespace

    from songe import schedule
    from songe.artifacts import storage
    from songe.config import training_fingerprint
    from songe.memory import Snapshot
    from songe.sleep import sizing

    config.upstream = "llamacpp"
    config.calibrated_peak_gb = 90
    config.calibration_available = True
    store.set("growth_requested", True)
    night = store.night(None)
    work = store.root / "versions" / f"night-{night}"
    adapter = work / "scale-0.5-adapter"
    adapter.mkdir(parents=True)
    weights = b"adapter weights" * 128
    (adapter / "adapters.safetensors").write_bytes(weights)
    artifact = work / "scale-0.5-artifact.gguf"
    store.night(
        night,
        status="interrupted",
        phase="fuse",
        record={
            "configuration": training_fingerprint(config),
            "base_fingerprint": schedule.base_fingerprint(config),
            "generation": store.get("candidate_generation"),
            "pending_export": {
                "kind": "gguf-lora",
                "training_adapter": str(adapter),
                "artifact": str(artifact),
            },
        },
    )
    sample = Snapshot(24 * 10**9, 4 * 10**9)
    platform = SimpleNamespace(name="darwin", keep_awake=lambda pid: None)
    parked, launched = [], []

    async def park(on_snapshot):
        parked.append(True)
        on_snapshot([])

    scheduler = Scheduler(config, store, SimpleNamespace(park=park), platform)
    scheduler.last_traffic -= 3600
    monkeypatch.setattr(schedule, "probe", lambda platform: replace(good(), free_gb=4))
    monkeypatch.setattr(schedule, "snapshot", lambda platform: sample)
    monkeypatch.setattr(
        sizing, "choose_size", lambda *args: pytest.fail("sized a training worker")
    )
    monkeypatch.setattr(
        storage,
        "phase_requirements",
        lambda *args, **kwargs: pytest.fail("sized training storage"),
    )
    reserve = 10**9
    usage = SimpleNamespace(free=reserve + len(weights), total=100 * reserve)
    monkeypatch.setattr(storage.shutil, "disk_usage", lambda path: usage)

    def baseline(*args, required_bytes, required_device_bytes, **kwargs):
        assert (required_bytes, required_device_bytes) == (0, 0)
        return sample

    monkeypatch.setattr(schedule, "capture_baseline", baseline)
    monkeypatch.setattr(schedule, "guard", lambda *args, **kwargs: None)

    async def spawn(*argv, **kwargs):
        launched.append(argv)
        assert "songe.sleep.worker" in argv
        assert "--export-only" in argv
        assert "--sizing" not in argv
        return SimpleNamespace(pid=1, returncode=None)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    await scheduler.tick()
    wait = store.get("disk_wait")
    assert wait and scheduler.reason == wait
    assert "Needs 1.0 GB free" in wait
    assert not parked and not launched
    assert store.nights()[0]["status"] == "interrupted"
    assert not artifact.exists()

    usage.free = reserve + 3 * len(weights)
    await scheduler.tick()
    assert scheduler.process
    assert len(parked) == len(launched) == 1
    assert store.get("disk_wait") is None
    await scheduler.guard_task


async def test_ready_swap_waits_for_inflight_and_observed_duration(
    config, store, monkeypatch
):
    import time

    from songe.sleep import swap
    from tests.test_store import version

    calls = []

    async def install(*args, **kw):
        calls.append(True)
        return True

    monkeypatch.setattr(swap, "install", install)
    store.add_version(version("base"))
    store.swap("base", None)
    record = {"candidate": version("candidate", 1), "expected": "base", "watermark": 1}
    night = store.night(None, status="ready", record=record)
    scheduler = Scheduler(config, store, None)
    scheduler.acquire("base")
    await scheduler.accept(store.nights()[0])
    assert not calls
    scheduler.release("base")
    scheduler.last_traffic = time.monotonic() - 1
    store.set("swap_durations", [10])
    await scheduler.accept(store.nights()[0])
    assert not calls and store.nights()[0]["id"] == night


async def test_wake_stops_worker_then_restores_parked_user_models(
    config, store, monkeypatch
):
    from songe import schedule

    monkeypatch.setattr(
        schedule, "interrupt_group", lambda child: child.send_signal("interrupt group")
    )
    from tests.test_store import version

    events = []

    class Upstream:
        async def restore(self, parked, managed):
            events.append(("restore", parked, managed))

        async def ensure(self, version):
            events.append(("ensure", version["id"]))

    class Child:
        returncode = None

        def send_signal(self, signal):
            events.append(("signal",))

        async def wait(self):
            self.returncode = 0
            events.append(("wait",))

    store.add_version(version("base"))
    store.swap("base", None)
    store.set("parked_models", [{"identifier": "user", "key": "key"}])
    scheduler = Scheduler(config, store, Upstream())
    scheduler.process = Child()
    scheduler.traffic()
    await scheduler.wake()
    assert events[0] == ("signal",)
    assert events[-2][0] == "restore" and events[-2][2] == {"base"}
    assert events[-1] == ("ensure", "base")
    assert store.get("parked_models") == []
    assert scheduler.process is None


def test_sleep_now_skips_only_the_idle_wait(config):
    config.calibration_available = True
    busy = dict(enough=True, traffic_idle=5, threshold=600)
    assert "without proxy traffic" in reason(config, good(), **busy)
    assert reason(config, good(), **busy, immediate=True) == "Will sleep when idle"
    hot = replace(good(), thermal=2)
    assert "cool" in reason(config, hot, **busy, immediate=True)


def ready_night(config, store):
    from songe.config import training_fingerprint
    from songe.schedule import base_fingerprint
    from tests.test_store import version

    store.add_version(version("base"))
    store.swap("base", None)
    record = {
        "candidate": version("candidate", 1),
        "expected": "base",
        "watermark": 1,
        "configuration": training_fingerprint(config),
        "base_fingerprint": base_fingerprint(config),
        "environment": store.get("environment_fingerprint"),
        "generation": store.get("candidate_generation"),
    }
    store.night(None, status="ready", record=record)


async def test_update_waits_for_memory_and_is_never_thrown_away(
    config, store, monkeypatch
):
    import time

    from songe.memory import MemoryPressure
    from songe.platform import Memory
    from songe.sleep import swap

    calls = []

    async def install(*args, **kw):
        calls.append(True)
        raise MemoryPressure(Memory(1000, 10))

    monkeypatch.setattr(swap, "install", install)
    ready_night(config, store)
    scheduler = Scheduler(config, store, None)
    scheduler.last_traffic = time.monotonic() - 1000
    for _ in range(5):
        await scheduler.accept(store.nights()[0])
        night = store.nights()[0]
        # Retry later, not on the next tick; open the wait to try again.
        await scheduler.accept(night)
        store.night(night["id"], record=night["record"] | {"swap_retry_at": 0})
    assert len(calls) == 5
    night = store.nights()[0]
    assert night["status"] == "ready"
    assert "swap_failures" not in night["record"]


async def test_update_the_server_refuses_is_rejected_after_three_spaced_tries(
    config, store, monkeypatch
):
    import time

    from songe.sleep import swap

    calls = []

    async def install(*args, **kw):
        calls.append(True)
        raise RuntimeError("bad weights")

    monkeypatch.setattr(swap, "install", install)
    ready_night(config, store)
    scheduler = Scheduler(config, store, None)
    scheduler.last_traffic = time.monotonic() - 1000
    await scheduler.accept(store.nights()[0])
    await scheduler.accept(store.nights()[0])
    assert len(calls) == 1 and store.nights()[0]["status"] == "ready"
    for _ in range(2):
        night = store.nights()[0]
        store.night(night["id"], record=night["record"] | {"swap_retry_at": 0})
        await scheduler.accept(store.nights()[0])
    assert len(calls) == 3 and store.nights()[0]["status"] == "rejected"


async def test_a_dream_the_server_never_loaded_practised_nothing(config, store, monkeypatch):
    """An update refused three times is rejected. Under Dreams the watermark
    counts practice scenes: moved past them, the scenes of a Dream nobody
    was ever served counted as practised."""
    import time

    from songe.practice import pool
    from songe.sleep import swap

    async def install(*args, **kw):
        raise RuntimeError("bad weights")

    monkeypatch.setattr(swap, "install", install)
    store.set("learning_mode", "dreams")
    ready_night(config, store)
    night = store.nights()[0]
    store.night(night["id"], record=night["record"] | {"watermark": 7, "practice_revisions": {"practice:a#v1": 7}})
    scheduler = Scheduler(config, store, None)
    scheduler.last_traffic = time.monotonic() - 1000
    for _ in range(3):
        night = store.nights()[0]
        store.night(night["id"], record=night["record"] | {"swap_retry_at": 0})
        await scheduler.accept(store.nights()[0])
    assert store.nights()[0]["status"] == "rejected"
    assert store.get("experience_watermark", 0) == 0 and store.get("practice_revisions", {}) == {}
    assert pool.rejected(store) == {"practice:a#v1": (7, 1)}


async def test_update_loads_alone_when_it_does_not_fit_beside_the_current_one(
    config, store, monkeypatch
):
    import time
    from types import SimpleNamespace

    from songe.memory import MemoryPressure
    from songe.platform import Memory
    from songe.sleep import swap

    calls, parked = [], []

    async def install(*args, **kw):
        calls.append(True)
        if len(calls) == 1:
            raise MemoryPressure(Memory(1000, 10))
        store.swap("candidate", "base")
        return True

    async def park(on_snapshot):
        parked.append(True)
        on_snapshot([{"identifier": "base"}])

    async def collect(*args, **kw):
        pass

    monkeypatch.setattr(swap, "install", install)
    monkeypatch.setattr(swap, "collect", collect)
    ready_night(config, store)
    from tests.test_store import version

    store.add_version(version("candidate", 1))
    scheduler = Scheduler(config, store, SimpleNamespace(park=park))
    scheduler.last_traffic = time.monotonic() - 1000
    await scheduler.accept(store.nights()[0])
    assert parked and len(calls) == 2
    assert store.nights()[0]["status"] == "accepted"
    assert store.get("parked_models") == []


def test_a_run_that_did_nothing_is_not_started_again_at_once(config, store):
    scheduler = Scheduler(config, store, None)
    scheduler.calibrating, scheduler.cancelled_at = False, None
    store.slice(store.slice(), units_done=0)
    scheduler.note_progress()
    first = scheduler.empty_run_wait()
    assert 0 < first <= 300
    store.slice(store.slice(), units_done=0)
    scheduler.note_progress()
    assert scheduler.empty_run_wait() > first
    # New conversations, or a run that did work, clear the wait.
    store.set("experience_revision", "new")
    assert scheduler.empty_run_wait() == 0
    store.slice(store.slice(), units_done=0)
    scheduler.note_progress()
    assert scheduler.empty_run_wait() > 0
    store.slice(store.slice(), units_done=3)
    scheduler.note_progress()
    assert scheduler.empty_run_wait() == 0
    # Being interrupted by a request is not a run that did nothing.
    scheduler.cancelled_at = 1.0
    store.slice(store.slice(), units_done=0)
    scheduler.note_progress()
    assert scheduler.empty_run_wait() == 0


def test_calibration_finishing_still_needing_measuring_backs_off(config, store):
    """Live: measuring exited 0 again and again while needs_growth stayed
    true; note_progress skipped it for being calibration, so nothing ever
    backed off."""
    scheduler = Scheduler(config, store, None)
    scheduler.calibrating, scheduler.cancelled_at = True, None
    config.calibration_available = True
    row = {"sequence": config.max_sequence, "response_tokens": config.response_tokens,
           "token_chunk": config.token_chunk, "host_peak_bytes": 1}
    store.set("calibration", {"rows": [row], "progress": {"policy": "stale", "complete": False}})
    # A measuring run that did not finish cleanly keeps its own waits.
    scheduler.note_progress()
    assert store.get("empty_runs") is None
    scheduler.note_progress(calibration_clean=True)
    assert scheduler.empty_run_wait() > 0
    scheduler.note_progress(calibration_clean=True)
    assert store.get("empty_runs")["count"] == 2
    # Measuring that clears the need clears the wait: training follows at once.
    store.set("calibration", {"rows": [row]})
    scheduler.note_progress(calibration_clean=True)
    assert store.get("empty_runs") is None and scheduler.empty_run_wait() == 0


def test_pressed_dream_stops_when_measuring_finishes_without_progress(store):
    """Live: a pressed Deep Dream measured thirty times in 2.5 hours because
    every clean measuring finish re-armed it, training never started, and
    nothing ever said why."""
    import time as _time

    from songe.config import Config
    from songe.schedule import CAPACITY_EDGES, ModelScheduler

    learner = store.scoped("m")
    measured = Config()
    measured.calibration_available = True
    fake = SimpleNamespace(installation_store=store, config_for=lambda m: measured)
    learner.set("calibration", {"rows": [{"sequence": 2048, "host_peak_bytes": 1}],
                                "progress": {"policy": "stale", "complete": False}})
    launch = {"model": "m", "requested": True, "nights": 0, "at": _time.time() - 1}
    end = dict(calibrating=True, failed=False, interrupted=False, stopped_by=None,
               memory_stop=False)
    for _ in range(CAPACITY_EDGES):
        store.set("requested_sleep", False)
        ModelScheduler.carry_on(fake, "m", launch, **end)
        assert store.get("requested_sleep") is True and learner.get("dream_stopped") is None
    store.set("requested_sleep", False)
    ModelScheduler.carry_on(fake, "m", launch, **end)
    stopped = learner.get("dream_stopped")
    assert store.get("requested_sleep") is False and stopped["reason"] == "training"
    assert "still needs measuring" in stopped["detail"]
    assert "could not start training" in stopped["detail"]
    assert learner.get("dream_calibration_no_progress") is None


def test_pressed_dream_trains_at_once_when_measuring_clears_the_need(store):
    """The normal path is unchanged: measuring finishes, the need is gone,
    and the pressed Dream re-arms for training with no note and no wait."""
    import time as _time

    from songe.config import Config
    from songe.schedule import ModelScheduler

    learner = store.scoped("m")
    measured = Config()
    measured.calibration_available = True
    fake = SimpleNamespace(installation_store=store, config_for=lambda m: measured)
    learner.set("dream_calibration_no_progress", 2)
    learner.set("calibration", {"rows": [{
        "sequence": measured.max_sequence,
        "response_tokens": measured.response_tokens,
        "token_chunk": measured.token_chunk,
        "host_peak_bytes": 1,
    }]})
    launch = {"model": "m", "requested": True, "nights": 0, "at": _time.time() - 1}
    ModelScheduler.carry_on(fake, "m", launch, calibrating=True, failed=False,
                            interrupted=False, stopped_by=None, memory_stop=False)
    assert store.get("requested_sleep") is True and store.get("requested_model") == "m"
    assert learner.get("dream_stopped") is None
    assert learner.get("dream_calibration_no_progress") is None


def test_service_restarts_itself_onto_upgraded_code(config, store, monkeypatch):
    from songe import upgrade

    scheduler = Scheduler(config, store, None)
    stopped = []
    scheduler.shutdown = lambda: stopped.append(True)
    scheduler.UPGRADE_CHECK_SECONDS = 0
    assert not scheduler.upgraded()
    monkeypatch.setattr(upgrade, "install_token", lambda: "new files")
    # Seen once: the install may still be copying.
    assert not scheduler.upgraded()
    scheduler.acquire("m")
    assert not scheduler.upgraded()  # never under an agent request
    scheduler.release("m")
    assert not scheduler.upgraded()  # nor between an agent's tool calls
    scheduler.last_traffic -= 1000
    assert scheduler.upgraded()


async def test_a_wait_for_memory_stays_open_across_ticks(config, store, monkeypatch, caplog):
    """Live (Qwen3-4B, memory short): each 5 s tick first set "Will sleep when
    idle" (the general checks passed), then the wait for memory again, so the
    wait ended and restarted every tick: 383 log lines in 16 min. The wait
    now stays open while memory is short, numbers changing included, and
    ends once training fits."""
    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from songe import schedule
    from songe.artifacts import storage
    from songe.memory import Snapshot
    from songe.sleep import calibration_state, sizing

    gb = 10**9
    config.upstream = "llamacpp"
    config.server_owned = True
    config.calibration_available = True
    store.set("calibration", {"rows": [{"sequence": 256, "host_peak_bytes": 9 * gb}]})
    store.set("requested_sleep", True)

    class Watched(Scheduler):
        seen = []

        @property
        def reason(self):
            return Scheduler.reason.fget(self)

        @reason.setter
        def reason(self, value):
            self.seen.append(value)
            Scheduler.reason.fset(self, value)

    parked = AsyncMock(side_effect=RuntimeError("parking"))
    upstream = SimpleNamespace(park=parked, loaded_bytes=AsyncMock(return_value=0))
    scheduler = Watched(config, store, upstream, SimpleNamespace(name="darwin", keep_awake=lambda _pid: None))
    monkeypatch.setattr(scheduler, "enough", AsyncMock(return_value=True))
    monkeypatch.setattr(schedule, "probe", lambda _platform: good())
    monkeypatch.setattr(schedule, "snapshot", lambda _platform: Snapshot(16 * gb, 6 * gb))
    monkeypatch.setattr(calibration_state, "needs_growth", lambda *args: False)
    monkeypatch.setattr(sizing, "choose_size", lambda *args: None)
    monkeypatch.setattr(storage, "admit_storage", lambda *args, **kwargs: None)
    free = iter(["6.1", "5.7", "7.3"])
    monkeypatch.setattr(
        scheduler, "memory_wait",
        lambda *a, **k: f"Waiting for memory: smallest calibrated work does not fit · {next(free)} GB free, needs 9.5 GB",
    )
    scheduler.last_fit = None
    caplog.set_level(logging.INFO, logger="songe")
    for _ in range(3):
        await scheduler.tick()
    opened = next(i for i, r in enumerate(Watched.seen) if r.startswith("Waiting for memory"))
    assert all(r.startswith("Waiting for memory") for r in Watched.seen[opened:]), Watched.seen
    lines = [r.getMessage() for r in caplog.records if "memory_wait" in r.getMessage()]
    assert len(lines) == 1 and lines[0].startswith("memory_wait Waiting for memory")
    # Memory frees up: the wait ends, once, as training goes on (to parking).
    monkeypatch.setattr(scheduler, "memory_wait", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="parking"):
        await scheduler.tick()
    lines = [r.getMessage() for r in caplog.records if "memory_wait" in r.getMessage()]
    assert len(lines) == 2 and lines[1].startswith("memory_wait_over")


def test_forget_vanished_skips_timeline_when_read_sessions_empty(tmp_path, monkeypatch):
    import asyncio
    import sqlite3
    from types import SimpleNamespace

    from songe.reading import timeline as reading_timeline

    db_path = tmp_path / "learner.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE read_sessions (model_id TEXT, session TEXT)")
        conn.execute("CREATE TABLE pruned_sessions (session TEXT)")

    learner = SimpleNamespace(
        model_id="m1",
        connect=lambda: sqlite3.connect(db_path),
    )
    installation_store = SimpleNamespace(scoped=lambda _mid: learner)
    entries = [{"id": "m1", "enabled": True, "config": {}}]

    timeline_calls = []
    monkeypatch.setattr(
        reading_timeline,
        "sessions",
        lambda _db: timeline_calls.append(1) or [],
    )
    forget_calls = []
    fake_reading = SimpleNamespace(
        forget_vanished=lambda _l, alive=None: forget_calls.append(alive) or 0,
        reread_copied=lambda _l: 0,
        reread_unreadable=lambda _l: 0,
        place_rules=lambda _l: 0,
    )

    scheduler = object.__new__(schedule.ModelScheduler)
    scheduler.stopping = False
    scheduler.installation_store = installation_store
    asyncio.run(scheduler._run_startup_reading(entries, fake_reading))
    assert timeline_calls == []
    assert forget_calls == [None]


def test_model_scheduler_start_non_blocking_and_close_cancels_task(tmp_path, monkeypatch):
    import asyncio
    import sqlite3
    from contextlib import contextmanager
    from types import SimpleNamespace

    from songe.config import Config
    from songe.models import registry as model_registry

    async def run():
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE model_registry (id TEXT PRIMARY KEY, enabled INTEGER, config TEXT)")
        conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO meta(key, value) VALUES (?, ?)", ("settings_schema", "7"))

        @contextmanager
        def connect():
            yield conn

        monkeypatch.setattr(model_registry, "migrate", lambda *_a, **_k: None)
        monkeypatch.setattr(model_registry, "entries", lambda _store: [{"id": "m1", "enabled": True, "config": {}}])
        config = Config(idle_default_seconds=60)
        learner = SimpleNamespace(model_id="m1", get=lambda *_a, **_k: False)
        installation_store = SimpleNamespace(
            scoped=lambda _mid: learner,
            get=lambda _k, default=None: default,
            connect=connect,
            root=tmp_path,
            event=lambda *_a, **_k: None,
            version=lambda: 0,
        )
        upstream = SimpleNamespace(park=lambda *a, **k: None)
        scheduler = schedule.ModelScheduler(config, installation_store, upstream)

        started = asyncio.Event()

        async def fake_startup(_entries, _reading):
            started.set()
            await asyncio.sleep(60)

        monkeypatch.setattr(scheduler, "_run_startup_reading", fake_startup)
        monkeypatch.setattr(schedule.Scheduler, "start", lambda self: asyncio.sleep(0))
        await scheduler.start()
        await asyncio.wait_for(started.wait(), timeout=1.0)
        assert scheduler._startup_reading_task is not None and not scheduler._startup_reading_task.done()
        scheduler._startup_reading_task.cancel()
        await asyncio.gather(scheduler._startup_reading_task, return_exceptions=True)
        assert scheduler._startup_reading_task.done()

    asyncio.run(run())
