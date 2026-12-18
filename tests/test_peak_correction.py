"""Tests for bounded host peak_correction, relaxation, fallback, and normal-pressure guard rules."""

from dataclasses import replace

from songe.config import Config
from songe.memory import GuardPolicy, Snapshot, guard
from songe.sleep.sizing import choose_size, learn_peak, relax_peak


class _FakePlatform:
    name = "darwin"

    def __init__(self, samples, rss_values):
        self._samples = list(samples)
        self._rss = list(rss_values)
        self._idx = 0

    def memory(self):
        return self._samples[min(self._idx, len(self._samples) - 1)]

    def accelerators(self):
        return []

    def process_bytes(self, pid):
        val = self._rss[min(self._idx, len(self._rss) - 1)]
        self._idx += 1
        return val


class _FakeProcess:
    def __init__(self, polls=2):
        self.pid = 424242
        self._remaining = polls
        self.returncode = None

    def poll(self):
        if self._remaining <= 0:
            self.returncode = 0
            return 0
        self._remaining -= 1
        return None


def _run_guard(monkeypatch, samples, rss_values, **guard_kwargs):
    import songe.memory as memory_mod

    monkeypatch.setattr(memory_mod, "process_tree_bytes", lambda p, pid: p.process_bytes(pid))
    monkeypatch.setattr(memory_mod, "process_tree_swap_bytes", lambda p, pid: None)
    monkeypatch.setattr(memory_mod, "interrupt", lambda proc: None)
    monkeypatch.setattr(memory_mod, "kill", lambda proc: None)

    events = []
    # guard() calls running(process) twice per loop iteration (loop header + post-snapshot).
    proc = _FakeProcess(polls=len(samples) * 2)
    platform = _FakePlatform(samples, rss_values)
    policy = GuardPolicy(min_interval=0.001, max_interval=0.001, grace_seconds=0.01)

    guard(
        proc,
        platform=platform,
        on_warn=lambda s: events.append(("warn", s)),
        on_critical=lambda s: events.append(("critical", s)),
        policy=policy,
        **guard_kwargs,
    )
    return events


def test_learn_peak_step_cap_and_ceiling(store):
    gb = 10**9
    store.set(
        "calibration",
        {
            "rows": [{"sequence": 2048, "host_peak_bytes": 10 * gb, "device_peak_bytes": 0}],
            "memory_baseline": {"total": 64 * gb},
        },
    )
    huge_stop = {
        "stop_reason": {
            "rule": "prediction_exceeded",
            "observed": {"tree_rss_bytes": 25 * gb},
            "prediction": {"peak_bytes": 10 * gb},
        }
    }
    # First stop capped to +20% (1.0 * 1.20 = 1.20)
    assert learn_peak(store, huge_stop) == 1.2
    # Second stop hits ceiling 1.25
    assert learn_peak(store, huge_stop) == 1.25
    # Third stop stays at 1.25
    assert learn_peak(store, huge_stop) == 1.25


def test_learn_peak_hardware_total_ceiling(store):
    gb = 10**9
    # 60% of 64 GB = 38.4 GB; with max(host_rows) = 34 GB, ceiling = 38.4 / 34 = 1.129
    store.set(
        "calibration",
        {
            "rows": [{"sequence": 2048, "host_peak_bytes": 34 * gb, "device_peak_bytes": 0}],
            "memory_baseline": {"total": 64 * gb},
        },
    )
    stop = {
        "stop_reason": {
            "rule": "prediction_exceeded",
            "observed": {"tree_rss_bytes": 45 * gb},
            "prediction": {"peak_bytes": 34 * gb},
        }
    }
    factor = learn_peak(store, stop)
    assert factor == round((64 * gb * 0.60) / (34 * gb), 3)
    assert factor < 1.20

    # Even when max(host_rows) > 60% of total, ceiling floors at 1.10
    store.set(
        "calibration",
        {
            "rows": [{"sequence": 2048, "host_peak_bytes": 45 * gb, "device_peak_bytes": 0}],
            "memory_baseline": {"total": 64 * gb},
        },
    )
    assert learn_peak(store, stop) == 1.1


def test_relax_peak_decays_and_removes(store):
    store.set("calibration", {"peak_correction": 1.24})
    # Observed 9_000 vs raw_predicted 10_000 -> target = max(1.0, 9450/10000) = 1.0
    # Halfway from 1.24 to 1.0 -> 1.12
    assert relax_peak(store, 9_000, 10_000) == 1.12
    assert store.get("calibration")["peak_correction"] == 1.12
    # Halfway from 1.12 to 1.0 -> 1.06
    assert relax_peak(store, 9_000, 10_000) == 1.06
    # Halfway from 1.06 to 1.0 -> 1.03
    assert relax_peak(store, 9_000, 10_000) == 1.03
    # Halfway from 1.03 to 1.0 -> 1.015 <= 1.02 -> popped, returns 1.0
    assert relax_peak(store, 9_000, 10_000) == 1.0
    assert "peak_correction" not in store.get("calibration")
    # Further calls when factor <= 1.0 are no-ops
    assert relax_peak(store, 9_000, 10_000) is None


def test_choose_size_falls_back_to_raw_calibration_on_inflated_peak_correction():
    gb = 10**9
    cfg = Config(max_sequence=2048, response_tokens=512, token_chunk=64, accumulation=1)
    cal = {
        "peak_correction": 1.5,
        "rows": [
            {
                "sequence": 1024,
                "response_tokens": 512,
                "token_chunk": 64,
                "accumulation": 1,
                "host_peak_bytes": 10 * gb,
                "device_peak_bytes": 0,
            },
            {
                "sequence": 2048,
                "response_tokens": 512,
                "token_chunk": 64,
                "accumulation": 1,
                "host_peak_bytes": 12 * gb,
                "device_peak_bytes": 0,
            },
        ],
    }
    # 20 GB total -> 2 GB margin; 14 GB available leaves 12 GB usable.
    # Inflated (1.5x) smallest row needs 15 GB (does not fit); raw (10-12 GB) fits.
    sample = Snapshot(total=20 * gb, available=14 * gb, pressure="normal", vram=())
    sizing = choose_size(cfg, cal, sample, {})
    assert sizing is not None
    assert sizing["host_bytes"] <= 12 * gb


def test_guard_skips_speculative_stops_under_normal_pressure_with_ample_margin(monkeypatch):
    gb = 10**9
    margin = 2 * gb
    # available = 8 GB >= 3 * margin (6 GB), pressure = "normal"
    baseline = Snapshot(total=32 * gb, available=8 * gb, pressure="normal", vram=())

    # predicted_margin would fire (8 - (10 - 1) = -1 < 2), but skipped under normal + >= 3*margin
    events = _run_guard(
        monkeypatch,
        [baseline],
        [1 * gb],
        baseline=baseline,
        margin_bytes=margin,
        predicted_peak_bytes=10 * gb,
    )
    assert events == []

    # prediction_exceeded would fire (rss=15 GB > 10 GB, 8-2=6 < 2*5=10), but skipped under normal + >= 3*margin
    events = _run_guard(
        monkeypatch,
        [baseline],
        [15 * gb],
        baseline=baseline,
        margin_bytes=margin,
        predicted_peak_bytes=10 * gb,
        prediction_error_bytes=0,
    )
    assert events == []


def test_guard_still_triggers_speculative_stops_when_tight_or_warn_pressure(monkeypatch):
    gb = 10**9
    margin = 2 * gb

    # available = 5 GB < 3 * margin (6 GB) -> predicted_margin triggers
    tight = Snapshot(total=32 * gb, available=5 * gb, pressure="normal", vram=())
    events = _run_guard(
        monkeypatch,
        [tight],
        [1 * gb],
        baseline=tight,
        margin_bytes=margin,
        predicted_peak_bytes=10 * gb,
    )
    assert events and events[0][1].stop_reason["rule"] == "predicted_margin"

    # pressure = "warn" even with available = 8 GB >= 3 * margin -> prediction_exceeded triggers
    warn_sample = Snapshot(total=32 * gb, available=8 * gb, pressure="warn", vram=())
    events = _run_guard(
        monkeypatch,
        [warn_sample],
        [15 * gb],
        baseline=warn_sample,
        margin_bytes=margin,
        predicted_peak_bytes=10 * gb,
        prediction_error_bytes=0,
    )
    assert events and events[0][1].stop_reason["rule"] == "prediction_exceeded"


def test_guard_invokes_on_rss_callback(monkeypatch):
    gb = 10**9
    baseline = Snapshot(total=32 * gb, available=20 * gb, pressure="normal", vram=())
    seen = []
    _run_guard(
        monkeypatch,
        [baseline, replace(baseline, available=19 * gb)],
        [2 * gb, 5 * gb],
        baseline=baseline,
        margin_bytes=2 * gb,
        on_rss=seen.append,
    )
    assert seen == [2 * gb, 5 * gb]
