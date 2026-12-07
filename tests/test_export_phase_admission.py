"""CPU-only measured whole-export admission; no model, live Store or GPU."""

import copy
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from songe import memory
from songe.config import Config
from songe.log import Store
from songe.platform import Memory
from songe.sleep import calibration_state, fuse, sizing
from tests.test_memory import Platform

MODEL = "cpu-fixture/export-model"
FUSION = {
    "effective_kind": "mlx-fused",
    "worker_sha256": "fixture-worker",
    "dtype": "fp16",
    "memory_limit_bytes": 32_000_000_000,
}
TOTAL = 68_720_000_000


@pytest.fixture
def phase_case(tmp_path, monkeypatch):
    model = tmp_path / "base"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"CPUFixtureOnly"}')
    (model / "model.safetensors").write_bytes(b"not real weights; never load")
    config = Config(model=str(model), model_key=MODEL, backend="mlx", upstream="mlx")
    store = Store(tmp_path / "installation")
    store.set("primary_model", MODEL)
    scoped = store.scoped(MODEL)
    monkeypatch.setattr(
        calibration_state, "fusion_policy", lambda cfg: copy.deepcopy(FUSION)
    )

    def phase(peak):
        return {
            "host_peak_bytes": peak,
            "device_peak_bytes": 0,
            "extra_host_bytes": 1,
            "extra_device_bytes": 0,
            "host_component_observations": {
                "complete": True,
                "at_host_peak": {"host_peak_bytes": peak},
            },
        }

    saved = {
        "model": config.model,
        "progress": {
            "complete": False,
            "policy": calibration_state.policy_key(config),
            "fusion_policy": copy.deepcopy(FUSION),
        },
        "memory_baseline": {"total": TOTAL, "vram": []},
        "peak_correction": 1.346,
        "rows": [
            {
                "sequence": 512,
                "response_tokens": config.response_tokens,
                "token_chunk": config.token_chunk,
                "accumulation": config.accumulation,
                "host_peak_bytes": 33_000_000_000,
                "device_peak_bytes": 0,
                "phase_peaks": {
                    "export": phase(30_000_000_000),
                    "fused_evaluation": phase(25_000_000_000),
                },
            }
        ],
    }
    scoped.set("calibration", saved)
    platform = SimpleNamespace(name="darwin", data_dir=lambda: store.root)
    sample = memory.snapshot(Platform([Memory(TOTAL, 40_000_000_000)]))
    owned = {"bytes": 21_000_000_000, "pids": []}
    monkeypatch.setattr(memory, "snapshot", lambda p: sample)

    def consume(p, pid):
        owned["pids"].append(pid)
        return owned["bytes"]

    monkeypatch.setattr(memory, "process_tree_bytes", consume)
    return SimpleNamespace(
        config=config,
        store=scoped,
        platform=platform,
        saved=saved,
        sample=sample,
        owned=owned,
    )


def test_completed_phase_can_be_reused_while_global_calibration_partial(phase_case):
    c = phase_case
    before = c.store.get("calibration")
    result = fuse._export_admission(c.config, c.platform)
    host = math.ceil(30_000_000_000 * 1.346)
    assert result["admission_required_bytes"] == host + host // 20 - c.owned["bytes"]
    assert result["margin_bytes"] == min(TOTAL // 10, sizing.RAM_RESERVE_MAX_BYTES)
    assert result["platform"] is c.platform
    assert "required_bytes" not in result and "child_bytes" not in result
    assert c.store.get("calibration") == before  # No record/profile writes.


def test_whole_peak_not_extra_and_parent_release_counterexample(phase_case):
    c = phase_case
    # Meter extra can be tiny or net out a released parent buffer: never use it.
    c.saved["rows"][0]["phase_peaks"]["export"]["extra_host_bytes"] = 0
    c.store.set("calibration", c.saved)
    first = fuse._export_admission(c.config, c.platform)
    c.owned["bytes"] -= 5_000_000_000
    second = fuse._export_admission(c.config, c.platform)
    assert (
        second["admission_required_bytes"]
        == first["admission_required_bytes"] + 5_000_000_000
    )
    assert (
        first["admission_required_bytes"] + 21_000_000_000
        == second["admission_required_bytes"] + 16_000_000_000
    )


def test_only_current_process_tree_credit_not_outer_guard(phase_case, monkeypatch):
    c = phase_case
    monkeypatch.setenv("SONGE_GUARD_PID", "987654321")
    fuse._export_admission(c.config, c.platform)
    assert c.owned["pids"] == [fuse.os.getpid()]
    assert 987654321 not in c.owned["pids"]


@pytest.mark.parametrize(
    "change",
    [
        "model",
        "policy",
        "worker",
        "hardware",
        "missing_rows",
        "missing_export",
        "incomplete",
        "observation_mismatch",
        "zero_peak",
        "nan_peak",
        "invalid_factor",
        "boolean_factor",
        "device_phase",
        "device_whole",
        "dedicated_device",
    ],
)
def test_unknown_drift_or_non_unified_profile_keeps_original_fallback(
    phase_case, monkeypatch, change
):
    c = phase_case
    saved = copy.deepcopy(c.saved)
    phase = saved["rows"][0]["phase_peaks"]["export"]
    if change == "model":
        saved["model"] = "foreign-model"
    elif change == "policy":
        saved["progress"]["policy"] = "foreign-policy"
    elif change == "worker":
        saved["progress"]["fusion_policy"]["worker_sha256"] = "changed"
    elif change == "hardware":
        saved["memory_baseline"]["total"] -= 1
    elif change == "missing_rows":
        saved["rows"] = []
    elif change == "missing_export":
        del saved["rows"][0]["phase_peaks"]["export"]
    elif change == "incomplete":
        phase["host_component_observations"]["complete"] = False
    elif change == "observation_mismatch":
        phase["host_component_observations"]["at_host_peak"]["host_peak_bytes"] -= 1
    elif change == "zero_peak":
        phase["host_peak_bytes"] = 0
    elif change == "nan_peak":
        phase["host_peak_bytes"] = float("nan")
    elif change == "invalid_factor":
        saved["peak_correction"] = 0.9
    elif change == "boolean_factor":
        saved["peak_correction"] = True
    elif change == "device_phase":
        phase["device_peak_bytes"] = 1
    elif change == "device_whole":
        saved["rows"][0]["device_peak_bytes"] = 1
    elif change == "dedicated_device":
        monkeypatch.setattr(
            memory,
            "snapshot",
            lambda p: replace(
                c.sample, vram=[SimpleNamespace(kind="cuda", memory_total=24_000)]
            ),
        )
    if change == "nan_peak":
        # Native set rejects NaN itself. Simulate an already-corrupt legacy
        # JSON record only in this owned temporary SQLite fixture.
        with c.store.connect() as db:
            db.execute(
                "UPDATE state SET value=? WHERE key=?",
                (json.dumps(saved), c.store.state_key("calibration")),
            )
    else:
        c.store.set("calibration", saved)
    assert fuse._export_admission(c.config, c.platform) == {}


@pytest.mark.parametrize("owned", [None, 0, -1, float("nan"), 100_000_000_000])
def test_unknown_or_nonpositive_remaining_uses_original_fallback(phase_case, owned):
    c = phase_case
    c.owned["bytes"] = owned
    assert fuse._export_admission(c.config, c.platform) == {}


def test_non_mlx_and_no_platform_leave_old_callers_unchanged(phase_case):
    c = phase_case
    assert fuse._export_admission(c.config, None) == {}
    assert fuse._export_admission(replace(c.config, backend="torch"), c.platform) == {}
    assert (
        fuse._export_admission(replace(c.config, upstream="ollama"), c.platform) == {}
    )


class BaselineCaptured(Exception):
    pass


def admission(monkeypatch, **kwargs):
    captured = {}

    def capture(platform, **values):
        captured.update(values)
        raise BaselineCaptured

    monkeypatch.setattr(memory, "capture_baseline", capture)
    monkeypatch.setattr(
        memory.subprocess, "Popen", lambda *a, **kw: pytest.fail("must not spawn")
    )
    platform = SimpleNamespace(process_bytes=lambda pid: 21_000_000_000)
    with pytest.raises(BaselineCaptured):
        memory.guarded_run(["not-started"], platform=platform, **kwargs)
    return captured


def test_positive_explicit_admission_not_inflated_by_parent_interpreter(monkeypatch):
    result = admission(
        monkeypatch,
        admission_required_bytes=10_000_000_000,
        required_bytes=0,
        margin_bytes=6_000_000_000,
    )
    assert result["required_bytes"] == 10_000_000_000
    assert result["required_device_bytes"] == 0
    assert result["margin_bytes"] == 6_000_000_000


@pytest.mark.parametrize(
    "invalid",
    [None, 0, -1, False, True, "unknown", float("nan"), float("inf"), 10**1000],
)
def test_missing_zero_bad_override_preserves_old_floor(monkeypatch, invalid):
    assert (
        admission(monkeypatch, admission_required_bytes=invalid)["required_bytes"]
        == 21_000_000_000
    )


def test_explicit_child_size_keeps_original_floor(monkeypatch):
    assert (
        admission(
            monkeypatch,
            child_bytes=24_000_000_000,
            admission_required_bytes=10_000_000_000,
        )["required_bytes"]
        == 24_000_000_000
    )


def test_admission_change_does_not_change_running_prediction(monkeypatch):
    seen = {}
    platform = SimpleNamespace(process_bytes=lambda pid: 21_000_000_000)

    def capture(p, **kw):
        seen["admission"] = kw
        return SimpleNamespace()

    monkeypatch.setattr(memory, "capture_baseline", capture)
    monkeypatch.setattr(memory, "guard", lambda *a, **kw: seen.update(guard=kw))

    class Thread:
        def __init__(self, target, args, kwargs, daemon):
            self.target, self.args, self.kwargs = target, args, kwargs

        def start(self):
            self.target(*self.args, **self.kwargs)

        def join(self, **kwargs):
            pass

    monkeypatch.setattr(memory.threading, "Thread", Thread)
    proc = SimpleNamespace(
        pid=123, returncode=0, communicate=lambda **kw: (b"", b""), wait=lambda: 0
    )
    monkeypatch.setattr(memory.subprocess, "Popen", lambda *a, **kw: proc)
    memory.guarded_run(
        ["synthetic-no-process"],
        platform=platform,
        required_bytes=30_000_000_000,
        admission_required_bytes=10_000_000_000,
        prediction_error_bytes=2_000_000_000,
    )
    assert seen["admission"]["required_bytes"] == 10_000_000_000
    assert seen["guard"]["predicted_peak_bytes"] == 30_000_000_000
    assert seen["guard"]["prediction_error_bytes"] == 2_000_000_000
    assert seen["guard"]["prediction_source"] is None


@pytest.mark.parametrize(
    "available,pressure,margin,reason",
    [
        (250, "normal", 100, "admission_prediction"),
        (900, "critical", 0, "admission_pressure"),
    ],
)
def test_real_native_admission_still_rejects_pressure_and_margin(
    monkeypatch, available, pressure, margin, reason
):
    platform = Platform([Memory(1000, available, pressure)])
    monkeypatch.setattr(
        memory.subprocess, "Popen", lambda *a, **kw: pytest.fail("must not start")
    )
    with pytest.raises(memory.MemoryPressure) as error:
        memory.guarded_run(
            ["not-started"],
            platform=platform,
            admission_required_bytes=200,
            margin_bytes=margin,
        )
    assert error.value.reason["rule"] == reason


def test_actual_fuse_call_receives_only_positive_admission_override(
    phase_case, monkeypatch, tmp_path
):
    from songe.artifacts import storage
    from songe.models import convert
    from songe.sleep import fusion_profile
    from songe.upstream import protection

    c = phase_case
    captured = {}
    destination = tmp_path / "fused-candidate"
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    monkeypatch.setattr(storage, "require_publish_volume", lambda *args: None)
    monkeypatch.setattr(convert, "require_disk", lambda *args: None)
    monkeypatch.setattr(protection, "weight_bytes", lambda *args: 1)
    monkeypatch.setattr(
        fusion_profile, "command", lambda *args: ["synthetic-not-executed"]
    )

    def guarded(argv, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(fuse, "guarded_run", guarded)
    assert fuse.fuse(c.config, adapter, destination, platform=c.platform) == destination
    assert captured["admission_required_bytes"] > 0
    assert captured["margin_bytes"] == min(TOTAL // 10, sizing.RAM_RESERVE_MAX_BYTES)
    assert captured["platform"] is c.platform
    assert (
        not {
            "required_bytes",
            "child_bytes",
            "prediction_source",
            "prediction_error_bytes",
        }
        & captured.keys()
    )


def test_unavailable_readonly_profile_falls_back(phase_case, monkeypatch):
    import sqlite3

    from songe import api

    def unavailable(*args):
        raise sqlite3.OperationalError("owned synthetic profile unavailable")

    monkeypatch.setattr(api, "ReadOnlyStore", unavailable)
    assert fuse._export_admission(phase_case.config, phase_case.platform) == {}
