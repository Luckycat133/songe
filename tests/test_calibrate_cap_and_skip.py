from types import ModuleType, SimpleNamespace

import songe.backends as backends
import songe.memory as memory
import songe.platform as plat
import songe.schedule as sched
from songe.config import Config
from songe.log import Store
from songe.sleep import calibrate, calibration_state, prompts


def test_cap_teacher_target_default_and_env(monkeypatch):
    monkeypatch.delenv("SONGE_MAX_TEACHER_CALIBRATION_SEQUENCE", raising=False)
    assert calibrate._cap_teacher_target(0) == 0
    assert calibrate._cap_teacher_target(32768) == 32768
    assert calibrate._cap_teacher_target(65536) == 65536
    assert calibrate._cap_teacher_target(247000) == 65536

    monkeypatch.setenv("SONGE_MAX_TEACHER_CALIBRATION_SEQUENCE", "16384")
    assert calibrate._cap_teacher_target(247000) == 16384

    monkeypatch.setenv("SONGE_MAX_TEACHER_CALIBRATION_SEQUENCE", "0")
    assert calibrate._cap_teacher_target(247000) == 247000

    monkeypatch.setenv("SONGE_MAX_TEACHER_CALIBRATION_SEQUENCE", "not-an-int")
    assert calibrate._cap_teacher_target(247000) == 65536


def test_calibrate_skips_model_load_when_tokenizer_shows_pool_covered(tmp_path, monkeypatch):
    import sys

    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3_5_moe"}')
    (model_dir / "model.safetensors").write_bytes(b"stub")

    root = tmp_path / "inst"
    store = Store(root)
    cfg = Config(
        model=str(model_dir),
        backend="mlx",
        max_sequence=2048,
        response_tokens=384,
        token_chunk=8,
        accumulation=4,
    )
    cfg.save(root)

    fake_mem = memory.Snapshot(
        total=64_000_000_000, available=48_000_000_000, pressure="normal"
    )
    fake_plat = SimpleNamespace(
        name="darwin",
        memory=lambda: fake_mem,
        process_bytes=lambda pid: 0,
        data_dir=lambda: root,
    )
    monkeypatch.setattr(plat, "current", lambda: fake_plat)
    monkeypatch.setattr(
        sched,
        "probe",
        lambda p: SimpleNamespace(available=True, dict=lambda: {"available": True}),
    )
    monkeypatch.setattr(memory, "admit", lambda *a, **kw: fake_mem)
    monkeypatch.setattr(calibrate, "collect_calibration", lambda *a, **kw: None)

    existing_rows = [
        {
            "sequence": 2048,
            "response_tokens": 384,
            "token_chunk": 8,
            "accumulation": 4,
            "host_peak_bytes": 25_000_000_000,
            "device_peak_bytes": 0,
            "teacher_sequence": 10000,
            "step_seconds": 5.0,
            "score_seconds": 1.0,
        }
    ]
    store.set(
        "calibration",
        {
            "model": str(model_dir),
            "rows": existing_rows,
            "teacher_rows": [
                {
                    "teacher_sequence": 65536,
                    "host_peak_bytes": 22_000_000_000,
                    "device_peak_bytes": 0,
                }
            ],
            "capacity_limits": [],
            "memory_baseline": {"total": 64_000_000_000, "vram": []},
            "progress": {
                "complete": True,
                "policy": calibration_state.policy_key(cfg),
                "pool": "old-pool",
                "target_sequence": 2048,
                "measured_sequence": 2048,
                "teacher_target_sequence": 10000,
                "teacher_measured_sequence": 10000,
            },
        },
    )

    class ExplodingBackend:
        kind = "mlx"

        def __init__(self, *args, **kwargs):
            raise AssertionError(
                "Should NOT load 30GB model weights when pool is already covered"
            )

    monkeypatch.setattr(backends, "choose", lambda *a, **kw: ExplodingBackend)
    fake_tok_mod = ModuleType("mlx_lm.tokenizer_utils")
    fake_tok_mod.load_tokenizer = lambda path: SimpleNamespace(name="fake-tok")
    fake_mlx_lm = ModuleType("mlx_lm")
    fake_mlx_lm.tokenizer_utils = fake_tok_mod
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.tokenizer_utils", fake_tok_mod)
    monkeypatch.setattr(
        prompts, "paired_prompts", lambda tok, step, c, **kw: ([1] * 20, [1] * 40)
    )
    monkeypatch.setattr(
        calibration_state,
        "sample_pool",
        lambda store, cfg: [],
    )
    monkeypatch.setattr(
        calibration_state,
        "teacher_wanted",
        lambda saved: [],
    )
    monkeypatch.setattr(
        calibration_state,
        "measure_pool",
        lambda c, s, tok: (
            [
                {
                    "id": "s1",
                    "revision": 1,
                    "required_sequence": 512,
                    "teacher_sequence": 247000,
                }
            ],
            512,
            "new-pool",
        ),
    )
    monkeypatch.setattr(
        calibration_state,
        "progress",
        lambda c, saved, target, pool: {"complete": True, "pool": pool},
    )

    rows = calibrate._calibrate(cfg, root, (256, 512, 1024, 2048))
    assert rows == existing_rows
    updated = store.get("calibration")
    assert updated["progress"]["pool"] == "new-pool"
    assert updated["progress"]["complete"] is True
    assert updated["teacher_target_sequence"] == 65536
def test_calibrate_loads_weights_when_pool_not_covered(tmp_path, monkeypatch):
    import sys

    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3_5_moe"}')
    (model_dir / "model.safetensors").write_bytes(b"stub")

    root = tmp_path / "inst"
    store = Store(root)
    cfg = Config(
        model=str(model_dir),
        backend="mlx",
        max_sequence=2048,
        response_tokens=384,
        token_chunk=8,
        accumulation=4,
    )
    cfg.save(root)

    fake_mem = memory.Snapshot(
        total=64_000_000_000, available=48_000_000_000, pressure="normal"
    )
    fake_plat = SimpleNamespace(
        name="darwin",
        memory=lambda: fake_mem,
        process_bytes=lambda pid: 0,
        data_dir=lambda: root,
    )
    monkeypatch.setattr(plat, "current", lambda: fake_plat)
    monkeypatch.setattr(
        sched,
        "probe",
        lambda p: SimpleNamespace(available=True, dict=lambda: {"available": True}),
    )
    monkeypatch.setattr(memory, "admit", lambda *a, **kw: fake_mem)
    monkeypatch.setattr(calibrate, "collect_calibration", lambda *a, **kw: None)

    existing_rows = [
        {
            "sequence": 2048,
            "response_tokens": 384,
            "token_chunk": 8,
            "accumulation": 4,
            "host_peak_bytes": 25_000_000_000,
            "device_peak_bytes": 0,
            "teacher_sequence": 10000,
            "step_seconds": 5.0,
            "score_seconds": 1.0,
        }
    ]
    store.set(
        "calibration",
        {
            "model": str(model_dir),
            "rows": existing_rows,
            "teacher_rows": [
                {
                    "teacher_sequence": 65536,
                    "host_peak_bytes": 22_000_000_000,
                    "device_peak_bytes": 0,
                }
            ],
            "capacity_limits": [],
            "memory_baseline": {"total": 64_000_000_000, "vram": []},
            "progress": {
                "complete": True,
                "policy": calibration_state.policy_key(cfg),
                "pool": "old-pool",
                "target_sequence": 2048,
                "measured_sequence": 2048,
                "teacher_target_sequence": 10000,
                "teacher_measured_sequence": 10000,
            },
        },
    )

    loaded = []

    class RecordingBackend:
        kind = "mlx"

        def __init__(self, cfg_arg, callback, **kwargs):
            loaded.append(cfg_arg)
            self.tokenizer = SimpleNamespace(name="fake-tok")

        def prepare(self):
            pass

        def reset_peak_memory(self):
            pass

        def peak_memory(self):
            return 0

        def sample(self, *args, **kwargs):
            return [], [], {}

    monkeypatch.setattr(backends, "choose", lambda *a, **kw: RecordingBackend)
    fake_tok_mod = ModuleType("mlx_lm.tokenizer_utils")
    fake_tok_mod.load_tokenizer = lambda path: SimpleNamespace(name="fake-tok")
    fake_mlx_lm = ModuleType("mlx_lm")
    fake_mlx_lm.tokenizer_utils = fake_tok_mod
    monkeypatch.setitem(sys.modules, "mlx_lm", fake_mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.tokenizer_utils", fake_tok_mod)
    monkeypatch.setattr(
        prompts, "paired_prompts", lambda tok, step, c, **kw: ([1] * 20, [1] * 40)
    )
    monkeypatch.setattr(
        calibration_state,
        "measure_pool",
        lambda c, s, tok: (
            [
                {
                    "id": "s1",
                    "revision": 1,
                    "required_sequence": 512,
                    "teacher_sequence": 247000,
                }
            ],
            512,
            "new-pool",
        ),
    )
    monkeypatch.setattr(
        calibration_state,
        "progress",
        lambda c, saved, target, pool: {"complete": False, "pool": pool},
    )
    monkeypatch.setattr(calibrate, "measure_teachers", lambda *a, **kw: None)
    monkeypatch.setattr(calibrate, "save_progress", lambda *a, **kw: None)
    monkeypatch.setattr(calibrate, "mark_capacity_samples", lambda *a, **kw: None)
    monkeypatch.setattr(calibrate, "probe_sizes", lambda *a, **kw: iter(()))

    rows = calibrate._calibrate(cfg, root, (256, 512, 1024, 2048))
    assert rows == existing_rows
    assert len(loaded) == 1
