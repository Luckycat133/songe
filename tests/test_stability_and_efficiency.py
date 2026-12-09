"""Tests for stability and efficiency optimizations:
- Bounded teacher_rows selection for prepared/short-sample slices
- peak_correction relaxation on clean completed slices
- guard on_rss tracking
- New mlx-lm Qwen3.5 nested wrapper & Qwen4 MoE compatibility
- Direct-cloud SFD attachment & right_action fallback
- DualEngine idle serving unload & configurable cloud HTTP timeout
"""

from types import SimpleNamespace

from songe.config import Config
from songe.memory import GuardPolicy, Memory, Snapshot, guard
from songe.sleep.sizing import choose_size, relax_peak

GB = 10**9


def test_choose_size_respects_max_teacher_needed():
    cfg = Config(max_sequence=2048, response_tokens=384, token_chunk=32, accumulation=4)
    cal = {
        "rows": [
            {
                "sequence": 512,
                "response_tokens": 384,
                "token_chunk": 1,
                "accumulation": 4,
                "teacher_sequence": 512,
                "host_peak_bytes": 22 * GB,
                "device_peak_bytes": 0,
                "phase_peaks": {
                    "load": {"host_peak_bytes": 16 * GB, "device_peak_bytes": 0},
                    "teacher": {"host_peak_bytes": 18 * GB, "device_peak_bytes": 0},
                    "train": {"host_peak_bytes": 22 * GB, "device_peak_bytes": 0},
                },
            },
            {
                "sequence": 2048,
                "response_tokens": 384,
                "token_chunk": 32,
                "accumulation": 4,
                "teacher_sequence": 2048,
                "host_peak_bytes": 30 * GB,
                "device_peak_bytes": 0,
                "phase_peaks": {
                    "load": {"host_peak_bytes": 16 * GB, "device_peak_bytes": 0},
                    "teacher": {"host_peak_bytes": 25 * GB, "device_peak_bytes": 0},
                    "train": {"host_peak_bytes": 30 * GB, "device_peak_bytes": 0},
                },
            },
        ],
        "teacher_rows": [
            {"teacher_sequence": 15408, "host_peak_bytes": 22 * GB, "device_peak_bytes": 0},
            {"teacher_sequence": 247664, "host_peak_bytes": 42 * GB, "device_peak_bytes": 0},
        ],
    }
    sample = Snapshot(68 * GB, 55 * GB, "normal")

    # Without cap: greedily includes the 247K teacher row (42 GB).
    unbounded = choose_size(cfg, cal, sample, {})
    assert unbounded is not None
    assert unbounded["host_bytes"] == 42 * GB
    assert unbounded["max_teacher_sequence"] == 247664

    # With cap=9756: only includes the covering 15408 teacher row, keeping host_bytes at 30 GB!
    bounded = choose_size(cfg, cal, sample, {}, max_teacher_needed=9756)
    assert bounded is not None
    assert bounded["host_bytes"] == 30 * GB
    assert bounded["max_teacher_sequence"] == 15408


def test_relax_peak_gradually_lowers_stale_peak_correction():
    state = {"calibration": {"peak_correction": 1.346}}

    class MemStore:
        def get(self, k, default=None):
            return state.get(k, default)

        def set(self, k, v):
            state[k] = v

    store = MemStore()
    # Real peak is 18 GB vs raw 30 GB -> target = 1.0, halfway = 1.173
    new_f = relax_peak(store, 18 * GB, 30 * GB)
    assert new_f == 1.173
    assert state["calibration"]["peak_correction"] == 1.173

    # Repeated clean runs converge cleanly back to 1.0 and remove the stale key.
    for _ in range(10):
        relax_peak(store, 18 * GB, 30 * GB)
    assert "peak_correction" not in state["calibration"]


def test_guard_on_rss_callback_records_peak():
    observed_rss = []
    baseline = Memory(64 * GB, 50 * GB, "normal")
    rss_values = iter([10 * GB, 17 * GB, 15 * GB])

    class FakeProc:
        pid = 12345
        returncode = None

        def poll(self):
            return self.returncode

    proc = FakeProc()
    samples = [baseline, baseline, baseline]

    class FakePlatform:
        name = "darwin"

        def memory(self):
            if not samples:
                proc.returncode = 0
                return baseline
            return samples.pop(0)

        def accelerators(self):
            return []

        def process_bytes(self, pid):
            val = next(rss_values, 15 * GB)
            if not samples:
                proc.returncode = 0
            return val

    guard(
        proc,
        FakePlatform(),
        policy=GuardPolicy(min_interval=0.01, max_interval=0.01, grace_seconds=0.05),
        baseline=baseline,
        margin_bytes=6 * GB,
        predicted_peak_bytes=30 * GB,
        on_rss=observed_rss.append,
    )
    assert max(observed_rss) == 17 * GB


def test_compat_gated_delta_patches_new_mlx_lm_recurrent_layout(monkeypatch):
    import sys
    from types import ModuleType

    from songe.sleep import compat

    fake_rec = ModuleType("mlx_lm.layers.recurrent")
    fake_rec.gated_delta_ops = lambda *a, **kw: None
    monkeypatch.setitem(sys.modules, "mlx_lm.layers.recurrent", fake_rec)
    monkeypatch.setattr(compat.mx, "fast", SimpleNamespace(gated_delta_update=lambda *a: (a[0], a[4])), raising=False)

    assert compat._gated_delta() is True
    assert getattr(fake_rec.gated_delta_ops, "__songe__", False) is True


def test_mlx_hidden_forward_and_head_support_nested_language_model_wrapper():
    from songe.backends.mlx import Backend

    class FakeEmbed:
        def as_linear(self, x):
            return ("tied", x)

    class FakeLM:
        def __init__(self):
            self.embed_tokens = FakeEmbed()

        def __call__(self, ids, **kwargs):
            return ("hidden", ids, kwargs)

    class NonCallableWrapper:
        def __init__(self):
            self.language_model = FakeLM()

    class FakeModel:
        def __init__(self, tied):
            self.model_type = "qwen3_5"
            self.args = SimpleNamespace(text=SimpleNamespace(tie_word_embeddings=tied))
            self.model = NonCallableWrapper()
            if not tied:
                self.lm_head = lambda h: ("untied", h)

    learner = object.__new__(Backend)
    learner.model = FakeModel(tied=False)
    assert learner._hidden_forward([1, 2], cache="c") == ("hidden", [1, 2], {"cache": "c"})
    assert learner.head("h") == ("untied", "h")

    learner.model = FakeModel(tied=True)
    assert learner.head("h") == ("tied", "h")


def test_sfd_attach_uses_direct_cloud_answer_and_supports_right_action_scenes(tmp_path, monkeypatch):
    import asyncio

    from songe.practice import sfd

    seen_step_due = []

    def fake_cloud_answer(store, context, tools, lesson, step=""):
        seen_step_due.append(step)
        return {
            "say": "Writing helper script.",
            "tool_calls": [{"type": "function", "function": {"name": "write", "arguments": "{\"path\":\"run.ps1\"}"}}],
        }

    monkeypatch.setattr(sfd, "cloud_answer", fake_cloud_answer)

    class FakeReader:
        server = "splash"

        async def reply(self, messages, **kw):
            raise AssertionError("local rewrite should not be called in direct-cloud SFD mode")

    store = SimpleNamespace(root=tmp_path)
    row = {
        "id": "row-1",
        "messages": [{"role": "user", "content": "Move files using PowerShell."}],
        "tools": [{"type": "function", "function": {"name": "write", "parameters": {}}}],
        "scene": {"right_action": "Write a .ps1 script using write tool."},
        "teacher_note": "Use a .ps1 file.",
    }
    state = {"on": True}
    ok = asyncio.run(sfd.attach(store, FakeReader(), row, "Use .ps1 scripts.", state))
    assert ok is True
    assert seen_step_due == ["Write a .ps1 script using write tool."]
    assert row["sfd"]["version"] == "cloud"
    assert "run.ps1" in row["sfd"]["text"]
    assert "dropped" not in row["sfd"]
    assert "A reference response for this situation" in row["teacher_note"]


def test_cloud_client_timeout_env_override(monkeypatch):
    from songe.cloud import client

    monkeypatch.delenv("SONGE_CLOUD_TIMEOUT", raising=False)
    assert client._timeout().read == client.TIMEOUT.read
    monkeypatch.setenv("SONGE_CLOUD_TIMEOUT", "300")
    assert client._timeout().read == 300.0
    monkeypatch.setenv("SONGE_CLOUD_TIMEOUT", "not-a-number")
    assert client._timeout().read == client.TIMEOUT.read


def test_dual_engine_unload_idle_serving_releases_after_10_minutes():
    import asyncio
    import time

    from songe.dual_engine import DualEngine

    stopped = []
    parked = []
    released = []

    class FakeSplash:
        process = SimpleNamespace(returncode=None)

        async def stop(self):
            stopped.append(True)
            self.process = None

    class FakeNative:
        async def park(self):
            parked.append(True)

    class FakeLease:
        def release(self):
            released.append(True)

    de = object.__new__(DualEngine)
    de.transition = asyncio.Lock()
    de.chat_waking = False
    de.active = 0
    de.engine_key = ("splash", "m", "rev", "art", "srev")
    de.native_active = False
    de.reader_route = {"url": "x"}
    de.splash = FakeSplash()
    de.native = FakeNative()
    de.lease = FakeLease()
    de.scheduler = SimpleNamespace(
        last_traffic=time.monotonic() - 120.0,
        in_flight={},
        process=None,
        reading_task=None,
        review_task=None,
    )

    # Under 10 minutes: stays resident
    assert asyncio.run(de.unload_idle_serving(600.0)) is False
    assert not stopped

    # Over 10 minutes: unloads cleanly and releases lease
    de.scheduler.last_traffic = time.monotonic() - 605.0
    assert asyncio.run(de.unload_idle_serving(600.0)) is True
    assert stopped == [True]
    assert released == [True]
    assert de.engine_key is None
    assert de.reader_route is None

    # A bare native learning reservation (native_active=True, engine_key=None)
    # must NOT be torn down by unload_idle_serving (avoids thrash during memory_wait).
    de.native_active = True
    de.engine_key = None
    assert asyncio.run(de.unload_idle_serving(600.0)) is False
    assert not parked


def test_prepared_memory_upper_bound_falls_back_when_revision_changed():
    from songe.sleep.prepared_memory import _step_teacher_upper_bound

    step = {"id": "s1", "messages": [{"role": "user", "content": "hello world" * 100}]}
    # Exact match wins when present
    assert _step_teacher_upper_bound(step, {("s1", "rev1"): 4321}, lambda _: "rev1") == 4321
    # Missing revision uses conservative char/2 upper bound instead of None
    est = _step_teacher_upper_bound(step, {}, lambda _: "rev2")
    assert est >= 1024
    assert est < 5000


def test_worker_admits_gate_heldout_and_drift_only_after_training():
    from pathlib import Path

    worker_src = (
        Path(__file__).resolve().parent.parent / "src" / "songe" / "sleep" / "worker.py"
    ).read_text(encoding="utf-8")
    trained_pos = worker_src.index('journal.unit("trained", consolidate)')
    admit_heldout_pos = worker_src.index(
        "heldout = admission.admit(heldout, backend.tokenizer, full_context=True)"
    )
    admit_drift_pos = worker_src.index(
        "drift_set = admission.admit(raw_drift, backend.tokenizer, full_context=checking)"
    )
    gate_drift_pos = worker_src.index('raw_drift = journal.unit("gate-drift"')
    # gate-drift.json is still materialized before training (check_resume expects it),
    # while heldout/drift teacher-length admission runs only in the check phase.
    assert gate_drift_pos < trained_pos
    assert admit_drift_pos > trained_pos
    assert admit_heldout_pos > trained_pos


def test_owned_splash_ensure_skips_memory_admit_for_foreground_serving(monkeypatch, tmp_path):
    import asyncio
    import json
    import socket

    import songe.memory as songe_memory
    from songe.dual_engine import OwnedSplash
    from songe.upstream import protection, supervisor

    admit_calls = []
    guard_calls = []
    monkeypatch.setattr(protection, "admit", lambda *a, **kw: admit_calls.append(a))
    monkeypatch.setattr(protection, "load_seconds", lambda *a, **kw: 10.0)
    monkeypatch.setattr(songe_memory, "guard", lambda *a, **kw: guard_calls.append(a))
    monkeypatch.setattr(supervisor, "owns_endpoint", lambda *a, **kw: True)

    class FakeStdin:
        def write(self, data):
            pass

        async def drain(self):
            pass

        def close(self):
            pass

    class FakeStdout:
        async def readline(self):
            return json.dumps({"pid": 99999, "create_time": 1234.5}).encode() + b"\n"

    class FakeProc:
        pid = 99999
        returncode = None
        stdin = FakeStdin()
        stdout = FakeStdout()

    async def fake_exec(*args, **kwargs):
        return FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "ready": True,
                "instance": {"id": "i1", "model": "splash/qwen4-35b-a3b"},
                "memory_plan": {"model": {"model_name": str(tmp_path)}},
            }

    class FakeClient:
        async def get(self, url, timeout=5):
            return FakeResp()

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cfg = SimpleNamespace(upstream_timeout=5.0, guard_grace_seconds=1.0)
    splash = OwnedSplash(cfg, tmp_path, "/usr/bin/true", FakeClient())
    binding = {
        "model": "splash/qwen4-35b-a3b",
        "artifact": str(tmp_path),
        "draft": str(tmp_path),
        "port": port,
        "persistent_cache": False,
    }
    asyncio.run(splash.ensure(binding, serving=True))
    assert admit_calls == []
    assert guard_calls == []
    assert splash.guard_task is None
    assert splash.binding == binding


def test_compat_qwen4_exp_patches_stop_gradient(monkeypatch):
    import sys
    from types import ModuleType

    from songe.sleep import compat

    stopped = []
    fake_mx = SimpleNamespace(stop_gradient=lambda v: (stopped.append(v), ("stopped", v))[1])
    monkeypatch.setattr(compat, "mx", fake_mx)

    class FakeNGram:
        def __call__(self, ids, cache=None, *, extra=None):
            return ("ngram", ids, cache, extra)

    fake_mod = ModuleType("mlx_lm.models.qwen4_exp.layers")
    fake_mod.NGramEmbedding = FakeNGram
    monkeypatch.setitem(sys.modules, "mlx_lm.models.qwen4_exp.layers", fake_mod)

    assert compat._qwen4_exp() is True
    assert FakeNGram()("ids-val", "c", extra=1) == ("ngram", ("stopped", "ids-val"), "c", 1)
    # Idempotent on second call
    assert compat._qwen4_exp() is False


def test_quick_words_and_similar_cached_semantics():
    from songe import quick

    assert quick.normal("Please fix the bug") == "fix the bug"
    assert quick.words("Running tests quickly") == {"runn", "test", "quick"}
    assert quick.similar("Fix the bug now", "Fix the bug immediately") is True
    assert quick.similar("Fix the bug", "Completely unrelated sentence") is False


def test_default_ram_reserve_caps_on_high_memory_hosts():
    from songe.platform import Memory
    from songe.sleep.sizing import (
        RAM_RESERVE_MAX_BYTES,
        PressureHistory,
        default_reserve,
    )

    assert default_reserve(24 * GB) == int(24 * GB * 0.10)
    assert default_reserve(68 * GB) == RAM_RESERVE_MAX_BYTES
    assert default_reserve(192 * GB) == RAM_RESERVE_MAX_BYTES
    # Critical boundary above the cap still takes precedence.
    history = PressureHistory(
        {"critical_boundary": {"warning_available": 6 * GB, "transition_width": 1 * GB}}
    )
    assert history.margin_for(Memory(68 * GB, 40 * GB, "normal")) == 7 * GB


def test_judged_guide_filters_harness_and_empty_hindsight_and_interleaves_practice():
    from songe.sleep import judged

    # Pure harness XML notifications and tool-only hindsight produce empty guide.
    bg_step = {
        "id": "r-bg",
        "conversation": "c-bg",
        "context": [
            {"role": "user", "content": "Run the tests"},
            {"role": "user", "content": "<system-update>Today is Wed</system-update>"},
        ],
        "hindsight": [
            {
                "role": "user",
                "content": '<background-result kind="shell" id="sh_1" status="completed">ok</background-result>',
            }
        ],
    }
    tool_only = {
        "id": "r-tool",
        "conversation": "c-tool",
        "context": [{"role": "user", "content": "Check git status"}],
        "hindsight": [{"role": "tool", "content": '{"exit_code": 0}'}],
    }
    mixed_real = {
        "id": "r-mixed",
        "conversation": "c-mixed",
        "context": [{"role": "user", "content": "Install deps"}],
        "hindsight": [
            {
                "role": "user",
                "content": "<system-reminder>hook</system-reminder>\nPlease use uv instead of pip.",
            }
        ],
    }
    html_user = {
        "id": "r-html",
        "conversation": "c-html",
        "context": [{"role": "user", "content": "Fix <div> layout"}],
        "hindsight": [{"role": "user", "content": "Keep the <div> semantic."}],
    }
    assert judged.guide_of(bg_step) == ""
    assert judged.request_of(bg_step) == "Run the tests"
    assert judged.guide_of(tool_only) == ""
    assert judged.guide_of(mixed_real) == "Please use uv instead of pip."
    assert judged.guide_of(html_user) == "Keep the <div> semantic."

    # 30 real units + 6 practice units: practice units are interleaved, never starved.
    many_real = [
        {
            "id": f"real-{i}",
            "conversation": f"rc-{i}",
            "hindsight": [{"role": "user", "content": f"real feedback {i}"}],
        }
        for i in range(30)
    ]
    practice_units = [
        {
            "id": f"prac-{i}",
            "conversation": f"signal:s{i}",
            "practice": True,
            "lesson": f"lesson {i}",
            "hindsight": [{"role": "user", "content": f"teacher note {i}"}],
        }
        for i in range(6)
    ]
    picked = judged.moments([bg_step, tool_only] + many_real + practice_units)
    picked_ids = {s["id"] for s in picked}
    assert "r-bg" not in picked_ids
    assert "r-tool" not in picked_ids
    assert len(picked) == judged.MOMENTS
    assert {f"prac-{i}" for i in range(6)} <= picked_ids


def test_compat_inkling_folds_message_input_inside_checkpoint(monkeypatch):
    import sys
    from types import ModuleType

    from songe.sleep import compat

    calls = []

    class FakeDecoderLayer:
        def __call__(self, h, bs, *, cache=None, conv_mask=None, messages=None):
            calls.append(("decoder", messages))
            return h, bs

        def trainable_parameters(self):
            return {}

        def update(self, _params):
            pass

    class FakeTextModel:
        def __init__(self, training=True):
            self.training = training
            self.args = SimpleNamespace(
                loop_core=slice(1, 2),
                loop_config={"num_passes": 2},
            )
            self.layers = [FakeDecoderLayer(), FakeDecoderLayer(), FakeDecoderLayer()]

        def message_input(self, bank, idx):
            calls.append(("msg", idx))
            return ("msgs", idx)

        def _run_loop(self, h, cache, conv_mask):
            calls.append(("orig", None))
            return h, None

    layers_mod = ModuleType("mlx_lm.models.inkling2.layers")
    layers_mod._use_kernels = lambda: True
    layers_mod._attention_reference = lambda *a, **k: a[0]
    layers_mod.DecoderLayer = FakeDecoderLayer
    layers_mod.unweighted_rms_norm = lambda x: x

    model_mod = ModuleType("mlx_lm.models.inkling2.model")
    model_mod.TextModel = FakeTextModel

    fake_mx = SimpleNamespace(
        float32="f32",
        checkpoint=lambda fn: fn,
        stop_gradient=lambda x: x,
        concatenate=lambda xs, axis=0: xs[0],
    )
    monkeypatch.setattr(compat, "mx", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.inkling2.layers", layers_mod)
    monkeypatch.setitem(sys.modules, "mlx_lm.models.inkling2.model", model_mod)

    assert compat._inkling() is True

    # Eval mode preserves original uncheckpointed loop.
    eval_m = FakeTextModel(training=False)
    eval_m._run_loop("h", [None] * 4, None)
    assert calls == [("orig", None)]

    # Training mode folds message_input inside checkpointed DecoderLayer call on loop_pass > 0.
    calls.clear()

    class FakeArr:
        shape = (1,)

        def astype(self, _):
            return self

        def __getitem__(self, _):
            return self

    train_m = FakeTextModel(training=True)
    # Give prelude a non-None block_states via a stub first layer
    orig_call = FakeDecoderLayer.__call__

    def with_bs(self, h, bs, *, cache=None, conv_mask=None, messages=None):
        orig_call(self, h, bs, cache=cache, conv_mask=conv_mask, messages=messages)
        return FakeArr(), FakeArr()

    FakeDecoderLayer.__call__ = with_bs
    # Re-apply shouldn't double-wrap, and folded loop calls captured orig_decoder_call.
    train_m.layers[0] = FakeDecoderLayer()
    # Direct smoke on pass 0 + pass 1 via FakeArr:
    train_m._run_loop(FakeArr(), [None] * 4, None)
    assert any(kind == "msg" for kind, _ in calls)


def test_prepare_text_only_model_drops_vision_and_mmaps_ngram(tmp_path, monkeypatch):
    import json
    import struct

    import mlx.core as mx
    import mlx.nn as nn
    import numpy as np
    from mlx.utils import tree_flatten

    from songe.backends import mlx_weight_io

    # Build a tiny safetensors file with 1 quantized ngram table (4 rows, dim=64).
    w = np.arange(4 * 8, dtype=np.uint32).reshape(4, 8)
    s = np.ones((4, 1), dtype=np.uint16) * 0x3F80  # bf16 1.0
    b = np.zeros((4, 1), dtype=np.uint16)
    prefix = "ple.ngram_embedding.0"
    raw_chunks = [
        (f"{prefix}.weight", "U32", list(w.shape), w.tobytes()),
        (f"{prefix}.scales", "BF16", list(s.shape), s.tobytes()),
        (f"{prefix}.biases", "BF16", list(b.shape), b.tobytes()),
    ]
    header, offset, blobs = {}, 0, []
    for k, dt, shape, data in raw_chunks:
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    hbytes = json.dumps(header).encode("utf-8")
    (tmp_path / "model-00001.safetensors").write_bytes(
        struct.pack("<Q", len(hbytes)) + hbytes + b"".join(blobs)
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001.safetensors" for k, *_ in raw_chunks}}),
        encoding="utf-8",
    )

    class FakeQuantEmb(nn.Module):
        def __init__(self):
            super().__init__()
            self.group_size, self.bits, self.mode = 64, 4, "affine"
            self.weight = mx.array(w)
            self.scales = mx.array(s).view(mx.bfloat16)
            self.biases = mx.array(b).view(mx.bfloat16)

    class FakePLE(nn.Module):
        def __init__(self):
            super().__init__()
            self.ngram_embedding = [FakeQuantEmb()]

    class FakeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.Linear(4, 4)
            self.ple = FakePLE()

    model = FakeModel()
    monkeypatch.setattr(mlx_weight_io, "_NGRAM_MMAP_MIN_BYTES", 1)
    info = mlx_weight_io.prepare_text_only_model(mx, model, tmp_path)
    assert info == {"dropped_vision": True, "mmapped_ngram_tables": 1}
    assert model.vision_tower is None
    assert tree_flatten(model.parameters()) == []

    idx = mx.array([[0, 2]])
    got = model.ple.ngram_embedding[0](idx)
    ref = mx.dequantize(
        mx.array(w[[0, 2]]),
        mx.array(s[[0, 2]]).view(mx.bfloat16),
        mx.array(b[[0, 2]]).view(mx.bfloat16),
        group_size=64,
        bits=4,
        mode="affine",
    )
    mx.eval(got, ref)
    assert float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))) == 0.0

    # Verify precompute_ngram_embeddings caches emb outside value_and_grad
    calls = []

    class FakeNGram(nn.Module):
        def __init__(self, emb):
            super().__init__()
            self.ngram_embedding = [emb]
            self._songe_mmapped = True

        def __call__(self, ids, cache=None):
            pre = getattr(self, "_songe_precomputed", None)
            if pre is not None:
                return pre
            calls.append(1)
            return self.ngram_embedding[0](ids)

    ng = FakeNGram(model.ple.ngram_embedding[0])
    host = SimpleNamespace(layers=[SimpleNamespace(ple=SimpleNamespace(ple_embedding=ng))])
    with mlx_weight_io.precompute_ngram_embeddings(mx, host, idx):
        out1 = ng(idx)
        out2 = ng(idx)
    assert len(calls) == 1
    assert out1 is out2
    assert getattr(ng, "_songe_precomputed", None) is None


def test_weight_io_policy_uses_explicit_version_not_source_bytes(tmp_path):
    from songe.backends import mlx_weight_io
    from songe.config import Config
    from songe.sleep import calibration_state

    model = tmp_path / "m"
    model.mkdir()
    (model / "model.safetensors").write_bytes(b"stub")
    cfg = Config(model=str(model), backend="mlx")
    policy = calibration_state.weight_io_policy(cfg)
    assert policy == {"name": mlx_weight_io.WEIGHT_IO_POLICY}
    assert "sha256" not in policy
    assert "caller_sha256" not in policy


def test_cloud_fallback_and_local_401_stays_enabled(tmp_path, monkeypatch):
    import httpx
    import pytest

    from songe import cloud
    from songe.cloud import client, keys, ledger
    from songe.log import Store

    store = Store(tmp_path / "inst")
    monkeypatch.setattr(keys, "BACKEND", False)
    keys.save(store.root, "local-key")
    keys.save_fallback(store.root, "sk-or-test-free")
    cloud.save(
        store,
        cloud.CloudSettings(
            enabled=True,
            provider="custom",
            base_url="http://127.0.0.1:18090/v1",
            model="gemini-4-carbon",
            disclaimer_version=99,
            fallback_provider="openrouter",
            fallback_model="nvidia/nemotron-3.5-super-vl:free",
        ),
    )

    seen_urls = []

    def handler(request):
        seen_urls.append(str(request.url))
        if "127.0.0.1:18090" in str(request.url):
            return httpx.Response(401, json={"error": {"message": "cookie expired"}})
        return httpx.Response(
            200,
            json={
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "choices": [{"message": {"content": "YES"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "cost": 0.0},
            },
        )

    monkeypatch.setattr(client, "TRANSPORT", httpx.MockTransport(handler))
    reply = cloud.complete(store, [{"role": "user", "content": "hi"}], purpose="judge")
    assert reply.text == "YES"
    assert reply.model == "nvidia/nemotron-3.5-super-vl:free"
    assert cloud.load(store).enabled is True
    assert any("127.0.0.1:18090" in u for u in seen_urls)
    assert any("openrouter.ai" in u for u in seen_urls)

    # Even when both primary (local 401) and fallback (429) fail, local gateway stays enabled.
    def both_fail(request):
        if "127.0.0.1:18090" in str(request.url):
            return httpx.Response(401, json={"error": {"message": "cookie expired"}})
        return httpx.Response(429, json={"error": {"message": "rate limited"}})

    monkeypatch.setattr(client, "TRANSPORT", httpx.MockTransport(both_fail))
    with pytest.raises(cloud.Unavailable):
        cloud.complete(store, [{"role": "user", "content": "hi"}], purpose="judge")
    assert cloud.load(store).enabled is True
    assert len(ledger.calls(store)) >= 3


def test_calibrate_skips_model_load_when_tokenizer_shows_pool_covered(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    import songe.backends as backends
    import songe.memory as memory
    import songe.platform as plat
    import songe.schedule as sched
    from songe.config import Config
    from songe.log import Store
    from songe.sleep import calibrate, calibration_state, prompts

    model_dir = tmp_path / "m"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "qwen3_5_moe"}')
    (model_dir / "model.safetensors").write_bytes(b"stub")

    root = tmp_path / "inst"
    store = Store(root)
    cfg = Config(model=str(model_dir), backend="mlx", max_sequence=2048, response_tokens=384, token_chunk=8)
    cfg.save(root)

    fake_mem = memory.Snapshot(total=64_000_000_000, available=48_000_000_000, pressure="normal")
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
            "teacher_rows": [{"teacher_sequence": 10000, "host_peak_bytes": 22_000_000_000, "device_peak_bytes": 0}],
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
            raise AssertionError("Should NOT load 30GB model weights when pool is already covered")

    monkeypatch.setattr(backends, "choose", lambda *a, **kw: ExplodingBackend)
    fake_tok_mod = ModuleType("mlx_lm.tokenizer_utils")
    fake_tok_mod.load_tokenizer = lambda path: SimpleNamespace(name="fake-tok")
    monkeypatch.setitem(sys.modules, "mlx_lm.tokenizer_utils", fake_tok_mod)
    monkeypatch.setattr(prompts, "paired_prompts", lambda tok, step, c, **kw: ([1] * 20, [1] * 40))
    monkeypatch.setattr(
        calibration_state,
        "measure_pool",
        lambda c, s, tok, prev=(): (
            [{"id": "s1", "revision": 1, "required_sequence": 512, "teacher_sequence": 4000}],
            512,
            "new-pool",
        ),
    )

    rows = calibrate._calibrate(cfg, root, (256, 512, 1024, 2048))
    assert rows == existing_rows
    updated = store.get("calibration")
    assert updated["progress"]["pool"] == "new-pool"
    assert updated["progress"]["complete"] is True


def test_evaluate_skips_lazy_heldout_refs_when_rows_false():
    from songe.sleep.evaluate import evaluate

    called = []

    def lazy_refs():
        called.append("refs")
        return []

    class FakeCandidate:
        config = SimpleNamespace(min_drift=10, general_drift_limit=0.05)

        def check(self):
            pass

    drift = evaluate(
        None,
        FakeCandidate(),
        lazy_refs,
        lambda: [],
        drift_refs=[],
        identical=True,
        rows=False,
    )
    assert drift is None
    assert called == []


def test_bound_judged_heldout_caps_unjudged_and_preserves_kl_only():
    from songe.sleep import worker

    judged_4 = [
        {"id": f"j-{i}", "conversation": f"cj-{i}", "teacher_sequence": 60000}
        for i in range(4)
    ]
    judged_24 = [
        {"id": f"j-{i}", "conversation": f"cj-{i}", "teacher_sequence": 4096}
        for i in range(24)
    ]
    huge_unjudged = [
        {"id": f"huge-{i}", "conversation": f"ch-{i}", "teacher_sequence": 40000}
        for i in range(10)
    ]
    short_unjudged = [
        {"id": f"short-{i}", "conversation": f"cs-{i}", "teacher_sequence": 2048}
        for i in range(110)
    ]

    # Non-judged / KL-only gate (empty moment_ids): keeps full heldout unchanged.
    full = judged_4 + huge_unjudged + short_unjudged
    assert worker.bound_judged_heldout(full, set()) == full

    # Judged gate with 4 moments (even >32K) + 120 unjudged: keeps all 4 judged
    # moments + 12 short unjudged steps (target=16), skipping >32K unjudged.
    bounded_small = worker.bound_judged_heldout(full, {s["id"] for s in judged_4})
    assert len(bounded_small) == worker.JUDGED_HELDOUT_TARGET
    ids_small = [s["id"] for s in bounded_small]
    assert ids_small[:4] == [f"j-{i}" for i in range(4)]
    assert not any(sid.startswith("huge-") for sid in ids_small)
    assert ids_small[4:] == [f"short-{i}" for i in range(worker.JUDGED_HELDOUT_TARGET - 4)]

    # Judged gate with 24 moments >= target (16) + 120 unjudged: keeps all 24
    # judged moments and 0 unjudged steps.
    full_24 = judged_24 + huge_unjudged + short_unjudged
    bounded_24 = worker.bound_judged_heldout(full_24, {s["id"] for s in judged_24})
    assert [s["id"] for s in bounded_24] == [f"j-{i}" for i in range(24)]


def test_dreams_gate_heldout_refs_bounds_unjudged_steps_and_progress(config, store, monkeypatch):
    from songe.platform import Accel
    from songe.sleep import evaluate as evaluate_mod
    from songe.sleep import gate, judged, worker
    from songe.sleep.gate import Decision
    from tests.test_dreams_cycle import Model, add_practice
    from tests.test_schedule import good

    Model.pools, Model.trained_units = [], []
    config.learning = "dreams"
    config.upstream, config.calibration_available = "mlx", True
    config.min_train = config.min_heldout = config.min_new = 1
    config.slice_limit = 100
    config.example_limit = 0

    # 120 held-out real steps across 120 conversations: judged.moments() picks 24,
    # leaving 96+ unjudged steps that must NOT all be sampled in heldout_refs().
    steps = [
        {
            "id": f"held-{i}",
            "source_id": 10 + i,
            "conversation": f"conv-{i}",
            "split": "heldout",
            "context": [{"role": "user", "content": f"Fix issue {i}"}],
            "hindsight": [{"role": "user", "content": f"Use fix {i}"}],
            "tools": [],
        }
        for i in range(120)
    ]
    store.sync_steps(steps)
    add_practice(store, 3)
    monkeypatch.setattr(worker, "probe", lambda: good())
    monkeypatch.setattr(
        worker,
        "current",
        lambda: SimpleNamespace(name="darwin", accelerators=lambda: [Accel("metal", "stand-in")]),
    )
    class JudgedModel(Model):
        def sample(self, prompt, seed=0, **kwargs):
            return super().sample(prompt, seed=seed)

    monkeypatch.setattr(worker, "choose", lambda *a: JudgedModel)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    anchors = worker.general_steps()[:1]
    monkeypatch.setattr(worker, "general_steps", lambda: anchors)

    sampled_heldout_ids = []
    real_references = evaluate_mod.references

    def spy_references(base, ref_steps, *, cache=None):
        for s in ref_steps:
            if s.get("split") == "heldout":
                sampled_heldout_ids.append(s["id"])
        return real_references(base, ref_steps, cache=cache)

    monkeypatch.setattr(evaluate_mod, "references", spy_references)

    def reject(scaled, before, *a, **kw):
        before()  # triggers heldout_refs() and incumbent rows
        return None, Decision(False, "Test rejection"), {}

    monkeypatch.setattr(gate, "choose_scale", reject)

    worker.run(config, store)
    assert len(sampled_heldout_ids) == judged.MOMENTS
    assert len(sampled_heldout_ids) < 120
    # Every judged moment is preserved in sampled heldout references.
    progress = store.nights()[-1]["record"]["data_progress"]
    assert progress["phase"] == "check" and progress["unit"] == "measured"
    assert progress["completed"] * 3 == progress["total"] * 2 > 0
    # Total reflects bounded 24 heldout + 1 anchor = 25 per pass * 3 passes = 75.
    assert progress["total"] == (judged.MOMENTS + len(anchors)) * 3














