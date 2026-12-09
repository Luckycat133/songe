import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

from ..config import Config, data_dir
from .fusion_profile import profile as full_fusion_profile
from ..log import Store
from ..storage import write_json


MAX_TEACHER_CALIBRATION_SEQUENCE = 65536


def _cap_teacher_target(target: int) -> int:
    """Cap synthetic teacher calibration length so a single giant tool-dump
    session (e.g. 247K tokens) cannot force swap-thrashing probes on unified
    memory. Longer real steps are already deferred cleanly by worker admission."""
    raw = os.environ.get("SONGE_MAX_TEACHER_CALIBRATION_SEQUENCE")
    try:
        cap = int(raw) if raw else MAX_TEACHER_CALIBRATION_SEQUENCE
    except ValueError:
        cap = MAX_TEACHER_CALIBRATION_SEQUENCE
    return min(target, cap) if cap > 0 else target


def full_length_sampler(backend):
    """Measure the requested response budget even when the model emits EOS."""
    return getattr(backend, "sample_full_length", backend.sample)


def costs(row, accumulation, response_tokens):
    """Measured optimizer/score costs, for slice planning and display only."""
    step = (
        row["step_seconds"]
        * accumulation
        / row.get("accumulation", 1)
        * max(
            1,
            response_tokens
            / row.get("sample_max_tokens", row.get("response_tokens", response_tokens)),
        )
    )
    # Legacy measurements without a forward pass can size optimizer units,
    # but do not supply a scoring ETA.
    score = (
        response_tokens / row["generation_tps"] + row["forward_seconds"]
        if "forward_seconds" in row
        else 0
    )
    return step, score


def derive(
    rows,
    free_gb,
    accumulation=4,
    response_tokens=128,
    *,
    device_free_gb=float("inf"),
):
    usable = [
        r
        for r in rows
        if r.get("step_seconds", 0) > 0
        and r.get(
            "host_peak_bytes",
            r.get("phase_peak_memory_gb", r.get("peak_memory_gb", 0)) * 1e9,
        )
        <= free_gb * 1e9
        and r.get("device_peak_bytes", 0) <= device_free_gb * 1e9
    ]
    if not usable:
        raise ValueError("No sequence length fits the measured memory budget")
    from .sizing import dimensions

    full_response = [r for r in usable if dimensions(r)[1] >= response_tokens]
    row = max(full_response or usable, key=dimensions)
    response_tokens = row.get(
        "response_tokens", min(response_tokens, row["sequence"] - 1)
    )
    step_seconds, score_seconds = costs(row, accumulation, response_tokens)
    return {
        "max_sequence": row["sequence"],
        "response_tokens": response_tokens,
        "token_chunk": min(row.get("token_chunk", 1), response_tokens),
        "accumulation": accumulation,
        "calibrated_step_seconds": step_seconds,
        "calibrated_score_seconds": score_seconds,
        "calibrated_peak_gb": row.get(
            "host_peak_bytes",
            row.get("phase_peak_memory_gb", row.get("peak_memory_gb", 0)) * 1e9,
        )
        / 1e9,
        "calibrated_host_gb": row.get(
            "host_peak_bytes",
            row.get("phase_peak_memory_gb", row.get("peak_memory_gb", 0)) * 1e9,
        )
        / 1e9,
        "calibrated_device_gb": row.get("device_peak_bytes", 0) / 1e9,
        "calibration_available": True,
    }


def calibrate(config, root, lengths=(256, 512, 1024, 2048)):
    """Public entry always isolates the allocation-heavy calibration."""
    from ..memory import (
        MemoryPressure,
        TrainingPlatform,
        guarded_run,
        record_memory_stop,
    )
    from ..platform import current
    from ..telemetry import configure

    configure(root)
    config.save(root)
    store = Store(root).scoped(config.model_key) if config.model_key else Store(root)
    from .sizing import PressureHistory

    history = PressureHistory(store.get("memory_pressure_history", {}))
    first_sample = True

    def observe(sample):
        nonlocal first_sample
        if first_sample or getattr(sample, "paging_noise", None):
            store.set("last_memory_baseline", asdict(sample))
            first_sample = False
        history.observe(sample)
        store.set("memory_pressure_history", history.data)

    try:
        result = guarded_run(
            [
                sys.executable,
                "-m",
                "songe.sleep.calibrate",
                "--data-dir",
                str(root),
                "--lengths",
                ",".join(map(str, lengths)),
                "--child",
                *(["--model-key", config.model_key] if config.model_key else []),
            ],
            platform=TrainingPlatform(current(), config),
            on_sample=observe,
            pressure_data=history.data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode:
            from ..telemetry import failure_hint, log_child_stderr

            log_child_stderr(getattr(result, "stderr", None))
            if not record_buffer_ceiling(store, getattr(result, "stderr", None)):
                raise RuntimeError(failure_hint("Calibration child", root))
            if not store.get("calibration", {}).get("rows"):
                return []
    except MemoryPressure as exc:
        record_memory_stop(store, exc, calibration=True)
        # Completed small configurations remain usable when a larger probe
        # reaches pressure. The guard has already stopped the allocating child.
        if not store.get("calibration", {}).get("rows"):
            raise
    finally:
        collect_calibration(root, store)
    if store.get("disk_wait"):
        return []
    calibrated = (
        Config.for_model(root, config.model_key)
        if config.model_key
        else Config.load(root)
    )
    # A pressure stop may leave only the smaller completed measurements. Publish
    # their compatible dimensions together, after the allocating child exits.
    saved = store.get("calibration", {})
    if saved.get("budget"):
        for key in derive_keys():
            if key in saved["budget"]:
                setattr(calibrated, key, saved["budget"][key])
        calibrated.save(root)
    for key in derive_keys():
        setattr(config, key, getattr(calibrated, key))
    return (
        store.get("calibration", {}).get("rows")
        or json.loads((root / "calibration.json").read_text(encoding="utf-8"))["rows"]
    )


def derive_keys():
    # Geometry is user policy. Measurements describe slices, and must never
    # replace the limits that subsequent idle gaps are allowed to explore.
    return (
        "calibrated_step_seconds",
        "calibrated_score_seconds",
        "calibrated_peak_gb",
        "calibrated_host_gb",
        "calibrated_device_gb",
        "calibration_available",
    )


def probe_sizes(policy, minimum, lengths, target, rows, failures):
    """Resume at the last geometry; bisect only absolute capacity failures."""

    from .sizing import dimensions

    done = {dimensions(r) for r in rows + failures}
    last = max((r["sequence"] for r in rows), default=minimum)
    boundary = min(
        (
            r["sequence"]
            for r in failures
            if dimensions(r)[1] <= policy.response_tokens and dimensions(r)[2] == 1
        ),
        default=None,
    )
    if boundary is not None:
        low = max(
            (
                r["sequence"]
                for r in rows
                if dimensions(r)[1] == policy.response_tokens
                and dimensions(r)[2] == 1
                and r["sequence"] < boundary
            ),
            default=minimum - 1,
        )
        from .calibration_state import close_enough

        lengths = [] if close_enough(low, boundary) else [(low + boundary) // 2]
    else:
        lengths = sorted({minimum, *lengths, target, last})
        lengths = [
            n
            for n in lengths
            if last <= n <= max(target, last) and n <= policy.max_sequence
        ]
    for length in lengths:
        response = min(policy.response_tokens, length - minimum + 1)
        chunk_full = min(policy.token_chunk, response)
        # Fallback geometries are memory probes at one micro-batch. The real
        # training geometry is measured once with its accumulation, so its
        # peak includes whatever serial accumulation actually retains.
        for r, chunk, batch in sorted(
            {
                (1, 1, 1),
                (response, 1, 1),
                (response, chunk_full, policy.accumulation),
            }
        ):
            size = (length, r, chunk, batch)
            if size in done or chunk > r:
                continue
            # A larger chunk cannot rescue an absolute smallest-chunk failure.
            if any(
                all(a >= b for a, b in zip(size[:3], dimensions(f)[:3], strict=True))
                for f in failures
            ):
                continue
            yield size


def save_progress(config, store, saved, target, pool):
    from .calibration_state import progress

    before = (store.get("calibration_progress") or {}).get("measured_sequence")
    saved["progress"] = progress(config, saved, target, pool)
    measured = saved["progress"].get("measured_sequence")
    if measured and measured != before:
        store.event(
            "measure",
            f"{measured} of {saved['progress'].get('target_sequence') or measured} tokens fit",
        )
    write_json(store.root / "calibration.json", saved)
    store.set("calibration", saved)
    store.set("calibration_progress", saved["progress"])


def release_fitting_unfit(config, store, saved):
    """Re-judge earlier "never fits" verdicts under today's measurements.

    A verdict made mid-calibration, or by an older estimator, removed the
    sample from scoring. Any that fit now go back to be scored."""
    from .samples import SampleAdmission

    unfit = store.get("unfit_samples", {}) or {}
    if not unfit or not saved:
        return 0
    admission = SampleAdmission(config, None, saved, store, None)
    keep, released = {}, []
    for key, entry in unfit.items():
        required = entry.get("required_sequence")
        if required is not None and admission.never_fit(required) is None:
            released.append(entry)
        else:
            keep[key] = entry
    if released:
        store.release_unfit(keep, released)
    return len(released)


def mark_capacity_samples(config, store, saved):
    from ..steps import revision_id
    from .calibration_state import sample_pool
    from .samples import SampleAdmission

    release_fitting_unfit(config, store, saved)
    admission = SampleAdmission(config, None, saved, store, None)
    lengths = {
        (s["id"], s["revision"]): s["required_sequence"]
        for s in saved.get("samples", [])
    }
    for step in sample_pool(store, config):
        if step.get("split") == "heldout":
            continue  # Gate forwards do not use the student backprop limit.
        required = lengths.get((step["id"], revision_id(step)))
        reason = admission.never_fit(required) if required is not None else None
        if reason and not admission.known_unfit(step):
            entry = {
                "id": step["id"],
                "revision": revision_id(step),
                "required_sequence": required,
                "reason": reason,
            }
            store.mark_unfit(admission.key(step), entry, step)


def absolute_capacity(config, total):
    """The most this machine can ever give one process, whatever else runs."""
    return min(total * config.memory_fraction, total * 0.9)


BUFFER_CEILING = re.compile(
    rb"Attempting to allocate (\d+) bytes which is greater than the maximum"
    rb" allowed buffer size"
)


def record_buffer_ceiling(store, stderr):
    """Metal refuses any single buffer above a fixed device size. The size
    being measured can never fit, however much memory is free: it is a
    capacity limit, and measuring continues with the smaller sizes."""
    from .calibration_state import policy_key

    match = BUFFER_CEILING.search(stderr or b"")
    saved = store.get("calibration", {})
    size = saved.get("in_progress")
    state = saved.get("progress") or {}
    if not match or not size or not state.get("target_sequence"):
        return False
    config = (
        Config.for_model(store.root, store.model_key)
        if store.model_key
        else Config.load(store.root)
    )
    if state.get("policy") != policy_key(config):
        return False
    kind = size.get("kind", "sequence")
    probe = {k: v for k, v in size.items() if k not in {"kind", "phase"}}
    requested = int(match[1])
    failed = probe | {"host_peak_bytes": requested, "device_peak_bytes": requested}
    failures = saved.setdefault(
        "teacher_limits" if kind == "teacher" else "capacity_limits", []
    )
    if failed not in failures:
        failures.append(failed)
    saved.pop("in_progress", None)
    save_progress(config, store, saved, state["target_sequence"], state["pool"])
    mark_capacity_samples(config, store, saved)
    store.event(
        "measure",
        f"{probe.get('sequence', '?')} tokens exceed this GPU's largest buffer"
        " · measuring smaller sizes",
    )
    return True


def count_teacher_try(saved):
    """An asked teacher length (teacher_wanted) whose measuring failed or was
    stopped by the memory guard: counted, so it is not asked without end.
    An interruption (the agent came back, battery, heat) is not a failure
    and is not counted."""
    size = saved.get("in_progress") or {}
    length = size.get("teacher_sequence")
    if size.get("kind") != "teacher" or length not in saved.get("teacher_wanted", []):
        return False
    tries = saved.setdefault("teacher_tries", {})
    tries[str(length)] = tries.get(str(length), 0) + 1
    return True


def record_capacity_stop(store, saved):
    """Only total capacity is permanent. A stop the probe caused while other
    apps held memory says what the size costs, not that it never fits: the
    size is held until that much memory is free again."""
    from .calibration_state import policy_key

    if count_teacher_try(saved):
        store.set("calibration", saved)
    size = saved.get("in_progress")
    state = saved.get("progress") or {}
    if not size or not state.get("target_sequence"):
        return
    config = (
        Config.for_model(store.root, store.model_key)
        if store.model_key
        else Config.load(store.root)
    )
    if state.get("policy") != policy_key(config):
        return
    stop = saved.get("memory_stop") or {}
    reason = stop.get("stop_reason") or {}
    observed = reason.get("observed") or {}
    own_bytes = observed.get("tree_rss_bytes") or 0
    total = stop.get("total", 0)
    if not total or not own_bytes:
        return
    kind = size.get("kind", "sequence")
    probe = {k: v for k, v in size.items() if k not in {"kind", "phase"}}
    # The probe accounts for the whole drop from the headroom it started with.
    drop = (reason.get("baseline") or {}).get("available", 0) - observed.get(
        "available", 0
    )
    if own_bytes > absolute_capacity(config, total):
        key = "teacher_limits" if kind == "teacher" else "capacity_limits"
        failed = probe | {"host_peak_bytes": own_bytes, "device_peak_bytes": 0}
        failures = saved.setdefault(key, [])
        if failed not in failures:
            failures.append(failed)
    elif size.get("phase") in SIZED_PHASES and 0 < drop <= 2 * own_bytes:
        # Loading, export and evaluation cost the same at every size; a stop
        # there has nothing to shrink and simply retries later. A sized
        # probe that caused at least half the drop holds the size until the
        # whole drop is free again (live: a 4096 stop while paging recorded
        # nothing and was probed again); measuring then completes at the
        # largest size that fit. Something else taking most of it: a retry.
        entry = probe | {"kind": kind, "needed_bytes": max(own_bytes, drop)}
        saved.setdefault("held", []).append(entry)
        from .calibration_state import held_key

        retries = saved.setdefault("held_retries", {})
        retries[held_key(entry)] = retries.get(held_key(entry), 0) + 1
    else:
        return
    saved.pop("in_progress", None)
    save_progress(config, store, saved, state["target_sequence"], state["pool"])
    mark_capacity_samples(config, store, saved)


# Phases whose memory grows with the probed length.
SIZED_PHASES = {"teacher", "train"}


def _calibrate(config, root, lengths):
    from ..platform.locking import acquire

    with (root / "worker.lock").open("a+", encoding="utf-8") as lease:
        acquire(lease)
        from ..artifacts.storage import admit_storage, collect_scratch
        from ..platform import current

        store = (
            Store(root).scoped(config.model_key) if config.model_key else Store(root)
        )
        collect_calibration(root, store, leased=True)
        collect_scratch(store)
        admit_storage(config, store, current(), calibration=True)
        if config.model_key:
            from ..models.registry import prepare

            prepare(config, Store(root).scoped(config.model_key), current())
        return _measure(config, root, lengths)


def collect_calibration(root, store, *, leased=False):
    """Remove this installation's abandoned calibration files under its lease."""
    import shutil

    from ..platform.locking import acquire

    if not leased:
        with (root / "worker.lock").open("a+", encoding="utf-8") as lease:
            try:
                acquire(lease)
            except BlockingIOError:
                return
            return collect_calibration(root, store, leased=True)
    from ..artifacts.storage import artifact_roots

    for old in (
        old
        for directory in artifact_roots(root)
        for old in directory.glob("calibration-*")
    ):
        marker = old / "songe_calibration.json"
        if old.is_symlink() or not marker.is_file():
            continue
        try:
            identity = json.loads(marker.read_text(encoding="utf-8")).get(
                "installation_id"
            )
        except (ValueError, OSError):
            continue
        if identity == store.get("installation_id"):
            shutil.rmtree(old)


def _observed_peak_corrections(saved, model):
    """Retain only proven conservative factors from this exact model profile."""
    if saved.get("model") != model:
        return {}
    retained = {}
    for key in ("peak_correction", "device_peak_correction"):
        factor = saved.get(key)
        if type(factor) not in (int, float):
            continue
        try:
            if factor > 0 and math.isfinite(factor):
                retained[key] = max(1.0, factor)
        except OverflowError:
            pass  # Not a usable finite native correction.
    return retained


def _measure(config, root, lengths):
    import gc

    from ..backends import choose
    from ..memory import TrainingPlatform, admit
    from ..platform import Rooted, current
    from ..schedule import probe
    from .calibration_state import measure_pool, policy_key, fusion_measurement_missing
    from .fuse import candidate_kind, evaluation_model, export_candidate
    from .measurement import Meter
    from .prompts import paired_prompts
    from .sizing import PressureHistory

    policy = replace(config)
    store = Store(root).scoped(config.model_key) if config.model_key else Store(root)
    from .prompts import serve_as, served_switches

    serve_as(served_switches(store))  # sizes are measured on the prompts trained on
    collect_calibration(root, store, leased=True)
    platform = Rooted(TrainingPlatform(current(), policy), root)
    hardware = probe(platform)
    if not hardware.available:
        raise ValueError(
            "Hardware probes are unavailable; calibration requires live memory telemetry"
        )
    saved = store.get("calibration") or {}
    previous_memory = saved.get("memory_baseline") or {}
    previous_policy = (saved.get("progress") or {}).get("policy")
    if saved.get("model", policy.model) != policy.model or (
        previous_policy and previous_policy != policy_key(policy)
    ) or fusion_measurement_missing(policy, saved):
        # Also discard stale capacity limits/dimensions: otherwise probe_sizes
        # treats an adapter-only geometry as done and never measures new phases.
        # New measurements never inherit old rows/progress. Keep observed
        # correction lower bounds only when the old hardware can be checked
        # against this run's baseline below, before any model allocation.
        saved = _observed_peak_corrections(saved, policy.model) if previous_memory else {}
    rows = [
        r
        for r in saved.get("rows", [])
        if "host_peak_bytes" in r and "device_peak_bytes" in r
    ]
    failures = saved.get("capacity_limits", [])
    history = PressureHistory(store.get("memory_pressure_history", {}))
    baseline = admit(platform, 0, 0, pressure_data=history.data)
    margin = history.margin_for(baseline)
    # A held size is tried again once what it needs is free.
    saved["held"] = [
        h
        for h in saved.get("held", [])
        if h["needed_bytes"] + margin > baseline.available
    ]
    if previous_memory and (
        previous_memory.get("total") != baseline.total
        or [
            (a.get("kind"), a.get("memory_total"))
            for a in previous_memory.get("vram", [])
        ]
        != [(a.kind, a.memory_total) for a in baseline.vram]
    ):
        saved, rows, failures = {}, [], []
    # Fast path: when valid rows already exist under this policy and hardware,
    # measure pool lengths with the lightweight tokenizer first so a new
    # conversation already covered by existing measurements never loads 20-35 GB
    # of model weights just to exit at `saved["progress"]["complete"]`.
    smallest_step = {
        "id": "calibration",
        "conversation": "calibration",
        "split": "train",
        "context": [{"role": "user", "content": "Read."}],
        "hindsight": [{"role": "user", "content": "Be concise."}],
        "tools": [],
    }
    backend_type = choose(policy, platform)
    if rows and getattr(backend_type, "kind", None) == "mlx" and policy.model:
        model_dir = Path(policy.model).expanduser()
        if model_dir.is_dir():
            try:
                from types import SimpleNamespace
                from mlx_lm.tokenizer_utils import load_tokenizer
                from ..inkling_protocol import configure_tokenizer
                from .calibration_state import progress as calibration_progress

                tok = load_tokenizer(model_dir)
                cfg_path = model_dir / "config.json"
                if cfg_path.is_file():
                    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(meta, dict) and meta.get("model_type"):
                        configure_tokenizer(SimpleNamespace(model_type=meta["model_type"]), tok)
                fast_prompts = paired_prompts(
                    tok,
                    smallest_step,
                    replace(policy, response_tokens=1, hindsight_tokens=1),
                    check_length=False,
                )
                fast_min = len(fast_prompts[0]) + 1
                fast_samples, fast_target, fast_pool = measure_pool(
                    policy, store, tok, saved.get("samples", ())
                )
                fast_teacher = _cap_teacher_target(
                    max((s["teacher_sequence"] for s in fast_samples), default=0)
                )
                fast_target = max(
                    fast_min,
                    fast_target
                    or max((n for n in lengths if n <= policy.max_sequence), default=fast_min),
                )
                fast_kind = candidate_kind(policy, platform)
                fast_saved = saved | {
                    "model": policy.model,
                    "artifact_kind": fast_kind,
                    "rows": rows,
                    "capacity_limits": failures,
                    "samples": fast_samples,
                    "teacher_target_sequence": fast_teacher,
                    "hardware": hardware.dict(),
                    "memory_baseline": asdict(baseline),
                }
                if calibration_progress(policy, fast_saved, fast_target, fast_pool)["complete"]:
                    fast_saved["budget"] = derive(
                        rows,
                        baseline.total * policy.memory_fraction / 1e9,
                        policy.accumulation,
                        policy.response_tokens,
                        device_free_gb=min(
                            (a.memory_total / 1e9 for a in baseline.vram),
                            default=float("inf"),
                        ),
                    )
                    save_progress(policy, store, fast_saved, fast_target, fast_pool)
                    mark_capacity_samples(policy, store, fast_saved)
                    for key in derive_keys():
                        setattr(config, key, fast_saved["budget"][key])
                    config.save(root)
                    return rows
            except Exception:
                pass
    # Python 3.11/3.12's Windows monotonic clock can round short probes to zero.
    # Use the high-resolution performance counter for measured phase costs.
    loading = time.perf_counter()
    with Meter(platform, baseline, interval=policy.guard_min_interval) as load_meter:
        backend = backend_type(
            replace(policy, response_tokens=1, token_chunk=1, accumulation=1),
            lambda: None,
        )
    load_seconds = time.perf_counter() - loading
    backend.prepare()
    prompts = paired_prompts(
        backend.tokenizer,
        smallest_step,
        replace(policy, response_tokens=1, hindsight_tokens=1),
        check_length=False,
    )
    # The smallest useful context is measured from this tokenizer's real template.
    minimum = len(prompts[0]) + 1
    # Summaries are frozen-base forwards too. Their memory is measured, cached,
    # and included in the admission envelope alongside teacher/train/export.
    with Meter(platform, baseline, backend, policy.guard_min_interval) as summarizing:
        samples, target, pool = measure_pool(
            policy, store, backend.tokenizer, saved.get("samples", ())
        )
    teacher_target = _cap_teacher_target(
        max((s["teacher_sequence"] for s in samples), default=0)
    )
    backend.sample = full_length_sampler(backend)
    # Explicit calibration without experience still measures the requested
    # grid. With experience, its intact token distribution sets the goal.
    target = target or max(
        (n for n in lengths if n <= policy.max_sequence), default=minimum
    )
    target = max(minimum, target)
    kind = candidate_kind(policy, platform)
    saved = saved | {
        "model": policy.model,
        "artifact_kind": kind,
        "rows": rows,
        "capacity_limits": failures,
        "samples": samples,
        "teacher_target_sequence": teacher_target,
        "hardware": hardware.dict(),
        "memory_baseline": asdict(baseline),
    }
    save_progress(policy, store, saved, target, pool)
    if saved["progress"]["complete"]:
        # Existing measurements may already cover a changed pool. Learn its
        # lengths and record impossible revisions without repeating GPU work.
        saved["budget"] = derive(
            rows,
            baseline.total * policy.memory_fraction / 1e9,
            policy.accumulation,
            policy.response_tokens,
            device_free_gb=min(
                (a.memory_total / 1e9 for a in baseline.vram), default=float("inf")
            ),
        )
        save_progress(policy, store, saved, target, pool)
        mark_capacity_samples(policy, store, saved)
        for key in derive_keys():
            setattr(config, key, saved["budget"][key])
        config.save(root)
        return rows
    phases = {"load": load_meter.result(), "summary": summarizing.result()}
    from ..artifacts.storage import admit_storage, artifact_root

    admit_storage(policy, store, platform, calibration=True)
    with tempfile.TemporaryDirectory(
        prefix="calibration-", dir=artifact_root(policy, store)
    ) as directory:
        work = Path(directory)
        write_json(
            work / "songe_calibration.json",
            {"installation_id": store.get("installation_id")},
        )
        artifact = work / ("artifact.gguf" if kind.startswith("gguf-") else "artifact")
        while size := next(
            probe_sizes(
                policy,
                minimum,
                lengths,
                target,
                [r for r in rows],
                failures + held(saved, "sequence"),
            ),
            None,
        ):
            length, response, chunk, batch = size
            saved["in_progress"] = dict(
                zip(
                    ("sequence", "response_tokens", "token_chunk", "accumulation"),
                    size,
                    strict=True,
                )
            ) | {"kind": "sequence", "phase": "setup"}

            def phase(name):
                saved["in_progress"]["phase"] = name
                save_progress(policy, store, saved, target, pool)

            phase("setup")
            admit(
                platform,
                0,
                0,
                pressure_data=store.get("memory_pressure_history", {}),
            )
            backend.reset_peak_memory()
            backend.config = replace(
                policy,
                max_sequence=length,
                response_tokens=response,
                token_chunk=chunk,
                accumulation=batch,
                hindsight_tokens=1,
            )
            tokens = backend.tokenizer.encode(
                "Read this short local calibration passage. ",
                add_special_tokens=False,
            )
            prompt = (tokens * (length // len(tokens) + 1))[: length - response]
            # Construct a synthetic sample of the measured size. Production
            # samples are never shortened to fit this calibration geometry.
            low, high = 0, len(prompt)
            while low < high:
                mid = (low + high + 1) // 2
                trial = smallest_step | {
                    "context": [
                        {
                            "role": "user",
                            "content": backend.tokenizer.decode(prompt[:mid]),
                        }
                    ]
                }
                pair = paired_prompts(
                    backend.tokenizer, trial, backend.config, check_length=False
                )
                if len(pair[0]) + response <= length:
                    low = mid
                else:
                    high = mid - 1
            step = smallest_step | {
                "context": [
                    {
                        "role": "user",
                        "content": backend.tokenizer.decode(prompt[:low]),
                    }
                ]
            }
            student, teacher = paired_prompts(backend.tokenizer, step, backend.config)
            # Long real teachers are measured on their own ladder below, so
            # one long conversation cannot make every probe large.
            full_student, measured_teacher = student, teacher
            # Release only unused buffers left after the previous train()
            # returned. Do this before Meter samples its entry, then reset the
            # phase counter; the native whole-run guard is never reset here.
            getattr(backend, "release", lambda: None)()
            backend.reset_peak_memory()
            phase("teacher")
            with Meter(
                platform, baseline, backend, policy.guard_min_interval
            ) as teaching:
                y, _, stats = backend.sample(prompt, seed=7613)
                start = time.perf_counter()
                # Includes the full-context gate forward, conservatively.
                backend.compare(full_student, measured_teacher, y)
                forward = time.perf_counter() - start
                teaching.sample()
            # Keep the next phase entry free of unused rollout/teacher
            # buffers. Live tensors and the prior phase peak remain recorded.
            getattr(backend, "release", lambda: None)()
            backend.reset_peak_memory()
            phase("train")
            with Meter(
                platform, baseline, backend, policy.guard_min_interval
            ) as training:
                start = time.perf_counter()
                # Two optimizer updates measure both lazy optimizer allocation
                # and steady work, using the actual serial microbatch loop.
                training_work = work / "training"
                backend.train(
                    [step] * (2 * batch),
                    [],
                    training_work,
                    lambda *_: None,
                )
                step_seconds = (time.perf_counter() - start) / 2 + forward * batch
                training.sample()
                # Measurements need no resumable checkpoints after this row.
                if training_work.exists():
                    shutil.rmtree(training_work)
            row_phases = phases | {
                "teacher": teaching.result(),
                "train": training.result(),
            }
            if kind != "mlx-adapter" and "export" not in phases:
                backend.save(work / "adapter")
                phase("export")
                if getattr(backend, "kind", None) == "mlx":
                    backend.mx.clear_cache()
                with Meter(
                    platform, baseline, backend, policy.guard_min_interval
                ) as exporting:
                    export_candidate(
                        policy,
                        kind,
                        work / "adapter",
                        artifact,
                        platform,
                        lambda: None,
                    )
                phases["export"] = exporting.result()
                row_phases["export"] = phases["export"]
            if kind in {"mlx-fused", "gguf-full"}:
                phase("evaluate")
                with Meter(
                    platform, baseline, backend, policy.guard_min_interval
                ) as evaluating:
                    model = evaluation_model(
                        policy, kind, artifact, platform, lambda: None
                    )
                    fused = backend_type(
                        replace(backend.config, model=str(model)),
                        lambda: None,
                        train=False,
                        **({"share_from": backend} if (
                            kind == "mlx-fused" and getattr(backend, "kind", None) == "mlx"
                            and full_fusion_profile(policy) is not None
                        ) else {}),
                    )
                    fused.sample = full_length_sampler(fused)
                    fused.kl_from(backend, student, teacher, y)
                    fused.sample(student, seed=7613)
                    evaluating.sample()
                    del fused
                    gc.collect()
                row_phases["fused_evaluation"] = evaluating.result()
            row = {
                "sequence": length,
                "response_tokens": response,
                "token_chunk": chunk,
                "accumulation": batch,
                "load_seconds": load_seconds,
                "student_prompt_tokens": len(student),
                "teacher_prompt_tokens": len(measured_teacher),
                "teacher_sequence": len(measured_teacher) + response,
                "sample_max_tokens": response,
                "generation_tps": stats.generation_tps,
                "prefill_tps": stats.prompt_tps,
                "step_seconds": step_seconds,
                "forward_seconds": forward,
                "peak_memory_gb": backend.peak_memory() / 1e9,
                "phase_peaks": row_phases,
                **{
                    resource + "_peak_bytes": max(
                        p[resource + "_peak_bytes"] for p in row_phases.values()
                    )
                    for resource in ("host", "device")
                },
            }
            absolute_host = absolute_capacity(policy, baseline.total)
            if row["host_peak_bytes"] > absolute_host or any(
                row["device_peak_bytes"] > a.memory_total for a in baseline.vram
            ):
                # Total capacity is evidence. Today's available RAM, paging,
                # battery and traffic are transient and never create a bound.
                failures.append(row)
            else:
                rows.append(row)
                saved["budget"] = derive(
                    rows,
                    min(
                        absolute_host / 1e9,
                        hardware.total_gb * policy.memory_fraction,
                    ),
                    policy.accumulation,
                    policy.response_tokens,
                    device_free_gb=min(
                        (a.memory_total / 1e9 for a in baseline.vram),
                        default=float("inf"),
                    ),
                )
            saved.pop("in_progress", None)
            save_progress(policy, store, saved, target, pool)
            print(json.dumps(row), flush=True)
    if not rows:
        if waiting := held(saved, "sequence"):
            # Every size left is held until the memory it needs is free again
            # (record_capacity_stop): a wait, not something this model cannot
            # do. As a ValueError it was kept as the model's capability error,
            # and the same one on the next try marked it unsupported for good.
            need = min(h["needed_bytes"] for h in waiting)
            raise RuntimeError(
                f"measuring waits for {need / 1e9:.1f} GB of free memory"
            )
        raise ValueError("max_sequence cannot fit this tokenizer's prompts")
    measure_teachers(
        policy, store, saved, backend, platform, baseline, target, pool, teacher_target
    )
    mark_capacity_samples(policy, store, saved)
    for key in derive_keys():
        if key in saved.get("budget", {}):
            setattr(config, key, saved["budget"][key])
    config.save(root)
    return rows


def held(saved, kind):
    return [h for h in saved.get("held", []) if h.get("kind") == kind]


def next_teacher(saved, teacher_target):
    """Double the measured teacher length toward the longest real one; bisect
    below a total-capacity limit or a size held for lack of free memory."""
    from .calibration_state import close_enough, teacher_measured, teacher_wanted

    wanted = teacher_wanted(saved)
    if wanted:
        return wanted[0]
    measured = teacher_measured(saved)
    if measured >= teacher_target:
        return None
    bound = min(
        (
            r["teacher_sequence"]
            for r in saved.get("teacher_limits", []) + held(saved, "teacher")
        ),
        default=None,
    )
    if bound is None:
        candidate = min(teacher_target, max(2 * measured, measured + 1))
        return teacher_target if close_enough(candidate, teacher_target) else candidate
    if close_enough(measured, bound):
        return None
    return min(teacher_target, (measured + bound) // 2)


def measure_teachers(
    policy, store, saved, backend, platform, baseline, target, pool, teacher_target
):
    """Frozen gate forwards over long real conversations, measured on their
    own: samples whose teacher does not fit today's free memory wait."""
    from .measurement import Meter

    if hold_teacher_budget(policy, store, saved, baseline, target, pool, teacher_target):
        return
    tokens = backend.tokenizer.encode(
        "Read this short local calibration passage. ", add_special_tokens=False
    )
    y = (tokens * (policy.response_tokens // len(tokens) + 1))[: policy.response_tokens]
    while length := next_teacher(saved, teacher_target):
        saved["in_progress"] = {
            "teacher_sequence": length,
            "kind": "teacher",
            "phase": "teacher",
        }
        save_progress(policy, store, saved, target, pool)
        prompt = (tokens * (length // len(tokens) + 1))[: max(1, length - len(y))]
        # A teacher-only probe uses the same clean phase boundary as the
        # joint probes; do not count a previous unit's unused allocator cache
        # as a live full-context requirement. The guard retains its history.
        getattr(backend, "release", lambda: None)()
        backend.reset_peak_memory()
        start = time.perf_counter()
        with Meter(platform, baseline, backend, policy.guard_min_interval) as meter:
            backend.teacher_hidden(prompt, y)
            meter.sample()
        result = meter.result()
        row = {
            "teacher_sequence": length,
            "seconds": time.perf_counter() - start,
            "host_peak_bytes": result["host_peak_bytes"],
            "device_peak_bytes": result["device_peak_bytes"],
        }
        getattr(backend, "release", lambda: None)()
        if row["host_peak_bytes"] > absolute_capacity(policy, baseline.total) or any(
            row["device_peak_bytes"] > a.memory_total for a in baseline.vram
        ):
            saved.setdefault("teacher_limits", []).append(row)
        else:
            saved.setdefault("teacher_rows", []).append(row)
        saved.pop("in_progress", None)
        save_progress(policy, store, saved, target, pool)
        print(json.dumps(row), flush=True)
        if hold_teacher_budget(policy, store, saved, baseline, target, pool, teacher_target):
            return


def hold_teacher_budget(policy, store, saved, baseline, target, pool, teacher_target):
    """Yield only after a real success exceeds normal slice admission today."""
    from .calibration_state import normal_admission_needed, normal_budget_inputs_hash, policy_key, teacher_row_hash
    from .sizing import choose_size, corrected

    if baseline.vram:
        return False
    rows = saved.get("teacher_rows", [])
    if not rows:
        return False
    row = max(rows, key=lambda item: item["teacher_sequence"])
    if row["teacher_sequence"] >= teacher_target:
        return False
    selected = choose_size(policy, saved, baseline, store.get("memory_pressure_history", {}))
    if (not selected or "max_teacher_sequence" not in selected
            or selected["max_teacher_sequence"] >= row["teacher_sequence"]
            or selected["response_tokens"] < policy.response_tokens):
        return False
    peak = max(corrected(saved)["teacher_rows"], key=lambda item: item["teacher_sequence"])["host_peak_bytes"]
    host = max(peak, selected["host_bytes"])
    needed = host + max(host // 20, selected["prediction_error_bytes"])
    if needed + selected["margin_bytes"] <= baseline.available:
        return False
    hold = {"kind": "teacher", "teacher_sequence": row["teacher_sequence"],
            "needed_bytes": needed, "normal_admission_budget": True,
            "normal_admission": {"schema": 1, "policy": policy_key(policy),
                "teacher_sequence": row["teacher_sequence"], "raw_row_sha256": teacher_row_hash(row),
                "budget_inputs_sha256": normal_budget_inputs_hash(saved),
                "factor": max(1.0, saved.get("peak_correction") or 1.0),
                "row_corrected_host_bytes": peak, "selected_host_bytes": selected["host_bytes"],
                "selected_prediction_error_bytes": selected["prediction_error_bytes"],
                "selected_max_teacher_sequence": selected["max_teacher_sequence"],
                "margin_bytes": selected["margin_bytes"], "available_before_load": baseline.available,
                "total_bytes": baseline.total}}
    if normal_admission_needed(saved, hold) is None:
        return False
    if saved.get("in_progress"):
        hold["paused_probe"] = saved["in_progress"]
    previous = saved.setdefault("held", [])
    if not any(item.get("normal_admission_budget") is True
               and item.get("normal_admission") == hold["normal_admission"]
               and item.get("kind") == "teacher" and item.get("teacher_sequence") == hold["teacher_sequence"]
               and item.get("needed_bytes") == needed for item in previous):
        previous.append(hold)
    saved.pop("in_progress", None)  # No teacher is executing after this synchronous yield.
    save_progress(policy, store, saved, target, pool)
    return True


def admit_phase(config, store, platform, phase):
    """Reserve the measured *additional* resources while the trunk is resident."""
    from ..memory import admit
    from .sizing import cost_model, predict

    saved = store.get("calibration") or {}
    rows = saved.get("rows", [])
    from .calibration_state import fusion_policy, fusion_row_valid, FUSION_PHASES
    fusion = fusion_policy(config)
    if fusion is not None and phase in FUSION_PHASES:
        if (saved.get("progress") or {}).get("fusion_policy") != fusion:
            raise ValueError("Full-VLM fusion calibration is stale; recalibrate export/fused_evaluation")
        rows = [r for r in rows if fusion_row_valid(r)]
        if not rows:
            raise ValueError("Full-VLM fusion phase measurements are missing; calibration is required")
    phases = [
        r | r["phase_peaks"][phase] for r in rows if phase in r.get("phase_peaks", {})
    ]
    size = (
        config.max_sequence,
        config.response_tokens,
        config.token_chunk,
        config.accumulation,
    )

    def extra(resource):
        model = cost_model(phases, resource)
        return (
            predict(model, size)
            if model
            else max((r[resource] for r in phases), default=0)
        )

    host = extra("extra_host_bytes")
    device = extra("extra_device_bytes")
    return admit(
        platform, host, device, pressure_data=store.get("memory_pressure_history", {})
    )


def device_full(exc):
    """The accelerator had no room for the model (torch.OutOfMemoryError, or
    the CUDA/HIP allocator's message), as when the user's model server holds
    most of the card. Not the host memory guard's stop."""
    return type(exc).__name__ == "OutOfMemoryError" or " out of memory" in str(exc).lower()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=data_dir())
    p.add_argument("--child", action="store_true")
    p.add_argument("--model-key")
    p.add_argument("--lengths", default="256,512,1024,2048")
    args = p.parse_args()
    from ..telemetry import configure

    configure(args.data_dir)
    store = Store(args.data_dir)
    scoped = store.scoped(args.model_key) if args.model_key else store
    scoped.set("child_error", None)
    try:
        (_calibrate if args.child else calibrate)(
            Config.for_model(args.data_dir, args.model_key)
            if args.model_key
            else Config.load(args.data_dir),
            args.data_dir,
            tuple(int(v) for v in args.lengths.split(",")),
        )
    except Exception as exc:
        from ..artifacts.storage import StorageWait
        from ..telemetry import failure_hint
        from ..wording import DEVICE_FULL

        if isinstance(exc, StorageWait):
            scoped.set("disk_wait", str(exc))
            return
        # The size being measured exceeds the device's largest buffer: that
        # is its capacity, so the smaller measured sizes stand.
        if args.child and record_buffer_ceiling(scoped, str(exc).encode()):
            return
        saved = scoped.get("calibration") or {}
        if count_teacher_try(saved):
            scoped.set("calibration", saved)
        scoped.set(
            "child_error",
            DEVICE_FULL if device_full(exc) else failure_hint("Calibration", args.data_dir),
        )
        # A capability error (the architecture cannot train) is final. Anything
        # environmental (files mid-upgrade, servers, IO) is retried by the
        # scheduler before the model is marked unsupported. A ValueError is
        # final only when the next try raises the same one: a load setting
        # transformers refuses (live: a 4-bit request on an FP8 checkpoint)
        # is fixed by an update, and one such error marked the model
        # unsupported for good.
        if args.model_key and isinstance(exc, (ValueError, NotImplementedError)):
            from ..models.registry import support

            line = (str(exc).splitlines() or [type(exc).__name__])[0][:300]
            again = scoped.get("capability_error") == line
            scoped.set("capability_error", line)
            if isinstance(exc, NotImplementedError) or again:
                support(Store(args.data_dir), args.model_key, "unsupported", line)
        raise
    else:
        scoped.set("capability_error", None)


if __name__ == "__main__":
    from songe.telemetry import diagnostic_main

    diagnostic_main(main)
