"""Durable calibration coverage, independent of model or accelerator imports."""

import json
import math

from ..steps import digest, revision_id
from .sizing import dimensions


def dreams(store, config=None):
    """Whether training reads kept practice scenes (learning = "dreams").

    The store's own mark is written by the first training slice. The first
    measurement runs before it, so the configuration is asked first."""
    return (getattr(config, "learning", None) or store.get("learning_mode")) == "dreams"


def sample_pool(store, config=None):
    # Include scored experience too: an interrupted selection may have consumed
    # its score revision without ever training it. Never lose that sizing need.
    steps = {s["id"]: s for s in store.active_steps() if s.get("hindsight")}
    for step in store.pool():
        if revision_id(step) >= revision_id(steps.get(step["id"], {})):
            steps[step["id"]] = step
    if not dreams(store, config):
        return list(steps.values())
    # Under dreams the examples trained on are practice scenes, and they can
    # be longer than every real conversation: a scene adds turns, and its
    # teacher reads the lesson's note too. Measuring only the conversations
    # left every scene above the measured size, deferred in every slice.
    from ..practice.pool import practice_steps

    return (
        list(steps.values())
        + practice_steps(store)
        + practice_steps(store, split="held_out")
    )


def _legacy_policy_key(config):
    return digest(
        {
            k: getattr(config, k)
            for k in (
                "model",
                "max_sequence",
                "response_tokens",
                "token_chunk",
                "hindsight_tokens",
                "rank",
                "backend",
                "torch_options",
                "artifact_kind",
                "memory_fraction",
                "teacher_chunk",
            )
        }
        # Bump when measurement itself changes (cache release, footprint
        # telemetry, teachers on their own ladder): older rows must be redone.
        | {"lora_targets": getattr(config, "lora_targets", []), "context_policy": 1, "measurement": 3}
    )


def fusion_policy(config):
    """Only explicit enabled fusion changes the calibration policy."""
    if not getattr(config, "splash_bindings_file", ""):
        return None
    from .fusion_profile import profile
    row = profile(config)
    if row is None:
        return None
    import hashlib
    from pathlib import Path
    worker = Path(row["worker"])
    dependencies = {}
    for name in ("fused_artifact.py", "adapter_provenance.py"):
        dependency = worker.parent / name
        if dependency.is_file():
            dependencies[name] = hashlib.sha256(dependency.read_bytes()).hexdigest()
    from ..backends import mlx_memory_budget, shared_weights
    allocator_source = Path(mlx_memory_budget.__file__)
    allocator_policy = {
        "name": mlx_memory_budget.ALLOCATOR_POLICY,
        "sha256": hashlib.sha256(allocator_source.read_bytes()).hexdigest(),
    }
    sharing = {"name": shared_weights.SHARING_POLICY,
               "sha256": hashlib.sha256(Path(shared_weights.__file__).read_bytes()).hexdigest()}
    return {"effective_kind":"mlx-fused", "allocator_policy":allocator_policy,
            "shared_evaluation":sharing, "dtype":row["dtype"],
            "memory_limit_bytes":row["memory_limit_bytes"],
            "worker_sha256":hashlib.sha256(worker.read_bytes()).hexdigest(),
            "dependencies_sha256":dependencies}


def checkpoint_policy(config):
    """Identify the changed Inkling MLX allocation policy without model imports."""
    import platform
    import sys
    from pathlib import Path

    backend = config.backend
    if backend == "auto":
        backend = ("mlx" if sys.platform == "darwin" and platform.machine() == "arm64"
                   and config.torch_options.get("device", "auto") == "auto" else "torch")
    if backend != "mlx" or not config.model:
        return None
    try:
        model = json.loads((Path(config.model) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(model, dict) and model.get("model_type") == "inkling2_loop":
        return "mlx-inkling-all-decoder-classes-frozen-prefix-query128-v3"
    return None


def weight_io_policy(config):
    """Bind eligible Darwin MLX safetensors measurements to loader IO code.

    The helper imports only stdlib; inspecting its source never loads MLX or
    opens weight data. Other platforms, backends and formats retain old keys.
    """
    import hashlib
    import platform
    import sys
    from pathlib import Path

    if sys.platform != "darwin":
        return None
    backend = config.backend
    if backend == "auto":
        backend = ("mlx" if platform.machine() == "arm64"
                   and config.torch_options.get("device", "auto") == "auto" else "torch")
    if backend != "mlx" or not config.model:
        return None
    model = Path(config.model).expanduser()
    try:
        # Match mlx_lm's actual base-weight discovery, not adapter or index files.
        if not model.is_dir() or not any(p.is_file() for p in model.glob("model*.safetensors")):
            return None
        from ..backends import mlx_weight_io
        source = Path(mlx_weight_io.__file__)
        return {"name": "darwin-owned-fd-nocache-v1",
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                # A caller rollback can stop using the helper while leaving
                # its file installed. Bind both sides of the IO contract.
                "caller_sha256": hashlib.sha256((source.parent / "mlx.py").read_bytes()).hexdigest()}
    except (ImportError, OSError):
        return None


def policy_key(config):
    legacy = _legacy_policy_key(config)
    fusion = fusion_policy(config)
    existing = digest({"legacy":legacy, "fusion":fusion}) if fusion is not None else legacy
    checkpoint = checkpoint_policy(config)
    existing = digest({"existing":existing, "checkpoint":checkpoint}) if checkpoint is not None else existing
    weight_io = weight_io_policy(config)
    return digest({"existing":existing, "weight_io":weight_io}) if weight_io is not None else existing


FUSION_PHASES = ("export", "fused_evaluation")


def fusion_row_valid(row):
    phases = row.get("phase_peaks", {})
    if not isinstance(phases, dict):
        return False
    for phase in FUSION_PHASES:
        measured = phases.get(phase)
        if not isinstance(measured, dict):
            return False
        for resource in ("extra_host_bytes", "extra_device_bytes"):
            value = measured.get(resource)
            if (not isinstance(value, (int,float)) or isinstance(value,bool)
                    or not math.isfinite(value) or value < 0):
                return False
    return True


def rows_for_policy(config, rows):
    return [r for r in rows if fusion_row_valid(r)] if fusion_policy(config) is not None else rows


def fusion_measurement_missing(config, saved):
    fusion = fusion_policy(config)
    if fusion is None:
        return False
    rows = saved.get("rows", [])
    return ((saved.get("progress") or {}).get("fusion_policy") != fusion
            or not rows or any(not fusion_row_valid(r) for r in rows))


def pool_key(steps):
    return revisions_key({s["id"]: revision_id(s) for s in steps})


def revisions_key(revisions):
    return digest(sorted(revisions.items()))


def sample_revisions(store, config=None):
    """sample_pool's {id: revision} without decoding steps, where the store
    can count them in SQL (an offline/legacy store decodes)."""
    if not hasattr(store, "sample_revisions"):
        return {s["id"]: revision_id(s) for s in sample_pool(store, config)}
    found = store.sample_revisions()
    if dreams(store, config):
        from ..practice.pool import practice_revisions

        found |= practice_revisions(store)
    return found


def pending_keys(store, config=None):
    if dreams(store, config):
        # Under dreams the training pool is kept practice; the step tables
        # and Store.pool belong to hindsight and would say nothing is pending,
        # letting a cycle's watermark skip practice it never trained.
        from ..practice.pool import untrained

        return {(s["id"], revision_id(s)) for s in untrained(store)}
    watermark = store.get("experience_watermark", 0)
    practiced = store.get("practice_revisions", {})
    pending = store.unscored(
        [s for s in store.active_steps("train") if s.get("hindsight")]
    )
    pending += [
        s
        for s in store.pool()
        if revision_id(s) > max(watermark, practiced.get(s["id"], 0))
    ]
    return {(s["id"], revision_id(s)) for s in pending}


def target_length(config, samples, pending):
    lengths = sorted(
        s["required_sequence"]
        for s in samples
        if not pending or (s["id"], s["revision"]) in pending
    )
    return (
        min(config.max_sequence, lengths[math.ceil(len(lengths) * 0.9) - 1])
        if lengths
        else None
    )


def close_enough(low, boundary):
    """Stop bisecting near the memory edge: within a tenth of the length the
    difference is noise from other apps, the gradient window trains longer
    examples anyway, and each probe costs the user minutes on first run."""
    return boundary - low <= max(64, boundary // 10)


def coverage(config, rows, target):
    """Coverage needs one jointly measured geometry, not independent maxima."""
    return (
        max(
            (
                r["sequence"]
                for r in rows_for_policy(config, rows)
                if dimensions(r)[1] >= config.response_tokens
                and dimensions(r)[2] >= min(config.token_chunk, config.response_tokens)
            ),
            default=0,
        )
        >= target
    )


def can_train(config, calibration):
    """Whether a measured row has the response length training uses; sizing
    (choose_size) admits nothing without one. The first probe of a short
    prompt has one response token: it measures loading, not a training step
    (#333: stopped after it, a Dream waited for memory that never helps)."""
    return any(
        dimensions(r)[1] >= config.response_tokens
        for r in (calibration or {}).get("rows", [])
    )


_GROWTH = {}


def needs_growth(config, store):
    """Cached until the store is written or the policy changes; dashboards
    and the scheduler ask on each refresh. While measuring, the store is
    written every few seconds, so the answer is mostly recomputed: the pool
    is read in SQL (Store.sample_revisions), never decoded."""
    from ..log import change_mark

    path = getattr(store, "path", None)
    mark = change_mark(path) if path is not None else None
    if mark is None:
        return _needs_growth(config, store)
    key = (str(path), getattr(store, "model_id", ""), mark, policy_key(config), dreams(store, config))
    if key not in _GROWTH:
        if len(_GROWTH) > 64:  # one entry per model and store version
            _GROWTH.clear()
        _GROWTH[key] = _needs_growth(config, store)
    return _GROWTH[key] or memory_freed(store)


def held_key(probe):
    return json.dumps(
        {k: v for k, v in probe.items() if k != "needed_bytes"}, sort_keys=True
    )


def teacher_row_hash(row):
    import hashlib

    return hashlib.sha256(json.dumps(row, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def normal_budget_inputs_hash(saved):
    return teacher_row_hash({key: saved.get(key, [])
                             for key in ("rows", "capacity_limits", "teacher_rows", "teacher_limits")})


def normal_admission_needed(saved, hold):
    """Validate a fully measured normal-budget hold, then reprice correction.

    Invalid typed holds never get the pressure-hold multiplier exception.
    The stored need already includes normal prediction error; correction can
    only raise the retry budget, never lower its original measured envelope.
    """
    try:
        proof = hold["normal_admission"]
        if (hold.get("normal_admission_budget") is not True or hold.get("kind") != "teacher"
                or type(proof.get("schema")) is not int or proof["schema"] != 1 or not proof.get("policy")
                or proof["policy"] != saved["progress"]["policy"]
                or proof["budget_inputs_sha256"] != normal_budget_inputs_hash(saved)):
            return None
        fields = ("teacher_sequence", "row_corrected_host_bytes", "selected_host_bytes",
                  "selected_prediction_error_bytes", "selected_max_teacher_sequence",
                  "margin_bytes", "available_before_load", "total_bytes")
        if any(type(proof.get(key)) is not int or proof[key] < 0 for key in fields):
            return None
        if (type(hold.get("needed_bytes")) is not int or hold["needed_bytes"] <= 0
                or type(hold.get("teacher_sequence")) is not int
                or hold.get("teacher_sequence") != proof["teacher_sequence"]
                or proof["selected_max_teacher_sequence"] >= proof["teacher_sequence"]
                or not 0 < proof["available_before_load"] <= proof["total_bytes"]
                or proof["total_bytes"] != saved["memory_baseline"]["total"]
                or saved["memory_baseline"].get("vram")):
            return None
        factor = proof["factor"]
        current = saved.get("peak_correction") or 1.0
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 1
               for value in (factor, current)):
            return None
        rows = [row for row in saved.get("teacher_rows", [])
                if row.get("teacher_sequence") == proof["teacher_sequence"]
                and teacher_row_hash(row) == proof["raw_row_sha256"]]
        if len(rows) != 1:
            return None
        raw = rows[0]["host_peak_bytes"]
        if type(raw) not in (int, float) or not math.isfinite(raw) or raw < 0:
            return None
        if proof["row_corrected_host_bytes"] != int(raw * factor):
            return None
        host = max(proof["row_corrected_host_bytes"], proof["selected_host_bytes"])
        error = max(host // 20, proof["selected_prediction_error_bytes"])
        if (hold["needed_bytes"] != host + error
                or hold["needed_bytes"] + proof["margin_bytes"] <= proof["available_before_load"]):
            return None
        ratio = max(1.0, current / factor)
        host = max(math.ceil(host * ratio), int(raw * max(current, factor)))
        error = max(host // 20, math.ceil(proof["selected_prediction_error_bytes"] * ratio))
        return max(hold["needed_bytes"], host + error)
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return None


def memory_freed(store):
    """A size held for lack of free memory is retried once that much is free."""
    saved = store.get("calibration") or {}
    if (saved.get("progress") or {}).get("completion_reason") != "held":
        return False
    tries = saved.get("held_retries", {})
    # Pressure holds record a stop on the way up and keep the original25%
    # uncertainty. Typed normal-budget holds already include measured normal
    # prediction error, and only their validated provenance permits reuse.
    needs = []
    for hold in saved.get("held", []):
        if tries.get(held_key(hold), 0) >= 3:
            continue
        if "normal_admission_budget" in hold or "normal_admission" in hold:
            needed = normal_admission_needed(saved, hold)
            if needed is not None:
                needs.append((needed, True))
        else:
            needs.append((int(hold["needed_bytes"] * 1.25), False))
    if not needs:
        return False
    try:
        from ..platform import current
        from .sizing import PressureHistory

        sample = current().memory()
        eligible = [needed for needed, normal in needs
                    if not normal or sample.total == saved.get("memory_baseline", {}).get("total")]
        if not eligible:
            return False
        needed = min(eligible)
        history = PressureHistory(store.get("memory_pressure_history", {}))
        if (history.data.get("critical_boundary") or {}).get("warning_available"):
            # Re-check a learned boundary while waiting on it: nothing else
            # samples memory then, so one PSI spike at 139 of 188 GB free
            # held a 6 GB size for 1 h 42 min. It expires once normal
            # samples outnumber the critical ones it came from.
            history.observe(sample)
            store.set("memory_pressure_history", history.data)
        return needed + history.margin_for(sample) <= sample.available
    except Exception:
        return False


def _needs_growth(config, store):
    saved = store.get("calibration") or {}
    if fusion_measurement_missing(config, saved):
        return True
    rows = saved.get("rows", [])
    if not rows:
        return False  # Initial/legacy admission is handled by the scheduler.
    progress = saved.get("progress") or {}
    if progress:
        if progress.get("policy") != policy_key(config):
            return True
        if progress.get("pool") != revisions_key(sample_revisions(store, config)):
            return True
        pending = pending_keys(store, config)
        # Scoring is not evidence that an intact sample fitted a measured
        # slice. Legacy stores can have no pending revisions and an empty
        # pool after scoring everything under an interrupted first probe.
        target = target_length(config, saved.get("samples", []), pending)
        if target and (
            target > progress.get("target_sequence", 0)
            or not coverage(config, rows, target)
            and progress.get("completion_reason") not in {"memory", "held"}
        ):
            return True
        return not progress.get("complete", False)
    # Old installations recorded rows but no completion evidence. A small
    # measurement is usable evidence, never proof that calibration is finished.
    return bool(sample_revisions(store, config)) or not coverage(
        config, rows, config.max_sequence
    )


def measure_pool(config, store, tokenizer, previous_samples=()):
    from .prompts import UnusableStep, paired_prompts

    from .length_identity import measurement_identity, reusable, sample_identity

    steps = sample_pool(store, config)
    measurement = measurement_identity(config, tokenizer)
    previous = {}
    if isinstance(previous_samples, (list, tuple)):
        for row in previous_samples:
            if type(row) is dict and type(row.get("length_identity")) is str:
                previous.setdefault(row["length_identity"], []).append(row)
    samples = []
    for step in steps:
        identity = sample_identity(step, measurement)
        matches = previous.get(identity, [])
        if len(matches) == 1 and reusable(matches[0], identity, config.response_tokens, step):
            samples.append({
                "id": step["id"], "revision": revision_id(step),
                "required_sequence": matches[0]["required_sequence"],
                "teacher_sequence": matches[0]["teacher_sequence"],
                "length_identity": identity,
            })
            continue
        try:
            student, teacher = paired_prompts(
                tokenizer, step, config, check_length=False
            )
        except UnusableStep:
            continue
        samples.append(
            {
                "id": step["id"],
                "revision": revision_id(step),
                "required_sequence": len(student) + config.response_tokens,
                "teacher_sequence": len(teacher) + config.response_tokens,
                **({"length_identity": identity} if identity is not None else {}),
            }
        )
    target = target_length(config, samples, pending_keys(store, config))
    return samples, target, pool_key(steps)


def teacher_measured(saved):
    return max(
        (
            r.get("teacher_sequence", 0)
            for r in saved.get("rows", []) + saved.get("teacher_rows", [])
        ),
        default=0,
    )


TEACHER_TRIES = 2


def pending_teachers(config, saved, store=None):
    """The teacher length each pending example needs."""
    pending = pending_keys(store, config) if store else None
    return [
        s.get("teacher_sequence") or s["required_sequence"]
        for s in saved.get("samples", [])
        if pending is None or (s["id"], s["revision"]) in pending
    ]


def teacher_to_ask(config, saved, store, sizing):
    """The calibration with the teacher length to measure for examples that
    today's slice defers (sizing admits shorter teachers only), or None when
    measuring would not help: then they wait, and the reason says so.

    It asks for the longest deferred length below the shortest measured one
    that does not fit, so one measurement admits all of them (#140). If an
    earlier ask was measured and still did not fit, it asks for the middle
    of what is left, so the lengths are bisected, not tried one by one."""
    admitted = sizing.get("max_teacher_sequence", float("inf"))
    deferred = sorted(t for t in pending_teachers(config, saved, store) if t > admitted)
    if not deferred:
        return None
    tries = saved.get("teacher_tries", {})
    measured = [
        r.get("teacher_sequence", 0)
        for r in saved.get("teacher_rows", [])
        + saved.get("teacher_limits", [])
        + [h for h in saved.get("held", []) if h.get("kind") == "teacher"]
    ] + [
        # Asked and failed every try: it does not fit either; look below it.
        w
        for w in saved.get("teacher_wanted", [])
        if tries.get(str(w), 0) >= TEACHER_TRIES
    ]
    ceiling = min((t for t in measured if t >= deferred[0]), default=None)
    # Within a tenth of a length that does not fit, it would not fit either.
    gap = [
        t
        for t in deferred
        if ceiling is None or (t < ceiling and not close_enough(t, ceiling))
    ]
    if not gap:
        return None
    asked_before = ceiling is not None and ceiling in saved.get("teacher_wanted", [])
    length = gap[(len(gap) - 1) // 2] if asked_before else gap[-1]
    return ask_for_teacher(saved, length)


def teacher_wanted(saved):
    """Teacher lengths deferred examples need that no measurement covers yet.

    Measuring doubles the teacher length toward the longest example, so it
    can jump over the length most examples need. When the measured length
    above it does not fit beside the user's server, every example is
    deferred and nothing measures again (#140); the scheduler then asks for
    that exact length here."""
    done = [
        r.get("teacher_sequence", 0)
        for r in saved.get("teacher_rows", [])
        + saved.get("teacher_limits", [])
        + [h for h in saved.get("held", []) if h.get("kind") == "teacher"]
    ]
    limits = [r.get("teacher_sequence", 0) for r in saved.get("teacher_limits", [])]
    tries = saved.get("teacher_tries", {})
    return sorted(
        w
        for w in set(saved.get("teacher_wanted", []))
        if not any(w <= t and close_enough(w, t) for t in done)
        # Beyond the whole machine: never measured again.
        and not any(t <= w for t in limits)
        # A measurement that failed twice (the card was full, say) is not
        # asked again; otherwise the model would measure instead of train.
        and tries.get(str(w), 0) < TEACHER_TRIES
    )


def ask_for_teacher(saved, length):
    """The calibration with a teacher of `length` tokens asked for (measuring
    is then incomplete), or None when a measurement already covers it."""
    asked = saved | {
        "teacher_wanted": sorted(set(saved.get("teacher_wanted", [])) | {length})
    }
    if not teacher_wanted(asked):
        return None
    if asked.get("progress"):
        asked["progress"] = asked["progress"] | {"complete": False}
    return asked


def bracket(config, rows, limits):
    """The smallest-chunk failure and the largest success below it."""
    boundary = min(
        (
            r["sequence"]
            for r in limits
            if dimensions(r)[1] <= config.response_tokens and dimensions(r)[2] == 1
        ),
        default=None,
    )
    maximum = max(
        (
            r["sequence"]
            for r in rows
            if dimensions(r)[1] >= config.response_tokens
            and dimensions(r)[2] == 1
            and (boundary is None or r["sequence"] < boundary)
        ),
        default=0,
    )
    return boundary, maximum


def chunk_limited(config, limits, target, maximum):
    return (
        any(
            r["sequence"] <= target
            and dimensions(r)[1] <= config.response_tokens
            and 1 < dimensions(r)[2] <= min(config.token_chunk, config.response_tokens)
            for r in limits
        )
        and maximum >= target
    )


def progress(config, saved, target, pool):
    rows = rows_for_policy(config, saved.get("rows", []))
    current_fusion = fusion_policy(config)
    if current_fusion is not None and (saved.get("progress") or {}).get("fusion_policy") != current_fusion:
        rows = []
    failures = saved.get("capacity_limits", [])
    held = [h for h in saved.get("held", []) if h.get("kind") == "sequence"]
    # A failing probe brackets capacity. Only an adjacent successful probe at
    # the smallest chunk proves that *no* larger sequence fits.
    boundary, maximum = bracket(config, rows, failures)
    memory_bounded = boundary is not None and close_enough(maximum, boundary)
    chunk_bounded = chunk_limited(config, failures, target, maximum)
    # A size held for lack of free memory brackets only today's capacity:
    # measurement pauses there, but no sample is judged by it.
    held_boundary, held_maximum = bracket(config, rows, failures + held)
    sequence_held = (
        held_boundary is not None and close_enough(held_maximum, held_boundary)
    ) or chunk_limited(config, held, target, held_maximum)
    teacher_target = saved.get("teacher_target_sequence", 0)
    measured_teacher = teacher_measured(saved)
    teacher_bounds = [
        r["teacher_sequence"]
        for r in saved.get("teacher_limits", [])
        + [h for h in saved.get("held", []) if h.get("kind") == "teacher"]
    ]
    teacher_stopped = bool(teacher_bounds) and close_enough(
        measured_teacher, min(teacher_bounds)
    )
    teacher_done = (
        measured_teacher >= teacher_target or teacher_stopped
    ) and not teacher_wanted(saved)
    sequence_done = coverage(config, rows, target) or sequence_held
    # A teacher length asked for (teacher_wanted) is measured even when the
    # window reached its memory limit; otherwise it would be asked forever.
    complete = (sequence_done and teacher_done) or (
        (memory_bounded or chunk_bounded) and not teacher_wanted(saved)
    )
    if fusion_policy(config) is not None and not rows:
        complete = False
    if memory_bounded or chunk_bounded:
        reason = "memory"
    elif complete and saved.get("held"):
        reason = "held"
    elif complete:
        reason = "coverage"
    else:
        reason = "partial"
    result = {
        "phase": "calibrate",
        "policy": policy_key(config),
        "pool": pool,
        "target_sequence": target,
        "measured_sequence": max((r["sequence"] for r in rows), default=0),
        "teacher_target_sequence": teacher_target,
        "teacher_measured_sequence": measured_teacher,
        "complete": complete,
        "completion_reason": reason,
        "memory_ceiling": maximum if memory_bounded else None,
    }
    if current_fusion is not None:
        result["fusion_policy"] = current_fusion
    return result


def smallest_pending(config, saved, store=None):
    """The shortest full context a pending example needs its teacher to read.

    The student backpropagates only its gradient window, so whether any
    example can train now depends on the teacher envelope, not the window."""
    pending = pending_keys(store, config) if store else None
    return min(
        (
            s.get("teacher_sequence") or s["required_sequence"]
            for s in saved.get("samples", [])
            if pending is None or (s["id"], s["revision"]) in pending
        ),
        default=None,
    )


def measuring_tokens(progress):
    """(done, target, longer): the dimension still being measured.

    Once the gradient window covers its target, only the teacher envelope can
    still be growing; showing the window would read 8192 of 6833."""
    measured = progress.get("measured_sequence") or 0
    target = progress.get("target_sequence") or 0
    teacher = progress.get("teacher_measured_sequence") or 0
    teacher_target = progress.get("teacher_target_sequence") or 0
    if target and measured >= target and teacher_target > teacher:
        return teacher, teacher_target, True
    return (min(measured, target) if target else measured), target, False


def measurement_text(progress):
    done, target, longer = measuring_tokens(progress)
    return f"measuring training size · {done} of ~{target} tokens" + (
        " · longer contexts" if longer else ""
    )


def training_window(config, saved):
    """What the dashboard says about a model's measured training window.

    Songe measures only as far as the recorded conversations need (target
    sequence), unless memory runs out first. So the measured window is either
    the memory limit or "enough for the conversations so far"; which one is
    decided by the same bracket the measurement itself uses. None before the
    first measurement.
    """
    saved = saved or {}
    rows = saved.get("rows", [])
    if not config.calibration_available or not rows:
        return None
    failures = saved.get("capacity_limits", []) + [
        h for h in saved.get("held", []) if h.get("kind") == "sequence"
    ]
    boundary, maximum = bracket(config, rows, failures)
    limited = boundary is not None and close_enough(maximum, boundary)
    step = config.calibrated_step_seconds or 0
    return {
        "window": int(config.max_sequence),
        "limit": "memory" if limited else "conversations",
        "served": int(config.context_window) if config.context_window else None,
        "example_seconds": round(step / max(1, config.accumulation), 1) if step else None,
    }
