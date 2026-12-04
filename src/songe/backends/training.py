"""Resumable optimizer units shared by the training backends."""

import json
import math
import os
import shutil
import time
import uuid

from ..steps import digest, revision_id
from ..storage import write_json


def sample_plan(pool, anchors, fraction):
    """One pass over the selected pool, interleaved with finite rehearsal.

    Rehearsal targets the configured share, cycling only the anchor set when
    needed. A full rehearsal share means one pass over all available anchors
    alongside the pool. An anchor never replaces a selected experience.
    """
    if not pool:
        return []
    count = (
        0
        if not anchors
        else (
            math.ceil(len(pool) * fraction / (1 - fraction))
            if fraction < 1
            else len(anchors)
        )
    )
    plan, anchor = [], 0
    for index in range(len(pool)):
        plan.append((False, index))
        while anchor < (index + 1) * count // len(pool):
            plan.append((True, anchor % len(anchors)))
            anchor += 1
    return plan


def sample_weights(pool):
    """How much each pool sample counts in its optimizer step; 1 on average.

    A lesson counts once however many of its practice scenes were kept (one
    to practice_per_signal), so its samples share its weight. A sample that
    is not a practice scene is its own unit and all weights are 1.
    """
    units = [step.get("signal_id") or step["id"] for step in pool]
    scenes = {}
    for unit in units:
        scenes[unit] = scenes.get(unit, 0) + 1
    return [len(pool) / (len(scenes) * scenes[unit]) for unit in units]


CHECKPOINT_MIN_SECONDS = 30.0


ROLLOUT_FIELDS = {
    "tokens": int, "max_tokens": int, "finish_reason": str, "cap_reached": bool,
    "valid": bool, "tool_call_count": int, "visible_chars": int,
    "still_thinking": bool, "thinking_end_seen": bool, "parse_status": str,
}


def rollout_metadata(tokenizer, prompt, tokens, text, last, tools, max_tokens):
    """Counts and structure only. Never retain generated text or token IDs."""
    result = {key: None for key in ROLLOUT_FIELDS}
    result.update(tokens=len(tokens), max_tokens=max_tokens,
                  cap_reached=len(tokens) >= max_tokens, parse_status="unknown")
    try:
        finish = getattr(last, "finish_reason", None)
        result["finish_reason"] = finish if isinstance(finish, str) else None
    except Exception:
        pass
    try:
        starts, ends = tokenizer.think_start_tokens, tokenizer.think_end_tokens
        if not starts or not ends:
            raise ValueError("Thinking protocol markers are unavailable")

        def last_marker(values, marker):
            return next((i for i in range(len(values) - len(marker), -1, -1)
                         if list(values[i:i + len(marker)]) == list(marker)), -1) if marker else -1

        start, end = last_marker(prompt, starts), last_marker(prompt, ends)
        initially_thinking = start > end
        start, end = last_marker(tokens, starts), last_marker(tokens, ends)
        result["thinking_end_seen"] = end >= 0
        result["still_thinking"] = start > end if max(start, end) >= 0 else initially_thinking
        from ..quick import visible
        from ..inkling_protocol import active, looks_framed, tool_call_start, THINK

        shown = text
        if active(tokenizer):
            # The template can already supply the thinking opener. Reattach
            # only its known channel for visibility accounting when the raw
            # response begins with its body; later end/text/tool frames retain
            # their actual boundaries. Never alter the parser's original text.
            if initially_thinking and not looks_framed(text):
                shown = tool_call_start + THINK + text
        elif tokenizer.think_start and tokenizer.think_end:
            # A template may already have opened thinking in the prompt. Do
            # not count an unfinished reasoning-only rollout as visible prose.
            pieces, remaining, thinking = [], text, initially_thinking
            while remaining:
                marker = tokenizer.think_end if thinking else tokenizer.think_start
                before, found, remaining = remaining.partition(marker)
                if not thinking:
                    pieces.append(before)
                if not found:
                    break
                thinking = not thinking
            shown = "".join(pieces)
        result["visible_chars"] = len(visible(shown))
    except Exception:
        # Missing protocol information is unknown, rather than a guess that
        # the model is or is not still thinking.
        pass
    try:
        from ..sleep.examples import answer

        parsed = answer(text, tokenizer, tools)
        result.update(valid=parsed["valid"], tool_call_count=len(parsed["tool_calls"]), parse_status="ok")
    except Exception:
        pass
    return result


def rollout_record(backend, step, is_anchor, cursor, iteration, count):
    """Sanitize the backend side channel before it reaches a durable record."""
    try:
        metadata = backend.last_training_rollout
    except Exception:
        metadata = None
    metadata = metadata if isinstance(metadata, dict) else {}
    clean = {key: metadata.get(key) if type(metadata.get(key)) is kind else None
             for key, kind in ROLLOUT_FIELDS.items()}
    if clean["parse_status"] not in {"ok", "unknown"}:
        clean["parse_status"] = "unknown"
    # The successful train_step's returned count is actual loss-token evidence
    # even if optional parsing failed. Never copy arbitrary side-channel text.
    clean["tokens"] = count
    return {"cursor": cursor, "optimizer_iteration": iteration, "step_id": step["id"],
            "revision": revision_id(step), "rehearsal": bool(is_anchor), **clean}


def restored_rollouts(meta, cursor, iteration, plan, pool, anchors, accumulation):
    audit = (meta or {}).get("training_rollouts")
    try:
        unknown, samples = audit["unknown_before_cursor"], audit["samples"]
        if (audit.get("schema") != 1 or type(unknown) is not int or not 0 <= unknown <= cursor
                or not isinstance(samples, list)
                or [sample["cursor"] for sample in samples] != list(range(unknown, cursor))
                or any(type(sample["optimizer_iteration"]) is not int
                       or not 0 < sample["optimizer_iteration"] <= iteration for sample in samples)):
            raise ValueError("unbound rollout metadata")
        for sample in samples:
            is_anchor, index = plan[sample["cursor"]]
            step = anchors[index] if is_anchor else pool[index]
            if (type(sample["rehearsal"]) is not bool or sample["rehearsal"] != bool(is_anchor)
                    or sample["step_id"] != step["id"] or sample["revision"] != revision_id(step)
                    or sample["optimizer_iteration"] != sample["cursor"] // accumulation + 1):
                raise ValueError("rollout does not match the frozen sample plan")
        return {"schema": 1, "unknown_before_cursor": unknown, "samples": [
            {key: sample.get(key) for key in ("cursor", "optimizer_iteration", "step_id", "revision", "rehearsal")}
            | {key: sample.get(key) if type(sample.get(key)) is kind else None for key, kind in ROLLOUT_FIELDS.items()}
            for sample in samples]}
    except Exception:
        return {"schema": 1, "unknown_before_cursor": cursor, "samples": []}


def _inplace(value, method, other):
    """value <op>= other without a copy for tensors (a large adapter's
    gradients are gigabytes); plain numbers (test doubles) get the result."""
    if hasattr(value, method):
        return getattr(value, method)(other)
    return {"mul_": value * other, "add_": value + other, "div_": value / other}[method]


def train(backend, pool, anchors, work, progress):
    config = backend.config
    if not pool:
        return {"iterations": 0, "steps_learned": 0, "trained_revisions": {}}
    # Freeze the sample order independently of each slice's memory sizing.
    plan_path = work / "training-plan.json"
    identity = {"pool": digest(pool), "anchors": digest(anchors)}
    if plan_path.exists():
        saved = json.loads(plan_path.read_text(encoding="utf-8"))
        if any(saved[k] != value for k, value in identity.items()):
            # Free memory decides which examples fit this slice; a smaller fit
            # pauses the cycle (resumable) instead of discarding its progress.
            from . import Interrupted

            raise Interrupted("waiting for memory to fit this cycle's examples")
        plan = saved["samples"]
        accumulation = saved.get("accumulation", config.accumulation)
    else:
        plan = sample_plan(pool, anchors, config.anchor_fraction)
        accumulation = config.accumulation
    write_json(plan_path, identity | {"samples": plan, "accumulation": accumulation})
    checkpoint = work / "checkpoint.json"
    meta = (
        json.loads(checkpoint.read_text(encoding="utf-8"))
        if checkpoint.exists()
        else None
    )
    iteration = meta["iteration"] if meta else 0
    cursor = meta["sample_cursor"] if meta else 0
    rollout_audit = restored_rollouts(meta, cursor, iteration, plan, pool, anchors, accumulation)
    audit_enabled = backend.kind == "mlx" or bool(meta and "training_rollouts" in meta)

    def audit_fields():
        return {"training_rollouts": rollout_audit | {"samples": list(rollout_audit["samples"])}} if audit_enabled else {}
    budget = math.ceil(len(plan) / accumulation)
    backend.prepare()
    warmup = min(10, max(1, budget // 10))  # Same short warmup as mlx-lm.

    def schedule(index):
        if index < warmup:
            return config.learning_rate * (index + 1) / warmup
        return (
            config.learning_rate
            * (
                1
                + math.cos(math.pi * min(1, (index - warmup) / max(1, budget - warmup)))
            )
            / 2
        )

    optimizer = backend.optimizer(schedule)
    weights = sample_weights(pool)
    losses, learned, skipped = [], set(), 0
    is_torch = backend.kind == "torch"
    if not is_torch:
        from mlx.utils import tree_flatten, tree_map, tree_unflatten

    if meta:
        generation = work / meta["directory"]
        backend.restore(generation)
        if is_torch:
            state = backend.torch.load(
                generation / "optimizer.pt",
                # Split layers: each state moves to its parameter's GPU
                # in load_state_dict; read to host first, not all to one.
                map_location="cpu" if getattr(backend, "split", False) else backend.device,
                weights_only=True,
            )
            optimizer.load_state_dict(state["optimizer"])
            from .torch import repage

            repage(optimizer)
            backend._updates = state["updates"]
        else:
            state = backend.mx.load(str(generation / "optimizer.safetensors"))
            optimizer.state = tree_unflatten(list(state.items()))
        iteration, losses = meta["iteration"], meta["losses"]
        learned = set(meta.get("learned", []))
    started = time.monotonic()

    from . import Interrupted

    saved = {"at": time.monotonic(), "cost": 0.0, "iteration": iteration}

    def checkpoint_due():
        # A checkpoint is the adapter plus optimizer state (gigabytes for a
        # large model). Writing one after every step wears the disk and can
        # cost more than the step, so they are spaced to at most a tenth of
        # the training time, and one is written when the run is interrupted.
        return time.monotonic() - saved["at"] >= max(
            CHECKPOINT_MIN_SECONDS, 10 * saved["cost"]
        )

    def save_checkpoint():
        began = time.monotonic()
        # Never overwrite the generation named by the currently durable manifest.
        name = f"checkpoint-{iteration:06d}-{uuid.uuid4().hex}"
        directory = work / name
        backend.save(directory)
        if is_torch:
            backend.torch.save(
                {"optimizer": optimizer.state_dict(), "updates": backend._updates},
                directory / "optimizer.pt",
            )
        else:
            backend.mx.save_safetensors(
                str(directory / "optimizer.safetensors"),
                dict(tree_flatten(optimizer.state)),
            )
        for path in directory.iterdir():
            if path.is_file():
                with path.open("r+b") as handle:
                    os.fsync(handle.fileno())
        if os.name != "nt":
            handle = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(handle)
            finally:
                os.close(handle)
        write_json(
            checkpoint,
            {
                "directory": name,
                "iteration": iteration,
                "sample_cursor": cursor,
                "losses": losses,
                "learned": sorted(learned),
                **audit_fields(),
            },
        )
        for old in work.glob("checkpoint-*"):
            if old.is_dir() and old.name != name:
                shutil.rmtree(old)
        saved.update(
            at=time.monotonic(), cost=time.monotonic() - began, iteration=iteration
        )

    if not checkpoint.exists():
        save_checkpoint()
    # Measured in this run, for the time left: steps differ in length from
    # the calibration's (long scenes cost more).
    step_times = []
    try:
        while cursor < len(plan):
            # A step boundary: the slice deadline may stop here, never midway.
            getattr(backend, "boundary", backend.check)()
            step_started = time.monotonic()
            gradients, loss, pending, used = None, 0.0, set(), 0
            batch_rollouts = []
            batch = plan[cursor : cursor + accumulation]
            samples = [anchors[i] if anchor else pool[i] for anchor, i in batch]
            seeds = [7613 + cursor + micro for micro in range(len(batch))]
            # The samples of one step are answered by the same weights; a
            # backend that can answer them together does it here, once.
            ahead = (
                backend.rollouts(samples, seeds)
                if len(batch) > 1 and hasattr(backend, "rollouts")
                else [None] * len(batch)
            )
            for micro, (is_anchor, index) in enumerate(batch):
                step = samples[micro]
                try:
                    value, grad, count = (
                        backend.train_step(
                            step, optimizer, seed=seeds[micro], rollout=ahead[micro]
                        )
                        if ahead[micro]
                        else backend.train_step(step, optimizer, seed=seeds[micro])
                    )
                except Exception as error:
                    # A mixture-of-experts model can route a token to another
                    # expert when a checkpointed layer is recomputed for the
                    # backward pass (Inkling 2 Mini: a routing tie), and torch
                    # then stops the step. Nothing was applied yet, so that
                    # one sample is passed over instead of ending the Dream.
                    if type(error).__name__ != "CheckpointError":
                        raise
                    skipped += 1
                    getattr(backend, "release", lambda: None)()
                    continue
                used += 1
                if not math.isfinite(value):
                    raise ValueError("Non-finite training loss")
                if count < 1:
                    raise ValueError("Training sample has no loss tokens")
                try:
                    has_rollout = hasattr(backend, "last_training_rollout")
                except Exception:
                    has_rollout = False
                if audit_enabled or has_rollout:
                    audit_enabled = True
                    batch_rollouts.append(rollout_record(backend, step, is_anchor, cursor + micro, iteration + 1, count))
                # Each sample's loss is already the mean over its own answer:
                # samples are averaged as they are, not by answer length, so a
                # 120-token answer does not count twelve times a 10-token tool
                # call. A lesson's scenes share one lesson's weight; general
                # rehearsal counts 1.
                weight = 1.0 if is_anchor else weights[index]
                if weight != 1.0:
                    if is_torch:
                        # In place: each copy of a large adapter's gradients
                        # is gigabytes of accelerator memory.
                        grad = {n: _inplace(g, "mul_", weight) for n, g in grad.items()}
                    else:
                        grad = tree_map(lambda g, w=weight: g * w, grad)
                if not is_anchor:
                    pending.add(step["id"])
                if gradients is None:
                    gradients = grad
                elif is_torch:
                    gradients = {
                        n: _inplace(g, "add_", grad[n]) for n, g in gradients.items()
                    }
                else:
                    gradients = tree_map(lambda a, b: a + b, gradients, grad)
                if not is_torch:
                    # Materialize the running sum before the next forward pass;
                    # retaining lazy gradient graphs would defeat serial sizing.
                    backend.mx.eval(gradients)
                del grad
                # Return this micro-batch's freed buffers before the next one;
                # otherwise accumulation grows the allocator cache by each shape.
                getattr(backend, "release", lambda: None)()
                loss += value * weight
            if gradients is None:
                # Every sample of this step was passed over.
                cursor += len(batch)
                continue
            size = used
            if is_torch:
                gradients = {n: _inplace(g, "div_", size) for n, g in gradients.items()}
            else:
                gradients = tree_map(lambda x, n=size: x / n, gradients)
                gradients, norm = backend.optim.clip_grad_norm(gradients, max_norm=1.0)
                if not math.isfinite(float(norm)):
                    raise ValueError("Non-finite training gradient")
            backend.apply(gradients, optimizer)
            iteration += 1
            cursor += len(batch)
            # A half batch is rolled back on resume. Only metadata belonging
            # to an actually applied optimizer unit advances with its cursor.
            if audit_enabled:
                rollout_audit["samples"].extend(batch_rollouts)
            learned.update(pending)
            losses.append(loss / size)
            step_times.append(time.monotonic() - step_started)
            if checkpoint_due():
                save_checkpoint()
            # Each step's loss and position go out with its progress, so the
            # record shows them before the next (spaced) checkpoint.
            progress(
                cursor,
                len(plan),
                {
                    "iteration": iteration,
                    "losses": list(losses),
                    "seconds_per_step": sum(step_times) / len(step_times),
                    **audit_fields(),
                },
            )
    except Interrupted:
        # Stopped between steps (a request arrived): keep the steps done. Any
        # other error may have left a step half applied, so nothing is saved.
        if iteration != saved["iteration"]:
            save_checkpoint()
        raise
    if iteration != saved["iteration"]:
        save_checkpoint()
    backend.save(work / "adapter")
    return {
        "iterations": iteration,
        "samples_trained": cursor,
        # In this slice; a resumed run counts from its resume.
        "samples_skipped": skipped,
        "steps_learned": len(learned),
        "trained_revisions": {
            s["id"]: revision_id(s) for s in pool if s["id"] in learned
        },
        "loss": losses[-1] if losses else None,
        "seconds": time.monotonic() - started,
        "peak_memory_gb": backend.peak_memory() / 1e9,
        "layer_deltas": backend.layer_deltas(),
        **audit_fields(),
    }
