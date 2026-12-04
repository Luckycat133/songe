"""Finite rebuild identities, using registered temporary native Stores only."""

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from songe import schedule
from songe.config import Config, training_fingerprint
from songe.log import Store
from songe.source_scope import Ownership

A, B = "cpu-fixture/rebuild-a", "cpu-fixture/rebuild-b"


@pytest.fixture
def rebuild_store(tmp_path):
    root = Store(tmp_path / "installation")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"CPUFixtureOnly"}')
    config = Config(model=str(model), model_key=A, learning="dreams")
    with root.connect() as db:
        for name in (A, B):
            db.execute(
                "INSERT INTO models(id,config,enabled,support,learning_level) VALUES (?,?,1,'trainable','all')",
                (
                    name,
                    json.dumps(
                        asdict(replace(config, model_key=name, public_model=name))
                    ),
                ),
            )
    scoped = root.scoped(A)
    scoped.set("candidate_generation", 1)
    scoped.set("environment_fingerprint", "fixture-env")
    scoped.set("rebuild_required", True)
    scoped.set("experience_watermark", 37)
    scoped.set("practice_revisions", {"fixture-scene": 11})
    with scoped.connect() as db:
        assert Ownership(scoped, db).learner == A
    return config, scoped, root.scoped(B)


def completed_attempt(config, store, *, key=None, **updates):
    record = {
        "rebuild": schedule.rebuild_reason(config, store),
        "rebuild_key": key or schedule.rebuild_key(config, store),
        "configuration": training_fingerprint(config),
        "base_fingerprint": schedule.base_fingerprint(config),
        "generation": store.get("candidate_generation"),
        "environment": store.get("environment_fingerprint"),
        "ended_at": 100.0,
    }
    values = dict(status="rejected", phase="check", progress=1, record=record)
    values.update(updates)
    return store.night(None, **values)


def state_snapshot(store):
    with store.connect() as db:
        return list(db.execute("SELECT key,value FROM state ORDER BY key"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("calibrated_peak_gb", 17.25),
        ("calibrated_step_seconds", 12.0),
        ("calibration_available", True),
        ("port", 8765),
        ("quick_quiet_seconds", 300.0),
    ],
)
def test_non_training_changes_preserve_real_legacy_completion(
    rebuild_store, field, value
):
    config, store, _ = rebuild_store
    key = schedule.legacy_rebuild_key(config, store)
    store.set("completed_rebuild", key)
    completed_attempt(config, store, key=key)
    updated = replace(config, **{field: value})
    assert training_fingerprint(config) == training_fingerprint(updated)
    assert key != schedule.legacy_rebuild_key(updated, store)
    before = state_snapshot(store)
    assert not schedule.rebuild_pending(updated, store)
    assert schedule.rebuild_key(updated, store) == schedule.rebuild_key(config, store)
    assert state_snapshot(store) == before  # migration is read-only
    assert store.get("completed_rebuild_v2") is None


def test_old_exact_completion_remains_compatible_without_synthesizing_a_night(
    rebuild_store,
):
    config, store, _ = rebuild_store
    store.set("completed_rebuild", schedule.legacy_rebuild_key(config, store))
    assert not store.nights()
    assert not schedule.rebuild_pending(config, store)
    assert not store.nights() and store.get("completed_rebuild_v2") is None


@pytest.mark.parametrize(
    "status", ["accepted", "ready", "running", "interrupted", "failed"]
)
def test_only_real_rejected_terminal_attempt_can_migrate_legacy_key(
    rebuild_store, status
):
    config, store, _ = rebuild_store
    legacy = schedule.legacy_rebuild_key(config, store)
    store.set("completed_rebuild", legacy)
    night = completed_attempt(config, store, key=legacy, status=status)
    updated = replace(config, calibrated_peak_gb=17.25)
    before = state_snapshot(store)
    assert schedule.rebuild_pending(updated, store)
    assert not schedule.mark_rebuild_completed(updated, store, night)
    assert state_snapshot(store) == before


@pytest.mark.parametrize(
    "change",
    [
        "phase",
        "progress",
        "ended_at",
        "configuration",
        "base_fingerprint",
        "generation",
        "environment",
        "rebuild",
        "rebuild_key",
        "model",
    ],
)
def test_legacy_migration_requires_exact_original_terminal_evidence(
    rebuild_store, change
):
    config, store, foreign = rebuild_store
    legacy = schedule.legacy_rebuild_key(config, store)
    store.set("completed_rebuild", legacy)
    night_id = completed_attempt(config, store, key=legacy)
    night = store.nights()[0]
    record = copy.deepcopy(night["record"])
    if change in {"phase", "progress"}:
        store.night(night_id, **{change: "swap" if change == "phase" else 0.9})
    elif change == "model":
        with store.connect() as db:
            db.execute(
                "UPDATE nights SET model_id=? WHERE id=?", (foreign.model_id, night_id)
            )
    else:
        record[change] = None if change == "ended_at" else "different"
        store.night(night_id, record=record)
    updated = replace(config, port=8765)
    before = state_snapshot(store)
    assert schedule.rebuild_pending(updated, store)
    assert state_snapshot(store) == before


@pytest.mark.parametrize("change", ["training", "generation", "environment", "base"])
def test_semantic_training_environment_generation_and_base_still_rearm(
    rebuild_store, change
):
    config, store, _ = rebuild_store
    night = completed_attempt(config, store)
    assert schedule.mark_rebuild_completed(config, store, night)
    assert not schedule.rebuild_pending(config, store)
    if change == "training":
        config = replace(config, learning_rate=config.learning_rate * 2)
    elif change == "base":
        (Path(config.model) / "fixture.safetensors").write_bytes(b"CPUFixtureOnly")
    else:
        store.set(
            "candidate_generation"
            if change == "generation"
            else "environment_fingerprint",
            2 if change == "generation" else "changed-env",
        )
    assert schedule.rebuild_pending(config, store)


def test_resumed_legacy_attempt_records_v2_without_rewriting_record_or_watermarks(
    rebuild_store,
):
    config, store, _ = rebuild_store
    legacy = schedule.legacy_rebuild_key(config, store)
    night = completed_attempt(
        config, store, key=legacy, status="interrupted", progress=0.7
    )
    assert not schedule.mark_rebuild_completed(config, store, night)
    assert store.get("completed_rebuild") is None
    store.night(night, status="rejected", progress=1)
    record = copy.deepcopy(store.nights()[0]["record"])
    updated = replace(config, calibrated_step_seconds=19)
    assert schedule.mark_rebuild_completed(updated, store, night)
    assert store.get("completed_rebuild") == legacy
    marker = store.get("completed_rebuild_v2")
    assert marker == {
        "schema": 2,
        "key": schedule.rebuild_key(updated, store),
        "night": night,
        "attempt_key": legacy,
    }
    assert store.nights()[0]["record"] == record
    assert store.get("experience_watermark") == 37
    assert store.get("practice_revisions") == {"fixture-scene": 11}
    assert not schedule.rebuild_pending(replace(updated, port=9001), store)


def test_unmatched_or_fake_v2_marker_does_not_acknowledge_pending_work(rebuild_store):
    config, store, _ = rebuild_store
    store.set("completed_rebuild", "unmatched-legacy-marker")
    store.set(
        "completed_rebuild_v2",
        {
            "schema": 2,
            "key": schedule.rebuild_key(config, store),
            "night": 17,
            "attempt_key": "unmatched-legacy-marker",
        },
    )
    assert schedule.rebuild_pending(config, store)
    assert store.get("completed_rebuild") == "unmatched-legacy-marker"


def test_no_reason_never_triggers(rebuild_store):
    config, store, _ = rebuild_store
    store.set("rebuild_required", False)
    assert schedule.rebuild_reason(config, store) is None
    assert not schedule.rebuild_pending(config, store)
