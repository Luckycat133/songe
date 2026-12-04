"""Owned pre-snapshot memory deferral, with real registered source ownership."""

import copy
import hashlib
import json
from dataclasses import asdict, replace

import pytest

from songe import schedule
from songe.config import Config, training_fingerprint
from songe.log import Store
from songe.source_scope import Ownership

A, B = "cpu-fixture/unfrozen-a", "cpu-fixture/unfrozen-b"


@pytest.fixture
def early_rewind(tmp_path):
    root = Store(tmp_path / "installation")
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text('{"model_type":"CPUFixtureOnly"}')
    config = Config(model=str(model), model_key=A, learning="hindsight")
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
    store = root.scoped(A)
    exchange = root.record(
        "/v1/chat/completions",
        {"model": A, "messages": [{"role": "user", "content": "Synthetic request"}]},
        {
            "model": A,
            "choices": [
                {"message": {"role": "assistant", "content": "Synthetic answer"}}
            ],
        },
        binding=A + ":base",
    )
    step = {
        "id": "owned-step",
        "conversation": "owned-conversation",
        "split": "train",
        "source_id": exchange,
        "observed_id": 0,
        "context": [{"role": "user", "content": "Synthetic request"}],
        "tools": [],
        "hindsight": [{"role": "user", "content": "Synthetic correction"}],
    }
    store.sync_steps([step])
    store.set("candidate_generation", 1)
    store.set("current", A + ":base")
    night_id = store.night(None)
    work = store.root / "versions" / f"night-{night_id}"
    work.mkdir(parents=True)
    (work / "songe_work.json").write_text(
        json.dumps({"night": night_id, "installation_id": store.get("installation_id")})
    )
    (work / "experience.json").write_text(
        json.dumps({"new": [], "pool": [step], "heldout": []})
    )
    record = {
        "work": str(work),
        "expected": store.get("current"),
        "configuration": training_fingerprint(config),
        "base_fingerprint": schedule.base_fingerprint(config),
        "generation": store.get("candidate_generation"),
        "environment": store.get("environment_fingerprint"),
        "reason": "Waiting for memory: intact training samples deferred",
    }
    store.night(night_id, status="interrupted", phase="rewind", record=record)
    with store.connect() as db:
        assert Ownership(store, db).learner == A
    return config, store, work, step


def latest(store):
    return store.nights()[0]


def test_owned_early_memory_deferral_resumes_without_rewriting_journal_or_record(
    early_rewind,
):
    config, store, work, _ = early_rewind
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in work.iterdir()
    }
    night = copy.deepcopy(latest(store))
    assert schedule.resumable(night, store, config)
    assert latest(store) == night
    assert before == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in work.iterdir()
    }


@pytest.mark.parametrize(
    "name,directory",
    [
        ("checkpoint.json", False),
        ("checkpoint-000001", True),
        ("adapter", True),
        ("trained.json", False),
        ("training-plan.json", False),
        ("train-progress.json", False),
        ("training_rollouts.json", False),
        ("iterations.json", False),
        ("unknown-state.json", False),
    ],
)
def test_missing_snapshot_with_any_training_or_unknown_trace_does_not_resume(
    early_rewind, name, directory
):
    config, store, work, _ = early_rewind
    if directory:
        (work / name).mkdir()
    else:
        (work / name).write_text("{}")
    assert not schedule.resumable(latest(store), store, config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("iterations", 0),
        ("training_rollouts", {}),
        ("consolidate_started", False),
        ("consolidate_seconds", 0),
        ("memory_stage", None),
        ("samples", {}),
        ("data_progress", {"phase": "train", "completed": 0}),
    ],
)
def test_training_record_trace_cannot_be_treated_as_fresh_missing_snapshot(
    early_rewind, field, value
):
    config, store, _, _ = early_rewind
    night = latest(store)
    store.night(night["id"], record=night["record"] | {field: value})
    assert not schedule.resumable(latest(store), store, config)


@pytest.mark.parametrize(
    "field",
    ["configuration", "base_fingerprint", "expected", "generation", "environment"],
)
def test_original_native_identity_changes_still_prevent_early_resume(
    early_rewind, field
):
    config, store, _, _ = early_rewind
    night = latest(store)
    store.night(night["id"], record=night["record"] | {field: "changed"})
    assert not schedule.resumable(latest(store), store, config)


def test_updated_source_revision_and_actual_ownership_withdrawal_reject_cached_experience(
    early_rewind,
):
    config, store, _, step = early_rewind
    store.sync_steps([step | {"observed_id": step["source_id"] + 1}])
    assert not schedule.resumable(latest(store), store, config)
    store.sync_steps([step])
    with store.connect() as db:
        db.execute(
            "UPDATE exchanges SET binding=?,response=? WHERE id=?",
            (
                B + ":base",
                json.dumps(
                    {
                        "model": B,
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "Synthetic foreign answer",
                                }
                            }
                        ],
                    }
                ),
                step["source_id"],
            ),
        )
        assert not Ownership(store, db).reading_ids()
    assert not schedule.resumable(latest(store), store, config)


def test_absent_or_empty_experience_is_not_early_deferral_evidence(early_rewind):
    config, store, work, _ = early_rewind
    (work / "experience.json").unlink()
    assert not schedule.resumable(latest(store), store, config)
    (work / "experience.json").write_text('{"new":[],"pool":[],"heldout":[]}')
    assert not schedule.resumable(latest(store), store, config)


def test_frozen_snapshot_does_not_excuse_missing_experience_and_foreign_night_is_rejected(
    early_rewind,
):
    config, store, work, step = early_rewind
    (work / "experience.json").unlink()
    (work / "snapshot.json").write_text(json.dumps({"pool": [step], "heldout": []}))
    assert not schedule.resumable(latest(store), store, config)
    (work / "snapshot.json").unlink()
    (work / "experience.json").write_text(
        json.dumps({"new": [], "pool": [step], "heldout": []})
    )
    assert not schedule.resumable(latest(store) | {"model_id": B}, store, config)
