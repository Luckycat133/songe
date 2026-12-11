"""Dashboard pending counts keep native eligibility and retry bookkeeping."""

import json

import pytest

from songe import pipeline
from songe.practice import pool


def test_pending_counts_match_training_without_preparing_large_prompts(config, store, monkeypatch):
    config.learning = "dreams"
    signal = next(f"s{i}" for i in range(100) if not pool.held_out(f"s{i}"))
    rows = [
        {"id": name, "signal_id": signal, "messages": [{"role": "user", "content": "long context " * 1000}],
         "tools": [], "teacher_note": "note", "later": 2}
        for name in ["fresh", "trained", "retry", "held", "blocked", "deleted", "empty"]
    ]
    rows[4]["signal_id"] = "blocked"
    rows[5]["deleted"] = True
    rows[6]["messages"] = []
    with store.connect() as db:
        for row in rows:
            db.execute('INSERT INTO practice(id,model_id,signal_id,payload,kept,"drop",created) '
                       'VALUES (?,?,?,?,1,NULL,0)',
                       (row["id"], store.model_id, row["signal_id"], json.dumps(row)))
    store.set(pool.EXTRA_HELD_OUT_SCENES, ["held"])
    store.set("learning_mode", "dreams")
    revisions = pool.practice_revisions(store)
    store.set("practice_revisions", {"practice:trained#s3": revisions["practice:trained#s3"]})
    store.set(pool.REJECTED, {"practice:retry#s3": [revisions["practice:retry#s3"], 1]})
    monkeypatch.setattr(pool, "not_admitted", lambda _: {"blocked"})
    expected = pool.untrained(store)
    assert {row["id"] for row in expected} == {"practice:fresh#s3", "practice:retry#s3"}

    redacted, original = [], pool.redact_secrets_value

    def redact(value):
        redacted.append(value)
        return original(value)

    monkeypatch.setattr(pool, "redact_secrets_value", redact)
    assert pool.practice_metadata(store) == [
        {"id": step["id"], "source_id": step["source_id"]}
        for step in pool.practice_steps(store)
    ]
    redacted.clear()
    assert pool.pending(config, store) == len(expected)
    assert redacted and all(set(value) <= {"id", "signal_id"} for value in redacted)
    store.set("practice_revisions", {"practice:trained#s3": revisions["practice:trained#s3"],
                                     "practice:fresh#s3": revisions["practice:fresh#s3"]})
    assert pool.pending(config, store) == 0  # retries alone still wait


@pytest.mark.parametrize("stage", ["train", "test", "new", "ready"])
def test_dream_pipeline_counts_match_full_steps_without_preparing_prompts(
    config, store, monkeypatch, stage
):
    config.learning = "dreams"
    signal = next(f"s{i}" for i in range(100) if not pool.held_out(f"s{i}"))
    row = {"id": "scene", "signal_id": signal,
           "messages": [{"role": "user", "content": "large old context " * 1000}],
           "tools": [], "teacher_note": "note", "path": [[], []]}
    with store.connect() as db:
        db.execute('INSERT INTO practice(id,model_id,signal_id,payload,kept,"drop",created) '
                   'VALUES (?,?,?,?,?,NULL,0)',
                   (row["id"], store.model_id, signal, json.dumps(row), stage != "train"))
    monkeypatch.setattr(pool, "not_admitted", lambda _: set())
    store.set("learning_mode", "dreams")
    if stage == "new":
        store.set("practice_revisions", pool.practice_revisions(store))
    tests = int(stage != "test")
    monkeypatch.setattr(pool, "heldout_units", lambda _: tests)
    monkeypatch.setattr("songe.config.Config.load", lambda _: config)

    examples = len(pool.practice_steps(store))
    pending = len(pool.untrained(store))
    expected = (
        {"stage": "train", "have": examples, "need": 1} if examples < 1 else
        {"stage": "test", "have": tests, "need": 1} if tests < 1 else
        {"stage": "new", "have": pending, "need": 1} if pending < 1 else
        {"stage": "ready"}
    )
    assert expected["stage"] == stage

    def full_payload(*args, **kwargs):
        pytest.fail("A dashboard count must not prepare full training prompts")

    monkeypatch.setattr(pool, "practice_steps", full_payload)
    for method in ("feedback_counts", "experience_counts", "pending_learnable"):
        monkeypatch.setattr(store, method, full_payload)
    original, scans = pool.practice_metadata, []

    def metadata(*args, **kwargs):
        scans.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pool, "practice_metadata", metadata)
    original_redact = pool.redact_secrets_value

    def redact_identity(value):
        assert set(value) <= {"id", "signal_id"}
        return original_redact(value)

    monkeypatch.setattr(pool, "redact_secrets_value", redact_identity)
    assert pipeline.next_update(store) == expected
    assert len(scans) == 1
