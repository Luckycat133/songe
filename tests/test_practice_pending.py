"""Dashboard pending counts keep native eligibility and retry bookkeeping."""

import json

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
    assert pool.pending(config, store) == len(expected)
    assert redacted and all(set(value) <= {"id", "signal_id"} for value in redacted)
    store.set("practice_revisions", {"practice:trained#s3": revisions["practice:trained#s3"],
                                     "practice:fresh#s3": revisions["practice:fresh#s3"]})
    assert pool.pending(config, store) == 0  # retries alone still wait
