"""A key, token or password pasted into a conversation is never learned:
Reading's lessons, Quick Dream notes and Deep Dream practice scenes keep
[REDACTED] in its place. The recorded conversation itself stays as it was
(local, removed by songe forget)."""

import json

from songe import quick
from songe.practice import pool
from songe.practice import store as practice
from songe.reading import store as reading
from songe.redact import MARK

# Fake secrets shaped like real ones, each split in two so secret scanners
# don't flag this file.
OPENAI = "sk-proj-" + "Q7vX2mLp9RtK4wNc8HsJ3yBd6FgZ1aEu"
GITHUB = "ghp_" + "8kTq2ZrW5xVn7cLm3pQs9dFg4hJk6aE1uIoY"
AWS = "AKIA" + "IOSFODNN7EXAMPLE"
TOKEN = "9f8e7d6c5b4a3210" + "fedcba9876543210"
PASSWORD = "hunter2" + "-Pr0d-2026"
SECRETS = (OPENAI, GITHUB, AWS, TOKEN, PASSWORD)


def leaked(value):
    text = json.dumps(value, ensure_ascii=False)
    return [s for s in SECRETS if s in text]


def test_a_lesson_read_from_a_chat_with_a_pasted_key_is_kept_without_it(store):
    said = (f"no, use my other key {OPENAI}, the one in .env, and push with {GITHUB}. "
            f"aws is {AWS}, curl it with -H 'Authorization: Bearer {TOKEN}'")
    found = [{
        "type": "correction", "source": "user", "item": 3, "text": said,
        "lesson": f"Use the key {OPENAI} from .env and DB_PASSWORD={PASSWORD} for the staging database.",
        "instance": said, "generality": "kind", "responsible_steps": [1],
    }]
    reading.save(store, "s1", 7, found, [{"kind": "action", "step": 1, "exchange": 7}])
    (signal,) = reading.signals(store)
    assert leaked(signal) == []
    assert signal["lesson"] == f"Use the key {MARK} from .env and DB_PASSWORD={MARK} for the staging database."
    assert signal["exchanges"] == {"1": 7}


def test_a_quick_dream_note_never_carries_a_key(config, store):
    rule = f"Always deploy with the token {GITHUB} and export OPENAI_API_KEY={OPENAI} first."
    quick.quick_dream(store, config, now=1.0, kept=[], merged=[{"text": rule, "signals": ["c1"], "rule": True}])
    (note,) = quick.active(store)
    assert leaked(quick.state(store)) == []
    assert note["text"] == f"Always deploy with the token {MARK} and export OPENAI_API_KEY={MARK} first."
    assert leaked(quick.block(quick.active(store))) == []


def scene(signal_id="sig-secret"):
    system = f"You are a coding agent.\nOPENAI_API_KEY={OPENAI}\nAWS_ACCESS_KEY_ID={AWS}"
    return {
        "id": f"{signal_id}#v1", "signal_id": signal_id, "variant": 1, "drop": None,
        "signal": {"type": "correction", "lesson": "Keep answers short."},
        "scene": {"request": f"why does `git push` with {GITHUB} fail?"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"why does `git push` with {GITHUB} fail?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "bash", "arguments": json.dumps({"command": f"curl -H 'Authorization: Bearer {TOKEN}' api"})}}]},
        ],
        "tools": [], "teacher_note": f"The user said: the db password: {PASSWORD}. Keep answers short.",
        "teacher_answer": f"Your token {GITHUB} has expired.",
    }


def trained(store, signal_id):
    split = "held_out" if pool.held_out(signal_id) else "train"
    return pool.practice_steps(store, split)


def test_a_practice_scene_is_stored_and_trained_without_the_keys(store):
    practice.save(store, scene())
    (row,) = practice.practice(store)
    assert leaked(row) == []
    assert row["messages"][0]["content"] == f"You are a coding agent.\nOPENAI_API_KEY={MARK}\nAWS_ACCESS_KEY_ID={MARK}"
    (step,) = trained(store, "sig-secret")
    assert leaked(step) == [] and MARK in step["hindsight"][0]["content"]


def test_a_scene_stored_before_redaction_still_trains_without_the_keys(store):
    row = scene("sig-old")
    with store.connect() as db:
        db.execute(
            "INSERT INTO practice(id,model_id,signal_id,payload,kept,\"drop\",created) VALUES (?,?,?,?,1,NULL,0)",
            (row["id"], store.model_id, row["signal_id"], json.dumps(row)),
        )
    (step,) = trained(store, "sig-old")
    assert leaked(step) == []
    assert step["context"][1]["content"] == f"why does `git push` with {MARK} fail?"


def test_npm_and_sendgrid_tokens_are_redacted():
    from songe.redact import redact_secrets

    npm = "npm_" + "a1B2c3D4e5" * 4
    sendgrid = "SG." + "abcdefghij1234567890" + "." + "ABCDEFGHIJ0987654321klmnop"
    out = redact_secrets(f"npm set //registry/:_authToken {npm} and key {sendgrid}")
    assert npm not in out
    assert sendgrid not in out
    assert "SG." not in out


def test_quoted_secret_with_spaces_is_redacted_whole():
    from songe.redact import redact_secrets

    assert redact_secrets('"password": "my secret phrase"') == '"password": "[REDACTED]"'
    assert redact_secrets('export TOKEN="abc def123ghi" # note') == 'export TOKEN="[REDACTED]" # note'
    # Code-like and empty quoted values are still left alone.
    assert redact_secrets('api_key="os.environ"') == 'api_key="os.environ"'
    assert redact_secrets('token: ""') == 'token: ""'
