import json

import pytest

from songe import quick
from songe.reading import store as reading


@pytest.fixture(autouse=True)
def one_session_is_enough(config):
    config.quick_min_sessions = 1


def add_signal(store, sid, lesson, *, kind="correction", generality="kind", revision=1, text=None, session="s",
               project=None, **extra):
    text = lesson if text is None and kind in quick.USER else text or ""
    payload = {
        "id": sid,
        "session": session,
        "type": kind,
        "source": "user" if kind in quick.USER else "tool",
        "lesson": lesson,
        "generality": generality,
        "revision": revision,
        "text": text,
        **extra,
    }
    if project:
        payload["project"] = project
    with store.connect() as db:
        db.execute(
            "INSERT INTO signals VALUES (?,?,?,?,?,NULL)",
            (sid, store.model_id, session, revision, json.dumps(payload)),
        )


def test_quick_dream_same_timestamp_does_not_recount_or_ban_on_undo(config, store):
    add_signal(store, "c1", "Always use Conventional Commits for commit messages.", revision=1)
    first = quick.quick_dream(store, config, now=100.0)
    assert first["added"] == 1
    assert first["changes"]["added"] == ["Always use Conventional Commits for commit messages."]
    quick.record(store, first, at=100.0)

    second = quick.quick_dream(store, config, now=100.0)
    assert second["added"] == 0
    assert second["changes"]["added"] == []
    entry = quick.record(store, second, at=100.0)

    quick.undo(store, entry["id"])
    assert [lesson["text"] for lesson in quick.active(store)] == [
        "Always use Conventional Commits for commit messages."
    ]
    assert quick.state(store)["removed"] == []


def test_moment_exchanges_mixed_keys_picks_lowest_valid_int(config, store, monkeypatch):
    add_signal(store, "c1", "Always use Conventional Commits for commit messages.", revision=1,
               exchanges={"bad": "ex-bad", "3": "ex-3", "1": "ex-1", None: "ex-none"})
    lesson = quick.active(store)[0] if quick.active(store) else {"signals": ["c1"]}

    seen = []

    def fake_request_of(_db, exchange):
        seen.append(exchange)
        return {"messages": [{"role": "user", "content": "please fix"}]}

    monkeypatch.setattr("songe.parts.request_of", fake_request_of)
    result = quick.moment(store, lesson)
    assert seen == ["ex-1"]
    assert result is not None
    assert result["asked"] == "please fix"


def test_moment_exchanges_only_non_int_keys_falls_back(config, store, monkeypatch):
    add_signal(store, "c1", "Always use Conventional Commits for commit messages.", revision=1,
               exchanges={"bad": "ex-bad", "also_bad": "ex-also-bad"}, item=2)
    lesson = {"signals": ["c1"]}

    monkeypatch.setattr(reading.timeline, "sessions", lambda _db: {"s": ["sess-1"]})
    monkeypatch.setattr(reading, "load_session", lambda _store, _ids: (None, [
        {"kind": "action", "exchange": "ex-fallback", "tool_calls": [{"name": "bash", "arguments": "git commit"}]}
    ]))
    monkeypatch.setattr("songe.parts.request_of", lambda _db, exchange: {
        "messages": [{"role": "user", "content": f"req:{exchange}"}]
    })

    result = quick.moment(store, lesson)
    assert result is not None
    assert result["asked"] == "req:ex-fallback"

    add_signal(store, "c2", "Never skip tests.", revision=2, exchanges="not-a-dict")
    assert quick.moment(store, {"signals": ["c2"]}) is None
