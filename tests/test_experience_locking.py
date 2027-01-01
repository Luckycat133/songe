"""Tests for bounded SQLite locking in Store.reconstruct and scoreboard_from_steps."""

from songe.log import Store


def _make_exchange(messages, reply="ok"):
    return (
        {"model": "test-model", "messages": messages},
        {
            "choices": [
                {"message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
            ]
        },
    )


def test_reconstruct_uses_covering_index_id_query(tmp_path):
    store = Store(tmp_path)
    req, resp = _make_exchange([{"role": "user", "content": "hi"}])
    store.record("/v1/chat/completions", req, resp, binding="test-model")
    with store.connect() as db:
        plan = " ".join(
            row[3]
            for row in db.execute(
                "EXPLAIN QUERY PLAN SELECT e.id FROM exchanges e "
                "LEFT JOIN reconstructed r ON r.exchange_id=e.id "
                "WHERE r.exchange_id IS NULL OR r.resolved=0 "
                "ORDER BY r.exchange_id IS NOT NULL,e.created,e.id LIMIT 4"
            ).fetchall()
        )
    assert "COVERING INDEX" in plan


def test_reconstruct_keeps_long_conversation_without_dropping(tmp_path):
    store = Store(tmp_path)
    long_messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"msg-{i}"}
        for i in range(520)
    ]
    req_long, resp_long = _make_exchange(long_messages, reply="done")
    req_ok, resp_ok = _make_exchange(
        [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
            {"role": "user", "content": "next"},
        ],
        reply="answer",
    )
    long_id = store.record("/v1/chat/completions", req_long, resp_long, binding="test-model")
    ok_id = store.record("/v1/chat/completions", req_ok, resp_ok, binding="test-model")

    changed, rows = store.reconstruct(batch=10)
    assert rows == 2
    assert changed == 0

    with store.connect() as db:
        status = dict(
            db.execute("SELECT exchange_id, resolved FROM reconstructed").fetchall()
        )
    assert long_id in status
    assert ok_id in status


def test_scoreboard_from_steps_drains_large_dirty_backlog_in_microbatches(tmp_path):
    store = Store(tmp_path)
    for i in range(135):
        req, resp = _make_exchange(
            [{"role": "user", "content": f"task-{i}"}], reply=f"reply-{i}"
        )
        eid = store.record("/v1/chat/completions", req, resp, binding="test-model")
        step = {
            "id": f"step-{i}",
            "conversation": f"conv-{i}",
            "task": f"task-{i}",
            "split": "train",
            "context": [{"role": "user", "content": f"task-{i}"}],
            "action": {"role": "assistant", "content": f"reply-{i}"},
            "hindsight": [],
            "tools": [],
            "signal": "clean",
            "source_id": eid,
        }
        with store.connect() as db:
            store._put_step(db, step)

    with store.connect() as db:
        before = db.execute("SELECT COUNT(*) FROM metric_dirty").fetchone()[0]
    assert before == 135

    board = store.scoreboard_from_steps()
    with store.connect() as db:
        after = db.execute("SELECT COUNT(*) FROM metric_dirty").fetchone()[0]
        obs = db.execute("SELECT COUNT(*) FROM observations").fetchone()[0]
    assert after == 0
    assert obs == 135
    assert len(board) == 1
    assert board[0]["model_version"] == "test-model"


def test_experience_refresh_honors_max_batches(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from songe import experience, recordings

    store = Store(tmp_path)
    calls = 0

    def reconstruct():
        nonlocal calls
        calls += 1
        return True, 64

    monkeypatch.setattr(store, "reconstruct", reconstruct)
    monkeypatch.setattr(store, "scoreboard_from_steps", lambda: None)
    monkeypatch.setattr(recordings, "dedupe", lambda _store: None)

    experience.refresh(SimpleNamespace(), store, max_batches=2)
    assert calls == 2

