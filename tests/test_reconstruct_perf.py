"""Tests for linear incremental prefix hashing and steps(conversation) indexing."""

import sqlite3
import time

from songe.api import ReadOnlyStore
from songe.log import Store
from songe.steps import all_prefix_keys, digest, prefix_keys


def _record_turn(store: Store, messages: list[dict], assistant_msg: dict, *, created: float) -> int:
    req = {"model": "test-model", "messages": messages}
    resp = {"choices": [{"message": assistant_msg}]}
    return store.record(
        "/v1/chat/completions",
        req,
        resp,
        200,
        True,
        "local",
        started=created,
    )


def _dump_tables(store: Store) -> dict[str, list[tuple]]:
    with store.connect() as db:
        return {
            "steps": [
                tuple(r)
                for r in db.execute(
                    "SELECT id, conversation, split, signal, strength, answer_hint, "
                    "env_fingerprint, retired_reason, payload FROM steps ORDER BY id"
                ).fetchall()
            ],
            "prefixes": [
                tuple(r)
                for r in db.execute(
                    "SELECT hash, step_id, root FROM prefixes ORDER BY hash"
                ).fetchall()
            ],
            "reconstructed": [
                tuple(r)
                for r in db.execute(
                    "SELECT exchange_id, resolved FROM reconstructed ORDER BY exchange_id"
                ).fetchall()
            ],
        }


def test_all_prefix_keys_matches_prefix_keys_bit_for_bit():
    assert all_prefix_keys([]) == []

    # Normal multi-turn + tool calls + CJK + legacy-divergent fields (whitespace content, index/type).
    messages = [
        {"role": "system", "content": "You are concise."},
        {"role": "user", "content": "检查配置文件并修复端口冲突"},
        {
            "role": "assistant",
            "content": "\n\n",
            "tool_calls": [
                {
                    "id": "call_1",
                    "index": 0,
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"path": "app.toml"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "port = 8000"},
        {"role": "assistant", "content": "已将端口改为 8080。"},
        {"role": "user", "content": [{"type": "text", "text": "谢谢"}, {"type": "text", "text": "，验证一下"}]},
    ]
    expected = [prefix_keys(messages[:n]) for n in range(1, len(messages) + 1)]
    actual = all_prefix_keys(messages)
    assert actual == expected
    # Confirm legacy divergence actually occurred on the tool-call assistant turn.
    assert any(len(ks) == 2 for ks in actual)

    # Edge case: list whose elements are all {"type": "text"} dicts (matches canonical() collapse).
    text_blocks = [{"type": "text", "text": "alpha"}, {"type": "text", "text": "beta"}]
    assert all_prefix_keys(text_blocks) == [
        prefix_keys(text_blocks[:n]) for n in range(1, len(text_blocks) + 1)
    ]


def test_reconstruct_row_equivalence_multiturn_branched_compacted_and_legacy(tmp_path, monkeypatch):
    def run_scenario(root, *, use_quadratic: bool):
        if use_quadratic:
            import songe.steps as steps_mod

            monkeypatch.setattr(
                steps_mod,
                "all_prefix_keys",
                lambda msgs: [prefix_keys(msgs[:n]) for n in range(1, len(msgs) + 1)],
            )
        store = Store(root)
        t = 1700000000.0
        # 1. Multi-turn session with a legacy-divergent assistant tool turn.
        u1 = {"role": "user", "content": "Inspect server.py and check the bind port."}
        a1 = {
            "role": "assistant",
            "content": "\n\n",
            "tool_calls": [
                {
                    "id": "tc_1",
                    "index": 0,
                    "type": "function",
                    "function": {"name": "Read", "arguments": '{"file": "server.py"}'},
                }
            ],
        }
        _record_turn(store, [u1], a1, created=t)

        # Echoed back with content=None and no index/type (matches normalized key).
        a1_echo = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tc_1",
                    "function": {"name": "Read", "arguments": '{"file": "server.py"}'},
                }
            ],
        }
        tr1 = {"role": "tool", "tool_call_id": "tc_1", "content": "PORT = 8000"}
        a2 = {"role": "assistant", "content": "server.py binds to port 8000."}
        _record_turn(store, [u1, a1_echo, tr1], a2, created=t + 1)

        # 2. Branch from turn 1 (different follow-up).
        u_branch = {"role": "user", "content": "Actually check config.yaml instead."}
        a_branch = {"role": "assistant", "content": "config.yaml sets host=127.0.0.1."}
        _record_turn(store, [u1, a1_echo, tr1, a2, u_branch], a_branch, created=t + 2)

        # 3. Compacted continuation (summary inserted before kept turns).
        summary = {
            "role": "user",
            "content": "The conversation history before this point was compacted: checked server.py.",
        }
        u3 = {"role": "user", "content": "Now update PORT to 9000."}
        a3 = {"role": "assistant", "content": "Updated PORT to 9000 in server.py."}
        _record_turn(store, [summary, u1, a1_echo, tr1, a2, u3], a3, created=t + 3)

        # 4. Seed a legacy-only prefix link and verify a continuation links via legacy key.
        legacy_u = {"role": "user", "content": "Legacy root prompt."}
        legacy_a = {"role": "assistant", "content": "  \n  "}
        _record_turn(store, [legacy_u], legacy_a, created=t + 4)
        store.reconstruct(batch=32)

        # Replace normalized prefix hash with legacy-only hash to test legacy lookup.
        norm_h = digest([legacy_u, legacy_a], legacy=False)
        leg_h = digest([legacy_u, legacy_a], legacy=True)
        assert norm_h != leg_h
        with store.connect() as db:
            row = db.execute("SELECT step_id, root FROM prefixes WHERE hash=?", (norm_h,)).fetchone()
            assert row is not None
            db.execute("DELETE FROM prefixes WHERE hash=?", (norm_h,))
            db.execute("INSERT OR REPLACE INTO prefixes VALUES (?,?,?)", (leg_h, row[0], row[1]))

        _record_turn(
            store,
            [legacy_u, legacy_a, {"role": "user", "content": "Continue legacy thread."}],
            {"role": "assistant", "content": "Continued cleanly via legacy key."},
            created=t + 5,
        )
        store.reconstruct(batch=32)
        return _dump_tables(store)

    linear_dump = run_scenario(tmp_path / "linear", use_quadratic=False)
    quad_dump = run_scenario(tmp_path / "quad", use_quadratic=True)
    assert linear_dump == quad_dump
    assert len(linear_dump["steps"]) == 6
    assert all(resolved == 1 for _eid, resolved in linear_dump["reconstructed"])


def test_steps_conversation_index_migration_and_readonly_store(tmp_path):
    # 1. Fresh Store creates idx_steps_conversation and SQLite uses it.
    fresh = Store(tmp_path / "fresh")
    with fresh.connect() as db:
        indexes = {
            r[0]
            for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='steps'"
            ).fetchall()
        }
        assert "idx_steps_conversation" in indexes
        plan = " ".join(
            str(r[-1])
            for r in db.execute(
                "EXPLAIN QUERY PLAN SELECT split FROM steps "
                "WHERE conversation=? AND split!='pending' LIMIT 1",
                ("conv_1",),
            ).fetchall()
        )
        assert "idx_steps_conversation" in plan

    # 2. Simulate an existing writable DB created without idx_steps_conversation.
    existing_dir = tmp_path / "existing"
    Store(existing_dir)
    db_path = existing_dir / "experience.sqlite3"
    with sqlite3.connect(db_path) as raw:
        raw.execute("DROP INDEX idx_steps_conversation")
        raw.commit()

    # ReadOnlyStore must open cleanly without attempting DDL or failing.
    ro = ReadOnlyStore(existing_dir)
    with ro.connect() as db:
        ro_indexes = {
            r[0]
            for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='steps'"
            ).fetchall()
        }
        assert "idx_steps_conversation" not in ro_indexes

    # ReadOnlyStore on an uninitialized directory must also succeed without error.
    ro_empty = ReadOnlyStore(tmp_path / "uninitialized")
    with ro_empty.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM exchanges").fetchone()[0] == 0

    # Opening existing DB with writable Store migrates and restores idx_steps_conversation.
    migrated = Store(existing_dir)
    with migrated.connect() as db:
        mig_indexes = {
            r[0]
            for r in db.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='steps'"
            ).fetchall()
        }
        assert "idx_steps_conversation" in mig_indexes


def test_reconstruct_80_turn_session_linear_speedup(tmp_path):
    store = Store(tmp_path / "bench")
    history: list[dict] = [{"role": "system", "content": "Be concise and verify every change."}]
    t = 1700000000.0
    for turn in range(80):
        u = {
            "role": "user",
            "content": f"Turn {turn}: inspect module_{turn % 10}.py and verify edge case #{turn} "
            + ("details " * 25),
        }
        a = {
            "role": "assistant",
            "content": f"Checked module_{turn % 10}.py for edge case #{turn}: tests pass. "
            + ("summary " * 20),
        }
        history.append(u)
        _record_turn(store, list(history), a, created=t + turn)
        history.append(a)

    started = time.perf_counter()
    total_changed = 0
    while True:
        changed, scanned = store.reconstruct(batch=32)
        total_changed += changed
        if scanned == 0:
            break
    elapsed = time.perf_counter() - started

    assert total_changed == 80
    assert elapsed < 5.0
    with store.connect() as db:
        step_count = db.execute("SELECT COUNT(*) FROM steps").fetchone()[0]
        unlinked = db.execute(
            "SELECT COUNT(*) FROM steps WHERE retired_reason IS NOT NULL"
        ).fetchone()[0]
    assert step_count == 80
    assert unlinked == 0
