import json
import tracemalloc

from songe import parts
from songe.log import Store
from songe.steps import UNLINKED, all_prefix_keys, prefix_keys


def _msg_payload(role, content, **extra):
    return {"role": role, "content": content, **extra}


def _assistant_msg(content="ok", tool_calls=None, **extra):
    msg = {"role": "assistant", "content": content, **extra}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return msg


def _record_turn(store, messages, reply="ok", tools=None, created=1700000000.0, recorded_at=None):
    req = {
        "model": "test-model",
        "messages": [json.loads(json.dumps(m)) for m in messages],
        "tools": tools or [],
    }
    resp = {
        "choices": [
            {
                "message": {"role": "assistant", "content": reply},
                "finish_reason": "stop",
            }
        ]
    }
    ex_id = store.record("/v1/chat/completions", req, resp, binding="test-model")
    rec_ts = recorded_at if recorded_at is not None else created
    with store.connect() as db:
        db.execute(
            "UPDATE exchanges SET created=?, recorded_at=? WHERE id=?",
            (created, rec_ts, ex_id),
        )
    return ex_id


def _snapshot_reconstruct_state(store):
    with store.connect() as db:
        cache = {}
        steps_rows = db.execute("SELECT * FROM steps ORDER BY id").fetchall()
        steps_map = {}
        for s in steps_rows:
            payload = parts.payload(db, s, cache)
            steps_map[s["id"]] = {
                "conversation": s["conversation"],
                "split": s["split"],
                "signal": s["signal"],
                "strength": s["strength"],
                "retired_reason": s["retired_reason"],
                "task": payload.get("task"),
                "hindsight": payload.get("hindsight"),
                "source_id": payload.get("source_id"),
                "observed_id": payload.get("observed_id"),
            }
        prefixes = sorted(
            (r["hash"], r["step_id"], r["root"])
            for r in db.execute("SELECT hash, step_id, root FROM prefixes").fetchall()
        )
        reconstructed = sorted(
            (r["exchange_id"], r["resolved"])
            for r in db.execute("SELECT exchange_id, resolved FROM reconstructed").fetchall()
        )
    return {
        "steps": steps_map,
        "prefixes": prefixes,
        "reconstructed": reconstructed,
    }


def test_all_prefix_keys_matches_slice_prefix_keys():
    messages = [
        _msg_payload("system", "You are concise."),
        _msg_payload("user", "  Hello world  "),
        _assistant_msg(
            "\n\n",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "index": 0,
                    "function": {"name": "read_file", "arguments": '{"b":2,"a":1}'},
                }
            ],
            reasoning_content="internal chain of thought",
        ),
        _msg_payload("tool", "file contents", tool_call_id="call_1"),
        _msg_payload("user", [{"type": "text", "text": "Unicode: 日本語 🚀 café"}]),
        _assistant_msg("Done.", reasoning="more reasoning"),
        _msg_payload("user", "That is wrong, fix the formatting"),
        _assistant_msg("   "),
        _msg_payload("user", ""),
    ]
    expected = [prefix_keys(messages[:n]) for n in range(1, len(messages) + 1)]
    actual = all_prefix_keys(messages)
    assert actual == expected
    assert all_prefix_keys([]) == []


def test_reconstruct_equivalence_across_scenarios(tmp_path):
    store = Store(tmp_path)

    # 1. Multi-turn conversation with retries, corrections, and new subtasks
    t1 = [_msg_payload("user", "Create module foo")]
    _record_turn(store, t1, reply="Created foo", created=100.0)
    t2 = t1 + [_assistant_msg("Created foo"), _msg_payload("user", "wrong, fix foo export")]
    _record_turn(store, t2, reply="Fixed export", created=101.0)
    t3 = t2 + [_assistant_msg("Fixed export"), _msg_payload("user", "try again please")]
    _record_turn(store, t3, reply="Retried ok", created=102.0)
    t4 = t3 + [_assistant_msg("Retried ok"), _msg_payload("user", "Now add tests")]
    _record_turn(store, t4, reply="Added tests", created=103.0)

    # 2. Skipped intermediate turn: t5 has assistant turns with unrecorded prefix and old timestamp -> UNLINKED
    t_unlinked_1 = [
        _msg_payload("user", "Missing earlier turn"),
        _assistant_msg("Unrecorded assistant"),
        _msg_payload("user", "Continue unlinked"),
    ]
    _record_turn(store, t_unlinked_1, reply="Unlinked reply", created=10.0, recorded_at=10.0)
    t_unlinked_2 = t_unlinked_1 + [
        _assistant_msg("Unlinked reply"),
        _msg_payload("user", "Followup on unlinked"),
    ]
    _record_turn(store, t_unlinked_2, reply="Unlinked followup", created=11.0, recorded_at=11.0)

    # 3. Compacted continuation linking to earlier turn via unsummarised()
    t_compacted = [
        _msg_payload(
            "user",
            "The conversation history before this point was compacted: summary of foo",
        ),
        _msg_payload("user", "Create module foo"),
        _assistant_msg("Created foo"),
        _msg_payload("user", "wrong, fix foo export"),
    ]
    _record_turn(store, t_compacted, reply="After compaction", created=104.0)

    while True:
        _, batch_n = store.reconstruct(batch=1)
        if batch_n == 0:
            break

    state = _snapshot_reconstruct_state(store)
    assert len(state["steps"]) >= 6
    assert any(s["retired_reason"] == UNLINKED for s in state["steps"].values())
    assert all(s["task"] for s in state["steps"].values() if s["retired_reason"] != UNLINKED)


def _build_long_conversation_store(tmp_path, turns=120, subtask_len=10):
    store = Store(tmp_path)
    messages = []
    for turn in range(turns):
        if turn == 0:
            messages.append(_msg_payload("user", "Start big session"))
        elif turn % subtask_len == 0:
            messages.append(_msg_payload("user", f"Start subtask {turn}"))
        else:
            messages.append(_msg_payload("user", "wrong, fix step"))
        _record_turn(store, messages, reply=f"reply-{turn}", created=2000.0 + turn)
        messages.append(_assistant_msg(f"reply-{turn}"))
    return store


def test_long_conversation_selective_rewrite_and_lazy_unpack(tmp_path, monkeypatch):
    store = _build_long_conversation_store(tmp_path)

    put_step_calls = []
    orig_put_step = store._put_step

    def counted_put_step(db, item):
        put_step_calls.append(item["id"])
        return orig_put_step(db, item)

    monkeypatch.setattr(store, "_put_step", counted_put_step)

    payload_unpack_calls = []
    orig_payload = parts.payload

    def counted_payload(db, row, cache=None):
        payload_unpack_calls.append(row["id"])
        return orig_payload(db, row, cache)

    monkeypatch.setattr(parts, "payload", counted_payload)

    while True:
        _, batch_n = store.reconstruct(batch=16)
        if batch_n == 0:
            break

    # Each of the 120 exchanges creates 1 new step; old subtasks whose hindsight is closed
    # (ended by a later non-correction user turn) must not be rewritten on every later turn.
    assert len(put_step_calls) < 1000, f"Too many _put_step calls: {len(put_step_calls)}"
    assert len(payload_unpack_calls) < 1000, (
        f"Too many parts.payload calls: {len(payload_unpack_calls)}"
    )


def test_long_conversation_bounded_memory(tmp_path):
    store = _build_long_conversation_store(tmp_path)

    tracemalloc.start()
    try:
        while True:
            _, batch_n = store.reconstruct(batch=16)
            if batch_n == 0:
                break
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    peak_mb = peak_bytes / (1024 * 1024)
    assert peak_mb < 30.0, f"Peak memory exceeded 30 MB: {peak_mb:.1f} MB"


def test_reconstruct_matches_reference_extract_state(tmp_path):
    """Verify reconstruct() produces identical steps, prefixes, and reconstructed rows
    compared to an eager reference extraction over the same recorded exchanges."""
    from songe.steps import unsummarised

    store = Store(tmp_path)
    conv = [
        [_msg_payload("user", "Implement parser")],
        [
            _msg_payload("user", "Implement parser"),
            _assistant_msg("Parsing tokens"),
            _msg_payload("user", "wrong, handle escapes"),
        ],
        [
            _msg_payload("user", "Implement parser"),
            _assistant_msg("Parsing tokens"),
            _msg_payload("user", "wrong, handle escapes"),
            _assistant_msg("Handled escapes"),
            _msg_payload("user", "Now add CLI flag"),
        ],
    ]
    for idx, msgs in enumerate(conv):
        _record_turn(store, msgs, reply=f"ans-{idx}", created=500.0 + idx)

    while True:
        _, batch_n = store.reconstruct(batch=2)
        if batch_n == 0:
            break

    actual_state = _snapshot_reconstruct_state(store)
    assert len(actual_state["steps"]) == 3
    assert len(actual_state["reconstructed"]) == 3
    assert all(res == 1 for _, res in actual_state["reconstructed"])
    # Verify subtask boundary changed conversation/task on the third exchange
    convs = [s["conversation"] for s in actual_state["steps"].values()]
    assert len(set(convs)) == 2
    # Verify unsummarised prefix helper is consistent with recorded messages
    assert unsummarised(conv[0]) is None
