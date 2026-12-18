"""Tests for compact, round-robin drift step selection in pool.drift_steps."""

from songe.practice import pool


def _make_store(signals_rows, requests_by_exchange):
    class _DummyStore:
        model_id = "test-model"

        def connect(self):
            class _Ctx:
                def __enter__(self_inner):
                    return object()

                def __exit__(self_inner, exc_type, exc, tb):
                    return False

            return _Ctx()

    store = _DummyStore()
    return store


def _run_drift(monkeypatch, signals_rows, requests_by_exchange):
    store = _make_store(signals_rows, requests_by_exchange)
    monkeypatch.setattr("songe.reading.store.signals", lambda _store, types=(): list(signals_rows))
    monkeypatch.setattr("songe.parts.request_of", lambda _db, exchange: requests_by_exchange.get(exchange))
    return pool.drift_steps(store)


def test_shortest_context_selected_first_within_session(monkeypatch):
    signals_rows = [
        {"type": "success", "confirmed": True, "session": "s1", "exchanges": {"1": "ex-long"}},
        {"type": "success", "confirmed": True, "session": "s1", "exchanges": {"2": "ex-short"}},
        {"type": "success", "confirmed": True, "session": "s1", "exchanges": {"3": "ex-mid"}},
    ]
    requests = {
        "ex-long": {"messages": [{"role": "user", "content": "x" * 500}], "tools": []},
        "ex-short": {"messages": [{"role": "user", "content": "hi"}], "tools": []},
        "ex-mid": {"messages": [{"role": "user", "content": "x" * 80}], "tools": []},
    }
    got = _run_drift(monkeypatch, signals_rows, requests)
    assert [s["source_id"] for s in got] == ["ex-short", "ex-mid", "ex-long"]
    assert all(s["conversation"] == "session:s1" for s in got)
    assert all(s["split"] == "drift" for s in got)


def test_round_robin_spreads_across_sessions_up_to_drift_max(monkeypatch):
    total_sessions = pool.DRIFT_MAX + 12
    signals_rows = []
    requests = {}
    for i in range(total_sessions):
        sid = f"s{i:02d}"
        for k in range(pool.MOMENTS_PER_CONVERSATION + 1):
            ex = f"ex-{i:02d}-{k}"
            signals_rows.append(
                {"type": "success", "confirmed": True, "session": sid, "exchanges": {str(k + 1): ex}}
            )
            content_len = 20 if k == 0 else 200 + k * 50
            requests[ex] = {"messages": [{"role": "user", "content": "a" * content_len}], "tools": []}

    got = _run_drift(monkeypatch, signals_rows, requests)
    assert len(got) == pool.DRIFT_MAX
    conversations = [s["conversation"] for s in got]
    assert len(set(conversations)) == pool.DRIFT_MAX
    # Newest sessions come first (s59 down to s12)
    assert conversations[0] == f"session:s{total_sessions - 1:02d}"


def test_small_store_fills_up_to_moments_per_conversation(monkeypatch):
    signals_rows = []
    requests = {}
    for i in range(3):
        sid = f"s{i}"
        for k in range(5):
            ex = f"ex-{i}-{k}"
            signals_rows.append(
                {"type": "success", "confirmed": True, "session": sid, "exchanges": {str(k + 1): ex}}
            )
            requests[ex] = {"messages": [{"role": "user", "content": "m" * (10 + k * 30)}], "tools": []}

    got = _run_drift(monkeypatch, signals_rows, requests)
    assert len(got) == 3 * pool.MOMENTS_PER_CONVERSATION
    per_session = {}
    for s in got:
        per_session[s["conversation"]] = per_session.get(s["conversation"], 0) + 1
    assert per_session == {
        "session:s0": pool.MOMENTS_PER_CONVERSATION,
        "session:s1": pool.MOMENTS_PER_CONVERSATION,
        "session:s2": pool.MOMENTS_PER_CONVERSATION,
    }


def test_deduplicates_exchanges_and_tie_breaks_deterministically(monkeypatch):
    signals_rows = [
        {"type": "success", "confirmed": True, "session": "s1", "exchanges": {"1": "ex-b"}},
        {"type": "success", "confirmed": True, "session": "s1", "exchanges": {"1": "ex-b"}},
        {"type": "success", "confirmed": True, "session": "s1", "exchanges": {"2": "ex-a"}},
    ]
    requests = {
        "ex-b": {"messages": [{"role": "user", "content": "same"}], "tools": []},
        "ex-a": {"messages": [{"role": "user", "content": "same"}], "tools": []},
    }
    got_first = _run_drift(monkeypatch, signals_rows, requests)
    got_second = _run_drift(monkeypatch, list(reversed(signals_rows)), requests)
    assert [s["id"] for s in got_first] == ["drift:ex-a", "drift:ex-b"]
    assert [s["id"] for s in got_first] == [s["id"] for s in got_second]


def test_integer_exchange_ids_order_sessions_numerically(monkeypatch):
    signals_rows = [
        {"type": "success", "confirmed": True, "session": "older", "exchanges": {"1": 9}},
        {"type": "success", "confirmed": True, "session": "newer", "exchanges": {"1": 10}},
    ]
    requests = {
        9: {"messages": [{"role": "user", "content": "a"}], "tools": []},
        10: {"messages": [{"role": "user", "content": "b"}], "tools": []},
    }
    got = _run_drift(monkeypatch, signals_rows, requests)
    assert [s["conversation"] for s in got] == ["session:newer", "session:older"]
