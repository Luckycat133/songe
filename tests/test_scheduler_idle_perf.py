"""Regression tests for idle scheduler CPU efficiency, SQL-only practice
pending counts, change_mark caching, and per-model under_way scoping."""

import json
import time
from types import SimpleNamespace

from songe.log import change_mark
from songe.models import registry
from songe.practice import pool
from songe.practice import store as practice_store
from songe.reading import store as reading_store
from songe.schedule import ModelScheduler, base_fingerprint, training_fingerprint


def _insert_practice(store, scene_id, signal_id, *, kept=1, messages=None, later=0, include_later=False, path=None):
    row = {
        "id": scene_id,
        "signal_id": signal_id,
        "messages": [{"role": "user", "content": "Run tests."}] if messages is None else messages,
        "tools": [],
        "teacher_note": f"Lesson for {signal_id}",
    }
    if include_later or later:
        row["later"] = later
    if path is not None:
        row["path"] = path
    with store.connect() as db:
        cur = db.execute(
            'INSERT INTO practice(id, model_id, signal_id, payload, kept, "drop", created)'
            " VALUES (?, ?, ?, ?, ?, NULL, 0)",
            (scene_id, store.model_id, signal_id, json.dumps(row), kept),
        )
        return cur.lastrowid


def test_practice_counts_matches_practice_steps_without_decoding(store, monkeypatch):
    train_sig = next(f"sig-t-{i}" for i in range(50) if not pool.held_out(f"sig-t-{i}"))
    held_sig = next(f"sig-h-{i}" for i in range(50) if pool.held_out(f"sig-h-{i}"))
    blocked_sig = next(
        f"sig-b-{i}" for i in range(50) if not pool.held_out(f"sig-b-{i}") and f"sig-b-{i}" != train_sig
    )

    r1 = _insert_practice(store, "sc-1", train_sig)
    r2 = _insert_practice(store, "sc-2", train_sig, later=2)
    r3 = _insert_practice(store, "sc-3", train_sig, path=[[{"role": "user", "content": "step"}]])
    # Edge case: explicit "later": null alongside a non-empty "path" must NOT add a #s suffix
    # (matching frame.later_steps(row) which returns None when "later" is present).
    r_null = _insert_practice(
        store,
        "sc-later-null",
        train_sig,
        later=None,
        include_later=True,
        path=[[{"role": "user", "content": "step"}]],
    )
    _insert_practice(store, "sc-extra-held", train_sig)
    _insert_practice(store, "sc-held", held_sig)
    _insert_practice(store, "sc-empty", train_sig, messages=[])
    _insert_practice(store, "sc-dropped", train_sig, kept=0)
    _insert_practice(store, "sc-blocked", blocked_sig)

    store.set("learning_mode", "dreams")
    store.set(pool.EXTRA_HELD_OUT_SCENES, ["sc-extra-held"])

    # Mark blocked_sig as not admitted via a stubbed signal table.
    monkeypatch.setattr(pool, "not_admitted", lambda s: {blocked_sig})

    def assert_exact():
        kept_train = pool.practice_steps(store, split="train")
        kept_held = pool.practice_steps(store, split="held_out")
        untrained = pool.untrained(store, kept_train)
        assert pool.practice_counts(store) == (len(kept_train), len(kept_held), len(untrained))
        assert pool.pending_count(store) == len(untrained)

    assert_exact()
    assert pool.practice_counts(store) == (4, 2, 4)

    # Mark sc-1 and sc-later-null practiced by revision (without #s suffix for later=null)
    # and sc-2/sc-3 as rejected retries -> 0 fresh means 0 pending.
    store.set(
        "practice_revisions",
        {
            pool.final_id("sc-1", 0): r1,
            pool.final_id("sc-later-null", None): r_null,
        },
    )
    store.set(
        pool.REJECTED,
        {
            pool.final_id("sc-2", 2): [r2, 1],
            pool.final_id("sc-3", 1): [r3, 1],
        },
    )
    assert_exact()
    assert pool.practice_counts(store) == (4, 2, 0)

    # Adding one fresh scene brings retries back alongside it (1 fresh + 2 retries = 3).
    _insert_practice(store, "sc-4", train_sig)
    assert_exact()
    assert pool.practice_counts(store) == (5, 2, 3)

    # Verify the SQL fast path never decodes or secret-redacts payloads on cache miss or hit.
    pool.clear_caches()
    monkeypatch.setattr(
        pool,
        "redact_secrets_value",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("decoded payload")),
    )
    assert pool.practice_counts(store) == (5, 2, 3)
    assert pool.pending_count(store) == 3


def test_summaries_skips_disabled_and_unsupported_models_and_caches(config, store, monkeypatch):
    config.learning = "dreams"
    registry.migrate(config, store)
    registry.observe(config, store, "active-m")
    registry.support(store, "active-m", "trainable")
    registry.register(config, store, "off-m")  # learning_level="off"
    registry.observe(config, store, "unsup-m")
    registry.support(store, "unsup-m", "unsupported", "too large")
    for row in registry.entries(store):
        if row["id"] not in {"active-m", "off-m", "unsup-m"}:
            registry.set_learning(store, row["id"], "off")

    seen = []
    real_pending = registry.pending_work

    def tracked(cfg, scoped):
        seen.append(scoped.model_key)
        return real_pending(cfg, scoped)

    monkeypatch.setattr(registry, "pending_work", tracked)

    first = registry.summaries(config, store)
    assert seen == ["active-m"]
    by_id = {m["id"]: m for m in first}
    assert by_id["off-m"]["pending"] == 0
    assert by_id["unsup-m"]["pending"] == 0

    # Mutating a returned dict must not corrupt the cached summaries.
    first[0]["pending"] = 999
    second = registry.summaries(config, store)
    assert seen == ["active-m"]  # cache hit on unchanged DB
    assert next(m for m in second if m["id"] == first[0]["id"])["pending"] != 999

    # Any DB write invalidates the cache.
    store.scoped("active-m").set("last_completed", 123.0)
    registry.summaries(config, store)
    assert seen == ["active-m", "active-m"]


async def test_enough_preserves_per_model_cache_across_select(config, store, monkeypatch):
    config.learning = "dreams"
    config.calibration_available = True
    registry.migrate(config, store)
    for model in ("m1", "m2"):
        registry.observe(config, store, model)
        registry.support(store, model, "trainable")

    calls = []
    real_counts = pool.practice_counts

    def tracked(scoped):
        calls.append(scoped.model_key)
        return real_counts(scoped)

    monkeypatch.setattr(pool, "practice_counts", tracked)
    scheduler = ModelScheduler(config, store, SimpleNamespace())

    scheduler.select("m1")
    assert await scheduler.enough() is False
    scheduler.select("m2")
    assert await scheduler.enough() is False
    scheduler.select("m1")
    assert await scheduler.enough() is False
    scheduler.select("m2")
    assert await scheduler.enough() is False

    # Each model computed once; switching via select() kept each model's cached revision.
    assert calls == ["m1", "m2"]


async def test_idle_read_sessions_does_not_write_or_rescan_unchanged_db(config, store, monkeypatch):
    config.learning = "dreams"
    registry.migrate(config, store)
    registry.observe(config, store, "m")
    registry.support(store, "m", "trainable")
    for row in registry.entries(store):
        if row["id"] != "m":
            registry.set_learning(store, row["id"], "off")

    memory_calls = 0
    wanted_calls = 0

    def fake_memory():
        nonlocal memory_calls
        memory_calls += 1
        return SimpleNamespace(available=32 * 10**9, total=64 * 10**9, pressure="normal")

    def fake_wanted(learner, per_signal):
        nonlocal wanted_calls
        wanted_calls += 1
        return []

    scheduler = ModelScheduler(
        config, store, SimpleNamespace(), platform=SimpleNamespace(memory=fake_memory)
    )

    async def fake_loaded():
        return {"m"}

    monkeypatch.setattr(scheduler, "loaded_identifiers", fake_loaded)
    monkeypatch.setattr(scheduler, "missing_packages", lambda model: None)
    monkeypatch.setattr(reading_store, "pending", lambda learner: [])
    monkeypatch.setattr(practice_store, "wanted", fake_wanted)

    before_mark = change_mark(store.path)
    assert await scheduler.read_sessions(practice=True) == 0
    after_first = change_mark(store.path)
    assert memory_calls == 1
    assert wanted_calls == 1
    # No unconditional learner.set("dream_stopped", None) write on already-None state.
    assert after_first == before_mark

    # Second idle call on unchanged DB short-circuits completely.
    assert await scheduler.read_sessions(practice=True) == 0
    assert memory_calls == 1
    assert wanted_calls == 1

    # A DB commit invalidates the no-op memo immediately.
    store.scoped("m").set("experience_revision", 1)
    assert await scheduler.read_sessions(practice=True) == 0
    assert memory_calls == 2
    assert wanted_calls == 2


async def test_under_way_is_scoped_to_selected_model(config, store, monkeypatch):
    config.learning = "dreams"
    config.calibration_available = True
    registry.migrate(config, store)
    registry.observe(config, store, "active-m")
    registry.support(store, "active-m", "trainable")
    registry.register(config, store, "disabled-m")  # off
    for row in registry.entries(store):
        if row["id"] not in {"active-m", "disabled-m"}:
            registry.set_learning(store, row["id"], "off")

    # Stale interrupted night on a disabled model must NOT let active-m bypass deep_quiet_seconds.
    store.scoped("disabled-m").night(None, status="interrupted", record={})

    scheduler = ModelScheduler(
        config,
        store,
        SimpleNamespace(),
        platform=SimpleNamespace(
            accelerators=lambda: [SimpleNamespace(kind="metal")],
            memory=lambda: SimpleNamespace(available=32 * 10**9, total=64 * 10**9, pressure="normal"),
        ),
    )
    now = time.monotonic()
    scheduler.last_traffic = now - config.idle_default_seconds - 5
    scheduler.verdicts_rechecked = True

    async def noop(*args, **kwargs):
        return 0

    for name in ("sync_served_contexts", "tidy_recordings", "review_replies", "read_sessions", "discover_models"):
        monkeypatch.setattr(scheduler, name, noop)

    async def pick_active():
        scheduler.select("active-m")
        return "active-m"

    monkeypatch.setattr(scheduler, "next_model", pick_active)

    super_ticks = []

    async def fake_super_tick(self):
        super_ticks.append(self.active_model)

    monkeypatch.setattr("songe.schedule.Scheduler.tick", fake_super_tick)

    await scheduler.tick()
    assert scheduler.reason == "Waiting for a long quiet period"
    assert super_ticks == []

    # A resumable interrupted night on active-m itself DOES allow resuming in a short pause.
    active_store = store.scoped("active-m")
    active_cfg = scheduler.config_for("active-m")
    active_store.night(
        None,
        status="interrupted",
        record={
            "expected": active_store.get("current"),
            "configuration": training_fingerprint(active_cfg),
            "generation": active_store.get("candidate_generation"),
            "base_fingerprint": base_fingerprint(active_cfg),
            "environment": active_store.get("environment_fingerprint"),
        },
    )
    await scheduler.tick()
    assert super_ticks == ["active-m"]


async def test_read_sessions_does_not_memoize_unreachable_server_or_quick_passes(
    config, store, monkeypatch
):
    config.learning = "dreams"
    registry.migrate(config, store)
    registry.observe(config, store, "m")
    registry.support(store, "m", "trainable")
    for row in registry.entries(store):
        if row["id"] != "m":
            registry.set_learning(store, row["id"], "off")

    scheduler = ModelScheduler(
        config,
        store,
        SimpleNamespace(),
        platform=SimpleNamespace(
            memory=lambda: SimpleNamespace(available=32 * 10**9, total=64 * 10**9, pressure="normal")
        ),
    )
    monkeypatch.setattr(scheduler, "missing_packages", lambda model: None)
    monkeypatch.setattr(reading_store, "pending", lambda learner: [])
    monkeypatch.setattr(practice_store, "wanted", lambda learner, per_signal: [])

    # 1. Server unreachable on tick 1 (loaded_identifiers() returns None) -> must NOT memoize.
    server_up = [False]
    loaded_calls = 0

    async def fake_loaded():
        nonlocal loaded_calls
        loaded_calls += 1
        return {"m"} if server_up[0] else None

    monkeypatch.setattr(scheduler, "loaded_identifiers", fake_loaded)
    assert await scheduler.read_sessions(practice=True) == 0
    assert loaded_calls == 1

    # Server comes up on tick 2 with no DB changes -> must re-check (not stuck memoized).
    server_up[0] = True
    assert await scheduler.read_sessions(practice=True) == 0
    assert loaded_calls == 2

    # Tick 3 with server reachable and DB still unchanged -> now memoized.
    assert await scheduler.read_sessions(practice=True) == 0
    assert loaded_calls == 2

    # 2. quick=True passes are never memoized: an unreachable reader returning None on
    #    tick 1 must be retried on tick 2 once the server is reachable, and quick_checked updates.
    quick_calls = []
    reader_up = [False]

    async def fake_quick_dream(model, reader=None):
        quick_calls.append((model, reader_up[0]))
        if not reader_up[0]:
            return None
        return {"added": 0, "lessons": 0}

    monkeypatch.setattr(scheduler, "quick_dream", fake_quick_dream)
    assert await scheduler.read_sessions(quick=True) == 0
    assert quick_calls == [("m", False)]

    reader_up[0] = True
    assert await scheduler.read_sessions(quick=True) == 0
    assert quick_calls == [("m", False), ("m", True)]

    # A subsequent quick=True tick still runs even on an unchanged DB so quick_checked stays fresh.
    assert await scheduler.read_sessions(quick=True) == 0
    assert quick_calls == [("m", False), ("m", True), ("m", True)]


async def test_read_sessions_retries_when_write_returns_zero(config, store, monkeypatch):
    config.learning = "dreams"
    registry.migrate(config, store)
    registry.observe(config, store, "m")
    registry.support(store, "m", "trainable")
    for row in registry.entries(store):
        if row["id"] != "m":
            registry.set_learning(store, row["id"], "off")

    scheduler = ModelScheduler(
        config,
        store,
        SimpleNamespace(),
        platform=SimpleNamespace(
            memory=lambda: SimpleNamespace(available=32 * 10**9, total=64 * 10**9, pressure="normal")
        ),
    )
    monkeypatch.setattr(scheduler, "missing_packages", lambda model: None)

    async def fake_loaded():
        return {"m"}

    monkeypatch.setattr(scheduler, "loaded_identifiers", fake_loaded)
    async def fake_quick_dream(model, reader=None):
        return None

    monkeypatch.setattr(scheduler, "quick_dream", fake_quick_dream)
    monkeypatch.setattr(reading_store, "pending", lambda learner: [("s1", {1})])
    monkeypatch.setattr(practice_store, "wanted", lambda learner, per_signal: True)

    async def fake_read(learner, reader, *, newest, seconds, on_session, on_start):
        return 0

    monkeypatch.setattr(reading_store, "read", fake_read)

    async def fake_check_imported(learner, reader):
        return None

    import songe.inherit as inherit

    monkeypatch.setattr(inherit, "check_imported", fake_check_imported)

    class FakeReader:
        failed_sessions = None

        def log_stats(self, stage):
            return None

        async def close(self):
            return None

    async def fake_endpoint(version, identifier):
        return ("http://x", "m")

    monkeypatch.setattr(scheduler, "own_calls_endpoint", fake_endpoint)
    import songe.reading.client as reading_client

    monkeypatch.setattr(reading_client, "Reader", lambda *a, **kw: FakeReader())

    writes = []

    async def fake_write(learner, reader, per_signal):
        writes.append(True)
        return 0

    monkeypatch.setattr(practice_store, "write", fake_write)

    # Tick 1: a pass that tries real work (a Reader is built, write is called)
    # but writes 0 scenes is not memoized as a no-op.
    assert await scheduler.read_sessions(practice=True) == 0
    assert writes == [True]

    # Tick 2 on the unchanged DB: write must be called again — on main the pass
    # was memoized as "nothing to do" and write was not retried.
    assert await scheduler.read_sessions(practice=True) == 0
    assert writes == [True, True]
