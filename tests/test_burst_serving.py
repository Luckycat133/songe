"""Burst is an explicit base-only serving option; learned routes remain authoritative."""

import asyncio
import contextvars
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from songe.dual_engine import (
    DualEngine,
    OwnedSplash,
    read_bindings,
    select_artifact,
    serving_binding,
)


@pytest.fixture
def burst_binding(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}", encoding="utf-8")
    pack = tmp_path / "pack"
    pack.mkdir()
    manifest = b'{"format":"opus-pack-v0","source":{"repo":"Qwen/Qwen4-35B-A3B"}}'
    (pack / "manifest.json").write_bytes(manifest)
    server = tmp_path / "server.py"
    server.write_text("# installed server", encoding="utf-8")
    metadata = tmp_path / "bindings.json"
    metadata.write_text(json.dumps({"schema": 1, "splash_binary": sys.executable,
        "gpu_lock_file": str(tmp_path / "gpu.lock"), "bindings": {"qwen4": {
            "model": "dankattn/qwen4-burst-base", "artifact": str(base), "draft": str(base),
            "port": 18344, "base_burst": {"python": sys.executable, "server": str(server),
                "engine": sys.executable, "pack": str(pack), "context": 32768,
                "manifest_sha256": hashlib.sha256(manifest).hexdigest()}}}}), encoding="utf-8")
    metadata.chmod(0o600)
    return read_bindings(str(metadata), "http://127.0.0.1:17613/v1")[2]["qwen4"]


def test_pack_identity_and_context_are_explicit(burst_binding, tmp_path):
    assert burst_binding["base_burst"]["identity"].startswith("burst:")
    manifest = tmp_path / "pack/manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    unavailable = read_bindings(str(tmp_path / "bindings.json"), "http://127.0.0.1:17613/v1")[2]["qwen4"]
    with pytest.raises(ValueError, match="manifest changed"):
        serving_binding({**unavailable, "learned": False})
    learned = {**unavailable, "learned": True}
    assert serving_binding(learned) is learned
    reader = {**unavailable, "learned": False}
    assert serving_binding(reader, allow_burst=False) is reader


def test_accepted_exports_and_native_fallback_never_become_burst(burst_binding):
    learned = {**burst_binding, "learned": True, "splash_revision": "accepted-export-hash"}
    assert serving_binding(learned) is learned
    assert serving_binding(None) is None
    plain = {"learned": False, "artifact": "original"}
    assert serving_binding(plain) is plain


def test_runtime_replaced_after_startup_is_not_reused(burst_binding):
    server = burst_binding["base_burst"]["server"]
    from pathlib import Path

    Path(server).write_text("# replaced installed runtime", encoding="utf-8")
    with pytest.raises(ValueError, match="runtime changed"):
        serving_binding({**burst_binding, "learned": False})
    learned = {**burst_binding, "learned": True}
    assert serving_binding(learned) is learned


class Learner:
    def __init__(self, base, current=None):
        self.base = base
        self.current = current or base
        self.saved = {}

    def version(self):
        return dict(self.current)

    def versions(self):
        return [self.base, self.current]

    def nights(self):
        return [{"id": 30, "status": "accepted", "record": {"accepted": True}}]

    def set(self, key, value):
        self.saved[key] = value


def fake_dual(binding):
    calls = []

    class Native:
        url = "http://127.0.0.1:17613/v1"
        process = None

        async def park(self):
            calls.append("park-native")
            self.process = None

        async def ensure(self, version):
            calls.append(("native", dict(version)))
            self.process = SimpleNamespace(returncode=None)

        async def _after_owned_release(self, operation, deadline):
            from songe.upstream.mlx import MLX

            self.config = SimpleNamespace(guard_min_interval=0.001)
            return await MLX._after_owned_release(self, operation, deadline)

    class Serving:
        process = None
        binding = None

        async def ensure(self, selected):
            calls.append(selected.get("engine", "splash"))
            self.binding = selected
            self.process = SimpleNamespace(returncode=None)

        async def stop(self):
            calls.append("stop-serving")
            self.process = None

    class Lease:
        fd = None

        async def acquire(self, timeout):
            self.fd = 1

        def release(self):
            self.fd = None

    dual = object.__new__(DualEngine)
    dual.bindings = {"qwen4": binding}
    dual.native, dual.splash, dual.lease = Native(), Serving(), Lease()
    dual.transition, dual.chat_slot = asyncio.Lock(), asyncio.Lock()
    dual.available = asyncio.Event()
    dual.available.set()
    dual.active = 0
    dual.engine_key = None
    dual.native_active = False
    dual.frontend_native = contextvars.ContextVar("test-native", default=False)
    dual._artifact_cache = {}
    return dual, calls


def test_switching_base_burst_learned_and_reader_preserves_adapter(burst_binding):
    async def run():
        dual, calls = fake_dual(burst_binding)
        base = {"id": "base", "artifact": burst_binding["artifact"], "kind": "base", "adapter": None}
        learned = {**base, "id": "night-30", "night": 30, "kind": "mlx-adapter",
                   "adapter": "/accepted/night-30/scale-0.5-adapter"}
        learner = Learner(base)
        config = SimpleNamespace(model=burst_binding["artifact"], upstream_timeout=1, guard_grace_seconds=1)
        first = await dual.chat("qwen4", base, learner, config)
        assert first["kind"] == "burst" and first["learned"] is False
        dual.finish_chat()
        # A newly accepted adapter must replace the resident base, never be ignored.
        learner.current = learned
        assert select_artifact("qwen4", burst_binding, learned, learner, config.model) is None
        second = await dual.chat("qwen4", base, learner, config)
        assert second["kind"] == "native"
        assert second["revision"] == "night-30"
        assert second["adapter"] == learned["adapter"]
        assert learner.current == learned
        assert "stop-serving" in calls
        assert calls[-1][1]["adapter"] == learned["adapter"]
        dual.finish_chat()
        # Reader preparation remains on the original Splash path, even for a base.
        learner.current = base
        third = await dual.chat("qwen4", base, learner, config, allow_burst=False)
        assert third["kind"] == "splash"
        dual.finish_chat()
        fourth = await dual.chat("qwen4", base, learner, config)
        assert fourth["kind"] == "burst" and calls[-1] == "burst"
        dual.finish_chat()
        assert dual.active == 0 and not dual.chat_slot.locked()

    asyncio.run(run())


@pytest.mark.parametrize("old_engine", ["burst", "splash"])
def test_only_owned_burst_release_gets_native_capacity_grace(burst_binding, monkeypatch, old_engine):
    from songe.memory import MemoryPressure

    monkeypatch.setattr(sys, "platform", "darwin")

    async def run():
        dual, calls = fake_dual(burst_binding)
        dual.splash.binding = {"engine": old_engine}
        dual.splash.process = SimpleNamespace(returncode=None)
        dual.engine_key = (old_engine, "previous")
        learned = {"id": "night-30", "artifact": burst_binding["artifact"],
                   "adapter": "/accepted/night-30/adapter", "kind": "mlx-adapter", "night": 30}
        learner = Learner(learned)
        attempts = []
        ensure = dual.native.ensure

        async def transient(version):
            attempts.append(version)
            if len(attempts) == 1:
                raise MemoryPressure(SimpleNamespace(pressure="normal", available=1, total=100),
                                     {"rule": "admission_prediction"})
            return await ensure(version)

        dual.native.ensure = transient
        config = SimpleNamespace(model=burst_binding["artifact"], upstream_timeout=1, guard_grace_seconds=1)
        if old_engine == "burst":
            route = await dual.chat("qwen4", learned, learner, config)
            assert route["revision"] == "night-30" and route["adapter"] == learned["adapter"]
            assert len(attempts) == 2 and calls.count("stop-serving") == 1
            dual.finish_chat()
        else:
            with pytest.raises(MemoryPressure):
                await dual.chat("qwen4", learned, learner, config)
            assert len(attempts) == 1
        assert learner.version() == learned

    asyncio.run(run())


def test_command_never_loads_an_adapter_into_base_pack(burst_binding):
    selected = serving_binding({**burst_binding, "learned": False})
    owned = OwnedSplash(SimpleNamespace(), ".", sys.executable, None)
    command = owned._command(selected)
    assert command[:2] == [sys.executable, burst_binding["base_burst"]["server"]]
    assert command[command.index("--cap") + 1] == "32768"
    assert command[command.index("--idle-unload") + 1] == "0"
    with pytest.raises(ValueError, match="learned version"):
        owned._command({**selected, "learned": True})


def test_version_accepted_during_burst_load_is_not_bypassed(burst_binding):
    async def run():
        dual, calls = fake_dual(burst_binding)
        base = {"id": "base", "artifact": burst_binding["artifact"], "kind": "base", "adapter": None}
        learned = {**base, "id": "night-30", "night": 30, "kind": "mlx-adapter", "adapter": "/accepted/adapter"}
        learner = Learner(base)
        ensure = dual.splash.ensure

        async def accepted_while_loading(selected):
            await ensure(selected)
            learner.current = learned

        dual.splash.ensure = accepted_while_loading
        config = SimpleNamespace(model=burst_binding["artifact"], upstream_timeout=1)
        route = await dual.chat("qwen4", base, learner, config)
        assert route["kind"] == "native" and route["adapter"] == learned["adapter"]
        assert learner.current == learned and dual.splash.process is None
        assert "burst" in calls and "stop-serving" in calls
        dual.finish_chat()

    asyncio.run(run())


def test_separate_profile_preserves_existing_catalog_and_version(config, store):
    from dataclasses import replace

    from songe.models import registry
    from songe.proxy import model_catalog

    registry.register(config, store, config.base_identifier, legacy=True)
    original = store.scoped(config.base_identifier)
    version = {"id": "night-30", "identifier": "accepted", "artifact": config.model,
               "adapter": "/accepted/night-30", "created": 1, "night": 30, "kind": "mlx-adapter"}
    original.add_version(version)
    original.swap("night-30", None)
    before = model_catalog(config, store)
    saved = original.version()
    profile = replace(config, base_identifier="qwen/qwen4-burst-base",
                      public_model="songe/qwen4-burst-base", context_window=32768)
    registry.register(profile, store, profile.base_identifier, legacy=True)
    registry.set_learning(store, profile.base_identifier, "off")
    after = model_catalog(config, store)
    assert [r for r in after if r["root"] != profile.base_identifier] == before
    added = next(r for r in after if r["root"] == profile.base_identifier)
    assert added["id"] == profile.public_model and added["context_length"] == 32768
    assert original.version() == saved
    assert not registry.find(store, profile.base_identifier)["enabled"]


def test_metrics_distinguish_burst_base_from_learned_routes():
    import httpx

    from songe.request_metrics import RequestMetricsMiddleware

    rows = []

    async def app(scope, receive, send):
        await receive()
        scope["songe_metrics"].update(serving_engine="burst", adapter_revision="base",
                                     splash_revision="burst:verified", learned_applied=False)
        body = json.dumps({"model": "songe/qwen4-burst-base", "choices": [
            {"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1}}).encode()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})

    async def run():
        wrapped = RequestMetricsMiddleware(app, sink=rows.append)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=wrapped), base_url="http://test") as client:
            response = await client.post("/v1/chat/completions", json={"model": "songe/qwen4-burst-base"})
            assert response.status_code == 200

    asyncio.run(run())
    assert rows[0]["configuration"]["serving_engine"] == "burst"
    assert rows[0]["configuration"]["adapter_revision"] == "base"
    assert rows[0]["configuration"]["learned_applied"] is False
    assert rows[0]["configuration"]["speculative_mode"] == "burst"


def test_owned_burst_spawn_uses_pack_budget_and_isolated_environment(burst_binding, tmp_path, monkeypatch):
    import socket

    from songe.upstream import protection, supervisor

    budgets, spawns = [], []
    monkeypatch.setattr(protection, "load_seconds", lambda config, path: budgets.append(path) or 1)
    monkeypatch.setattr(supervisor, "owns_endpoint", lambda *args: True)
    monkeypatch.setenv("DANKATTN_ROOT", "/unrelated")
    monkeypatch.setenv("OPUS_BURST_CHUNK", "256")

    class Input:
        def write(self, data):
            assert data == b"1"

        async def drain(self):
            pass

    class Output:
        async def readline(self):
            return b'{"pid": 99999, "create_time": 1234.5}\n'

    async def spawn(*args, **kwargs):
        spawns.append((args, kwargs))
        return SimpleNamespace(pid=99999, returncode=None, stdin=Input(), stdout=Output())

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    owned = OwnedSplash(SimpleNamespace(upstream_timeout=1, guard_grace_seconds=1), tmp_path, sys.executable, None)

    async def ready(binding, url):
        return "verified-owned-engine"

    owned._ready = ready
    binding = serving_binding({**burst_binding, "learned": False})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        binding["port"] = sock.getsockname()[1]
    asyncio.run(owned.ensure(binding))
    assert budgets == [burst_binding["base_burst"]["pack"]]
    env = spawns[0][1]["env"]
    assert "DANKATTN_ROOT" not in env and "OPUS_BURST_CHUNK" not in env
    assert env["DANKATTN_BURST_EDIT"] == "1" and env["DANKATTN_CRASH_MAX"] == "1"
    assert env["DANKATTN_SLOTS"] == "1" and env["DANKATTN_LANES"] == "0"
    assert spawns[0][1]["start_new_session"] is True


@pytest.mark.parametrize("mismatch", [None, "foreign_pid", "pack", "model", "context", "starting"])
def test_readiness_attests_owned_engine_pack_and_context(burst_binding, monkeypatch, mismatch):
    import psutil

    burst = burst_binding["base_burst"]
    engine = SimpleNamespace(pid=33, create_time=lambda: 42.0,
        cmdline=lambda: [burst["engine"], "/wrong" if mismatch == "pack" else burst["pack"], "serve", "32768"])
    monkeypatch.setattr(psutil, "Process", lambda pid: SimpleNamespace(children=lambda recursive: [engine]))

    class Client:
        async def get(self, url, timeout):
            data = ({"state": "starting" if mismatch == "starting" else "up",
                     "pid": 99 if mismatch == "foreign_pid" else 33} if url.endswith("/health") else
                    {"data": [{"id": "wrong" if mismatch == "model" else burst_binding["model"],
                               "max_model_len": 8192 if mismatch == "context" else 32768}]})
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: data)

    owned = OwnedSplash(SimpleNamespace(), ".", sys.executable, Client())
    owned.process = SimpleNamespace(pid=11)
    selected = serving_binding({**burst_binding, "learned": False})
    assert bool(asyncio.run(owned._ready(selected, "http://local"))) == (mismatch is None)
