"""Owned MLX switches release the old process before measuring the new one."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from songe.config import Config
from songe.memory import MemoryPressure
from songe.platform import Memory
from songe.upstream.mlx import MLX


@pytest.mark.parametrize("available_after_close", [9000, 1000])
async def test_mlx_switch_admission_uses_memory_after_owned_exit(
    tmp_path, monkeypatch, available_after_close
):
    from songe import memory, platform
    from songe.upstream import protection, supervisor

    old = tmp_path / "old.safetensors"
    new = tmp_path / "new.safetensors"
    old.write_bytes(b"0" * 5000)
    new.write_bytes(b"0" * 2000)
    config = Config(model=str(old), upstream="mlx", upstream_url="http://127.0.0.1:1235/v1")
    upstream = MLX(config, tmp_path)
    events = []
    free = [500]

    class Process:
        returncode = None

        async def wait(self):
            events.append("exit")
            free[0] = available_after_close
            self.returncode = 0

    previous = Process()
    upstream.process = previous
    upstream.version = {"identifier": "old", "artifact": str(old)}
    probe = SimpleNamespace(
        name="test", memory=lambda: Memory(10000, free[0]), accelerators=lambda: []
    )
    original_admit = protection.admit

    def admit(p, required=0):
        events.append(("admit", required, free[0]))
        return original_admit(p, required)

    async def spawn(*args, **kwargs):
        events.append(("spawn", args[args.index("--model") + 1]))
        return Process()

    async def post(self, url, **kwargs):
        events.append("warm")
        return httpx.Response(200, json={}, request=httpx.Request("POST", url))

    async def supervise():
        pass

    monkeypatch.setattr(platform, "current", lambda: probe)
    monkeypatch.setattr(protection, "admit", admit)
    monkeypatch.setattr(memory, "terminate", lambda p: events.append("stop"))
    monkeypatch.setattr(memory, "guard", lambda *a, **kw: None)
    monkeypatch.setattr(memory, "owned_command", lambda args: args)
    monkeypatch.setattr(supervisor, "provision_endpoint", lambda config: None)
    monkeypatch.setattr(supervisor, "owns_endpoint", lambda *a: True)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(upstream, "supervise", supervise)
    incoming = {"identifier": "new", "artifact": str(new)}
    try:
        if available_after_close < 2000:
            with pytest.raises(MemoryPressure):
                await upstream.load(incoming)
            # The old child is gone, so nothing claims to be loaded.
            assert upstream.version is None and upstream.process is None
            assert not any(isinstance(e, tuple) and e[0] == "spawn" for e in events)
        else:
            await upstream.load(incoming)
            assert upstream.version == incoming
            assert ("spawn", str(new)) in events
            assert "warm" in events
        assert events[:3] == ["stop", "exit", ("admit", 2000, available_after_close)]
        assert all(e[1] == 2000 for e in events if isinstance(e, tuple) and e[0] == "admit")
    finally:
        await upstream.close()


async def test_mlx_start_checks_incoming_weights(tmp_path, monkeypatch):
    from songe import memory, platform
    from songe.upstream import protection, supervisor

    configured = tmp_path / "configured"
    incoming = tmp_path / "incoming"
    configured.write_bytes(b"0" * 5000)
    incoming.write_bytes(b"0" * 2000)
    upstream = MLX(Config(model=str(configured), upstream="mlx"), tmp_path)
    probe = SimpleNamespace(
        name="test", memory=lambda: Memory(10000, 3000), accelerators=lambda: []
    )
    checked = []
    original_admit = protection.admit

    def admit(p, required=0):
        checked.append(required)
        return original_admit(p, required)

    async def spawn(*args, **kwargs):
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(platform, "current", lambda: probe)
    monkeypatch.setattr(protection, "admit", admit)
    monkeypatch.setattr(supervisor, "provision_endpoint", lambda config: None)
    monkeypatch.setattr(memory, "owned_command", lambda args: args)
    monkeypatch.setattr(memory, "guard", lambda *a, **kw: None)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    try:
        await upstream.start(str(incoming))
        assert checked == [2000]
    finally:
        await upstream.close()


def failing_switch(tmp_path, monkeypatch, fail):
    """An owned MLX serving A, whose switch to B fails the way `fail` says."""
    from songe import memory, platform
    from songe.upstream import reuse, supervisor

    paths = {}
    for name in ("a", "b"):
        paths[name] = tmp_path / f"{name}.safetensors"
        paths[name].write_bytes(b"0" * 1000)
    config = Config(
        model=str(paths["a"]), upstream="mlx", upstream_url="http://127.0.0.1:1235/v1"
    )
    upstream = MLX(config, tmp_path)
    spawned, warmed = [], []

    class Process:
        def __init__(self, model):
            self.model = model
            self.returncode = None

        async def wait(self):
            self.returncode = 0

    async def spawn(*args, **kwargs):
        model = args[args.index("--model") + 1]
        spawned.append(model)
        if fail == "start" and model == str(paths["b"]):
            raise OSError("cannot launch")
        process = Process(model)
        if fail == "exit" and model == str(paths["b"]):
            process.returncode = 1
        return process

    async def post(self, url, **kwargs):
        model = kwargs["json"]["model"]
        warmed.append(model)
        status = 500 if fail == "error" and model == str(paths["b"]) else 200
        return httpx.Response(status, json={}, request=httpx.Request("POST", url))

    async def served_base(*args, **kwargs):
        return None

    async def supervise():
        pass

    probe = SimpleNamespace(
        name="test", memory=lambda: Memory(100000, 90000), accelerators=lambda: []
    )
    monkeypatch.setattr(platform, "current", lambda: probe)
    monkeypatch.setattr(memory, "terminate", lambda p: None)
    monkeypatch.setattr(memory, "guard", lambda *a, **kw: None)
    monkeypatch.setattr(memory, "owned_command", lambda args: args)
    monkeypatch.setattr(supervisor, "provision_endpoint", lambda config: None)
    monkeypatch.setattr(supervisor, "owns_endpoint", lambda *a: True)
    monkeypatch.setattr(reuse, "served_base", served_base)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(upstream, "supervise", supervise)
    a = {"identifier": "a", "artifact": str(paths["a"])}
    b = {"identifier": "b", "artifact": str(paths["b"])}
    return upstream, a, b, spawned, warmed


@pytest.mark.parametrize("fail", ["exit", "error", "start"])
async def test_mlx_restores_previous_version_after_failed_switch(
    tmp_path, monkeypatch, fail
):
    # swap.install restores the serving version with upstream.load(current)
    # when a candidate fails to load; that must start A again, not trip over
    # B's dead (or never started) child, nor keep a live B claiming to be A.
    upstream, a, b, spawned, warmed = failing_switch(tmp_path, monkeypatch, fail)
    try:
        await upstream.load(a)
        with pytest.raises((RuntimeError, OSError, httpx.HTTPStatusError)):
            await upstream.load(b)
        assert upstream.process is None and upstream.version is None
        assert upstream.watchdog is None

        await upstream.load(a)
        assert spawned[-1] == a["artifact"] and warmed[-1] == a["artifact"]
        assert upstream.version == a
        assert upstream.process.model == a["artifact"]
        assert upstream.process.returncode is None
        assert upstream.watchdog is not None
    finally:
        await upstream.close()
