"""Owned MLX model switch releases the previous model before admission.

Regression test for sous-labs/songe#360: ``MLX.load()`` used to admit the
replacement model while the Songe-owned model it replaces was still resident,
so a switch that would fit once the old allocation is released was refused as
though both models had to coexist. The fix closes (and waits on) the previous
owned model before the final admission decision.
"""
import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest

from songe.memory import MemoryPressure
from songe.platform import Memory
from songe.upstream.mlx import MLX

GB = 10 ** 9


class Platform:
    name = "darwin"

    def __init__(self, trace, free):
        self.trace, self.free = trace, free

    def memory(self):
        self.trace.append(("memory", self.free // GB))
        return Memory(64 * GB, self.free)


class Process:
    def __init__(self, platform, trace, resident):
        self.platform, self.trace, self.resident = platform, trace, resident
        self.returncode = None

    async def wait(self):
        assert self.returncode is not None
        self.trace.append(("wait", self.resident // GB))
        self.platform.free += self.resident
        self.resident = 0
        return self.returncode


@pytest.fixture
def owned(monkeypatch, tmp_path):
    trace = []
    platform = Platform(trace, 18 * GB)
    config = SimpleNamespace(
        upstream_url="http://127.0.0.1:1235/v1",
        model="synthetic-model-a",
        server_source_url="",
        upstream_timeout=10,
        guard_min_interval=0.1,
    )
    upstream = MLX(config, tmp_path)
    old = {"identifier": "model-a", "artifact": "synthetic-model-a"}
    new = {"identifier": "model-b", "artifact": "synthetic-model-b"}
    upstream.version = old
    upstream.process = Process(platform, trace, 21 * GB)
    monkeypatch.setattr("songe.platform.current", lambda: platform)
    monkeypatch.setattr(
        "songe.upstream.protection.weight_bytes", lambda _: 20 * GB
    )
    monkeypatch.setattr("songe.upstream.supervisor.owns_endpoint", lambda *a: True)

    def terminate_process(process):
        trace.append(("terminate", process.resident // GB))
        process.returncode = 0

    monkeypatch.setattr("songe.memory.terminate", terminate_process)

    async def start(model):
        trace.append(("start", model))
        # Keep the second admission in real start(), without creating a child.
        from songe.memory import admit

        admit(platform, 20 * GB)
        platform.free -= 20 * GB
        upstream.process = Process(platform, trace, 20 * GB)
        upstream.stopping = False
        upstream.finished = threading.Event()

    async def supervise():
        await asyncio.Event().wait()

    monkeypatch.setattr(upstream, "start", start)
    monkeypatch.setattr(upstream, "supervise", supervise)
    client = httpx.AsyncClient

    def warmup(request):
        trace.append(("http", request.url.path))
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    monkeypatch.setattr(
        "songe.upstream.mlx.httpx.AsyncClient",
        lambda **kwargs: client(transport=httpx.MockTransport(warmup), **kwargs),
    )
    return upstream, platform, trace, old, new


@pytest.mark.parametrize("serving", [False, True])
def test_owned_switch_releases_before_admitting_replacement(owned, serving):
    upstream, platform, trace, old, new = owned
    new = {**new, "serving": serving}

    async def scenario():
        await upstream.load(new)
        # The previous owned model is terminated and waited on before B is
        # admitted, so B's admission sees the freed memory (39 GB), not the
        # original 18 GB: a switch that only fits after release now succeeds.
        assert trace[:3] == [("terminate", 21), ("wait", 21), ("memory", 39)]
        assert upstream.version == new
        assert upstream.process.returncode is None
        assert platform.free == 19 * GB
        assert any(event[0] == "http" for event in trace)
        await upstream.close()

    asyncio.run(scenario())


def test_owned_switch_still_refused_when_too_big_even_after_release(
    owned, monkeypatch
):
    upstream, platform, trace, old, new = owned
    from songe.upstream import protection

    monkeypatch.setattr(protection, "weight_bytes", lambda _: 50 * GB)

    async def scenario():
        with pytest.raises(MemoryPressure) as rejected:
            await upstream.load(new)
        assert rejected.value.reason["rule"] == "admission_prediction"
        assert rejected.value.reason["prediction"]["peak_bytes"] == 50 * GB
        # The old model was still released before the failing admission.
        assert trace[:3] == [("terminate", 21), ("wait", 21), ("memory", 39)]
        assert upstream.version == old
        assert upstream.process is None
        assert not any(event[0] == "http" for event in trace)

    asyncio.run(scenario())
