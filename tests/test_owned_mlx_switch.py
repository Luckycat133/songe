"""Switching between owned MLX models releases the previous one before
admitting the replacement (#360). No real server, model, weights, or process."""

import threading
from types import SimpleNamespace

import httpx
import pytest

from songe.memory import MemoryPressure
from songe.platform import Memory
from songe.upstream.mlx import MLX

GB = 10**9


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


def make_owned(monkeypatch, tmp_path, free, resident, new_weight):
    trace = []
    platform = Platform(trace, free)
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
    upstream.process = Process(platform, trace, resident)
    monkeypatch.setattr("songe.platform.current", lambda: platform)
    monkeypatch.setattr("songe.upstream.protection.weight_bytes", lambda _: new_weight)
    monkeypatch.setattr("songe.upstream.supervisor.owns_endpoint", lambda *a: True)

    def terminate(process):
        trace.append(("terminate", process.resident // GB))
        process.returncode = 0

    monkeypatch.setattr("songe.memory.terminate", terminate)

    async def start(model):
        trace.append(("start", model))
        # Real start() re-admits with the model it loads; nothing is allocated yet.
        from songe.memory import admit

        admit(platform, new_weight)
        platform.free -= new_weight
        upstream.process = Process(platform, trace, new_weight)
        upstream.stopping = False
        upstream.finished = threading.Event()

    async def supervise():
        return None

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
async def test_owned_switch_releases_before_admission(monkeypatch, tmp_path, serving):
    """A switch that fits once the old owned model is gone is accepted."""
    upstream, platform, trace, old, new = make_owned(
        monkeypatch, tmp_path, 18 * GB, 21 * GB, 20 * GB
    )
    new = {**new, "serving": serving}
    old_process = upstream.process

    await upstream.load(new)

    assert upstream.version == new
    assert upstream.process is not None
    assert upstream.process.returncode is None
    # The old model was terminated and waited for before admission sampled memory.
    assert trace.index(("terminate", 21)) < trace.index(("wait", 21))
    assert trace.index(("wait", 21)) < next(
        index
        for index, event in enumerate(trace)
        if event[0] == "memory" and event[1] == 39
    )
    assert ("start", "synthetic-model-b") in trace
    assert any(event[0] == "http" for event in trace)
    assert old_process.returncode == 0
    assert platform.free == 19 * GB


async def test_owned_switch_refused_when_it_fits_neither_alongside_nor_alone(
    monkeypatch, tmp_path
):
    """Protection still applies after release: a model too big even alone is
    refused, the old model is released, and the serving pointer is preserved."""
    upstream, platform, trace, old, new = make_owned(
        monkeypatch, tmp_path, 18 * GB, 21 * GB, 40 * GB
    )
    old_process = upstream.process

    with pytest.raises(MemoryPressure) as rejected:
        await upstream.load(new)
    assert rejected.value.reason["rule"] == "admission_prediction"
    assert rejected.value.reason["prediction"]["peak_bytes"] == 40 * GB
    assert trace.index(("terminate", 21)) < trace.index(("wait", 21))
    assert upstream.version == old
    assert upstream.process is None
    assert old_process.returncode == 0
    assert platform.free == 39 * GB


async def test_nothing_running_still_admits_before_start(monkeypatch, tmp_path):
    """With nothing running, admission still precedes start (not relaxed)."""
    upstream, platform, trace, old, new = make_owned(
        monkeypatch, tmp_path, 18 * GB, 0, 20 * GB
    )
    upstream.version = None
    upstream.process = None

    async def no_binding(*a, **k):
        return None

    monkeypatch.setattr("songe.upstream.reuse.served_base", no_binding)

    with pytest.raises(MemoryPressure) as rejected:
        await upstream.load(new)
    assert rejected.value.reason["rule"] == "admission_prediction"
    assert trace == [("memory", 18)]
    assert upstream.version is None
    assert upstream.process is None
