"""Regression tests for Ollama model entry name fallback and normalization."""

import asyncio
import json
from types import SimpleNamespace

import httpx

from songe.upstream.cleanup import purge_imports
from songe.upstream.ollama import Ollama, _entry_name


class _MemoryStore:
    def __init__(self, data=None):
        self.data = data or {}

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


def _make_ollama(handler, *, store=None):
    config = SimpleNamespace(
        upstream_url="http://localhost:11434",
        upstream_timeout=5.0,
        ollama_models_dir=None,
        guard_min_interval=0.01,
    )
    transport = httpx.MockTransport(handler)
    return Ollama(config, transport=transport, store=store)


def test_entry_name_normalization():
    assert _entry_name({"name": "qwen:latest"}) == "qwen:latest"
    assert _entry_name({"model": "qwen:latest"}) == "qwen:latest"
    assert _entry_name({"name": None, "model": "qwen:latest"}) == "qwen:latest"
    assert _entry_name({"name": "", "model": "qwen:latest"}) == "qwen:latest"
    assert _entry_name({"name": None}) is None
    assert _entry_name({}) is None
    assert _entry_name(None) is None
    assert _entry_name("qwen:latest") is None


def test_ollama_ps_and_tags_fallback_methods(tmp_path):
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"gguf-bytes")
    digest = "sha256:" + "a" * 64
    manifest_digest = "sha256:" + "b" * 64

    ps_entries = [
        {"model": "demo:latest", "context_length": 8192, "size_vram": 2048, "digest": manifest_digest},
        {"name": None, "model": "other:latest", "context_length": 4096, "size_vram": 1024},
        {"name": None, "model": None, "context_length": 2048, "size_vram": 512},
        {"context_length": 1024, "size_vram": 256},
    ]
    tags_entries = [
        {"model": "demo:latest", "digest": manifest_digest},
        {"name": None, "model": "other:latest", "digest": "sha256:" + "c" * 64},
        {"name": None},
        {},
    ]
    warm_calls = []
    unloaded = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal unloaded
        if request.url.path == "/api/ps":
            if unloaded:
                return httpx.Response(200, json={"models": ps_entries[1:]})
            return httpx.Response(200, json={"models": ps_entries})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": tags_entries})
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={"modelfile": f"FROM /blobs/{digest}"},
            )
        if request.url.path == "/api/generate":
            payload = json.loads(request.content)
            warm_calls.append(payload)
            if payload.get("keep_alive") == 0:
                unloaded = True
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    store = _MemoryStore({"installation_id": "inst-1"})
    ollama = _make_ollama(handler, store=store)
    ollama.owned = {}

    version = {
        "identifier": "demo:latest",
        "artifact": str(artifact),
        "digest": digest,
        "manifest_digest": manifest_digest,
    }

    async def run():
        contexts = await ollama.served_contexts()
        assert contexts == {"demo:latest": 8192, "other:latest": 4096}

        assert await ollama.resident(version) is True
        assert await ollama.reuse(version) is True
        assert ollama.request_model(version) == "demo:latest"

        ticket = await ollama.replacement_ticket(version)
        assert ticket is not None
        await ollama.release_replaced(ticket)
        assert warm_calls

        # Restore demo:latest as running under {"name": None, "model": "demo:latest"}
        # to exercise loaded_bytes() and unload() fallback paths.
        nonlocal unloaded
        unloaded = False
        ps_entries[0] = {
            "name": None,
            "model": "demo:latest",
            "context_length": 8192,
            "size_vram": 2048,
            "digest": manifest_digest,
        }
        ollama.owned = {"demo:latest": {"identifier": "demo:latest", "artifact": str(artifact), "digest": digest}}
        assert await ollama.loaded_bytes() == 2048
        assert await ollama.unload(version) is True
        assert "demo:latest" not in ollama.owned

    asyncio.run(run())


def test_ollama_load_persists_manifest_digest_from_model_key(tmp_path):
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"gguf-bytes")
    manifest_digest = "sha256:" + "e" * 64

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": None}, {}]})
        if request.url.path == "/api/show":
            return httpx.Response(404)
        if request.url.path.startswith("/api/blobs/"):
            return httpx.Response(200)
        if request.url.path == "/api/create":
            return httpx.Response(200, json={"status": "success"})
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": None},
                        {},
                        {"model": "demo:latest", "digest": manifest_digest},
                    ]
                },
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        return httpx.Response(404)

    store = _MemoryStore({"installation_id": "inst-1"})
    ollama = _make_ollama(handler, store=store)
    version = {
        "identifier": "demo:latest",
        "artifact": str(artifact),
    }

    asyncio.run(ollama.load(version))
    imports = store.get("runtime_imports", {})
    assert imports["demo:latest"]["manifest_digest"] == manifest_digest


def test_purge_imports_handles_missing_and_fallback_names():
    manifest_digest = "sha256:" + "d" * 64
    deleted = []
    ps_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal ps_calls
        if request.url.path == "/api/tags":
            if deleted:
                return httpx.Response(200, json={"models": [{"name": None}]})
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"model": "demo:latest", "digest": manifest_digest},
                        {"name": None},
                        {},
                    ]
                },
            )
        if request.url.path == "/api/ps":
            ps_calls += 1
            if ps_calls >= 2:
                return httpx.Response(200, json={"models": []})
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": None, "model": "demo:latest", "digest": manifest_digest},
                        {},
                    ]
                },
            )
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        if request.url.path == "/api/delete":
            deleted.append(request.content)
            return httpx.Response(200, json={})
        return httpx.Response(404)

    store = _MemoryStore(
        {
            "installation_id": "inst-1",
            "runtime_imports": {
                "demo:latest": {
                    "identifier": "demo:latest",
                    "installation_id": "inst-1",
                    "state": "created",
                    "manifest_digest": manifest_digest,
                }
            },
        }
    )
    ollama = _make_ollama(handler, store=store)

    async def fake_same_weights(_version):
        return True

    ollama.same_weights = fake_same_weights

    asyncio.run(purge_imports(ollama, store, {"demo:latest"}))
    assert deleted
    assert "demo:latest" not in store.get("runtime_imports", {})
