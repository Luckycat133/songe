import importlib.util
import json
import logging
import sys
from pathlib import Path

import httpx
import pytest

from songe.sleep.swap import collect, install
from songe.storage import write_json
from tests.test_store import version


class Upstream:
    def __init__(self, fail=False):
        self.fail = fail
        self.loaded = []
        self.unloaded = []

    async def load(self, v):
        if self.fail:
            raise RuntimeError("failed load")
        self.loaded.append(v["id"])

    async def unload(self, v):
        self.unloaded.append(v["id"])


async def test_failed_load_does_not_commit(config, store):
    store.add_version(version("base"))
    store.swap("base", None)
    with pytest.raises(RuntimeError, match="failed load"):
        await install(store, Upstream(fail=True), config, version("night-1", 1), "base")
    assert store.get("current") == "base"
    assert store.get("previous") is None


async def test_healthcheck_before_atomic_commit_and_cas(config, store, monkeypatch):
    store.add_version(version("base"))
    store.swap("base", None)
    real = httpx.AsyncClient

    async def handler(request):
        assert store.get("current") == "base"
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "hello"}}]}
        )

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler))
    )
    await install(store, Upstream(), config, version("night-1", 1), "base")
    assert store.get("current") == "night-1"
    assert store.get("previous") == "base"


async def test_gc_keeps_only_current_inflight_and_unowned(tmp_path, store):
    for name in ["base", "old", "previous", "current", "busy", "unowned"]:
        artifact = tmp_path / name
        artifact.mkdir()
        if name != "unowned":
            write_json(
                artifact / "songe_owned.json",
                {"installation_id": store.get("installation_id")},
            )
        store.add_version(version(name) | {"artifact": str(artifact)})
    store.swap("previous", None)
    store.swap("current", "previous")
    upstream = Upstream()
    await collect(store, upstream, {"busy": 1})
    # An older version keeps its adapter and is fused again on return.
    assert not (tmp_path / "old").exists()
    assert not (tmp_path / "previous").exists()
    assert all(
        (tmp_path / name).is_dir() for name in ["base", "current", "busy", "unowned"]
    )
    assert store.get("current") == "current"


async def test_request_arriving_during_healthcheck_defers_pointer_commit(
    config, store, monkeypatch
):
    from songe.schedule import Scheduler

    store.add_version(version("base"))
    store.swap("base", None)
    scheduler = Scheduler(config, store, Upstream())
    revision = scheduler.traffic_revision
    real = httpx.AsyncClient

    async def handler(request):
        scheduler.traffic()
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "ready"}}]}
        )

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler))
    )
    result = await install(
        store,
        scheduler.upstream,
        config,
        version("candidate", 1),
        "base",
        can_commit=lambda: scheduler.traffic_revision == revision,
    )
    assert result is False
    assert store.get("current") == "base"
    assert store.get("previous") is None


async def test_rollback_failure_does_not_mask_original_install_error(
    config, store, caplog
):
    class FailingRollbackUpstream:
        def __init__(self):
            self.calls = []

        async def load(self, v):
            self.calls.append(v["id"])
            if v["id"] == "night-1":
                raise RuntimeError("candidate bridge failed")
            raise FileNotFoundError("offline incumbent volume")

    store.add_version(version("base"))
    store.swap("base", None)
    upstream = FailingRollbackUpstream()
    with caplog.at_level(logging.WARNING, logger="songe.sleep.swap"):
        with pytest.raises(RuntimeError, match="candidate bridge failed") as exc_info:
            await install(store, upstream, config, version("night-1", 1), "base")
    assert upstream.calls == ["night-1", "base"]
    assert any(
        "Swap rollback failed: offline incumbent volume" in note
        for note in getattr(exc_info.value, "__notes__", ())
    )
    assert any("Swap rollback failed" in rec.message for rec in caplog.records)
    assert getattr(exc_info.value, "_songe_rollback_failed", False) is True
    assert store.get("current") == "base"


async def test_mlx_load_http_error_surfaces_response_detail(tmp_path, monkeypatch):
    from songe import memory, platform
    from songe.config import Config
    from songe.upstream import mlx, protection, supervisor

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    cfg = Config(
        upstream="mlx",
        model=str(model_dir),
        upstream_url="http" + "://127.0.0.1:1235/v1",
        server_command=[sys.executable, "-c", "import time; time.sleep(5)"],
    )
    upstream = mlx.MLX(cfg, tmp_path)
    monkeypatch.setattr(memory, "owned_command", lambda args: args)
    monkeypatch.setattr(memory, "process_options", lambda: {})
    monkeypatch.setattr(memory, "guard", lambda *args, **kwargs: None)
    monkeypatch.setattr(protection, "weight_bytes", lambda _path: 1024)
    monkeypatch.setattr(protection, "admit", lambda _platform, _req: None)
    monkeypatch.setattr(protection, "load_seconds", lambda _cfg, _path: 5.0)
    monkeypatch.setattr(supervisor, "provision_endpoint", lambda _cfg: None)
    monkeypatch.setattr(supervisor, "owns_endpoint", lambda _cfg, _proc: True)
    monkeypatch.setattr(
        platform, "current", lambda: type("P", (), {"name": "darwin"})()
    )
    real = httpx.AsyncClient

    async def handler(request):
        return httpx.Response(
            400,
            json={"detail": "Failed to load model: Model type qwen4_moe not supported"},
            request=request,
        )

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler))
    )
    with pytest.raises(httpx.HTTPStatusError) as exc_info:
        await upstream.load({"identifier": "ours", "artifact": str(model_dir)})
    assert "Model type qwen4_moe not supported" in str(exc_info.value)
    assert exc_info.value.response.status_code == 400


async def test_mlx_child_exit_surfaces_exit_code_and_bounded_stderr_tail(
    tmp_path, monkeypatch
):
    from songe import memory, platform
    from songe.config import Config
    from songe.upstream import mlx, protection, supervisor

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    script = (
        "import sys; "
        "sys.stderr.write('HEAD_DROPPED' + chr(10) + 'x' * 6000 + chr(10) + 'BOOM_STDERR_TAIL' + chr(10)); "
        "sys.stderr.flush(); "
        "sys.exit(2)"
    )
    cfg = Config(
        upstream="mlx",
        model=str(model_dir),
        upstream_url="[http://127.0.0.1:1235/v1](http://127.0.0.1:1235/v1)",
        server_command=[sys.executable, "-c", script],
    )
    upstream = mlx.MLX(cfg, tmp_path)
    monkeypatch.setattr(memory, "owned_command", lambda args: args)
    monkeypatch.setattr(memory, "process_options", lambda: {})
    monkeypatch.setattr(memory, "guard", lambda *args, **kwargs: None)
    monkeypatch.setattr(protection, "weight_bytes", lambda _path: 1024)
    monkeypatch.setattr(protection, "admit", lambda _platform, _req: None)
    monkeypatch.setattr(protection, "load_seconds", lambda _cfg, _path: 5.0)
    monkeypatch.setattr(supervisor, "provision_endpoint", lambda _cfg: None)
    monkeypatch.setattr(
        platform, "current", lambda: type("P", (), {"name": "darwin"})()
    )

    with pytest.raises(RuntimeError) as exc_info:
        await upstream.load({"identifier": "ours", "artifact": str(model_dir)})
    message = str(exc_info.value)
    assert "MLX child exited before readiness" in message
    assert "(code 2)" in message
    assert "BOOM_STDERR_TAIL" in message
    assert "HEAD_DROPPED" not in message
    assert upstream._stderr_task is None


_LOCAL_BRIDGE = (
    Path.home()
    / "Library/Application Support/songe/local-bridge/songe_vlm_adapter_bridge.py"
)


@pytest.mark.skipif(
    not _LOCAL_BRIDGE.is_file(), reason="local-bridge script not installed"
)
def test_local_bridge_load_model_identities_skips_offline_and_rejects_errors(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "songe_vlm_adapter_bridge", _LOCAL_BRIDGE
    )
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)

    live_dir = (tmp_path / "live-model").resolve()
    live_dir.mkdir()
    offline_path = str(tmp_path / "offline-volume" / "missing-model")

    identities = tmp_path / "identities.json"
    identities.write_text(
        json.dumps(
            {
                offline_path: "offline/model",
                str(live_dir): "live/model",
            }
        )
    )
    assert bridge.load_model_identities(str(identities)) == {
        str(live_dir): "live/model"
    }

    # Invalid JSON is rejected.
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not json")
    with pytest.raises(bridge.InvalidModelIdentityFile):
        bridge.load_model_identities(str(bad_json))

    # Existing non-directory path is rejected.
    regular_file = (tmp_path / "not-a-dir").resolve()
    regular_file.write_text("x")
    bad_file = tmp_path / "file.json"
    bad_file.write_text(json.dumps({str(regular_file): "bad/file"}))
    with pytest.raises(bridge.InvalidModelIdentityFile):
        bridge.load_model_identities(str(bad_file))

    # Non-canonical symlink (both live and dangling) is rejected.
    link_dir = tmp_path / "link-to-live"
    link_dir.symlink_to(live_dir)
    bad_link = tmp_path / "link.json"
    bad_link.write_text(json.dumps({str(link_dir): "bad/link"}))
    with pytest.raises(bridge.InvalidModelIdentityFile):
        bridge.load_model_identities(str(bad_link))

    dangling = tmp_path / "dangling-link"
    dangling.symlink_to(tmp_path / "nowhere")
    bad_dangling = tmp_path / "dangling.json"
    bad_dangling.write_text(json.dumps({str(dangling): "bad/dangling"}))
    with pytest.raises(bridge.InvalidModelIdentityFile):
        bridge.load_model_identities(str(bad_dangling))

    # Duplicate JSON keys are rejected.
    dup_json = tmp_path / "dup.json"
    dup_json.write_text(
        f'{{"{live_dir}": "live/a", "{live_dir}": "live/b"}}'
    )
    with pytest.raises(bridge.InvalidModelIdentityFile):
        bridge.load_model_identities(str(dup_json))
