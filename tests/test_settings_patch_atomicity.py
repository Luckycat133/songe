import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

from starlette.requests import Request

from songe.api import api_routes


@dataclass
class DummyConfig:
    model: str = "songe/default"
    upstream: str = "httphttp://127.0.0.1:8080"
    idle_default_seconds: float = 60.0
    replace_loaded_model: bool = False

    def validate(self):
        if not self.model or not self.upstream:
            raise ValueError("invalid config")

    def save(self, root):
        return None


class DummyStore:
    def __init__(self, root: Path, *, version=None, nights=None, deep_auto_start=False):
        self.root = root
        self._version = version
        self._nights = nights or []
        self._data = {
            "deep_auto_start": deep_auto_start,
            "interface_settings": {},
        }
        self.set_calls = []
        self.invalidate_calls = 0

    def get(self, key, default=None):
        return self._data.get(key, default)

    def set(self, key, value):
        self._data[key] = value
        self.set_calls.append((key, value))

    def version(self):
        return self._version

    def nights(self):
        return list(self._nights)

    def invalidate_pending(self):
        self.invalidate_calls += 1


def _make_patch_request(payload: dict) -> Request:
    body = json.dumps(payload).encode("utf-8")
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "method": "PATCH",
        "path": "/api/settings",
        "headers": [(b"content-type", b"application/json")],
    }
    return Request(scope, receive)


def _get_patch_handler(config, store, scheduler=None):
    route_list = api_routes(config, store, scheduler)
    for route in route_list:
        if getattr(route, "path", None) == "/api/settings" and "PATCH" in getattr(
            route, "methods", set()
        ):
            return route.endpoint
    raise AssertionError("PATCH /api/settings route not found")


def test_patch_validation_error_does_not_persist_deep_auto_start(tmp_path):
    config = DummyConfig(idle_default_seconds=60.0)
    store = DummyStore(tmp_path, deep_auto_start=False)
    handler = _get_patch_handler(config, store)

    with patch("songe.api.guard", return_value=None):
        resp = asyncio.run(
            handler(
                _make_patch_request(
                    {"deep_auto_start": True, "schedule_default_seconds": "bad"}
                )
            )
        )

    assert resp.status_code == 400
    assert store.get("deep_auto_start") is False
    assert config.idle_default_seconds == 60.0
    assert ("deep_auto_start", True) not in store.set_calls


def test_patch_conflict_does_not_persist_deep_auto_start(tmp_path):
    config = DummyConfig(model="songe/default")
    store = DummyStore(tmp_path, version="v1", deep_auto_start=False)
    scheduler = MagicMock()
    handler = _get_patch_handler(config, store, scheduler=scheduler)

    with patch("songe.api.guard", return_value=None):
        resp = asyncio.run(
            handler(
                _make_patch_request({"deep_auto_start": True, "model": "other-model"})
            )
        )

    assert resp.status_code == 409
    assert store.get("deep_auto_start") is False
    assert config.model == "songe/default"
    assert ("deep_auto_start", True) not in store.set_calls


def test_patch_save_oserror_rolls_back_all_fields(tmp_path):
    config = DummyConfig(idle_default_seconds=60.0)
    store = DummyStore(tmp_path, deep_auto_start=False)
    handler = _get_patch_handler(config, store)

    with (
        patch("songe.api.guard", return_value=None),
        patch.object(DummyConfig, "save", side_effect=OSError("disk full")),
    ):
        resp = asyncio.run(
            handler(
                _make_patch_request(
                    {"deep_auto_start": True, "schedule_default_seconds": 120}
                )
            )
        )

    assert resp.status_code == 409
    assert store.get("deep_auto_start") is False
    assert config.idle_default_seconds == 60.0
    assert store.invalidate_calls == 0


def test_patch_validation_error_skips_cloud_update(tmp_path):
    config = DummyConfig(idle_default_seconds=60.0)
    store = DummyStore(tmp_path, deep_auto_start=False)
    handler = _get_patch_handler(config, store)

    cloud_update_mock = MagicMock()
    with (
        patch("songe.api.guard", return_value=None),
        patch("songe.cloud.update", cloud_update_mock),
    ):
        resp = asyncio.run(
            handler(
                _make_patch_request(
                    {"cloud": {"provider": "openai"}, "schedule_default_seconds": -1}
                )
            )
        )

    assert resp.status_code == 400
    cloud_update_mock.assert_not_called()


def test_patch_valid_combined_persists_both(tmp_path):
    config = DummyConfig(idle_default_seconds=60.0)
    store = DummyStore(tmp_path, deep_auto_start=False)
    handler = _get_patch_handler(config, store)

    with (
        patch("songe.api.guard", return_value=None),
        patch("songe.cloud.summary", return_value={"enabled": False}),
    ):
        resp = asyncio.run(
            handler(
                _make_patch_request(
                    {"deep_auto_start": True, "schedule_default_seconds": 120}
                )
            )
        )

    assert resp.status_code == 200
    assert store.get("deep_auto_start") is True
    assert config.idle_default_seconds == 120
    assert store.get("interface_settings") == {}
