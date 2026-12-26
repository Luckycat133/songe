from __future__ import annotations

import io
import signal
import sys
import types
from pathlib import Path

import pytest

from songe import cli
from songe.platform.services import TaskScheduler


def test_task_scheduler_write_definition_rejects_unserializable_env_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "songe.xml"
    launcher = target.with_suffix(".py")
    target.write_text("existing-xml", encoding="utf-8")

    scheduler = TaskScheduler(target, activate=False)
    monkeypatch.setattr(scheduler, "check_owner", lambda env: None)
    with pytest.raises(TypeError):
        scheduler.write_definition(["songe", "serve"], {"BAD": object()})

    assert not launcher.exists()
    assert target.read_text(encoding="utf-8") == "existing-xml"


def _install_serve_mocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ran: list[bool]
) -> None:
    agents_mod = types.ModuleType("songe.agents")
    agents_mod.migrate = lambda config, root: None
    proxy_mod = types.ModuleType("songe.proxy")
    proxy_mod.create_app = lambda config, store, scheduler=None: object()
    schedule_mod = types.ModuleType("songe.schedule")

    class DummyScheduler:
        def __init__(self, config, store, upstream) -> None:
            self.shutdown = lambda: None

    schedule_mod.ModelScheduler = DummyScheduler
    telemetry_mod = types.ModuleType("songe.telemetry")
    telemetry_mod.configure = lambda root: None
    upstream_mod = types.ModuleType("songe.upstream")
    upstream_mod.create = lambda config, root: object()

    class DummyServer:
        def __init__(self, config) -> None:
            self.config = config
            self.should_exit = False

        def run(self) -> None:
            ran.append(True)

    uvicorn_mod = types.ModuleType("uvicorn")
    uvicorn_mod.Config = lambda *args, **kwargs: object()
    uvicorn_mod.Server = DummyServer

    monkeypatch.setitem(sys.modules, "songe.agents", agents_mod)
    monkeypatch.setitem(sys.modules, "songe.proxy", proxy_mod)
    monkeypatch.setitem(sys.modules, "songe.schedule", schedule_mod)
    monkeypatch.setitem(sys.modules, "songe.telemetry", telemetry_mod)
    monkeypatch.setitem(sys.modules, "songe.upstream", upstream_mod)
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn_mod)

    monkeypatch.setattr(cli, "acquire_lock", lambda path: None)
    monkeypatch.setattr(
        cli,
        "Config",
        types.SimpleNamespace(
            load=lambda root: types.SimpleNamespace(port=8765, model="m", exposed_models=[])
        ),
    )
    monkeypatch.setattr(cli, "LocalClient", lambda root, config: object())
    monkeypatch.setattr(cli, "Store", lambda root: object())


def test_serve_skips_sigusr2_when_stacks_file_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[bool] = []
    _install_serve_mocks(tmp_path, monkeypatch, ran)

    real_open = open

    def fake_open(path, *args, **kwargs):
        if Path(path).name == "stacks.txt":
            raise PermissionError("permission denied")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(signal, "SIGUSR2", 31, raising=False)

    rc = cli.main(["--data-dir", str(tmp_path), "serve"])
    assert rc in (0, None)
    assert ran == [True]


def test_serve_closes_stacks_file_and_unregisters_sigusr2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[bool] = []
    _install_serve_mocks(tmp_path, monkeypatch, ran)

    class TrackedStream(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.closed_flag = False

        def close(self) -> None:
            self.closed_flag = True
            super().close()

    stream = TrackedStream()
    registered = []
    unregistered = []

    import faulthandler

    monkeypatch.setattr(
        faulthandler,
        "register",
        lambda sig, file=None, all_threads=True: registered.append((sig, file, all_threads)),
    )
    monkeypatch.setattr(
        faulthandler,
        "unregister",
        lambda sig: unregistered.append(sig),
    )

    real_open = open

    def fake_open(path, *args, **kwargs):
        if Path(path).name == "stacks.txt":
            return stream
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(signal, "SIGUSR2", 31, raising=False)

    rc = cli.main(["--data-dir", str(tmp_path), "serve"])
    assert rc in (0, None)
    assert ran == [True]
    assert len(registered) == 1
    assert unregistered == [31]
    assert stream.closed_flag is True
