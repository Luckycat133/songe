from __future__ import annotations

import faulthandler
import io
import signal
import types
from pathlib import Path

import pytest

from songe import agents, cli, proxy, schedule, telemetry, upstream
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
    import uvicorn

    class DummyScheduler:
        def __init__(self, config, store, up) -> None:
            self.shutdown = lambda: None

    class DummyServer:
        def __init__(self, config) -> None:
            self.config = config
            self.should_exit = False

        def run(self) -> None:
            ran.append(True)

    monkeypatch.setattr(agents, "migrate", lambda config, root: None)
    monkeypatch.setattr(proxy, "create_app", lambda config, store, scheduler=None: object())
    monkeypatch.setattr(schedule, "ModelScheduler", DummyScheduler)
    monkeypatch.setattr(telemetry, "configure", lambda root: None)
    monkeypatch.setattr(upstream, "create", lambda config, root: object())
    monkeypatch.setattr(uvicorn, "Config", lambda *args, **kwargs: object())
    monkeypatch.setattr(uvicorn, "Server", DummyServer)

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


def _ensure_sigusr2(monkeypatch: pytest.MonkeyPatch) -> int:
    if hasattr(signal, "SIGUSR2"):
        return signal.SIGUSR2
    monkeypatch.setattr(signal, "SIGUSR2", 31, raising=False)
    return 31


def test_serve_skips_sigusr2_when_stacks_file_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[bool] = []
    _install_serve_mocks(tmp_path, monkeypatch, ran)
    _ensure_sigusr2(monkeypatch)

    real_open = open

    def fake_open(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).name == "stacks.txt":
            raise PermissionError("permission denied")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)

    rc = cli.main(["--data-dir", str(tmp_path), "serve"])
    assert rc in (0, None)
    assert ran == [True]


def test_serve_closes_stacks_file_and_unregisters_sigusr2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[bool] = []
    _install_serve_mocks(tmp_path, monkeypatch, ran)
    sigusr2 = _ensure_sigusr2(monkeypatch)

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

    monkeypatch.setattr(
        faulthandler,
        "register",
        lambda sig, file=None, all_threads=True: registered.append((sig, file, all_threads)),
        raising=False,
    )
    monkeypatch.setattr(
        faulthandler,
        "unregister",
        lambda sig: unregistered.append(sig),
        raising=False,
    )

    real_open = open

    def fake_open(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).name == "stacks.txt":
            return stream
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)

    rc = cli.main(["--data-dir", str(tmp_path), "serve"])
    assert rc in (0, None)
    assert ran == [True]
    assert len(registered) == 1
    assert registered[0][0] == sigusr2
    assert unregistered == [sigusr2]
    assert stream.closed_flag is True
