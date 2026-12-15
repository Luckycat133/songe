"""llama.cpp's own installer puts one binary, `llama`, on PATH: the server is
`llama serve -hf <repo>:<quant>` (Hugging Face's "Use this model" snippets say
the same). Songe must take that command as the user's llama.cpp server."""

from types import SimpleNamespace

import httpx
import psutil
import pytest

import songe.platform as platforms
from songe.config import Config
from songe.platform import Accel, Memory

LLAMA = "/home/me/.local/bin/llama"
USERS = [LLAMA, "serve", "-hf", "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M", "-c", "32768"]


def listening(command, port):
    connection = SimpleNamespace(
        status=psutil.CONN_LISTEN, laddr=SimpleNamespace(ip="127.0.0.1", port=port)
    )
    return SimpleNamespace(
        info={"pid": 1, "exe": command[0], "cmdline": command},
        cmdline=lambda: command,
        net_connections=lambda kind: [connection],
    )


@pytest.mark.parametrize(
    "command,found",
    [
        (USERS, True),
        ([LLAMA, "server", "-m", "/m.gguf"], True),
        (["llama.exe", "serve", "-hf", "a/b"], True),
        (["/usr/bin/llama-server", "-m", "/m.gguf"], True),
        ([LLAMA, "cli", "-hf", "a/b"], False),
        ([LLAMA], False),
    ],
)
def test_llama_serve_is_the_users_llama_cpp_server(monkeypatch, command, found):
    from songe.upstream import supervisor

    monkeypatch.setattr(
        psutil, "process_iter", lambda attrs: iter([listening(command, 9931)])
    )
    config = Config(upstream="llamacpp", upstream_url="http://127.0.0.1:9931/v1")
    assert (supervisor.listening_server(config) is not None) is found


def test_init_keeps_the_llama_serve_command(tmp_path, monkeypatch):
    from songe import agents, cli
    from songe.backends import install
    from songe.models import ModelRef, discovery
    from songe.upstream import supervisor

    base = tmp_path / "Qwen3.8-27B-UD-Q4_K_M.gguf"
    base.write_bytes(b"model")
    root = tmp_path / "data"
    platform = SimpleNamespace(
        name="test",
        accelerators=lambda: [Accel("cpu", "cpu")],
        service=lambda: SimpleNamespace(target=tmp_path / "service"),
    )
    monkeypatch.setattr(platforms, "current", lambda: platform)
    monkeypatch.setattr(
        discovery,
        "llamacpp",
        lambda url: [ModelRef("llamacpp", "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M", "gguf", base, "qwen35")],
    )
    monkeypatch.setattr(install, "plan", lambda *a: [])
    monkeypatch.setattr(install, "conversion_plan", lambda *a: [])
    monkeypatch.setattr(agents, "proposed", lambda *a, **kw: [])
    monkeypatch.setattr(agents, "apply", lambda *a: None)
    monkeypatch.setattr(
        psutil, "process_iter", lambda attrs: iter([listening(USERS, 9931)])
    )
    # llama.cpp's installer: `llama` only, no llama-server.
    monkeypatch.setattr(supervisor.shutil, "which", lambda name: LLAMA if name in ("llama", LLAMA) else None)

    def init(data):
        args = cli.parser().parse_args(
            ["--data-dir", str(data), "init", "--upstream", "llamacpp",
             "--upstream-url", "http://127.0.0.1:9931/v1",
             "--launchd-target", str(tmp_path / f"{data.name}.plist"), "--yes"]
        )
        cli.initialize(args, data)
        return Config.load(data)

    saved = init(root)
    assert saved.server_command == USERS
    assert saved.server_source_url == "http://127.0.0.1:9931/v1"
    # The server is not found (another user's process, say): start `llama serve`.
    monkeypatch.setattr(psutil, "process_iter", lambda attrs: iter([]))
    assert init(tmp_path / "data2").server_command == [LLAMA, "serve"]


async def test_songes_own_llama_serve_loads_its_model_not_the_hf_repo(
    tmp_path, config, monkeypatch
):
    from songe.upstream import protection, supervisor

    monkeypatch.setattr(
        protection,
        "current",
        lambda: SimpleNamespace(
            name="test", memory=lambda: Memory(10**9, 9 * 10**8), accelerators=lambda: []
        ),
    )
    monkeypatch.setattr(supervisor, "current", protection.current)
    monkeypatch.setattr(supervisor, "listening_server", lambda config: None)
    monkeypatch.setattr(supervisor, "guard", lambda *args, **kwargs: None)
    launched = []

    async def spawn(*args, **kwargs):
        launched.append(args)
        return SimpleNamespace(pid=123, returncode=None)

    async def healthy(client, url):
        return httpx.Response(200, request=httpx.Request("GET", url))

    async def stopped():
        pass

    monkeypatch.setattr(supervisor.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(httpx.AsyncClient, "get", healthy)
    config.upstream = "llamacpp"
    config.server_command = USERS
    llama = supervisor.LlamaServer(config, tmp_path)
    monkeypatch.setattr(llama, "stop", stopped)
    await llama.restart({"artifact": "/merged.gguf", "kind": "gguf-full"})
    args = launched[-1]
    start = args.index(LLAMA)
    assert args[start : start + 2] == (LLAMA, "serve")
    assert "-hf" not in args and "unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M" not in args
    assert args[args.index("--model") + 1] == "/merged.gguf"
    assert args[args.index("-c") + 1] == "32768"
    await llama.watcher
