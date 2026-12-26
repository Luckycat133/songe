"""Own a loopback llama-server and register immutable adapter slots on restart."""

import asyncio
import contextlib
import os
import shutil
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..memory import (
    guard,
    kill,
    owned_command,
    process_options,
    process_tree_bytes,
    terminate,
)
from ..platform import current
from .protection import load_seconds

RECENT_NIGHTS = 3


def provision_endpoint(config):
    """Choose a private loopback endpoint; never adopt a discovered process."""
    import socket

    if config.server_owned:
        return
    if not config.server_command and config.upstream != "mlx":
        raise ValueError(
            "A local server invocation is required for a separate Songe endpoint"
        )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    # A racing listener is checked again at launch and is never stopped.
    config.server_source_url = config.upstream_url
    config.upstream_url = f"http://127.0.0.1:{port}/v1"
    config.server_owned = True


def llama_cpp_server(command):
    """llama-server, or llama.cpp's single `llama` binary running `llama serve`
    (alias `server`), which is all its own installer puts on PATH."""
    name = Path(command[0]).name.lower() if command else ""
    return name in {"llama-server", "llama-server.exe"} or (
        name in {"llama", "llama.exe"} and command[1:2] in (["serve"], ["server"])
    )


def llama_cpp_command():
    """How to start llama.cpp's server when the user's command is unknown."""
    if found := shutil.which("llama-server"):
        return [found]
    if found := shutil.which("llama"):
        return [found, "serve"]
    return ["llama-server"]


def listening_server(config):
    """Identify the exact local server process, never a process by name alone."""
    import psutil

    port = urlparse(config.upstream_url).port
    if urlparse(config.upstream_url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        return None
    for process in psutil.process_iter(["pid", "exe", "cmdline"]):
        try:
            command = process.info["cmdline"] or []
            allowed = bool(command) and (
                llama_cpp_server(command)
                if config.upstream == "llamacpp"
                else ("mlx_lm" in command or "mlx_lm.server" in command)
                if config.upstream == "mlx"
                else Path(command[0]).name.lower() in {"vllm", "vllm.exe"}
                or any(
                    token
                    in {
                        "vllm.entrypoints.openai.api_server",
                        "vllm.entrypoints.cli.main",
                    }
                    or Path(token).name.lower() in {"vllm", "vllm.exe"}
                    for token in command[1:]
                )
            )
            if not allowed:
                continue
            if any(
                c.status == psutil.CONN_LISTEN
                and c.laddr.port == port
                and c.laddr.ip in {"127.0.0.1", "::1", "0.0.0.0", "::"}
                for c in process.net_connections("tcp")
            ):
                return process
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            continue
    return None


def owns_endpoint(config, process):
    """Readiness requires a listener inside our child tree, not just HTTP 200."""
    import psutil

    try:
        tree = [psutil.Process(process.pid)]
        tree += tree[0].children(recursive=True)
        port = urlparse(config.upstream_url).port
        return any(
            c.status == psutil.CONN_LISTEN and c.laddr.port == port
            for child in tree
            for c in child.net_connections("tcp")
        )
    except (psutil.AccessDenied, psutil.NoSuchProcess, OSError):
        return False


class LlamaServer:
    def __init__(self, config, root):
        self.config, self.root = config, root
        self.process, self.watcher = None, None
        self.finished = threading.Event()
        self.platform = current()

    def memory_bytes(self):
        pid = self.process.pid if self.process else None
        return (
            process_tree_bytes(self.platform, pid)
            if pid and hasattr(self.platform, "process_bytes")
            else 0
        )

    def waits_for_descendants(self):
        """Whether stopping waits for the server's own children as well as
        the group leader: they can still hold the model's memory after the
        leader has exited."""
        return self.platform.name == "darwin" and self.config.upstream == "llamacpp"

    async def stop(self):
        if self.process is None:
            return
        if self.process.returncode is None:
            import psutil

            process = self.process
            grace = self.config.guard_grace_seconds
            children = []
            if self.waits_for_descendants():
                with contextlib.suppress(psutil.NoSuchProcess):
                    children = psutil.Process(process.pid).children(recursive=True)

            async def released(timeout=None):
                await process.wait()
                # The process-group wrapper can exit before llama-server
                # releases its Metal allocations. Remember the server before
                # termination reparents it and wait for it as well.
                if children:
                    _, alive = await asyncio.to_thread(
                        psutil.wait_procs, children, timeout=timeout
                    )
                    if alive:
                        raise TimeoutError("llama.cpp is still releasing its model")

            terminate(process)
            try:
                await asyncio.wait_for(released(timeout=grace), grace)
            except TimeoutError:
                kill(process)
                # After escalation, the owned server can need longer to
                # release its allocations, but cap the wait so stop() cannot hang.
                escalation_timeout = max(grace * 4, 1.0) if grace else 1.0
                with contextlib.suppress(TimeoutError, asyncio.TimeoutError):
                    await asyncio.wait_for(
                        released(timeout=escalation_timeout), escalation_timeout
                    )
        self.finished.set()
        if self.watcher:
            await self.watcher
        self.process, self.watcher = None, None

    async def restart(self, version):
        await self.stop()
        from .protection import admit, weight_bytes

        baseline = await asyncio.to_thread(
            admit,
            self.platform,
            weight_bytes(version.get("base") or version["artifact"]),
        )
        if await asyncio.to_thread(listening_server, self.config):
            raise RuntimeError(
                "The upstream port belongs to a user process. Stop it or select a separate endpoint before Songe starts its own server"
            )
        command = self.config.server_command or llama_cpp_command()
        # Retain the user's runtime arguments, replacing the binding and LoRA
        # slots that this supervisor owns. No shell or arbitrary code executes.
        argv, index = [command[0]], 1
        # -hf names the user's model by repo; Songe's --model must win.
        options = {
            "-m",
            "--model",
            "-hf",
            "-hfr",
            "--hf-repo",
            "-hff",
            "--hf-file",
            "--alias",
            "-a",
            "--host",
            "--port",
            "--lora",
            "--lora-scaled",
        }
        while index < len(command):
            part = command[index]
            if part in options:
                index += 2
            elif part == "--lora-init-without-apply":
                index += 1
            else:
                argv.append(part)
                index += 1
        argv += [
            "--model",
            str(version.get("base") or version["artifact"]),
            "--alias",
            self.config.base_identifier,
            "--host",
            "127.0.0.1",
            "--port",
            str(urlparse(self.config.upstream_url).port or 8080),
        ]
        paths = {str(Path(a["path"]).resolve()) for a in version.get("adapters", [])}
        from ..artifacts.storage import artifact_roots

        # Recent nights stay registered so serving, candidate and undo switch
        # by scale; an older adapter is registered by restarting on demand,
        # so memory and startup do not grow with every accepted night.
        def night(path):
            try:
                return int(path.parent.name.removeprefix("night-"))
            except ValueError:
                return -1

        recent = sorted(
            (
                p
                for directory in artifact_roots(self.root)
                for p in (directory / "versions").glob("night-*/scale-*-artifact.gguf")
            ),
            key=night,
            reverse=True,
        )
        nights = sorted({night(p) for p in recent}, reverse=True)[:RECENT_NIGHTS]
        paths.update(str(p.resolve()) for p in recent if night(p) in nights)
        if version.get("kind") == "gguf-lora":
            paths.add(str(Path(version["artifact"]).resolve()))
        for path in sorted(paths):
            argv += ["--lora", path]
        if paths:
            argv += ["--lora-init-without-apply"]
        self.process = await asyncio.create_subprocess_exec(
            *owned_command(argv),
            **process_options(),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self.finished = threading.Event()
        self.watcher = asyncio.create_task(
            asyncio.to_thread(
                guard,
                self.process,
                self.platform,
                stop=self.finished,
                baseline=baseline,
            )
        )
        deadline = time.monotonic() + load_seconds(self.config)
        async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
            while time.monotonic() < deadline and self.process.returncode is None:
                try:
                    response = await client.get(
                        self.config.upstream_url.removesuffix("/v1") + "/health"
                    )
                    if response.is_success:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(self.config.guard_min_interval)
        await self.stop()
        raise RuntimeError(
            "llama.cpp did not become ready; serving pointer was preserved"
        )

    async def close(self):
        with contextlib.suppress(ProcessLookupError):
            await self.stop()


class VLLMServer(LlamaServer):
    """Enable local LoRA updates on Songe's own vLLM server."""

    def waits_for_descendants(self):
        # The wrapper waits only for `vllm serve`; the GPU is held by its
        # EngineCore child, which can outlive it while it tears down. Admitting
        # the next start (or a Dream) before it is gone reads the card as full
        # (live, A100: "VRAM available 15.67 GB of 80 GB" restarting serving).
        return True

    async def restart(self, version):
        await self.stop()
        from .protection import admit, weight_bytes

        baseline = await asyncio.to_thread(
            admit, self.platform, weight_bytes(self.config.model)
        )
        if await asyncio.to_thread(listening_server, self.config):
            raise RuntimeError(
                "The upstream port belongs to a user process; Songe will wait for a separate endpoint"
            )
        argv = list(self.config.server_command)
        if not argv:
            raise RuntimeError(
                "No local vLLM server invocation was discovered; rerun songe init"
            )
        # Preserve the user's base and runtime controls; force control endpoints
        # onto loopback before enabling the runtime LoRA management API.
        for option, value in (
            ("--host", "127.0.0.1"),
            ("--port", str(urlparse(self.config.upstream_url).port or 8000)),
        ):
            if option in argv:
                argv[argv.index(option) + 1] = value
            else:
                argv += [option, value]
        if "--enable-lora" not in argv:
            argv.append("--enable-lora")
        env = os.environ | {"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"}
        self.process = await asyncio.create_subprocess_exec(
            *owned_command(argv),
            env=env,
            **process_options(),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        self.finished = threading.Event()
        self.watcher = asyncio.create_task(
            asyncio.to_thread(
                guard,
                self.process,
                self.platform,
                stop=self.finished,
                baseline=baseline,
            )
        )
        deadline = time.monotonic() + load_seconds(self.config)
        async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
            while time.monotonic() < deadline and self.process.returncode is None:
                try:
                    response = await client.get(self.config.upstream_url + "/models")
                    if response.is_success:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(self.config.guard_min_interval)
        await self.stop()
        raise RuntimeError("vLLM did not become ready; serving pointer was preserved")
