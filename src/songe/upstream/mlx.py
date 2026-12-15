import asyncio
import sys
import threading
import time
from urllib.parse import urlparse

import httpx

from .protection import load_seconds


class MLX:
    """Owned subprocess only. A watchdog restarts it after unexpected death."""

    name = "mlx"
    serves = ("mlx-adapter",)
    _STDERR_TAIL_BYTES = 4096
    # Defaults for objects built without __init__ (tests use __new__):
    # close() must never crash on a missing drain task.
    _stderr_task = None
    _stderr_chunks = bytearray()

    def __init__(self, config, root):
        self.config, self.root = config, root
        self.process = None
        self.stopping = False
        self.watchdog = None
        self.version = None
        self.url = config.upstream_url
        self.guard_task = None
        self.finished = threading.Event()
        self.routes = {}
        self._stderr_chunks = bytearray()
        self._stderr_task = None

    def discover(self):
        from ..models.discovery import mlx

        return mlx(self.url)

    async def loaded_bytes(self):
        from ..memory import process_tree_bytes
        from ..platform import current

        platform = current()
        return (
            process_tree_bytes(platform, self.process.pid)
            if self.process and hasattr(platform, "process_bytes")
            else 0
        )

    async def park(self, on_snapshot=None):
        parked = [self.version] if self.version else []
        if on_snapshot:
            on_snapshot(parked)
        await self.close()
        return parked

    async def restore(self, parked, managed):
        for version in parked:
            if version["identifier"] not in managed:
                await self.load(version)

    async def ensure(self, version):
        await self.load(version)

    async def start(self, model=None):
        from ..memory import guard, owned_command, process_options
        from ..platform import current
        from .protection import admit, weight_bytes
        from .supervisor import provision_endpoint

        provision_endpoint(self.config)
        self.url = self.config.upstream_url
        platform = current()
        baseline = await asyncio.to_thread(
            admit, platform, weight_bytes(model or self.config.model)
        )
        self.stopping = False
        self.finished = threading.Event()
        port = urlparse(self.config.upstream_url).port or 1235
        command = self.config.server_command or [
            sys.executable, "-m", "mlx_lm", "server"
        ]

        self._stderr_chunks = bytearray()
        self._stderr_task = None
        self.process = await asyncio.create_subprocess_exec(
            *owned_command(
                [
                    *command,
                    "--model",
                    model or self.config.model,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ]
            ),
            **process_options(),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        stderr = getattr(self.process, "stderr", None)
        if stderr is not None:
            self._stderr_task = asyncio.create_task(
                self._drain_stderr(stderr, self._stderr_chunks)
            )

        self.guard_task = asyncio.create_task(
            asyncio.to_thread(
                guard, self.process, platform, stop=self.finished, baseline=baseline
            )
        )

    @classmethod
    async def _drain_stderr(cls, stream, buf):
        limit = cls._STDERR_TAIL_BYTES
        while True:
            try:
                chunk = await stream.read(4096)
            except asyncio.CancelledError:
                raise
            except Exception:
                # Keep draining: stopping here would let the pipe fill and
                # block the child on its next stderr write. Discard nothing
                # already buffered; just try reading again.
                await asyncio.sleep(0.01)
                continue
            if not chunk:
                break
            try:
                buf.extend(chunk)
                if len(buf) > limit:
                    del buf[:-limit]
            except Exception:
                # A bad chunk must not stop the drain either.
                continue

    async def _read_stderr_tail(self):
        task = getattr(self, "_stderr_task", None)
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), 1.0)
            except (TimeoutError, asyncio.CancelledError, Exception):
                pass
        chunks = getattr(self, "_stderr_chunks", bytearray())
        return bytes(chunks).decode("utf-8", errors="replace").strip()

    async def _child_exit_error(self, message):
        process = getattr(self, "process", None)
        code = process.returncode if process is not None else None
        tail = await self._read_stderr_tail()
        prefix = f"{message} (code {code})" if code is not None else message
        if tail:
            return f"{prefix}: {tail}"
        return prefix

    async def supervise(self):
        from ..memory import MemoryPressure

        while not self.stopping:
            await self.process.wait()
            if not self.stopping:
                self.finished.set()
                if self.guard_task:
                    await self.guard_task
                while not self.stopping:
                    await asyncio.sleep(self.config.guard_max_interval)
                    try:
                        await self.start(
                            self.version["artifact"] if self.version else None
                        )
                        break
                    except (MemoryPressure, OSError):
                        continue

    async def load(self, version):
        from ..platform import current
        from .protection import admit, weight_bytes
        from .reuse import served_base

        # The route stays while the server is asked again: a request that
        # arrives meanwhile must not fall back to the owned port (502).
        if getattr(self.config, "server_source_url", "") or self.process is None:
            binding = await served_base(
                self.config, version, transport=getattr(self, "transport", None)
            )
            if binding:
                self.routes[version["identifier"]] = binding
                return
        self.routes.pop(version["identifier"], None)
        if self.version == version and self.process and self.process.returncode is None:
            return

        # mlx-lm caches model/adapter pairs. Release our previous cache before
        # warming another binding, rather than retaining whole model copies.
        # A child that already exited is released too, so it is started again.
        if (self.version and self.version != version) or (
            self.process and self.process.returncode is not None
        ):
            await self.close()
        try:
            await asyncio.to_thread(
                admit, current(), weight_bytes(version["artifact"])
            )
            if self.process is None:
                await self.start(version["artifact"])
            await self.warm(version)
        except BaseException:
            # Whatever failed, nothing owned is left half-loaded: the next
            # load (e.g. restoring the previous version) starts from scratch.
            await self.close()
            raise

    async def warm(self, version):
        from .supervisor import owns_endpoint

        deadline = time.monotonic() + load_seconds(self.config)
        # Warm the explicit (base path, unique adapter path) cache key before
        # committing the pointer. Even the unadapted request sends adapters=null.
        async with httpx.AsyncClient(trust_env=False, timeout=120) as client:
            while time.monotonic() < deadline:
                if self.process.returncode is not None:
                    raise RuntimeError(
                        await self._child_exit_error(
                            "MLX child exited before readiness; serving pointer was preserved"
                        )
                    )
                if not await asyncio.to_thread(
                    owns_endpoint, self.config, self.process
                ):
                    await asyncio.sleep(self.config.guard_min_interval)
                    continue
                try:
                    response = await client.post(
                        self.config.upstream_url + "/chat/completions",
                        json={
                            "model": version["artifact"],
                            "adapters": version.get("adapter"),
                            "messages": [{"role": "user", "content": "Hello"}],
                            "max_tokens": 1,
                        },
                    )
                    if response.is_error:
                        detail = ""
                        try:
                            payload = response.json()
                        except ValueError:
                            payload = None
                        if isinstance(payload, dict):
                            raw_detail = payload.get("detail")
                            if raw_detail is None and isinstance(payload.get("error"), dict):
                                raw_detail = payload["error"].get("message")
                            if raw_detail is not None:
                                detail = str(raw_detail)
                        if not detail:
                            detail = response.text.strip()
                        detail = " ".join(detail.split())[:300]
                        try:
                            response.raise_for_status()
                        except httpx.HTTPStatusError as exc:
                            if detail:
                                raise httpx.HTTPStatusError(
                                    f"{exc} — {detail}",
                                    request=exc.request,
                                    response=exc.response,
                                ) from None
                            raise
                    if self.process.returncode is not None:
                        raise RuntimeError(
                            await self._child_exit_error(
                                "MLX child exited during warmup"
                            )
                        )
                    self.version = dict(version)
                    if self.watchdog is None:
                        self.watchdog = asyncio.create_task(self.supervise())
                    return
                except httpx.ConnectError:
                    await asyncio.sleep(0.5)
            raise RuntimeError("MLX server did not become ready")

    def request_model(self, version):
        return self.routes.get(version["identifier"], {}).get(
            "model", version["artifact"]
        )

    def request_url(self, version):
        return self.routes.get(version["identifier"], {}).get("url", self.url)

    async def unload(self, version):
        if version["identifier"] in self.routes:
            return
        if self.version and self.version["identifier"] == version["identifier"]:
            await self.close()

    async def close(self):
        from ..memory import kill, terminate

        self.stopping = True
        if self.watchdog:
            self.watchdog.cancel()
            await asyncio.gather(self.watchdog, return_exceptions=True)
        if self.process and self.process.returncode is None:
            terminate(self.process)
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except TimeoutError:
                kill(self.process)
                await self.process.wait()

        self.finished.set()
        if self.guard_task:
            await self.guard_task
            self.guard_task = None
        stderr_task = getattr(self, "_stderr_task", None)
        if stderr_task:
            if not stderr_task.done():
                stderr_task.cancel()
            await asyncio.gather(stderr_task, return_exceptions=True)
            self._stderr_task = None
        # Nothing owned is running now; keeping the handles would make a later
        # load believe a child is still up and skip starting one.
        self.process, self.watchdog, self.version = None, None, None
