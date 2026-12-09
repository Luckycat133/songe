import asyncio
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .protection import load_seconds


def _local_artifact(path):
    if not isinstance(path, (str, Path)) or not str(path) or not Path(path).is_absolute():
        raise ValueError("Native MLX requires a nonempty absolute local artifact path")
    return str(path)


class MLX:
    """Owned subprocess only. A watchdog restarts it after unexpected death."""

    name = "mlx"
    serves = ("mlx-adapter",)
    _STDERR_TAIL_BYTES = 4096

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
        process = self.process
        native = (process_tree_bytes(platform, process.pid)
                  if process and hasattr(platform, "process_bytes") else 0)
        dual = getattr(self, "dual_engine", None)
        if dual is None or getattr(dual, "native", None) is not self:
            return native  # Preserve standalone native accounting.
        try:
            extra = await dual.splash_loaded_bytes(platform, native_pid=process.pid if process else None)
        except Exception:
            extra = 0
        if (self.process is not process or getattr(self, "dual_engine", None) is not dual
                or process is not None and process.returncode is not None):
            return 0  # A transition invalidated this estimate; actual admission will remeasure.
        return native + (extra if type(extra) is int and extra >= 0 else 0)

    async def park(self, on_snapshot=None):
        parked = [self.version] if self.version else []
        if on_snapshot:
            on_snapshot(parked)
        await self.close()
        self.process, self.watchdog = None, None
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

        selected_model = _local_artifact(model or self.config.model)
        if getattr(self, "dual_engine", None):
            await self.dual_engine.before_native()
        provision_endpoint(self.config)
        self.url = self.config.upstream_url
        platform = current()
        required = await asyncio.wait_for(asyncio.to_thread(weight_bytes, selected_model), self.config.upstream_timeout)
        baseline = await asyncio.to_thread(admit, platform, required)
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
        try:
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > limit:
                    del buf[:-limit]
        except (asyncio.CancelledError, Exception):
            pass

    async def _read_stderr_tail(self):
        task = self._stderr_task
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), 1.0)
            except (TimeoutError, asyncio.CancelledError, Exception):
                pass
        return self._stderr_chunks.decode("utf-8", errors="replace").strip()

    async def _child_exit_error(self, message):
        code = self.process.returncode if self.process is not None else None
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
                    # close() still owns the guard thread after cancellation.
                    await asyncio.shield(self.guard_task)
                while not self.stopping:
                    await asyncio.sleep(self.config.guard_max_interval)
                    try:
                        # A prior cleanup failure must not let load() mistake
                        # its still-running partial child for a ready binding.
                        if self.process is not None and self.process.returncode is None:
                            await self.close()
                            self.process = None
                        # Restore the full binding, including adapter warmup.
                        await self.load(dict(self.version))
                        if self.process is None:
                            # A verified external base binding is never ours to
                            # supervise or restart.
                            return
                        break
                    except Exception:
                        # load() cleaned the partial child. Retry the preserved
                        # pointer; asyncio cancellation still propagates.
                        continue

    async def _after_owned_release(self, operation, deadline):
        """Retry only transient capacity telemetry after closing our own child.

        Both admission calls keep their original thresholds. One shared short
        deadline covers the outer check and start()'s independent baseline.
        """
        from ..memory import MemoryPressure

        while True:
            try:
                return await operation()
            except MemoryPressure as error:
                now = time.monotonic()
                if (
                    deadline is None
                    or now >= deadline
                    or self.process is not None
                    or error.memory.pressure not in {"normal", "warn"}
                    or error.reason.get("rule") not in {"admission_prediction", "admission_margin"}
                ):
                    raise
                await asyncio.sleep(min(self.config.guard_min_interval, deadline - now))

    async def load(self, version):
        from ..platform import current
        from .protection import admit, weight_bytes
        from .reuse import served_base

        _local_artifact(version.get("artifact"))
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

        previous = dict(self.version) if self.version else None
        restore_previous = self.process is not None and previous is not None and previous != version
        # This process handle is created only by start()/owned_command().
        # Free its model/cache before sampling a fresh admission baseline. An
        # external route above is never signalled or counted as reclaimable.
        reclaim_deadline = None
        if self.process is not None:
            reclaimable = 0
            if (
                self.process.returncode is None
                and current().name == "darwin"
                and self.config.server_owned
            ):
                try:
                    reclaimable = await self.loaded_bytes()
                except Exception:
                    pass  # Unreadable ownership telemetry never authorizes a retry.
            await self.close()
            self.process = None
            if self.watchdog is not asyncio.current_task():
                self.watchdog = None
            if reclaimable > 0:
                reclaim_deadline = time.monotonic() + self.config.guard_grace_seconds
        try:
            async def admit_version():
                required = await asyncio.wait_for(
                    asyncio.to_thread(weight_bytes, version["artifact"]), self.config.upstream_timeout)
                return await asyncio.to_thread(admit, current(), required)
            await self._after_owned_release(admit_version, reclaim_deadline)
            if self.process is None:
                await self._after_owned_release(
                    lambda: self.start(version["artifact"]), reclaim_deadline
                )
            from .supervisor import owns_endpoint

            deadline = time.monotonic() + await asyncio.wait_for(
                asyncio.to_thread(load_seconds, self.config, version["artifact"]), self.config.upstream_timeout)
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
                        if response.status_code == 503:
                            try:
                                payload = response.json()
                            except ValueError:
                                payload = None
                            detail = payload.get("detail") if isinstance(payload, dict) else None
                            if isinstance(detail, dict) and detail.get("code") == "model_loading":
                                await asyncio.sleep(self.config.guard_min_interval)
                                continue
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

        except asyncio.CancelledError:
            # A cancelled load must not leave its partial model behind or start
            # another model against the foreground request that cancelled it.
            if self.process is not None:
                await self.close()
                self.process = None
                if self.watchdog is not asyncio.current_task():
                    self.watchdog = None
            raise
        except Exception as error:
            cleaned = True
            if self.process is not None:
                try:
                    await self.close()
                    self.process = None
                    if self.watchdog is not asyncio.current_task():
                        self.watchdog = None
                except Exception as cleanup_error:
                    cleaned = False
                    error.add_note("MLX partial-model cleanup failed: " + str(cleanup_error))
            # version is committed only after successful warmup. Restore the
            # prior owned binding once, without swallowing the requested load's
            # original error. A failed rollback retains that pointer for retry.
            if restore_previous and cleaned:
                try:
                    await self.load(previous)
                except Exception as restore_error:
                    error.add_note("MLX rollback failed; previous serving pointer retained: " + str(restore_error))
            raise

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
            self.process, self.watchdog, self.version = None, None, None

    async def close(self):
        from ..memory import kill, terminate

        # Recovery may close its own dead/partial child. External close must
        # still cancel the watchdog, including during replacement warmup.
        if self.watchdog is not asyncio.current_task():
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
        if self._stderr_task:
            if not self._stderr_task.done():
                self._stderr_task.cancel()
            await asyncio.gather(self._stderr_task, return_exceptions=True)
            self._stderr_task = None
