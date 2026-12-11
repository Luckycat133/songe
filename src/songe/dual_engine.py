"""Private owned Splash for chat; Songe's existing MLX lifecycle for learning.

Disabled unless an explicit private manifest is configured. Never adopts,
releases, or signals an externally discovered model server.
"""
import asyncio
import contextvars
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import sys
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlparse

import httpx

from .gpu_lease import GPULease


class DualEngineBusy(RuntimeError):
    pass


# Normal SIGTERM may include Splash's 5s shutdown drain, up to 6s persistent
# cache flush and descendant TERM/KILL cleanup. This is a stop-only allowance,
# not a request timeout and not a change to the memory-pressure guard.
PERSISTENT_STOP_GRACE_SECONDS = 45.0


def _json(path):
    path = Path(path)
    if not path.is_absolute() or path.is_symlink():
        raise ValueError("Dual-engine metadata must be an absolute non-symlink file")
    info = path.stat()
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
            or stat.S_IMODE(info.st_mode) & 0o077 or info.st_size > 1024 * 1024):
        raise ValueError("Dual-engine metadata must be a private owned file below 1 MiB")
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate dual-engine metadata key")
            result[key] = value
        return result
    value = json.loads(path.read_text(), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("Dual-engine metadata must be an object")
    return value


def _directory(value):
    if not isinstance(value, str) or not Path(value).is_absolute():
        raise ValueError("Model artifacts must be absolute real directories")
    path = Path(value).resolve(strict=True)
    if str(path) != value or not path.is_dir():
        raise ValueError("Model artifacts must be canonical real directories")
    return str(path)


def _identifier(value):
    if (not isinstance(value, str) or not value or value != value.strip()
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError("Invalid dual-engine model identity")
    return value


def _base_burst(value):
    """An explicit local Qwen4 base pack; never an accepted adapter/export."""
    if not isinstance(value, dict):
        raise ValueError("base_burst must be an explicit local runtime binding")
    result = {}
    for key in ("python", "server", "engine"):
        path = value.get(key)
        if not isinstance(path, str) or not Path(path).is_absolute() or not Path(path).is_file():
            raise ValueError(f"base_burst {key} must be an installed absolute file")
        if key != "server" and not os.access(path, os.X_OK):
            raise ValueError(f"base_burst {key} must be executable")
        result[key] = path  # Keep the venv interpreter path, not its symlink target.
    result["pack"] = _directory(value.get("pack"))
    context = value.get("context")
    if type(context) is not int or not 1024 <= context <= 1048576:
        raise ValueError("base_burst requires an explicit supported context")
    result["context"] = context
    manifest = Path(result["pack"]) / "manifest.json"
    if manifest.stat().st_size > 1024 * 1024:
        raise ValueError("base_burst pack manifest exceeds its metadata limit")
    data = manifest.read_bytes()
    expected = value.get("manifest_sha256")
    if not isinstance(expected, str) or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("base_burst pack manifest changed")
    pack = json.loads(data)
    if (not isinstance(pack, dict) or pack.get("format") != "opus-pack-v0"
            or not isinstance(pack.get("source"), dict)
            or pack["source"].get("repo") != "Qwen/Qwen4-35B-A3B"):
        raise ValueError("base_burst requires the explicit Qwen4 base pack")
    result["manifest_sha256"] = expected
    identity = hashlib.sha256(json.dumps(result, sort_keys=True).encode())
    for key in ("server", "engine"):
        identity.update(Path(result[key]).read_bytes())
    result["identity"] = "burst:" + identity.hexdigest()
    return result


def serving_binding(selected, *, allow_burst=True):
    """Opt in only after the existing Store/base/accepted-export selection."""
    if selected is not None and allow_burst and selected.get("learned") is False:
        if selected.get("base_burst_error"):
            raise ValueError("Qwen4 Burst is unavailable: " + selected["base_burst_error"])
        if selected.get("base_burst"):
            current = _base_burst(selected["base_burst"])
            if current["identity"] != selected["base_burst"]["identity"]:
                raise ValueError("Qwen4 Burst runtime changed; reload its binding before serving")
            return {**selected, "engine": "burst", "persistent_cache": False,
                    "splash_revision": selected["base_burst"]["identity"]}
    return selected


def read_bindings(filename, native_url):
    document = _json(filename)
    if document.get("schema") != 1 or not isinstance(document.get("bindings"), dict):
        raise ValueError("Unsupported dual-engine binding manifest")
    binary = document.get("splash_binary")
    if not isinstance(binary, str) or not Path(binary).is_absolute() or not Path(binary).is_file():
        raise ValueError("An explicit installed Splash executable is required")
    lock = document.get("gpu_lock_file")
    if not isinstance(lock, str) or not Path(lock).is_absolute():
        raise ValueError("An absolute GPU lease file is required")
    native_port = urlparse(native_url).port
    ports, result = set(), {}
    for raw, row in document["bindings"].items():
        _identifier(raw)
        if not isinstance(row, dict):
            raise ValueError("Invalid Splash binding")
        port = row.get("port")
        if type(port) is not int or not 1024 <= port <= 65535 or port == native_port or port in ports:
            raise ValueError("Splash requires a distinct private loopback port per binding")
        ports.add(port)
        try:
            artifact = _directory(row.get("artifact"))
            draft = _directory(row.get("draft"))
        except FileNotFoundError:
            # Skip bindings whose external model volume is temporarily offline.
            continue
        model = _identifier(row.get("model", raw))
        fused = row.get("fused_manifest")
        if fused is not None and (not isinstance(fused, str) or not Path(fused).is_absolute()):
            raise ValueError("Fused manifest path must be absolute")
        fusion = row.get("fusion", {})
        if not isinstance(fusion, dict) or type(fusion.get("enabled", False)) is not bool:
            raise ValueError("Invalid per-model fusion profile")
        if fusion.get("enabled"):
            if (type(fusion.get("memory_limit_bytes")) is not int or fusion["memory_limit_bytes"] <= 0
                    or fusion.get("dtype", "native") not in {"native", "fp16"}):
                raise ValueError("Fusion requires a positive memory limit and a supported production dtype")
            for key in ("worker", "python"):
                if not isinstance(fusion.get(key), str) or not Path(fusion[key]).is_absolute() or not Path(fusion[key]).is_file():
                    raise ValueError("Fusion worker/python must be explicit installed files")
        persistent_cache = row.get("persistent_cache", False)
        if type(persistent_cache) is not bool:
            raise ValueError("persistent_cache must be a boolean")
        result[raw] = {"model": model, "artifact": artifact, "draft": draft,
                       "port": port, "fused_manifest": fused, "fusion": dict(fusion),
                       "persistent_cache": persistent_cache}
        if "base_burst" in row:
            try:
                result[raw]["base_burst"] = _base_burst(row["base_burst"])
            except (OSError, ValueError) as error:
                # An optional local runtime cannot prevent other models or
                # accepted learned versions from serving/learning normally.
                result[raw]["base_burst_error"] = str(error)
    return binary, lock, result


def _file_hashes(root, hashes):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Fused artifact requires complete file hashes")
    for relative, expected in hashes.items():
        if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Invalid fused artifact file path")
        path = Path(root) / relative
        if (path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(Path(root).resolve())
                or any(parent.is_symlink() for parent in path.parents if parent != Path(root).parent)):
            raise ValueError("Fused artifact files must be owned immutable regular files")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError("Invalid fused artifact SHA256")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Fused artifact hash does not match its accepted manifest")
    actual = {str(p.relative_to(root)) for p in Path(root).rglob("*") if p.is_file()}
    if actual != set(hashes):
        raise ValueError("Fused artifact file set differs from its accepted manifest")


def learned_version(version):
    if not version:
        return False
    if version.get("adapter") or version.get("training_adapter"):
        return True
    identifier, night = version.get("id", ""), version.get("night")
    # ensure_base uses mlx-fused as a storage format even for original weights.
    # A real fused learned candidate still needs the accepted gate below.
    return bool(version.get("kind") == "mlx-fused" and type(night) is int and night > 0
                and identifier != "base" and not identifier.startswith("base-"))


def select_artifact(raw, binding, version, learner, model_path, verify=_file_hashes):
    """Missing accepted fused export keeps learned answers on native MLX."""
    if not learned_version(version):
        def matches(v):
            return not learned_version(v) and Path(v["artifact"]).resolve() == Path(binding["artifact"])
        base = version if version and matches(version) else next(
            (v for v in learner.versions() if matches(v)), None)
        if base is None:
            raise ValueError("Splash base requires its existing Store version metadata")
        return {**binding, "revision": base["id"], "splash_revision": "base", "learned": False}
    filename = binding.get("fused_manifest")
    if not filename or not Path(filename).exists():
        return None  # Current adapter must remain applied through native MLX.
    manifest = _json(filename)
    if (manifest.get("schema") != 1 or manifest.get("status") != "ready"
            or manifest.get("canPublish") is not True or manifest.get("qa_only") is not False
            or manifest.get("runtime_requirements", {}).get("splash_compatible") is not True
            or manifest.get("model_id") != raw or manifest.get("accepted_version_id") != version["id"]):
        return None
    night = next((n for n in learner.nights() if n["id"] == version.get("night") and n["status"] == "accepted"), None)
    gate = (night or {}).get("record") or {}
    candidate = gate.get("candidate") or {}
    if (gate.get("accepted") is not True or candidate.get("id") != version["id"]
            or any(candidate.get(k) != version.get(k) for k in ("base", "adapter", "training_adapter"))
            or any(manifest.get("verification", {}).get(k) is not True for k in ("all_modules", "vision", "delta", "quality"))):
        return None
    expected_adapter = version.get("training_adapter") or version.get("adapter")
    if (_directory(manifest["base"]["path"]) != _directory(model_path)
            or _directory(manifest["adapter"]["path"]) != _directory(expected_adapter)):
        raise ValueError("Fused manifest does not match the accepted model/adapter")
    artifact = _directory(manifest["artifact"]["path"])
    verify(manifest["base"]["path"], manifest["base"]["file_hashes"])
    verify(manifest["adapter"]["path"], manifest["adapter"]["file_hashes"])
    verify(artifact, manifest["artifact"]["file_hashes"])
    if not (Path(artifact) / "config.json").is_file() or not any(Path(artifact).glob("*.safetensors")):
        raise ValueError("Fused artifact is not a complete MLX checkpoint")
    if learner.version() != version:
        raise ValueError("Accepted Store binding changed while verifying fused artifact")
    provenance = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    return {**binding, "artifact": artifact, "revision": version["id"], "splash_revision": provenance, "learned": True}


def artifact_root_matches(root, expected):
    if not isinstance(root, str) or not Path(root).is_absolute():
        return False
    path = Path(root).resolve()
    if path == Path(expected).resolve():
        return True
    metadata = path / "model.json"
    if not metadata.is_file() or metadata.stat().st_size > 1024 * 1024:
        return False
    try:
        record = json.loads(metadata.read_text())
        source = record.get("model")
        return (record.get("target_format") == "mlx" and isinstance(source, str)
                and Path(source).is_absolute() and Path(source).resolve() == Path(expected).resolve())
    except (OSError, ValueError, TypeError):
        return False


class OwnedSplash:
    def __init__(self, config, root, binary, client):
        self.config, self.root, self.binary, self.client = config, Path(root), binary, client
        self.process = None
        self.binding = None
        self.guard_task = None
        self.finished = threading.Event()
        self.birth = None
        self.granted = False
        self.persistent_cache = False
        self.receipt = self.root / "private-splash-owner.json"

    def _same_child(self):
        import psutil
        return self.process is not None and psutil.Process(self.process.pid).create_time() == self.birth

    async def stop(self):
        from .memory import terminate, kill
        owned_identity = (self.process.pid, self.birth) if self.process is not None else None
        if self.process is not None and self.process.returncode is None and not self.granted:
            # The launcher cannot exec Splash before our grant; EOF makes it exit.
            self.process.stdin.close()
            await asyncio.wait_for(self.process.wait(), self.config.guard_grace_seconds + 2)
        if self.process is not None and self.process.returncode is None:
            if not await asyncio.to_thread(self._same_child):
                raise RuntimeError("Owned Splash identity changed; no process was signalled")
            terminate(self.process)
            try:
                grace = (max(self.config.guard_grace_seconds, PERSISTENT_STOP_GRACE_SECONDS)
                         if self.persistent_cache else self.config.guard_grace_seconds)
                await asyncio.wait_for(self.process.wait(), grace)
            except TimeoutError:
                if not await asyncio.to_thread(self._same_child):
                    raise RuntimeError("Owned Splash identity changed while stopping")
                kill(self.process)
                await self.process.wait()
        self.finished.set()
        if self.guard_task:
            # A cancelled caller must not poison the owned guard for the next stop.
            await asyncio.shield(self.guard_task)
            self.guard_task = None
        self.process, self.binding, self.birth = None, None, None
        self.granted = False
        self.persistent_cache = False
        if owned_identity and self.receipt.exists():
            try:
                receipt = _json(self.receipt)
            except (OSError, ValueError):
                receipt = {}  # Preserve metadata whose ownership cannot be proved.
            if (receipt.get("owner_pid") == os.getpid()
                    and (receipt.get("pid"), receipt.get("create_time")) == owned_identity):
                self.receipt.unlink()

    def _command(self, binding):
        if binding.get("engine") == "burst":
            if binding.get("learned") is not False:
                raise ValueError("Burst base cannot serve a learned version")
            burst = binding["base_burst"]
            return [burst["python"], burst["server"], "--engine", burst["engine"],
                    "--pack", burst["pack"], "--model-id", binding["model"],
                    "--port", str(binding["port"]), "--cap", str(burst["context"]),
                    "--idle-unload", "0"]  # Songe owns idle unload and the shared GPU lease.
        persistent = binding.get("persistent_cache", False)
        if type(persistent) is not bool:
            raise ValueError("persistent_cache must be a boolean")
        command = [self.binary, "serve", "--model", binding["model"], "--model-dir", binding["artifact"],
                   "--draft-model", binding["draft"], "--port", str(binding["port"]),
                   "--max-concurrent-requests", "1"]
        if persistent:
            command.append("--persistent-cache")
        if binding.get("learned"):
            command += ["--weights", "original"]
        return command

    async def _ready(self, binding, url):
        if binding.get("engine") != "burst":
            response = await self.client.get(url + "/status", timeout=5)
            response.raise_for_status()
            status = response.json()
            instance = status.get("instance") or {}
            if (status.get("ready") and instance.get("model") == binding["model"]
                    and artifact_root_matches(status.get("memory_plan", {}).get("model", {}).get("model_name"),
                                              binding["artifact"])):
                return instance.get("id")
            return None
        import psutil
        try:
            health = await self.client.get(url + "/health", timeout=5)
            health.raise_for_status()
            health = health.json()
            models = await self.client.get(url + "/v1/models", timeout=5)
            models.raise_for_status()
            models = models.json()
        except ValueError:
            return None
        burst = binding["base_burst"]
        if (not isinstance(health, dict) or not isinstance(models, dict)
                or health.get("state") != "up" or type(health.get("pid")) is not int
                or not isinstance(models.get("data"), list)
                or not any(isinstance(row, dict) and row.get("id") == binding["model"]
                           and row.get("max_model_len") == burst["context"] for row in models["data"])):
            return None
        def attest():
            try:
                engine = next((p for p in psutil.Process(self.process.pid).children(recursive=True)
                               if p.pid == health["pid"]), None)
                if engine is not None and engine.cmdline() == [burst["engine"], burst["pack"], "serve", str(burst["context"])]:
                    return f"{engine.pid}:{engine.create_time()}"
            except psutil.Error:
                pass
            return None
        return await asyncio.to_thread(attest)

    async def ensure(self, binding, *, serving=True):
        from .memory import guard, owned_command, process_options
        from .platform import current
        from .upstream.protection import admit, weight_bytes, load_seconds
        from .upstream.supervisor import owns_endpoint
        from .storage import write_json
        import psutil
        if type(binding.get("persistent_cache", False)) is not bool:
            raise ValueError("persistent_cache must be a boolean")
        if self.binding == binding and self.process is not None and self.process.returncode is None:
            return
        await self.stop()
        # A listener from a different owner is never reused or stopped.
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", binding["port"]))
        platform = current()
        # Match upstream.protection: a load the user's own foreground chat
        # request needs is never refused with 502 MemoryPressure or cancelled
        # midway by a background memory guard (macOS reclaims purgeable/inactive
        # cache lazily as Splash maps weights).
        baseline = None
        load_artifact = binding["base_burst"]["pack"] if binding.get("engine") == "burst" else binding["artifact"]
        if not serving:
            required = await asyncio.to_thread(lambda: weight_bytes(load_artifact)
                + (0 if binding.get("engine") == "burst" else weight_bytes(binding["draft"])))
            baseline = await asyncio.to_thread(admit, platform, required)
        command = self._command(binding)
        self.finished = threading.Event()
        # A pre-exec handshake closes the spawn→identity cancellation gap.
        # No Splash process/GPU allocation can happen until a validated grant.
        load_budget = await asyncio.wait_for(
            asyncio.to_thread(load_seconds, self.config, load_artifact), self.config.upstream_timeout)
        self.granted = False
        self.persistent_cache = binding.get("persistent_cache", False)
        extra = {}
        if binding.get("engine") == "burst":
            # Do not inherit unrelated tuning or let the inner supervisor
            # respawn children after Songe stops its owned process group.
            extra["env"] = {k: v for k, v in os.environ.items() if not k.startswith(("DANKATTN_", "OPUS_"))} | {
                "DANKATTN_BURST_EDIT": "1", "DANKATTN_LK": "1", "DANKATTN_BURST_CHUNK": "64",
                "DANKATTN_SLOTS": "1", "DANKATTN_LANES": "0", "DANKATTN_KV8": "1",
                "DANKATTN_NG_CACHE_MB": "128", "DANKATTN_CRASH_MAX": "1", "DANKATTN_RESUME": "0"}
        self.process = await asyncio.create_subprocess_exec(
            *owned_command([sys.executable, "-m", "songe.dual_engine", "--private-splash-launch", *command]),
            **process_options(), **extra, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL)
        url = f"http://127.0.0.1:{binding['port']}"
        deadline = time.monotonic() + load_budget
        try:
            line = await asyncio.wait_for(self.process.stdout.readline(), 10)
            identity = json.loads(line)
            if (identity.get("pid") != self.process.pid or type(identity.get("create_time")) not in (float, int)):
                raise RuntimeError("Private launcher did not attest its owned group identity")
            self.birth = identity["create_time"]
            if not serving:
                self.guard_task = asyncio.create_task(asyncio.to_thread(
                    guard, self.process, platform, stop=self.finished, baseline=baseline))
            self.process.stdin.write(b"1")
            self.granted = True
            await self.process.stdin.drain()
            while time.monotonic() < deadline:
                if self.process.returncode is not None:
                    raise RuntimeError("Owned Splash exited before readiness")
                if await asyncio.to_thread(owns_endpoint, SimpleNamespace(upstream_url=url), self.process):
                    try:
                        instance_id = await self._ready(binding, url)
                        if instance_id:
                            self.binding = dict(binding)
                            receipt = {"schema": 1, "owner_pid": os.getpid(), "pid": self.process.pid,
                                "create_time": self.birth, "instance_id": instance_id, "artifact": binding["artifact"],
                                "model": binding["model"], "port": binding["port"]}
                            if binding.get("engine") == "burst":
                                receipt.update(engine="burst", pack=binding["base_burst"]["pack"])
                            write_json(self.receipt, receipt)
                            return
                    except httpx.HTTPError:
                        pass
                await asyncio.sleep(0.1)
            raise RuntimeError("Owned Splash did not become ready")
        except BaseException:
            await self.stop()
            raise


class DualEngine:
    def __init__(self, config, root, native, client):
        if config.upstream != "mlx" or not config.server_owned or config.server_source_url:
            raise ValueError("Dual engine requires a private owned native MLX learning server")
        binary, lock, self.bindings = read_bindings(config.splash_bindings_file, config.upstream_url)
        self.native, self.client = native, client
        self.lease = GPULease(lock)
        self.splash = OwnedSplash(config, root, binary, client)
        self.transition = asyncio.Lock()
        self.chat_slot = asyncio.Lock()
        self.scheduler = None
        self.native_active = False
        self.chat_waking = False
        native.dual_engine = self
        self._artifact_cache = {}
        self.active = 0
        self.engine_key = None
        self.reader_route = None
        self.available = asyncio.Event()
        self.available.set()
        self.frontend_native = contextvars.ContextVar("songe_frontend_native", default=False)

    async def splash_loaded_bytes(self, platform, *, native_pid=None):
        """Estimate only our still-identical owned Splash tree; never unload it.

        No transition/lease lock: callers may already be in native lifecycle.
        Overlapping or unprovable trees receive no additional Splash credit.
        Actual post-park memory admission remains the authority.
        """
        import math
        import psutil
        from .memory import process_tree_bytes

        splash = getattr(self, "splash", None)
        if type(splash) is not OwnedSplash or not hasattr(platform, "process_bytes"):
            return 0
        process, birth = getattr(splash, "process", None), getattr(splash, "birth", None)
        if (process is None or type(getattr(process, "pid", None)) is not int or process.pid <= 0
                or type(birth) not in (int, float)
                or (type(birth) is float and not math.isfinite(birth)) or birth <= 0):
            return 0
        pid = process.pid

        def measure():
            try:
                def valid():
                    if (self.splash is not splash or splash.process is not process or splash.birth != birth
                            or getattr(splash, "granted", False) is not True
                            or getattr(process, "returncode", 1) is not None):
                        return False
                    live = psutil.Process(pid)
                    return (live.create_time() == birth and live.is_running()
                            and live.status() != psutil.STATUS_ZOMBIE)

                def disjoint():
                    if native_pid is None:
                        return True
                    if type(native_pid) is not int or native_pid <= 0 or native_pid == pid:
                        return False
                    # Either containment would duplicate an existing native
                    # tree sample. Uncertain ancestry is conservatively zero.
                    return (all(parent.pid != native_pid for parent in psutil.Process(pid).parents())
                            and all(parent.pid != pid for parent in psutil.Process(native_pid).parents()))

                if not valid() or not disjoint():
                    return 0
                value = process_tree_bytes(platform, pid)
                if type(value) is not int or value < 0 or not valid() or not disjoint():
                    return 0
                return value
            except Exception:
                return 0  # Missing ownership/telemetry never invents credit.

        return await asyncio.to_thread(measure)

    async def before_native(self):
        if self.frontend_native.get():
            return  # The foreground transition already parked Splash under the lease.
        async with self.transition:
            if not self.available.is_set() or self.active or self.scheduler and any(self.scheduler.in_flight.values()):
                raise DualEngineBusy("Native learning waits for the current chat")
            await self.lease.acquire(timeout=0.1)
            self.reader_route = None
            await self.splash.stop()
            self.native_active = True
            self.engine_key = None

    async def finish_learning(self):
        """Release idle learning resources; never preload a serving model."""
        async with self.transition:
            if (self.chat_waking or self.active or any(self.scheduler.in_flight.values())
                    or getattr(self.scheduler, "process", None) is not None):
                return False
            if any(task is not None and not task.done() for task in (
                    getattr(self.scheduler, "reading_task", None),
                    getattr(self.scheduler, "review_task", None))):
                return False
            # A resident chat (including a learned native fallback) keeps its
            # model and lease. Only a completed learning reservation is idle.
            if self.native_active and self.engine_key is None:
                self.reader_route = None
                await self.native.park()
                self.native_active = False
                self.lease.release()
            return True

    async def unload_idle_serving(self, idle_seconds=600.0):
        """Unload any idle resident serving model (Splash or native) once user
        traffic has been quiet for `idle_seconds` (default 10 min)."""
        quiet = time.monotonic() - getattr(self.scheduler, "last_traffic", time.monotonic())
        if quiet < idle_seconds:
            return False
        async with self.transition:
            if (self.chat_waking or self.active or any(self.scheduler.in_flight.values())
                    or getattr(self.scheduler, "process", None) is not None):
                return False
            if any(task is not None and not task.done() for task in (
                    getattr(self.scheduler, "reading_task", None),
                    getattr(self.scheduler, "review_task", None))):
                return False
            quiet = time.monotonic() - getattr(self.scheduler, "last_traffic", time.monotonic())
            if quiet < idle_seconds:
                return False
            has_splash = self.splash.process is not None and self.splash.process.returncode is None
            has_native_serving = self.native_active and self.engine_key is not None
            if not has_splash and not has_native_serving:
                return False
            self.reader_route = None
            if has_splash:
                await self.splash.stop()
            if has_native_serving:
                await self.native.park()
                self.native_active = False
            self.engine_key = None
            self.lease.release()
            import logging

            logging.getLogger("songe").info("dual_engine_idle_unload after %.0fs", quiet)
            return True

    async def _reuse_ready_splash_reader(self, model, version):
        # Read/judge/practice may reuse only the already-ready exact current target.
        learner = self.scheduler.installation_store.scoped(model)
        current = await asyncio.to_thread(learner.version)
        binding = self.bindings.get(model)
        if version is None or current != version or binding is None:
            return False
        selected = await asyncio.to_thread(select_artifact, model, binding, version, learner,
                                            self.scheduler.config_for(model).model, self._verify_artifact)
        if selected is None:
            return False
        expected = ("splash", model, selected["revision"], selected["artifact"], selected["splash_revision"])
        async with self.transition:
            if (not self.available.is_set() or self.active or any(self.scheduler.in_flight.values())
                    or self.lease.fd is None or self.engine_key != expected
                    or self.splash.process is None or self.splash.process.returncode is not None
                    or self.splash.binding != selected or await asyncio.to_thread(learner.version) != version):
                return False
            self.reader_route = {"version": dict(version), "engine_key": expected,
                "url": f"http://127.0.0.1:{selected['port']}/v1", "model": selected["model"]}
            return True

    async def prepare_reader(self, model, version, *, quick=False):
        if await self._reuse_ready_splash_reader(model, version):
            return True
        if quick:
            return False  # A short pause never loads another engine/model.
        self.reader_route = None
        if version is not None and model in self.bindings:
            # Deep preparation uses the same verified private inference route
            # as chat. Quick remains reuse-only; actual training stays native.
            learner = self.scheduler.installation_store.scoped(model)
            route = None
            try:
                route = await self.chat(model, version, learner, self.scheduler.config_for(model), allow_burst=False)
            finally:
                if route is not None:
                    self.finish_chat()
            if route["kind"] == "splash":
                return await self._reuse_ready_splash_reader(model, version)
            return await asyncio.to_thread(learner.version) == version
        await self.before_native()
        async with self.scheduler.lock:
            if any(self.scheduler.in_flight.values()):
                raise DualEngineBusy("Native reading waits for the current chat")
            if not version:
                config = self.scheduler.config_for(model)
                version = {"id": model + ":base", "identifier": model, "artifact": config.model, "adapter": None, "kind": "base"}
            await self.native.ensure(version)
        return True

    def reader_endpoint(self, version, identifier):
        route = self.reader_route
        if (route and version == route["version"] and version.get("identifier") == identifier
                and self.engine_key == route["engine_key"] and self.splash.process is not None
                and self.splash.process.returncode is None):
            return route["url"], route["model"]
        return None

    def reader_cache_identity(self, version, identifier):
        if self.reader_endpoint(version, identifier) is None:
            return None
        return "splash-reader:" + json.dumps({"model": self.reader_route["model"],
            "version": version["id"], "splash_revision": self.reader_route["engine_key"][4]},
            sort_keys=True, separators=(",", ":"))

    def configure_reader(self, reader, version, identifier):
        for attribute in ("native_adapter", "cache_identity", "inherit_sampling_defaults"):
            if hasattr(reader, attribute):
                delattr(reader, attribute)
        identity = self.reader_cache_identity(version, identifier)
        if identity is not None:
            reader.cache_identity = identity
            reader.inherit_sampling_defaults = True
            return
        if version is not None and reader.url == self.native.url.rstrip("/"):
            # Bind the intended adapter explicitly rather than relying on the
            # server's mutable warmup cache. None means base; revisions bind wire
            # adapter and cache identity, while base cache keys stay unchanged.
            adapter = version.get("adapter")
            if adapter is not None and (not isinstance(adapter, str) or not Path(adapter).is_absolute()):
                raise ValueError("Native Reader adapter requires an absolute local path")
            reader.native_adapter = adapter
            if learned_version(version):
                reader.cache_identity = "native-mlx-reader:" + json.dumps({
                    "model": reader.model, "version": version["id"],
                    "adapter": version.get("adapter")},
                    sort_keys=True, separators=(",", ":"))

    async def wake_chat(self):
        # traffic() already cancelled Reader/review and interrupted the worker.
        self.chat_waking = True
        try:
            for name in ("reading_task", "review_task"):
                task = getattr(self.scheduler, name, None)
                if task is not None and task is not asyncio.current_task():
                    await asyncio.gather(task, return_exceptions=True)
            await self.scheduler.wake()
            self.reader_route = None
        finally:
            self.chat_waking = False

    def _verify_artifact(self, root, hashes):
        files = sorted(Path(root).rglob("*"))
        signature = tuple((str(p.relative_to(root)), p.lstat().st_ino, p.lstat().st_size,
                           p.lstat().st_mtime_ns, p.lstat().st_ctime_ns) for p in files if p.is_file() or p.is_symlink())
        key = (root, tuple(sorted(hashes.items())), signature)
        if key not in self._artifact_cache:
            _file_hashes(root, hashes)
            if len(self._artifact_cache) >= 8:
                self._artifact_cache.clear()
            self._artifact_cache[key] = True

    async def chat(self, model, version, learner, config, *, allow_burst=True):
        # FIFO admission, outside transition and before model/lease work. The
        # response owns this slot until finish_chat; cancelled waiters own none.
        await self.chat_slot.acquire()
        try:
            return await self._chat(model, version, learner, config, allow_burst=allow_burst)
        except BaseException:
            self.chat_slot.release()
            raise

    async def _chat(self, model, version, learner, config, *, allow_burst=True):
        # A pending/unknown local row must never turn artifact="" into cwd traversal.
        model_path = await asyncio.to_thread(_directory, config.model)
        if not await asyncio.to_thread(lambda: (Path(model_path) / "config.json").is_file()):
            raise ValueError("Native model artifact requires its local config.json")
        while True:
            await self.available.wait()
            async with self.transition:
                if not self.available.is_set():
                    continue
                acquired_here = self.lease.fd is None
                switching = False
                try:
                    await self.lease.acquire(timeout=config.upstream_timeout)
                    # Resolve once, after maintenance/transition/lease waits. Full
                    # current-version, gate and source verification remains here.
                    version = await asyncio.to_thread(learner.version)
                    binding = self.bindings.get(model)
                    selected = (await asyncio.to_thread(select_artifact, model, binding, version, learner, config.model, self._verify_artifact)
                                if binding is not None else None)
                    if binding is not None and learned_version(version):
                        if selected is not None and selected.get("learned"):
                            learner.set("splash_export_pending", None)
                        else:
                            night = next((n for n in learner.nights() if n["id"] == version.get("night") and n["status"] == "accepted"), None)
                            if night and (night.get("record") or {}).get("accepted") is True:
                                learner.set("splash_export_pending", {"model_id": model, "version_id": version["id"],
                                    "requested_at": time.time(), "reason": "accepted_fused_missing"})
                    if selected is not None:
                        selected = await asyncio.to_thread(serving_binding, selected, allow_burst=allow_burst)
                        kind = selected.get("engine", "splash")
                        key = (kind, model, selected["revision"], selected["artifact"], selected["splash_revision"])
                        route = {**selected, "url": f"http://127.0.0.1:{selected['port']}/v1", "kind": kind}
                    else:
                        native_version = version or {"id": model + ":base", "identifier": model, "artifact": config.model, "adapter": None}
                        native_version = dict(native_version)
                        native_version["artifact"] = await asyncio.to_thread(_directory, native_version.get("artifact"))
                        key = ("native", model, native_version["id"])
                        route = {"model": native_version["artifact"], "url": self.native.url, "kind": "native",
                                 "adapter": native_version.get("adapter"), "revision": native_version["id"], "learned": learned_version(native_version)}
                    if await asyncio.to_thread(learner.version) != version:
                        continue
                    if self.active:
                        pass  # Existing response keeps its engine; this one queues.
                    else:
                        if self.engine_key != key:
                            # The previous engine is no longer a ready route
                            # once its replacement starts. A cancelled load
                            # must not leave that stale identity behind.
                            switching = True
                            self.engine_key = None
                            if selected is not None:
                                await self.native.park()
                                self.native_active = False
                                await self.splash.ensure(selected)
                                if kind == "burst" and await asyncio.to_thread(learner.version) != version:
                                    await self.splash.stop()
                                    continue  # An accepted version won the cold-load race; resolve it again.
                            else:
                                burst_released = (self.splash.binding is not None
                                    and self.splash.binding.get("engine") == "burst"
                                    and self.splash.process is not None
                                    and self.splash.process.returncode is None)
                                await self.splash.stop()
                                reclaim_deadline = (time.monotonic() + config.guard_grace_seconds
                                    if burst_released and sys.platform == "darwin" else None)
                                self.native_active = True
                                token = self.frontend_native.set(True)
                                try:
                                    if reclaim_deadline is not None:
                                        # The owned Burst child has exited, but macOS may
                                        # still be reclaiming its pages. Keep native guards.
                                        await self.native._after_owned_release(
                                            lambda: self.native.ensure(native_version), reclaim_deadline)
                                    else:
                                        await self.native.ensure(native_version)
                                finally:
                                    self.frontend_native.reset(token)
                            self.engine_key = key
                        elif ((selected is not None and (self.splash.process is None or self.splash.process.returncode is not None))
                              or (selected is None and (self.native.process is None or self.native.process.returncode is not None))):
                            if self.active:
                                raise RuntimeError("Owned chat engine exited during an active stream")
                            self.engine_key = None
                            continue
                        self.active += 1
                        return route
                finally:
                    if (switching and self.engine_key is None
                            and self.native.process is None and self.splash.process is None):
                        self.native_active = False
                    # Release only this attempt's unused cold reservation, while
                    # still owning transition. Queued cancellation never waits
                    # for a second lock acquisition or releases a resident lease.
                    if ((acquired_here or switching) and not self.active and self.engine_key is None
                            and not self.native_active and self.splash.process is None):
                        self.lease.release()
            await asyncio.sleep(0.05)

    def finish_chat(self):
        if not self.active:
            return
        self.active -= 1
        if not self.active and self.chat_slot.locked():
            self.chat_slot.release()

    async def maintenance(self, action):
        if action == "resume":
            self.available.set()
            return {"parked": False}
        if action != "park":
            raise ValueError("action must be park or resume")
        if self.active or any(self.scheduler.in_flight.values()):
            raise DualEngineBusy("A foreground request is active; nothing was interrupted")
        self.available.clear()
        try:
            self.scheduler.traffic()
            await self.wake_chat()
            async with self.transition:
                await self.native.park()
                await self.splash.stop()
                self.native_active = False
                self.engine_key = None
                self.lease.release()
            return {"parked": True}
        except BaseException:
            self.available.set()
            raise

    async def close(self):
        await self.splash.stop()
        self.lease.release()


def _private_splash_launch(command):
    """Pre-exec attestation: a failed/cancelled parent never starts the model."""
    import psutil
    parent = os.getppid()
    if str(parent) != os.environ.get("SONGE_GUARD_PID"):
        raise RuntimeError("Private Splash launcher requires the official owned parent")
    birth = psutil.Process(parent).create_time()
    print(json.dumps({"pid": parent, "create_time": birth}), flush=True)
    if sys.stdin.buffer.read(1) != b"1":
        return
    if os.getppid() != parent or psutil.Process(parent).create_time() != birth:
        raise RuntimeError("Private Splash parent identity changed before exec")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0); os.dup2(null, 1); os.close(null)
    os.execv(command[0], command)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "--private-splash-launch":
        raise SystemExit("Private owned Splash launcher only")
    _private_splash_launch(sys.argv[2:])
