"""Ollama fused-GGUF import and lifecycle through its local HTTP API."""

import asyncio
import hashlib
import re
from functools import cache
from pathlib import Path

import httpx

from ..models import discovery
from .protection import admit_load, claim, close_owned, guarded_load, live_claims

IO_CHUNK_BYTES = 1024 * 1024  # Bounded streaming IO, not a model-size threshold.


@cache
def _tls():
    """One TLS context for every client made here. By default httpx builds a new
    one for each client and reads the whole certificate bundle again: about
    200 ms on Windows, paid twice on every request the proxy relays (it asks
    /api/ps while making sure the model is served)."""
    return httpx.create_ssl_context(trust_env=False)


def _entry_name(entry):
    if not isinstance(entry, dict):
        return None
    name = entry.get("name") or entry.get("model")
    return name if isinstance(name, str) and name else None


def _tag(identifier):
    return (
        identifier if ":" in identifier.rsplit("/", 1)[-1] else identifier + ":latest"
    )


class Ollama:
    name = "ollama"
    serves = ("gguf-full",)

    def __init__(self, config, *, transport=None, store=None):
        self.config, self.transport = config, transport
        self.store = store
        self.url = config.upstream_url.rstrip("/")
        if not self.url.endswith("/v1"):
            self.url += "/v1"
        self.root_url = self.url.removesuffix("/v1")
        self.timeout = getattr(config, "upstream_timeout", 180.0)
        self.routes = {}
        self.reused = {}
        self.fingerprints = {}

    def discover(self):
        return discovery.ollama(
            folder=getattr(self.config, "ollama_models_dir", None),
            url=self.root_url,
            transport=self.transport,
        )

    def client(self):
        return httpx.AsyncClient(
            transport=self.transport,
            timeout=self.timeout,
            trust_env=False,
            verify=_tls(),
        )

    async def _request(self, method, path, **kwargs):
        async with self.client() as client:
            response = await client.request(method, self.root_url + path, **kwargs)
            response.raise_for_status()
            return response.json() if response.content else {}

    async def _running(self):
        return (await self._request("GET", "/api/ps")).get("models", [])

    async def listing(self):
        """The models Ollama holds in memory now (/api/ps), each under its own
        name and under the Songe identifiers routed to it; None when Ollama
        cannot say. Ollama loads any model it is asked for, so background work
        (reading, Quick Dream's before and after) asks only a model that is
        listed here. Reported by Jack in a test on 11-24: with no listing,
        Quick Dream's examples loaded an 8B into Ollama (6 GB) while the
        conversion for training needed that memory, and the memory guard
        stopped the conversion."""
        try:
            running = await self._running()
        except (httpx.HTTPError, ValueError):
            return None
        names = {
            _tag(name)
            for m in running
            if (name := _entry_name(m)) is not None
        }
        found = set()
        for name in names:
            found |= {name, name.removesuffix(":latest")}
        for identifier, name in self.routes.items():
            if isinstance(name, str) and _tag(name) in names:
                found.add(identifier)
        return [{"identifier": i, "type": "llm"} for i in sorted(found)]

    async def served_contexts(self):
        """Context Ollama runs each loaded model with (its OLLAMA_CONTEXT_LENGTH,
        4096 by default), from /api/ps. A model that is not loaded is not
        listed and keeps the fallback. Songe's own loads set no num_ctx, so
        every value is the user's server setting."""
        contexts = {}
        for m in await self._running():
            name = _entry_name(m)
            if name is not None and m.get("context_length"):
                contexts[name] = int(m["context_length"])
        return contexts

    async def digest(self, version):
        def fingerprint():
            path = Path(version["artifact"]).resolve()
            info = path.stat()
            stamp = (
                info.st_dev,
                info.st_ino,
                info.st_size,
                info.st_mtime_ns,
                info.st_ctime_ns,
            )
            cached = self.fingerprints.get(path)
            if cached and cached[0] == stamp:
                return cached[1]
            with path.open("rb") as source:
                digest = "sha256:" + hashlib.file_digest(source, "sha256").hexdigest()
            self.fingerprints[path] = (stamp, digest)
            return digest

        return await asyncio.to_thread(fingerprint)

    async def same_weights(self, version):
        try:
            details = await self._request(
                "POST", "/api/show", json={"model": version["identifier"]}
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return False
            raise
        match = re.search(
            r'^FROM\s+.*sha256[:-]([a-f0-9]{64})["\s]*$',
            details.get("modelfile", ""),
            re.M,
        )
        expected = version.get("digest") or await self.digest(version)
        return bool(match and "sha256:" + match[1] == expected)

    async def resident(self, version):
        running = {
            _tag(name)
            for m in await self._running()
            if (name := _entry_name(m)) is not None
        }
        if _tag(version["identifier"]) not in running:
            return False
        if not await self.same_weights(version):
            raise RuntimeError(
                "Ollama identifier already refers to other or unverifiable weights"
            )
        return True

    async def reuse(self, version):
        identifier = version["identifier"]
        self.routes.pop(identifier, None)
        running = await self._running()
        if _tag(identifier) not in {
            _tag(name) for m in running if (name := _entry_name(m)) is not None
        }:
            getattr(self, "owned", {}).pop(identifier, None)
        expected = version.get("digest") or await self.digest(version)
        # /api/ps reports the manifest digest. Compare those directly when
        # supplied, and otherwise verify the GGUF layer via /api/show.
        for model in sorted(
            running,
            key=lambda m: (
                (name := _entry_name(m)) is None or _tag(name) != _tag(identifier)
            ),
        ):
            name = _entry_name(model)
            if name is None:
                continue
            same = (
                bool(version.get("manifest_digest"))
                and model.get("digest") == version["manifest_digest"]
            ) or await self.same_weights(
                version | {"identifier": name, "digest": expected}
            )
            if same:
                self.routes[identifier] = name
                if name not in getattr(self, "owned", {}):
                    self.reused[identifier] = dict(
                        version,
                        identifier=name,
                        digest=expected,
                        manifest_digest=model.get("digest"),
                    )
                return True
            if _tag(name) == _tag(identifier):
                raise RuntimeError(
                    "Ollama identifier already refers to other or unverifiable weights"
                )
        return False

    async def replacement_ticket(self, version):
        return self.reused.get(version["identifier"])

    async def release_replaced(self, ticket):
        live = next(
            (
                m
                for m in await self._running()
                if (name := _entry_name(m)) is not None
                and _tag(name) == _tag(ticket["identifier"])
            ),
            None,
        )
        if (
            live
            and ticket.get("manifest_digest") == live.get("digest")
            and await self.same_weights(ticket)
        ):
            await self._warm(ticket["identifier"], 0)
        self.reused = {k: v for k, v in self.reused.items() if v != ticket}

    def request_model(self, version):
        return self.routes.get(version["identifier"], version["identifier"])

    @guarded_load
    async def load(self, version):
        if await self.reuse(version):
            return
        path = Path(version["artifact"])

        digest = await self.digest(version)
        try:
            details = await self._request(
                "POST", "/api/show", json={"model": version["identifier"]}
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 404:
                raise
            details = None
        running = {
            _tag(name)
            for m in await self._running()
            if (name := _entry_name(m)) is not None
        }
        if details is not None:
            # Verify the GGUF blob behind an existing tag; never overwrite it.
            # https://github.com/ollama/ollama/blob/main/docs/api.md#show-model-information
            match = re.search(
                r"^FROM\s+.*sha256[:-]([a-f0-9]{64})[\"\s]*$",
                details.get("modelfile", ""),
                re.M,
            )
            if not match or "sha256:" + match[1] != digest:
                raise RuntimeError(
                    "Ollama identifier already refers to other or unverifiable weights"
                )
            if _tag(version["identifier"]) in running:
                return  # Reuse never adopts ownership of a user's instance.
            await admit_load(self, version)
            claim(self, version)
            await self._warm(version["identifier"], version.get("keep_alive"))
            return
        if _tag(version["identifier"]) in running:
            raise RuntimeError("Ollama running identifier could not be verified")
        # Persist before upload/create: an interrupted import may already have
        # created its tag even when the request never returned to this process.
        if self.store:
            imports = self.store.get("runtime_imports", {})
            imports[version["identifier"]] = dict(version) | {
                "digest": digest,
                "installation_id": self.store.get("installation_id"),
                "state": "uploading",
            }
            self.store.set("runtime_imports", imports)
        async with self.client() as client:
            response = await client.head(self.root_url + "/api/blobs/" + digest)
            if response.status_code == 404:

                async def content():
                    with path.open("rb") as source:
                        while chunk := source.read(IO_CHUNK_BYTES):
                            yield chunk

                response = await client.post(
                    self.root_url + "/api/blobs/" + digest, content=content()
                )
            response.raise_for_status()
        # The files API is the API equivalent of a Modelfile's FROM <gguf>.
        await admit_load(self, version)
        claim(self, version)
        if self.store:
            imports = self.store.get("runtime_imports", {})
            imports[version["identifier"]]["state"] = "creating"
            self.store.set("runtime_imports", imports)
        result = await self._request(
            "POST",
            "/api/create",
            json={
                "model": version["identifier"],
                "files": {path.name: digest},
                "stream": False,
            },
        )
        if result.get("error") or result.get("status") != "success":
            raise RuntimeError(f"Ollama import failed: {result.get('error', result)}")
        if self.store:
            imports = self.store.get("runtime_imports", {})
            imports[version["identifier"]]["state"] = "created"
            self.store.set("runtime_imports", imports)
            tags = (await self._request("GET", "/api/tags")).get("models", [])
            manifest = next(
                (
                    m.get("digest")
                    for m in tags
                    if (name := _entry_name(m)) is not None
                    and _tag(name) == _tag(version["identifier"])
                ),
                None,
            )
            imports = self.store.get("runtime_imports", {})
            imports[version["identifier"]]["manifest_digest"] = manifest
            self.store.set("runtime_imports", imports)
        await self._warm(version["identifier"], version.get("keep_alive"))

    async def _warm(self, identifier, keep_alive=None, still=None):
        # Without an explicit keep_alive the user's Ollama setting (default or
        # OLLAMA_KEEP_ALIVE) decides how long the model stays in memory.
        await self._request(
            "POST",
            "/api/generate",
            json={"model": identifier, "prompt": "", "stream": False}
            | ({} if keep_alive is None else {"keep_alive": keep_alive}),
        )
        if keep_alive == 0:
            # The unload response can precede removal from /api/ps. Keep the
            # ownership claim until the runtime confirms physical release.
            try:
                async with asyncio.timeout(self.timeout):
                    while _tag(identifier) in {
                        _tag(name)
                        for m in await self._running()
                        if (name := _entry_name(m)) is not None
                    }:
                        if still is not None and not still():
                            return False  # a request arrived meanwhile
                        await asyncio.sleep(
                            getattr(self.config, "guard_min_interval", 0.1)
                        )
            except TimeoutError as exc:
                raise TimeoutError(
                    f"Ollama did not release model {identifier}"
                ) from exc
        return True

    async def unload(self, version, still=None):
        """Release an instance Songe requested. still: checked right before
        the release and while waiting for it; once it says no, the release
        stops and returns False with Songe's claim kept (the caller decides
        whether to try again or leave the instance to the agent)."""
        identifier = version["identifier"]
        if identifier in getattr(self, "owned", {}):
            if still is not None and _tag(identifier) not in {
                _tag(name)
                for m in await self._running()
                if (name := _entry_name(m)) is not None
            }:
                # Already gone: an empty generate would load it again.
                self.owned.pop(identifier, None)
                return True
            if await self.same_weights(self.owned[identifier]):
                if still is not None and not still():
                    return False
                if not await self._warm(identifier, 0, still=still):
                    return False
            self.owned.pop(identifier, None)
        return True

    async def prune_version(self, version):
        # Imported full GGUF blobs are another copy on the library volume.
        # Reuse the ownership/digest checks from uninstall, for this tag only.
        if self.store:
            from .cleanup import purge_imports

            await purge_imports(self, self.store, {version["identifier"]})

    async def ensure(self, version):
        await self.load(version)

    async def park(self, on_snapshot=None):
        parked = [v | {"songe_requested": True} for v in await live_claims(self)]
        if on_snapshot:
            on_snapshot(parked)
        for item in parked:
            await self.unload(item)
        return parked

    async def restore(self, parked, managed):
        for item in parked:
            if item.get("songe_requested") and item["identifier"] not in managed:
                await self.load(item)

    async def loaded_bytes(self):
        await live_claims(self)
        owned = {_tag(k) for k in getattr(self, "owned", {})}
        return sum(
            int(m.get("size_vram", 0))
            for m in await self._running()
            if (name := _entry_name(m)) is not None and _tag(name) in owned
        )

    async def close(self):
        await close_owned(self)
