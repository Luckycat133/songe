"""Scoped Darwin weight reads using owned per-fileglob F_NOCACHE handles.

No MLX import at module import, global vnode flag, guard changes or model writes. The caller
must keep this synchronous context until all lazy model parameters are evaluated.
"""
import inspect
import json
import mmap
import os
import stat
import struct
import sys
import threading
import weakref
from contextlib import contextmanager
from pathlib import Path

_LOCK = threading.RLock()
_F_NOCACHE = 48
_FNOCACHE = 0x00040000  # Darwin kernel fileglob flag, observable via F_GETFL.
_EAGER_BATCH_BYTES = 256 * 1024 * 1024
_NGRAM_MMAP_MIN_BYTES = 256 * 1024 * 1024
# Explicit memory-contract version for calibration policy_key; bump only when
# loader memory footprint actually changes instead of hashing raw source bytes.
WEIGHT_IO_POLICY = "darwin-owned-fd-nocache-v2"


def _drop_unused_vision(model):
    """Drop VLM vision encoders before parameter realization: Songe MLX
    training/evaluation runs strictly on text tokens and exports LoRA only."""
    dropped = False
    for container in (model, getattr(model, "model", None)):
        if container is None:
            continue
        for attr in ("vision_tower", "visual", "vision_model"):
            if getattr(container, attr, None) is not None:
                setattr(container, attr, None)
                dropped = True
    return dropped


def _make_mmap_quantized_embedding(mx, nn, np, w_view, s_view, b_view, *, group_size, bits, mode, keepalive):
    class MmapQuantizedEmbedding(nn.Module):
        """Read-only mmap lookup for frozen multi-GB N-gram embedding tables.

        Holds zero MLX parameter arrays so model realization never pulls 10M-row
        hash tables into wired/GPU memory; gathers only the active tokens' rows.
        """

        def __init__(self):
            super().__init__()
            self._w = w_view
            self._s = s_view
            self._b = b_view
            self._group_size = group_size
            self._bits = bits
            self._mode = mode
            self._keepalive = keepalive

        def __call__(self, x):
            idx = np.asarray(mx.stop_gradient(x), dtype=np.int64)
            w = mx.array(self._w[idx])
            s = mx.array(self._s[idx]).view(mx.bfloat16)
            b = mx.array(self._b[idx]).view(mx.bfloat16)
            return mx.dequantize(
                w, s, b, group_size=self._group_size, bits=self._bits, mode=self._mode
            )

    return MmapQuantizedEmbedding()


def _mmap_ngram_embeddings(mx, model, model_path):
    """Replace huge frozen quantized NGramEmbedding tables (e.g. Qwen4's 11.5 GB
    10M-row PLE tables) with read-only mmap gatherers before lazy eval."""
    root = Path(model_path).expanduser()
    if not root.is_dir():
        return 0
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        return 0
    import mlx.nn as nn
    import numpy as np

    candidates = [
        (prefix, mod)
        for prefix, mod in model.named_modules()
        if isinstance(getattr(mod, "ngram_embedding", None), list)
        and mod.ngram_embedding
        and all(
            hasattr(t, "weight") and hasattr(t, "scales") and hasattr(t, "biases")
            for t in mod.ngram_embedding
        )
    ]
    if not candidates:
        return 0
    total_bytes = sum(
        t.weight.nbytes + t.scales.nbytes + t.biases.nbytes
        for _, mod in candidates
        for t in mod.ngram_embedding
    )
    if total_bytes < _NGRAM_MMAP_MIN_BYTES:
        return 0
    weight_map = json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
    needed_files = set()
    for prefix, mod in candidates:
        for h in range(len(mod.ngram_embedding)):
            for suf in ("weight", "scales", "biases"):
                fname = weight_map.get(f"{prefix}.ngram_embedding.{h}.{suf}")
                if not fname:
                    return 0
                needed_files.add(fname)

    handles = {}

    def _close_handles(items):
        for fp, mm in items:
            try:
                mm.close()
            except Exception:
                pass
            try:
                fp.close()
            except Exception:
                pass

    headers, data_starts = {}, {}
    try:
        for fname in sorted(needed_files):
            fp = (root / fname).open("rb")
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            hlen = struct.unpack("<Q", mm[:8])[0]
            headers[fname] = json.loads(mm[8 : 8 + hlen])
            data_starts[fname] = 8 + hlen
            handles[fname] = (fp, mm)
    except Exception:
        _close_handles(handles.values())
        return 0

    keepalive = list(handles.values())
    replaced = 0
    for prefix, mod in candidates:
        new_tables = []
        for h, table in enumerate(mod.ngram_embedding):
            views = {}
            for suf, np_dt in (("weight", np.uint32), ("scales", np.uint16), ("biases", np.uint16)):
                key = f"{prefix}.ngram_embedding.{h}.{suf}"
                fname = weight_map[key]
                meta = headers[fname][key]
                s, e = meta["data_offsets"]
                off = data_starts[fname] + s
                views[suf] = np.frombuffer(
                    handles[fname][1],
                    dtype=np_dt,
                    count=(e - s) // np.dtype(np_dt).itemsize,
                    offset=off,
                ).reshape(meta["shape"])
            new_tables.append(
                _make_mmap_quantized_embedding(
                    mx,
                    nn,
                    np,
                    views["weight"],
                    views["scales"],
                    views["biases"],
                    group_size=getattr(table, "group_size", 64),
                    bits=getattr(table, "bits", 4),
                    mode=getattr(table, "mode", "affine"),
                    keepalive=keepalive,
                )
            )
            replaced += 1
        mod.ngram_embedding = new_tables
        mod._songe_mmapped = True
        cls = type(mod)
        orig_call = getattr(cls, "__call__", None)
        if callable(orig_call) and not getattr(orig_call, "__songe_precompute__", False):
            def _wrapped_ngram_call(self, ids, cache=None, _orig=orig_call):
                pre = getattr(self, "_songe_precomputed", None)
                if pre is not None:
                    return pre
                return _orig(self, ids, cache)

            _wrapped_ngram_call.__songe_precompute__ = True
            cls.__call__ = _wrapped_ngram_call
    if replaced:
        weakref.finalize(model, _close_handles, keepalive)
    else:
        _close_handles(keepalive)
    return replaced


@contextmanager
def precompute_ngram_embeddings(mx, model, ids, cache=None):
    """Evaluate mmap-offloaded NGramEmbedding tables ONCE outside value_and_grad
    so np.asarray never triggers a host sync inside mx.checkpoint."""
    active = []
    for idx, layer in enumerate(getattr(model, "layers", ()) or ()):
        ple = getattr(layer, "ple", None)
        emb_mod = getattr(ple, "ple_embedding", None)
        if emb_mod is not None and getattr(emb_mod, "_songe_mmapped", False):
            layer_cache = cache[idx] if cache is not None and idx < len(cache) else None
            emb = mx.stop_gradient(emb_mod(ids, layer_cache))
            mx.eval(emb)
            emb_mod._songe_precomputed = emb
            active.append(emb_mod)
    try:
        yield
    finally:
        for emb_mod in active:
            emb_mod._songe_precomputed = None


def prepare_text_only_model(mx, model, model_path):
    """Trim unused vision encoders and mmap-offload frozen multi-GB N-gram tables."""
    dropped = _drop_unused_vision(model)
    mmapped = _mmap_ngram_embeddings(mx, model, model_path)
    return {"dropped_vision": dropped, "mmapped_ngram_tables": mmapped}


def load_eager_bounded(mx, load, model):
    """Realize every parameter, in bounded groups, before weight FDs close.

    Only the known explicit lazy=False loader contract opts in. An opaque or
    incompatible signature retains the original call; actual load/eval errors
    propagate without retry. The byte limit bounds eval inputs, not process
    memory: one tensor and its dependencies can exceed it. clear_cache frees
    unused allocator buffers, never live model parameters.
    """
    if sys.platform != "darwin":
        return load(model)
    try:
        lazy = inspect.signature(load).parameters.get("lazy")
    except (TypeError, ValueError):
        return load(model)
    if (lazy is None or lazy.kind not in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                         inspect.Parameter.KEYWORD_ONLY)
            or lazy.default is not False):
        return load(model)
    from mlx.utils import tree_flatten

    loaded = load(model, lazy=True)
    prepare_text_only_model(mx, loaded[0], model)
    batch, size = [], 0

    def realize():
        try:
            mx.eval(*batch)
        except BaseException:
            # Cache cleanup must not replace a real data/eval/cancellation
            # failure. Still release what can be released, without retrying IO.
            try:
                mx.clear_cache()
            except BaseException:
                pass
            raise
        else:
            mx.clear_cache()

    for _, array in tree_flatten(loaded[0].parameters()):
        if batch and size + array.nbytes > _EAGER_BATCH_BYTES:
            realize()
            batch, size = [], 0
        batch.append(array)
        size += array.nbytes
        if size >= _EAGER_BATCH_BYTES:
            realize()
            batch, size = [], 0
    if batch:
        realize()
    return loaded


@contextmanager
def uncached_weight_reads(mx, model):
    """Redirect only this thread's in-model safetensors mx.load calls.

    Each load gets a fresh read-only descriptor at offset zero. /dev/fd opens
    share its fileglob, so MLX's own ParallelFileReader inherits F_NOCACHE and
    owns its duplicate. No global caching state needs restoration on SIGKILL.
    Other threads, paths, formats and file-like objects use the original loader.
    """
    report = {"policy": "darwin-owned-fd-nocache-v1", "enabled": sys.platform == "darwin", "reads": [],
              "fallback_count": 0, "fallbacks": []}
    if not report["enabled"]:
        yield report
        return
    import fcntl

    scope = Path(model).expanduser().resolve(strict=True)
    directory = scope if scope.is_dir() else scope.parent
    only_file = None if scope.is_dir() else scope
    owner = threading.get_ident()
    descriptors = []
    with _LOCK:
        original = mx.load

        def scoped_load(file, *args, **kwargs):
            if threading.get_ident() != owner or not isinstance(file, (str, Path)):
                return original(file, *args, **kwargs)
            try:
                path = Path(file).expanduser().resolve(strict=True)
            except OSError:
                return original(file, *args, **kwargs)
            suffix = path.suffix.removeprefix(".")
            if (suffix != "safetensors"
                    or not path.is_relative_to(directory)
                    or only_file is not None and path != only_file):
                return original(file, *args, **kwargs)
            requested_format = args[0] if args else kwargs.get("format")
            if requested_format is not None and requested_format != suffix:
                return original(file, *args, **kwargs)
            expected = path.stat()
            if not stat.S_ISREG(expected.st_mode):
                return original(file, *args, **kwargs)
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
            try:
                actual = os.fstat(fd)
                if (actual.st_dev, actual.st_ino) != (expected.st_dev, expected.st_ino):
                    raise OSError("Weight identity changed before opening")
            except BaseException:
                os.close(fd)
                raise
            # Capability probing is separate from opening/identifying weights
            # and from the real loader. Only these optional preparation steps
            # may fall back; real I/O, identity races and data errors propagate.
            stage = "fcntl_nocache"
            try:
                fcntl.fcntl(fd, _F_NOCACHE, 1)
                stage = "dev_fd_open"
                duplicate = os.open(f"/dev/fd/{fd}", os.O_RDONLY | os.O_CLOEXEC)
                try:
                    stage = "dev_fd_inheritance"
                    if not fcntl.fcntl(duplicate, fcntl.F_GETFL) & _FNOCACHE:
                        raise OSError("/dev/fd did not inherit F_NOCACHE")
                finally:
                    os.close(duplicate)
            except OSError as exc:
                os.close(fd)  # Close all owned fileglob refs before original I/O.
                report["fallback_count"] += 1
                report["fallbacks"].append({"file": str(path.relative_to(directory)),
                                            "stage": stage, "errno": exc.errno})
                return original(file, *args, **kwargs)
            except BaseException:
                os.close(fd)
                raise
            descriptors.append(fd)
            report["reads"].append({"file": str(path.relative_to(directory)),
                                    "device": actual.st_dev, "inode": actual.st_ino,
                                    "bytes": actual.st_size, "nocache": True})
            if args:
                return original(f"/dev/fd/{fd}", suffix, *args[1:], **kwargs)
            return original(f"/dev/fd/{fd}", **(kwargs | {"format": suffix}))

        mx.load = scoped_load
        try:
            yield report
        finally:
            mx.load = original
            for fd in reversed(descriptors):
                os.close(fd)
