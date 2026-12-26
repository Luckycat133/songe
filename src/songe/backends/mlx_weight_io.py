"""Scoped Darwin weight reads using owned per-fileglob F_NOCACHE handles.

No MLX import at module import, global vnode flag, guard changes or model writes. The caller
must keep this synchronous context until all lazy model parameters are evaluated.
"""
import glob
import inspect
import json
import mmap
import os
import re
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
WEIGHT_IO_POLICY = "darwin-owned-fd-nocache-v3-index-sharded-ngram"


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


# safetensors dtype -> (numpy dtype, MLX view dtype name or None).
# BF16 has no numpy dtype: store as uint16 bits and view as mx.bfloat16.
_SAFETENSORS_DTYPES = {
    "U8": ("uint8", None),
    "U16": ("uint16", None),
    "U32": ("uint32", None),
    "U64": ("uint64", None),
    "I8": ("int8", None),
    "I16": ("int16", None),
    "I32": ("int32", None),
    "I64": ("int64", None),
    "F16": ("float16", None),
    "BF16": ("uint16", "bfloat16"),
    "F32": ("float32", None),
    "F64": ("float64", None),
    "BOOL": ("bool", None),
}
_MX_VIEW_DTYPES = {"bfloat16": "bfloat16"}


def _mx_dtype(mx, view_kind):
    return getattr(mx, _MX_VIEW_DTYPES[view_kind])



def _np_dtype(np, dtype_name):
    """Return (numpy dtype, view kind) for a safetensors header dtype."""
    if dtype_name not in _SAFETENSORS_DTYPES:
        raise ValueError(f"unsupported safetensors dtype {dtype_name!r}")
    np_name, view_kind = _SAFETENSORS_DTYPES[dtype_name]
    return np.dtype(getattr(np, np_name)), view_kind


def _mx_from_np(mx, arr, view_kind):
    out = mx.array(arr)
    if view_kind is not None:
        out = out.view(_mx_dtype(mx, view_kind))
    return out


def _mx_scalar_dtype(mx, view_kind, dtype_name):
    if view_kind is not None:
        return _mx_dtype(mx, view_kind)
    return {
        "float16": mx.float16,
        "float32": mx.float32,
        "float64": mx.float64,
        "uint32": mx.uint32,
        "uint16": mx.uint16,
        "uint8": mx.uint8,
    }.get(dtype_name, mx.bfloat16)



def _make_mmap_quantized_embedding(
    mx, nn, np, w_view, s_view, b_view, *, group_size, bits, mode, keepalive,
    w_kind=None, s_kind=None, b_kind=None, weight_scale=None,
):
    w_kind = w_kind or ("uint32", None)
    s_kind = s_kind or ("uint16", "bfloat16")
    b_kind = b_kind or ("uint16", "bfloat16")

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
            self._w_kind = w_kind
            self._s_kind = s_kind
            self._b_kind = b_kind
            self._weight_scale = weight_scale

        def __call__(self, x):
            idx = np.asarray(mx.stop_gradient(x), dtype=np.int64)
            w = _mx_from_np(mx, self._w[idx], self._w_kind[1])
            s = _mx_from_np(mx, self._s[idx], self._s_kind[1])
            b = _mx_from_np(mx, self._b[idx], self._b_kind[1])
            if self._weight_scale is not None:
                s = s * self._weight_scale
                b = b * self._weight_scale
            return mx.dequantize(
                w, s, b, group_size=self._group_size, bits=self._bits, mode=self._mode
            )

    return MmapQuantizedEmbedding()


def _make_sharded_mmap_quantized_embedding(mx, nn, np, pieces, *, keepalive):
    """Mmap gatherer for one head whose rows span equal-row checkpoint shards.

    ``pieces`` is a list of dicts in concatenated-row order, each covering a
    contiguous ``[start, end)`` slice of the head's (global) row range with
    its own numpy views and exact (group_size, bits, mode). Only the rows a
    lookup touches are read from the mmap; each piece is dequantized with
    its own shard parameters and the results are permuted back to the
    caller's index order.
    """
    head_start = pieces[0]["start"]
    ends = np.array([p["start"] + p["rows"] for p in pieces], dtype=np.int64)
    out_dim = pieces[0]["s"].shape[-1] * pieces[0]["group_size"]
    empty_dtype = _mx_scalar_dtype(mx, pieces[0]["s_kind"][1], pieces[0]["s_kind"][0])

    class ShardedMmapQuantizedEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            self._pieces = pieces
            self._ends = ends
            self._head_start = head_start
            self._out_dim = out_dim
            self._empty_dtype = empty_dtype
            self._keepalive = keepalive

        def __call__(self, x):
            idx = np.asarray(mx.stop_gradient(x), dtype=np.int64)
            if idx.size == 0:
                return mx.zeros(idx.shape + (self._out_dim,), dtype=self._empty_dtype)
            flat = idx.reshape(-1) + self._head_start
            piece_id = np.searchsorted(self._ends, flat, side="right")
            order = np.argsort(piece_id, kind="stable")
            sorted_flat = flat[order]
            sorted_piece = piece_id[order]
            outs = []
            for pid, piece in enumerate(self._pieces):
                lo = int(np.searchsorted(sorted_piece, pid, side="left"))
                hi = int(np.searchsorted(sorted_piece, pid, side="right"))
                if lo == hi:
                    continue
                local = sorted_flat[lo:hi] - piece["start"]
                w = _mx_from_np(mx, piece["w"][local], piece["w_kind"][1])
                s = _mx_from_np(mx, piece["s"][local], piece["s_kind"][1])
                b = _mx_from_np(mx, piece["b"][local], piece["b_kind"][1])
                scale = piece.get("weight_scale")
                if scale is not None:
                    s = s * scale
                    b = b * scale
                outs.append(
                    mx.dequantize(
                        w, s, b,
                        group_size=piece["group_size"], bits=piece["bits"],
                        mode=piece["mode"],
                    )
                )
            merged = mx.concatenate(outs) if len(outs) > 1 else outs[0]
            inv = np.empty_like(order)
            inv[order] = np.arange(order.size)
            result = mx.take(merged, mx.array(inv), axis=0)
            return result.reshape(idx.shape + (self._out_dim,))

    return ShardedMmapQuantizedEmbedding()


def indexed_safetensors_files(model_path):
    """Sorted unique safetensors filenames from model.safetensors.index.json.

    Returns None when there is no usable index. mlx_lm.utils.load_model only
    globs ``model*.safetensors``, which misses files such as
    ``engram8-000.safetensors`` that the index legitimately references.
    """
    root = Path(model_path).expanduser()
    index_path = root / "model.safetensors.index.json"
    if not root.is_dir() or not index_path.is_file():
        return None
    try:
        weight_map = (
            json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
        )
    except (OSError, ValueError):
        return None
    files = sorted(
        {name for name in weight_map.values() if str(name).endswith(".safetensors")}
    )
    return files or None


@contextmanager
def index_aware_weight_files(model_path):
    """Scope mlx_lm's model*.safetensors glob to the full index file list.

    Only active when the index references safetensors files the glob would
    miss. The mlx_lm.utils module reference is restored on exit; nothing is
    mutated globally outside this context.
    """
    root = Path(model_path).expanduser()
    if not root.is_dir():
        yield
        return
    files = indexed_safetensors_files(root)
    if not files:
        yield
        return
    globbed = {Path(p).name for p in glob.glob(str(root / "model*.safetensors"))}
    if set(files) <= globbed:
        yield
        return
    try:
        import mlx_lm.utils as mlx_utils
    except Exception:
        yield
        return
    real_glob_module = mlx_utils.glob
    target = [str(root / name) for name in files]
    root_resolved = root.resolve()

    class _ScopedGlob:
        def glob(self, pattern, *args, **kwargs):
            pattern_str = str(pattern)
            if pattern_str.endswith("model*.safetensors"):
                parent = Path(pattern_str).parent
                try:
                    matches = parent == root or parent.resolve() == root_resolved
                except OSError:
                    matches = parent == root
                if matches:
                    return list(target)
            return real_glob_module.glob(pattern, *args, **kwargs)

        def __getattr__(self, name):
            return getattr(real_glob_module, name)

    with _LOCK:
        mlx_utils.glob = _ScopedGlob()
        try:
            yield
        finally:
            mlx_utils.glob = real_glob_module


def _checkpoint_base_candidates(prefix):
    candidates = []
    variants = [prefix]
    if prefix.startswith("model."):
        variants.append(prefix[len("model.") :])
    if prefix.startswith("language_model."):
        variants.append(prefix[len("language_model.") :])
    for variant in list(variants):
        variants.append("language_model." + variant)
        variants.append("model." + variant)
        variants.append("language_model.model." + variant)
    for variant in variants:
        if variant not in candidates:
            candidates.append(variant)
    return candidates


def _layer_index_of(name):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return int(match.group(1)) if match else None


def _find_checkpoint_base(prefix, weight_map):
    for base in _checkpoint_base_candidates(prefix):
        if (
            f"{base}.ngram_embedding.shards.0.weight" in weight_map
            or f"{base}.ngram_embedding.0.weight" in weight_map
        ):
            return base
    # Fallback: match shard bases by layer index and trailing segments.
    layer = _layer_index_of(prefix)
    tail = prefix.rsplit(".ple_embedding", 1)[0].rsplit(".", 1)[-1:]
    shard_bases = set()
    for key in weight_map:
        match = re.match(r"(.*)\.ngram_embedding\.shards\.\d+\.weight$", key)
        if match:
            shard_bases.add(match.group(1))
    matches = []
    for base in shard_bases:
        if _layer_index_of(base) != layer:
            continue
        base_tail = base.rsplit(".ple_embedding", 1)[0].rsplit(".", 1)[-1:]
        if tail and base_tail == tail:
            matches.append(base)
    return sorted(matches)[0] if len(matches) == 1 else None


def _shard_params(table, prefix, base, shard_index, quant_map, defaults):
    if all(hasattr(table, attr) for attr in ("group_size", "bits", "mode")):
        return table.group_size, table.bits, table.mode
    for key_base in (base, prefix):
        entry = quant_map.get(f"{key_base}.ngram_embedding.shards.{shard_index}")
        if isinstance(entry, dict):
            return (
                entry.get("group_size", defaults[0]),
                entry.get("bits", defaults[1]),
                entry.get("mode", defaults[2]),
            )
    entry = quant_map.get(f"{prefix}.ngram_embedding")
    if isinstance(entry, dict):
        return (
            entry.get("group_size", defaults[0]),
            entry.get("bits", defaults[1]),
            entry.get("mode", defaults[2]),
        )
    return defaults


def _load_config_quantization(root):
    config_path = root / "config.json"
    if not config_path.is_file():
        return {}, (64, 4, "affine")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, (64, 4, "affine")
    quant = config.get("quantization")
    if not isinstance(quant, dict):
        return {}, (64, 4, "affine")
    defaults = (
        quant.get("group_size", 64),
        quant.get("bits", 4),
        quant.get("mode", "affine"),
    )
    return quant, defaults


def mmap_ngram_embeddings(mx, model, model_path):
    """Replace huge frozen quantized NGramEmbedding tables (e.g. Qwen4's 11.5 GB
    10M-row PLE tables) with read-only mmap gatherers before lazy eval.

    Supports both unsharded per-head keys
    (``{base}.ngram_embedding.{h}.{weight,scales,biases}``) and equal-row
    sharded keys (``{base}.ngram_embedding.shards.{i}.{...}``) where each
    head's ``[start, end)`` row range slices across several shard files.
    """
    root = Path(model_path).expanduser()
    if not root.is_dir():
        return 0
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        return 0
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
    try:
        import mlx.nn as nn
        import numpy as np
    except ImportError:
        return 0
    try:
        weight_map = (
            json.loads(index_path.read_text(encoding="utf-8")).get("weight_map") or {}
        )
    except (OSError, ValueError):
        return 0
    quant_map, quant_defaults = _load_config_quantization(root)

    # Plan phase: resolve every candidate before opening/replacing anything,
    # so a missing key aborts cleanly with the eager tables untouched.
    plans = []  # (prefix, mod, base, shard_indices or None, weight_scale_key)
    needed_files = set()
    for prefix, mod in candidates:
        base = _find_checkpoint_base(prefix, weight_map)
        if base is None:
            return 0
        shard_indices = sorted(
            {
                int(m.group(1))
                for key in weight_map
                if (
                    m := re.match(
                        re.escape(base)
                        + r"\.ngram_embedding\.shards\.(\d+)\.weight$",
                        key,
                    )
                )
            }
        )
        if shard_indices:
            if shard_indices != list(range(len(shard_indices))):
                return 0
            for i in shard_indices:
                for suf in ("weight", "scales", "biases"):
                    fname = weight_map.get(
                        f"{base}.ngram_embedding.shards.{i}.{suf}"
                    )
                    if not fname:
                        return 0
                    needed_files.add(fname)
        else:
            for h in range(len(mod.ngram_embedding)):
                for suf in ("weight", "scales", "biases"):
                    fname = weight_map.get(f"{base}.ngram_embedding.{h}.{suf}")
                    if not fname:
                        return 0
                    needed_files.add(fname)
        scale_key = f"{base}.ngram_embedding.weight_scale"
        if scale_key in weight_map:
            needed_files.add(weight_map[scale_key])
        plans.append((prefix, mod, base, shard_indices or None, scale_key))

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

    def _view(key, fname):
        meta = headers[fname][key]
        np_dt, view_kind = _np_dtype(np, meta["dtype"])
        s, e = meta["data_offsets"]
        off = data_starts[fname] + s
        arr = np.frombuffer(
            handles[fname][1],
            dtype=np_dt,
            count=(e - s) // np_dt.itemsize,
            offset=off,
        ).reshape(meta["shape"])
        return arr, view_kind, meta

    keepalive = list(handles.values())
    try:
        replacements = []  # (mod, [new tables])
        for prefix, mod, base, shard_indices, scale_key in plans:
            weight_scale = None
            if scale_key in weight_map:
                arr, view_kind, _ = _view(scale_key, weight_map[scale_key])
                weight_scale = _mx_from_np(mx, arr, view_kind)
            tables = mod.ngram_embedding
            sizes = getattr(mod, "head_vocab_sizes", None)
            if not sizes or len(sizes) != len(tables):
                sizes = [int(t.weight.shape[0]) for t in tables]
            new_tables = []
            if shard_indices is None:
                for h, table in enumerate(tables):
                    views, kinds = {}, {}
                    for suf in ("weight", "scales", "biases"):
                        key = f"{base}.ngram_embedding.{h}.{suf}"
                        views[suf], view_kind, meta = _view(key, weight_map[key])
                        kinds[suf] = (
                            _np_dtype(np, meta["dtype"])[0].name,
                            view_kind,
                        )
                    new_tables.append(
                        _make_mmap_quantized_embedding(
                            mx, nn, np,
                            views["weight"], views["scales"], views["biases"],
                            group_size=getattr(table, "group_size", 64),
                            bits=getattr(table, "bits", 4),
                            mode=getattr(table, "mode", "affine"),
                            keepalive=keepalive,
                            w_kind=kinds["weight"], s_kind=kinds["scales"],
                            b_kind=kinds["biases"], weight_scale=weight_scale,
                        )
                    )
            else:
                shard_rows = []
                shard_views = []
                for i in shard_indices:
                    per_suf = {}
                    for suf in ("weight", "scales", "biases"):
                        key = f"{base}.ngram_embedding.shards.{i}.{suf}"
                        per_suf[suf] = _view(key, weight_map[key])
                    shard_rows.append(int(per_suf["weight"][2]["shape"][0]))
                    shard_views.append(per_suf)
                shard_starts = []
                running = 0
                for rows in shard_rows:
                    shard_starts.append(running)
                    running += rows
                start = 0
                for h, table in enumerate(tables):
                    end = start + int(sizes[h])
                    pieces = []
                    for i, rows in enumerate(shard_rows):
                        shard_start = shard_starts[i]
                        lo = max(start, shard_start)
                        hi = min(end, shard_start + rows)
                        if lo >= hi:
                            continue
                        local_lo = lo - shard_start
                        local_hi = hi - shard_start
                        group_size, bits, mode = _shard_params(
                            table, prefix, base, i, quant_map, quant_defaults
                        )
                        if mode != "affine":
                            raise ValueError(f"unsupported ngram mode {mode!r}")
                        piece = {
                            "start": lo,
                            "rows": hi - lo,
                            "group_size": group_size,
                            "bits": bits,
                            "mode": mode,
                            "weight_scale": weight_scale,
                        }
                        for suf, short in (("weight", "w"), ("scales", "s"), ("biases", "b")):
                            arr, view_kind, meta = shard_views[i][suf]
                            piece[short] = arr[local_lo:local_hi]
                            piece[f"{short}_kind"] = (
                                _np_dtype(np, meta["dtype"])[0].name,
                                view_kind,
                            )
                        pieces.append(piece)
                    if not pieces:
                        raise ValueError("sharded ngram head covers no rows")
                    new_tables.append(
                        _make_sharded_mmap_quantized_embedding(
                            mx, nn, np, pieces, keepalive=keepalive
                        )
                    )
                    start = end
            replacements.append((mod, new_tables))
    except Exception:
        _close_handles(keepalive)
        return 0

    replaced = 0
    for mod, new_tables in replacements:
        mod.ngram_embedding = new_tables
        mod._songe_mmapped = True
        replaced += len(new_tables)
        cls = type(mod)
        orig_call = vars(cls).get("__call__")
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
    mmapped = mmap_ngram_embeddings(mx, model, model_path)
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
        with index_aware_weight_files(model):
            return load(model)
    try:
        lazy = inspect.signature(load).parameters.get("lazy")
    except (TypeError, ValueError):
        with index_aware_weight_files(model):
            return load(model)
    if (
        lazy is None
        or lazy.kind
        not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
        or lazy.default is not False
    ):
        with index_aware_weight_files(model):
            return load(model)
    from mlx.utils import tree_flatten

    with index_aware_weight_files(model):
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
    report = {
        "policy": "darwin-owned-fd-nocache-v1",
        "enabled": sys.platform == "darwin",
        "reads": [],
        "fallback_count": 0,
        "fallbacks": [],
    }
    if not report["enabled"]:
        yield report
        return
    try:
        scope = Path(model).expanduser().resolve(strict=True)
    except OSError:
        report["enabled"] = False
        yield report
        return
    try:
        import fcntl
    except ImportError:
        report["enabled"] = False
        yield report
        return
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
            if (
                suffix != "safetensors"
                or not path.is_relative_to(directory)
                or only_file is not None
                and path != only_file
            ):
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
                if (actual.st_dev, actual.st_ino) != (
                    expected.st_dev,
                    expected.st_ino,
                ):
                    raise OSError("Weight identity changed before opening")
            except BaseException:
                os.close(fd)
                raise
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
                os.close(fd)
                report["fallback_count"] += 1
                report["fallbacks"].append(
                    {
                        "file": str(path.relative_to(directory)),
                        "stage": stage,
                        "errno": exc.errno,
                    }
                )
                return original(file, *args, **kwargs)
            except BaseException:
                os.close(fd)
                raise
            descriptors.append(fd)
            report["reads"].append(
                {
                    "file": str(path.relative_to(directory)),
                    "device": actual.st_dev,
                    "inode": actual.st_ino,
                    "bytes": actual.st_size,
                    "nocache": True,
                }
            )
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
