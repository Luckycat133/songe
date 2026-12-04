"""Scoped Darwin weight reads using owned per-fileglob F_NOCACHE handles.

No MLX import at module import, global vnode flag, guard changes or model writes. The caller
must keep this synchronous context until all lazy model parameters are evaluated.
"""
from contextlib import contextmanager
import inspect
import os
from pathlib import Path
import stat
import sys
import threading

_LOCK = threading.RLock()
_F_NOCACHE = 48
_FNOCACHE = 0x00040000  # Darwin kernel fileglob flag, observable via F_GETFL.
_EAGER_BATCH_BYTES = 256 * 1024 * 1024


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
