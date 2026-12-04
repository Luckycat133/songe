"""One private recovery package per owned round; no scheduler or DB mutations.

The trained phase is an independent clone/copy made before gate/checkpoint GC.
Terminal work moves here atomically when it has no published path dependency.
Neither phase, nor an older round, is automatically removed.
"""

import ctypes
import errno
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys

from ..storage import private_dir, private_tree, write_json
from ..artifacts.storage import StorageWait, preflight

RECOVERY = ".checkpoint-recovery"


def _capacity_wait(function):
    @wraps(function)
    def operation(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except OSError as exc:
            if exc.errno in {errno.ENOSPC, getattr(errno, "EDQUOT", errno.ENOSPC)}:
                raise StorageWait("Checkpoint retention is waiting for free storage") from exc
            raise
    return operation


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _plain(path):
    path = Path(path).absolute()
    if path != path.resolve():
        raise ValueError("Recovery paths cannot traverse symbolic links")
    return path


def _inventory(root):
    root = _plain(root)
    files, directories = {}, []
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            directories.append(relative)
        elif stat.S_ISREG(mode):
            before = path.stat()
            if before.st_nlink != 1:
                raise ValueError("Recovery files cannot share an inode outside their owned path")
            files[relative] = {"bytes": before.st_size, "sha256": _hash(path)}
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_nlink) != (
                after.st_ino, after.st_size, after.st_mtime_ns, after.st_nlink
            ):
                raise ValueError("Recovery source changed during hashing")
        else:
            raise ValueError("Recovery trees must contain only directories and regular files")
    return {"directories": directories, "files": files}


def _clone(source, destination):
    if sys.platform != "darwin":
        return False
    clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    clonefile.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int)
    clonefile.restype = ctypes.c_int
    return clonefile(os.fsencode(source), os.fsencode(destination), 0) == 0


def _copy(source, destination):
    # The destination is always inside an owned pending directory.
    staging = destination.with_name(destination.name + ".copy-pending")
    if staging.exists() or staging.is_symlink():
        if not staging.is_file() or staging.is_symlink() or staging.stat().st_nlink != 1:
            raise ValueError("Invalid pending copy")
        staging.unlink()
    if not _clone(source, staging):
        if staging.exists():
            staging.unlink()
        # Reuse the native volume reserve. Copies are sequential, so admission
        # is repeated against actual remaining space before each allocation.
        preflight([(destination.parent, source.stat().st_size)])
        shutil.copyfile(source, staging)
    staging.chmod(0o600)
    with staging.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(staging, destination)


def _copy_tree(source, target, inventory):
    target = _plain(target)
    private_dir(target)
    for name in inventory["directories"]:
        private_dir(_plain(target / name))
    for name, expected in inventory["files"].items():
        destination = target / name
        private_dir(_plain(destination.parent))
        if destination.exists() and (
            destination.is_symlink() or not destination.is_file()
            or destination.stat().st_nlink != 1
        ):
            raise ValueError("Invalid recovery destination")
        if not destination.exists() or (
            destination.stat().st_size != expected["bytes"]
            or _hash(destination) != expected["sha256"]
        ):
            _copy(source / name, destination)
        original = (source / name).stat()
        copied = destination.stat()
        if (original.st_dev, original.st_ino) == (copied.st_dev, copied.st_ino):
            raise ValueError("A hard link is not an independent recovery copy")


def _binding(store, config, work, night):
    work = _plain(work)
    from ..artifacts.storage import artifact_roots

    if work.parent.parent not in {Path(p).resolve() for p in artifact_roots(store.root)}:
        raise ValueError("Work is outside this installation's registered artifact roots")
    if night["model_id"] != store.model_id:
        raise ValueError("Foreign model cannot authorize retention")
    marker = work / "songe_work.json"
    if marker.is_symlink() or json.loads(marker.read_text()) != {
        "night": night["id"], "installation_id": store.get("installation_id")
    }:
        raise ValueError("Recovery requires exact work ownership")
    record = night["record"]
    if (
        work.name != f"night-{night['id']}"
        or work.parent.name != "versions"
        or _plain(record["work"]) != work
        or not record.get("configuration")
        or not record.get("base_fingerprint")
    ):
        raise ValueError("Recovery requires the original night/config/base binding")
    from ..config import training_fingerprint
    from ..schedule import base_fingerprint

    if (training_fingerprint(config) != record["configuration"]
            or base_fingerprint(config) != record["base_fingerprint"]):
        raise ValueError("Current config/base cannot describe this original training round")
    return {
        "installation_id": store.get("installation_id"),
        "data_root": str(store.root.resolve()),
        "model_id": store.model_id,
        "night": night["id"],
        "source_work": str(work),
        "configuration": record["configuration"],
        "base_fingerprint": record["base_fingerprint"],
        "expected": record.get("expected"),
        "generation": record.get("generation"),
        "environment": record.get("environment"),
        # Base weights remain an explicit external dependency, not a copied model.
        "base_path": str(config.model),
    }


def _root(store, artifact):
    parent = _plain(artifact)
    root = parent / RECOVERY
    expected = {"installation_id": store.get("installation_id"),
                "data_root": str(store.root.resolve()), "schema": 1}
    marker = root / "owner.json"
    if root.exists():
        if (_plain(root) != root or not marker.is_file() or marker.is_symlink()
                or marker.stat().st_nlink != 1):
            raise ValueError("Unowned recovery root")
        if json.loads(marker.read_text()) != expected:
            raise ValueError("Foreign recovery root")
    else:
        private_dir(root)
        write_json(marker, expected)
        marker.chmod(0o600)
    return root


def _publish(pending, destination):
    _inventory(pending)  # Reject unsafe hard links before chmod touches any inode.
    manifest = json.loads((pending / "manifest.json").read_text())
    if _inventory(pending / "work") != manifest["inventory"]:
        raise ValueError("Recovery content/hash verification failed")
    private_tree(pending)
    for path in (pending / "work").rglob("*"):
        if path.is_file():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
    for path in sorted((p for p in pending.rglob("*") if p.is_dir()),
                       key=lambda p: len(p.parts), reverse=True):
        _sync_dir(path)
    write_json(pending / "complete.json", {"manifest_sha256": _hash(pending / "manifest.json")})
    (pending / "complete.json").chmod(0o600)
    os.rename(pending, destination)
    _sync_dir(destination.parent)
    return destination


def _sync_dir(path):
    if os.name != "nt":
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def verify(phase):
    """Verify content, not file presence. Never loads a model or changes SQLite."""
    phase = _plain(phase)
    for path in (phase / "manifest.json", phase / "complete.json"):
        if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError("Recovery metadata cannot be linked outside its owned path")
    manifest = json.loads((phase / "manifest.json").read_text())
    if json.loads((phase / "complete.json").read_text()) != {
        "manifest_sha256": _hash(phase / "manifest.json")
    } or _inventory(phase / "work") != manifest["inventory"]:
        raise ValueError("Recovery package is incomplete or damaged")
    return manifest


def _slot_key(binding):
    # Mutable config/current/base paths may reject the round, never split it.
    return _digest({key: binding[key] for key in (
        "installation_id", "data_root", "model_id", "night", "source_work")})


def _pruned_accepted(work, saved, current, retained):
    original = saved["inventory"]
    if (not set(current["directories"]) <= set(original["directories"])
        or any(original["files"].get(name) != info
               for name, info in current["files"].items())):
        raise ValueError("Accepted work changed beyond verified pruning")
    # Reuse collect_work's exact native keep set: all adapters, but only
    # serving/protected exports. A superseded rebuildable export may be pruned.
    if retained is None:
        raise ValueError("Accepted retention requires the native published keep set")
    for path in retained:
        path = Path(path).resolve()
        if path == work or path.is_relative_to(work):
            if not path.exists():
                raise ValueError("Published accepted path disappeared")
            relative = str(path.relative_to(work))
            for name, info in original["files"].items():
                if relative == "." or name == relative or name.startswith(relative + "/"):
                    if current["files"].get(name) != info:
                        raise ValueError("Published accepted adapter/export changed or disappeared")


def _retain(store, config, work, night, phase, move=False, retained=None):
    work = _plain(work)
    binding = _binding(store, config, work, night)
    slot = _root(store, work.parent.parent) / _slot_key(binding)
    private_dir(_plain(slot))
    destination, pending = slot / phase, slot / (phase + ".pending")
    _plain(destination)
    _plain(pending)
    # The first phase fixes the original binding for the entire round.
    for manifest_path in slot.glob("*/manifest.json"):
        if manifest_path.is_symlink() or manifest_path.stat().st_nlink != 1:
            raise ValueError("Invalid recovery binding metadata")
        if json.loads(manifest_path.read_text())["binding"] != binding:
            raise ValueError("Recovery round already has a different original binding")
    if destination.exists():
        existing = verify(destination)
        if existing["binding"] != binding:
            raise ValueError("Recovery binding changed")
        if phase == "terminal":
            current = _inventory(work)
            if night["status"] == "accepted":
                _pruned_accepted(work, existing, current, retained)
            elif current != existing["inventory"]:
                raise ValueError("Terminal recovery already exists with different content")
        # A completed phase is immutable. Never replace its previous proof.
        return destination
    inventory = _inventory(work)
    if not pending.exists():
        private_dir(pending)
        trained = verify(slot / "trained") if phase == "terminal" and (slot / "trained").exists() else None
        duplicate = [name for name, info in inventory["files"].items()
                     if trained and trained["inventory"]["files"].get(name) == info]
        manifest = {"schema": 1, "phase": phase, "binding": binding,
                    "night_evidence": night, "inventory": inventory,
                    "method": "same-volume-rename" if move else "clonefile-or-independent-copy",
                    "base_weights_copied": False,
                    "phases_at_capture": ["trained", "terminal"] if trained else [phase],
                    "duplicate_trained_paths": duplicate,
                    "duplicate_trained_bytes": sum(inventory["files"][p]["bytes"] for p in duplicate)}
        write_json(pending / "manifest.json", manifest)
        (pending / "manifest.json").chmod(0o600)
    else:
        manifest = json.loads((pending / "manifest.json").read_text())
        if manifest["binding"] != binding or manifest["inventory"] != inventory:
            raise ValueError("Pending retention source changed; preserve both for review")
    if move:
        if (pending / "work").exists():
            raise ValueError("Pending move needs recovery before another move")
        os.rename(work, pending / "work")
        _sync_dir(work.parent)
        _sync_dir(pending)
    else:
        _copy_tree(work, pending / "work", inventory)
        if _inventory(work) != inventory:
            raise ValueError("Recovery source changed during copying")
    return _publish(pending, destination)


@_capacity_wait
def protect_trained(store, config, work, night_id):
    """Call immediately after Journal.unit('trained'), before checkpoint pruning."""
    night = next(n for n in store.nights()
                 if n["id"] == night_id and n["model_id"] == store.model_id)
    work = Path(work)
    if not (work / "trained.json").is_file() or not (work / "adapter").is_dir():
        raise ValueError("A trained journal and actual adapter are required")
    weights = [p for p in (work / "adapter").rglob("*")
               if p.is_file() and p.suffix in {".safetensors", ".bin", ".pt", ".npz"}]
    if not any(p.stat().st_size for p in weights):
        raise ValueError("No actual adapter weights to retain")
    return _retain(store, config, work, night, "trained")


@_capacity_wait
def retain_terminal(store, config, work, night, *, move, retained=None):
    if night["status"] not in {"accepted", "failed", "rejected", "discarded", "waiting"}:
        raise ValueError("Only terminal work can leave its native path")
    return _retain(store, config, work, night, "terminal", move=move, retained=retained)


@_capacity_wait
def recover_pending(store, artifact):
    """Finish a post-rename crash, preserving ownership and content proofs.

    Interrupted copies resume only through the original retain call. A partial
    tree is never labeled complete and is never automatically removed.
    """
    root = Path(artifact) / RECOVERY
    if not root.exists():
        return []
    root = _root(store, artifact)
    recovered = []
    for pending in root.glob("*/terminal.pending"):
        manifest = json.loads((pending / "manifest.json").read_text())
        binding = manifest["binding"]
        if (binding["model_id"] != store.model_id
            or binding["installation_id"] != store.get("installation_id")
            or binding["data_root"] != str(store.root.resolve())
            or pending.parent.name != _slot_key(binding)):
            continue
        destination = pending.with_name("terminal")
        if not destination.exists() and (pending / "work").is_dir():
            recovered.append(_publish(pending, destination))
    return recovered


@_capacity_wait
def restore_copy(phase, destination):
    """Restore into a new path only; DB/status/current/config are untouched."""
    manifest = verify(phase)
    destination = _plain(destination)
    if destination.exists():
        raise FileExistsError(destination)
    pending = destination.with_name(destination.name + ".restore-pending")
    if pending.exists():
        raise FileExistsError(pending)
    _copy_tree(Path(phase) / "work", pending, manifest["inventory"])
    if _inventory(pending) != manifest["inventory"]:
        raise ValueError("Restored content does not match retained hashes")
    os.rename(pending, destination)
    _sync_dir(destination.parent)
    return manifest["binding"]
