"""Process-wide MLX allocator budget; no accelerator imports or side effects.

OS available memory is additional headroom, not the total allocator budget.
macOS available includes inactive pages: cached buffers may overlap it, so
cache telemetry is deliberately NOT added a second time. Admission and OS
pressure guards remain separate and unchanged.
"""
import math

ALLOCATOR_POLICY = "clear-unused-cache-then-active-plus-available-v1"


def _number(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(name + " must be numeric")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(name + " must be finite and nonnegative")
    return value


def process_budget(total_bytes, available_bytes, fraction, active_bytes, cache_bytes):
    """Return bounded budget and sanitized metadata, never change an allocator.

    active/cache are MLX process telemetry, not an additional reservation.
    Cache is retained in the trace but excluded from incremental headroom.
    The fraction remains a hard cap even if resident arrays exceed it.
    """
    total = _number(total_bytes, "total_bytes", positive=True)
    available = _number(available_bytes, "available_bytes")
    active = _number(active_bytes, "active_bytes")
    cache = _number(cache_bytes, "cache_bytes")
    fraction = _number(fraction, "fraction", positive=True)
    if fraction > 1 or available > total:
        raise ValueError("fraction must be <=1 and available must be <=total")
    limit = int(min(total * fraction, available + active))
    return {"policy":ALLOCATOR_POLICY, "total_bytes":int(total),
            "available_bytes":int(available), "fraction":fraction,
            "owned_active_bytes":int(active), "owned_cache_bytes":int(cache),
            "cache_added_bytes":0, "limit_bytes":limit}


def budget_after_cache_release(mx, probe, fraction):
    """Release unused allocator buffers BEFORE sampling OS headroom.

    The learner owns this process; active model/KV arrays are not released.
    No wired limit, resource admission or physical memory guard is changed.
    """
    before = _number(mx.get_cache_memory(), "cache_before_bytes")
    mx.clear_cache()
    hardware = probe()
    if not hardware.available:
        return None
    budget = process_budget(
        hardware.total_gb * 1e9, hardware.free_gb * 1e9, fraction,
        mx.get_active_memory(), mx.get_cache_memory(),
    )
    budget["cache_before_bytes"] = int(before)
    budget["cache_after_bytes"] = budget["owned_cache_bytes"]
    return budget
