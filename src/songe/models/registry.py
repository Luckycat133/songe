"""Per-model learners over one local experience log.

Discovery is read-only. Support is established by the existing guarded
conversion/calibration, never by an architecture or parameter-count heuristic.
"""

import json
import logging
import time
from dataclasses import asdict, replace
from pathlib import Path

from ..steps import digest
from .names import public_name

# Serving and scheduling policy remain installation-wide. Only these measured
# dimensions and bindings may vary between learners.
MODEL_FIELDS = {
    "model",
    "model_ref",
    "base_identifier",
    "public_model",
    "artifact_kind",
    "context_window",
    "backend",
    "torch_options",
    "lora_targets",
    "max_sequence",
    "response_tokens",
    "token_chunk",
    "accumulation",
    "calibrated_step_seconds",
    "calibrated_score_seconds",
    "calibrated_peak_gb",
    "calibrated_host_gb",
    "calibrated_device_gb",
    "calibration_available",
}

# Optional per-model training overrides: inherited from installation config
# unless explicitly stored for a model.
OPTIONAL_MODEL_FIELDS = frozenset({
    "learning_rate",
})

LEARNING_LEVELS = ("off", "new", "all")

logger = logging.getLogger(__name__)


def decode(row):
    result = dict(row) | {"config": json.loads(row["config"])}
    result.setdefault("learning_level", "new" if row["enabled"] else "off")
    result.setdefault("learning_cutoff", None)
    result["enabled"] = result["learning_level"] != "off"
    return result


def entries(store):
    with store.connect() as db:
        exists = db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='models'"
        ).fetchone()
        if not exists:
            return []
        return [decode(r) for r in db.execute("SELECT * FROM models ORDER BY rowid")]


def find(store, model):
    with store.connect() as db:
        row = db.execute("SELECT * FROM models WHERE id=?", (model,)).fetchone()
        if row:
            return decode(row)
    rows = entries(store)
    exact = next(
        (row for row in rows if row["config"].get("public_model") == model), None
    )
    if exact or not model:
        return exact
    # The name `songe models` shows (Qwen3.5-4B for .../Qwen3.5-4B-MLX-4bit).
    from .library import model_name

    named = [row for row in rows if model_name(row["id"]).lower() == str(model).lower()]
    # An ambiguous name matches nothing here; materialize explains it.
    return named[0] if len(named) == 1 else None


def model_config(config, store, model):
    return model_config_with_keys(config, store, model)[0]


def model_config_with_keys(config, store, model):
    """Resolve the model config and report which saved keys were used or ignored."""
    row = find(store, model)
    if row is None:
        raise ValueError(f"Unknown model: {model}")
    saved = row["config"]
    allowed = MODEL_FIELDS | OPTIONAL_MODEL_FIELDS
    overrides = {
        key: value
        for key, value in saved.items()
        if key in allowed and (key not in OPTIONAL_MODEL_FIELDS or value is not None)
    }
    resolved = replace(config, **overrides, model_key=row["id"])
    # The GPUs the user chose for this model's Deep Dreams (set_gpus).
    chosen = store.scoped(row["id"]).get("gpus")
    if chosen is not None:
        resolved = replace(
            resolved, torch_options={**resolved.torch_options, "gpus": chosen}
        )
    return (resolved, frozenset(overrides), saved.keys() - allowed)


def save_config(config, store):
    raw = asdict(config)
    values = {k: v for k, v in raw.items() if k in MODEL_FIELDS}
    with store.connect() as db:
        row = db.execute(
            "SELECT config FROM models WHERE id=?", (config.model_key,)
        ).fetchone()
        existing = json.loads(row["config"]) if row else {}
        for key in OPTIONAL_MODEL_FIELDS:
            if key in existing and raw.get(key) is not None:
                values[key] = raw[key]
        db.execute(
            "UPDATE models SET config=? WHERE id=?",
            (json.dumps(values), config.model_key),
        )


def set_override(store, model, key, value):
    """Set or clear (value=None) an optional per-model training override."""
    import math

    if key not in OPTIONAL_MODEL_FIELDS:
        raise ValueError(f"Unsupported per-model override: {key}")
    row = find(store, model)
    if row is None:
        raise ValueError(f"Unknown model: {model}")
    saved = dict(row["config"])
    if value is None:
        saved.pop(key, None)
    else:
        if key == "learning_rate":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("learning_rate must be a positive number")
            value = float(value)
            if not math.isfinite(value) or value <= 0:
                raise ValueError("learning_rate must be a positive finite number")
        saved[key] = value
    with store.connect() as db:
        db.execute(
            "UPDATE models SET config=? WHERE id=?",
            (json.dumps(saved), row["id"]),
        )
    return find(store, row["id"])


def support(store, model, status, reason=""):
    if status not in {"pending", "trainable", "unsupported"}:
        raise ValueError("Invalid trainability status")
    with store.connect() as db:
        row = db.execute("SELECT support FROM models WHERE id=?", (model,)).fetchone()
        db.execute(
            "UPDATE models SET support=?,reason=? WHERE id=?", (status, reason, model)
        )
    if row and row[0] == "pending" and status != "pending":
        # Measured for the first time, on whichever path: the page says how
        # it ended, once (live: a restart mid-measuring skipped the note).
        import time

        store.scoped(model).set("machine_measured", {"at": time.time(), "support": status, "reason": reason})


def mark_chosen(store, model):
    """An explicit user choice; first use no longer switches learning on."""
    row = find(store, model)
    followed = store.get("followed_models", [])
    if row and row["id"] not in followed:
        store.set("followed_models", [*followed, row["id"]])


def enable(store, model, enabled):
    """Compatibility for the previous boolean local control contract."""
    if not isinstance(enabled, bool):
        raise ValueError("enabled must be true or false")
    return set_learning(store, model, "new" if enabled else "off")


def set_learning(store, model, level):
    if level not in LEARNING_LEVELS:
        raise ValueError("Learning level must be off, new, or all")
    if row := find(store, model):
        model = row["id"]
    with store.connect() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT * FROM models WHERE id=?", (model,)).fetchone()
        if not row:
            raise ValueError(f"Unknown model: {model}")
        if row["learning_level"] == level:
            if level != "off" and row["support"] == "unsupported":
                db.execute(
                    "UPDATE models SET support='pending',reason=? WHERE id=?",
                    ("Waiting to recheck measured trainability", model),
                )
                return True
            return False
        cutoff = time.time() if level == "new" else row["learning_cutoff"]
        db.execute(
            "UPDATE models SET enabled=?,learning_level=?,learning_cutoff=? WHERE id=?",
            (level != "off", level, cutoff, model),
        )
        scoped = store.scoped(model)
        scoped._invalidate_pending(db)
        # Start a fresh selection window. Versions and undo remain intact, but
        # replay/scoring cursors must not hide older data when choosing 'all'.
        db.execute("DELETE FROM pool WHERE model_id=?", (scoped.model_id,))
        db.execute("DELETE FROM scored_revisions WHERE model_id=?", (scoped.model_id,))
        for key in (
            "experience_watermark",
            "practice_revisions",
            "rejected_practice",
            "score_watermark",
            "unfit_samples",
            "teacher_gain",
        ):
            db.execute("DELETE FROM state WHERE key=?", (scoped.state_key(key),))
        if level != "off" and row["support"] == "unsupported":
            db.execute(
                "UPDATE models SET support='pending',reason=? WHERE id=?",
                ("Waiting to recheck measured trainability", model),
            )
    from ..sleep.lessons import prune_lessons

    prune_lessons(scoped)
    if level != "off":
        bring_to_front(store, model)
    return True


def auto_dream(store, row):
    """Whether Dreams start on their own for this model (in idle gaps).

    Off: nothing starts by itself, but Dream still runs one now and a Dream
    already started finishes in later idle gaps. A model that is not
    learning at all (level off, e.g. only found in the library) is off;
    otherwise on unless the user turned it off."""
    if row["learning_level"] == "off":
        return False
    value = store.scoped(row["id"]).get("auto_dream")
    return True if value is None else bool(value)


def set_gpus(store, model, gpus):
    """The GPUs this model's Deep Dreams may use: "all" (the default) or a
    list of GPU UUIDs. It trains on as few of them as hold the model
    (memory.gpus_needed)."""
    row = find(store, model)
    if not row:
        raise ValueError(f"Unknown model: {model}")
    if gpus != "all" and not (
        isinstance(gpus, list)
        and gpus
        and all(isinstance(g, str) and g.strip() for g in gpus)
    ):
        raise ValueError('gpus: "all" or a nonempty list of GPU ids')
    store.scoped(row["id"]).set("gpus", None if gpus == "all" else list(dict.fromkeys(gpus)))
    mark_chosen(store, row["id"])
    return find(store, row["id"])


def set_auto_dream(store, model, on):
    """Turn auto-dream on or off. Turning it on makes a library model learn
    from new conversations (what it learns from is Songe's decision: new
    practice, with older practice replayed for retention)."""
    row = find(store, model)
    if not row:
        raise ValueError(f"Unknown model: {model}")
    if on and row["learning_level"] == "off":
        set_learning(store, row["id"], "new")
    store.scoped(row["id"]).set("auto_dream", bool(on))
    mark_chosen(store, row["id"])
    return find(store, row["id"])


ORDER_KEY = "model_order"


def bring_to_front(store, model):
    """Turning learning on lists a model first; turning it off never moves it."""
    order = [m for m in store.get(ORDER_KEY, []) if m != model]
    store.set(ORDER_KEY, [model, *order])


def migrate(config, store):
    """Keep legacy ids, pointers, adapters, watermarks and undo in place."""
    for row in entries(store):
        from . import ModelRef
        from .library import is_embedding

        ref = row["config"].get("model_ref", {})
        if ref and is_embedding(
            ModelRef(
                config.upstream,
                row["id"],
                ref.get("format", "unknown"),
                Path(ref.get("path") or row["config"].get("model") or "/missing"),
                ref.get("architecture", ""),
            )
        ):
            if row["support"] != "unsupported" or row["reason"] != "embedding model":
                support(store, row["id"], "unsupported", "embedding model")
            continue
        # Earlier builds marked a memory-stopped calibration as unsupported;
        # that never meant the model cannot train, so measure it again.
        if row.get("support") == "unsupported" and str(
            row.get("reason", "")
        ).startswith(
            (
                "Calibration stopped at measured memory pressure",
                "Guarded calibration failed",
                "RuntimeError: Model fusion failed",
                "RuntimeError: Calibration child failed",
                "ModuleNotFoundError",
            )
        ):
            support(
                store,
                row["id"],
                "pending",
                "calibration paused · memory · retry when idle",
            )
    if entries(store):
        adopt_configured(config, store)
        return
    if not config.model:
        return
    model = (
        config.model_ref.get("serving_id")
        or config.base_identifier
        or config.public_model
    )
    register(config, store, model, legacy=True)


def same_weights(a, b):
    if not a or not b:
        return False
    try:
        return Path(a).resolve() == Path(b).resolve()
    except (OSError, ValueError):
        return a == b


def weights_of(row):
    saved = row["config"]
    return (saved.get("model_ref") or {}).get("path") or saved.get("model") or ""


def names_weights(row, config):
    """Whether a row and config.toml name the same weights, either by the
    discovered file (model_ref.path) or the trained base (model): an older
    install's row may know only one of the two."""
    saved = row["config"]
    ours = {(saved.get("model_ref") or {}).get("path"), saved.get("model")}
    theirs = {(config.model_ref or {}).get("path"), config.model}
    return any(same_weights(a, b) for a in ours for b in theirs)


def configured(config, store):
    """The registered model config.toml names (its model_ref, else model).

    Normally the primary learner; after a hand edit of config.toml it is the
    model the edit names, which the owned server must start with."""
    serving_id = (config.model_ref or {}).get("serving_id")
    rows = entries(store)
    return next(
        (row["id"] for row in rows if names_weights(row, config)),
        None,
    ) or next(
        (row["id"] for row in rows if serving_id and row["id"] == serving_id),
        None,
    )


def adopt_configured(config, store):
    """config.toml names the installation's model: a model it names that the
    registry does not know with its weights becomes a learner of its own.

    Live: a store made for Qwen3-4B, its config.toml then edited to name
    Qwen3-1.7B. The edited model was only registered as a name without
    weights (unsupported, forwarding only), so the owned mlx-lm server
    started the 4B again and every request for the 1.7B went to the unused
    server_source_url (502). The earlier model keeps its row, versions and
    undo; the primary learner is never rebound (its data is stored under
    the primary key, so rebinding would hand the 4B's history to the 1.7B).
    """
    from . import ModelRef

    values = config.model_ref or {}
    serving_id, path = values.get("serving_id"), values.get("path")
    if not serving_id or not path:
        return None
    if any(names_weights(row, config) for row in entries(store)):
        return None
    row = find(store, serving_id)
    if row and row["id"] == store.get("primary_model"):
        return None  # Its weights are its own; init alone binds them.
    if row and row["config"].get("model_ref"):
        logger.warning(
            "configured_model_conflict %s is registered with other weights"
            " · keep config.toml's model_ref or run songe init --model",
            serving_id,
        )
        return None
    if not Path(path).exists():
        logger.warning(
            "configured_model_missing config.toml names %s, which is not on"
            " this machine · fix model_ref.path or run songe init --model",
            path,
        )
        return None
    ref = ModelRef(
        values.get("upstream") or config.upstream,
        serving_id,
        values.get("format", "unknown"),
        Path(path),
        values.get("architecture", ""),
    )
    row = register(config, store, serving_id, ref)
    if config.public_model:
        # The edited name belongs to the edited model (agents ask for it);
        # an earlier model holding it gets the name of its own weights.
        for other in entries(store):
            if other["id"] != row["id"] and other["config"].get("public_model") == config.public_model:
                taken = {r["config"].get("public_model") for r in entries(store)}
                alias = public_name(weights_of(other) or other["id"])
                if alias in taken:
                    alias += f"-{digest(other['id'])[:8]}"
                moved = model_config(config, store, other["id"])
                moved.public_model = alias
                save_config(moved, store)
        selected = model_config(config, store, row["id"])
        selected.public_model = config.public_model
        save_config(selected, store)
    if row["support"] != "unsupported":
        set_learning(store, row["id"], "new")
    mark_chosen(store, row["id"])
    logger.info("adopted_configured_model %s", serving_id)
    return find(store, row["id"])


def register(config, store, model, ref=None, *, legacy=False):
    from .library import is_embedding

    if not isinstance(model, str) or not model.strip():
        raise ValueError("A nonempty model id is required")
    row = find(store, model)
    if row:
        if ref and not row["config"].get("model_ref"):
            selected = model_config(config, store, model)
            selected.model = str(ref.path)
            selected.model_ref = asdict(ref) | {"path": str(ref.path)}
            selected.save(store.root)
            support(store, model, "pending")
            ensure_base(store, model, ref)
        if ref and is_embedding(ref):
            support(store, model, "unsupported", "embedding model")
        return find(store, model)
    values = {k: v for k, v in asdict(config).items() if k in MODEL_FIELDS}
    if not legacy:
        alias = public_name(model)
        if any(row["config"].get("public_model") == alias for row in entries(store)):
            alias += f"-{digest(model)[:8]}"
        values.update(
            model=str(ref.path) if ref else "",
            model_ref=asdict(ref) | {"path": str(ref.path)} if ref else {},
            base_identifier=model,
            public_model=alias,
            artifact_kind="",
            calibration_available=False,
            calibrated_peak_gb=0,
            calibrated_host_gb=0,
            calibrated_device_gb=0,
            calibrated_step_seconds=0,
            calibrated_score_seconds=0,
        )
    state = "trainable" if legacy and config.calibration_available else "pending"
    explanation = "" if state == "trainable" else "Waiting for measured trainability"
    if not legacy and ref is None:
        state, explanation = "pending", "Waiting for local weights discovery"
    if ref and is_embedding(ref):
        state, explanation = "unsupported", "embedding model"
    with store.connect() as db:
        db.execute(
            "INSERT OR IGNORE INTO models(id,config,support,reason,learning_level,enabled,learning_cutoff) VALUES (?,?,?,?,?,?,?)",
            (
                model,
                json.dumps(values),
                state,
                explanation,
                "new" if legacy else "off",  # library models start off
                1 if legacy else 0,
                time.time(),
            ),
        )
        if legacy:
            db.execute(
                "INSERT OR IGNORE INTO state VALUES ('primary_model',?)",
                (json.dumps(model),),
            )
    scoped = store.scoped(model)
    if legacy:
        scoped.invalidate_pending()
    if not scoped.get("candidate_generation"):
        import uuid

        scoped.set("candidate_generation", str(uuid.uuid4()))
    if not legacy and ref:
        ensure_base(store, model, ref)
    return find(store, model)


def ensure_base(store, model, ref):
    scoped = store.scoped(model)
    if scoped.version():
        return
    base_id = f"base-{digest(model)[:16]}"
    scoped.add_version(
        {
            "id": base_id,
            "identifier": model,
            "artifact": str(ref.path),
            "adapter": None,
            "kind": "base"
            if ref.upstream == "vllm"
            else "gguf-full"
            if ref.format == "gguf"
            else "mlx-fused",
            "created": time.time(),
            "night": 0,
        }
    )
    scoped.swap(base_id, None)


def observe(config, store, model, refs=()):
    """A model used through Songe starts learning once (auto-follow).

    Library models start off; a model the user later switches off stays off.
    """
    # Startup already migrates the registry. Daily requests read fresh state,
    # but need not rescan every model's on-disk config or re-register a model
    # that has already been explicitly followed. Keep repair/ref paths intact.
    row = find(store, model)
    followed = store.get("followed_models", [])
    ref = next((r for r in refs if r.serving_id == model), None)
    if (row and row["id"] in followed and row["support"] != "unsupported"
            and ref is None):
        return row
    migrate(config, store)
    row = register(config, store, model, ref)
    followed = store.get("followed_models", [])
    if row and row["id"] not in followed:
        store.set("followed_models", [*followed, row["id"]])
        if row["learning_level"] == "off" and row["support"] != "unsupported":
            set_learning(store, row["id"], "new")
            row = find(store, row["id"])
    return row


def discover(config, upstream=None):
    from . import discovery

    if upstream and hasattr(upstream, "discover"):
        return upstream.discover()
    if config.upstream == "lmstudio":
        return discovery.loaded_lmstudio(
            discovery.lmstudio(folder=config.models_dir or None),
            config.lms,
            config.models_dir or discovery.lmstudio_downloads(),
        )
    if config.upstream == "ollama":
        return discovery.ollama(
            folder=config.ollama_models_dir or None, url=config.upstream_url
        )
    if config.upstream == "llamacpp":
        # As LlamaCPP.discover: the owned server may not be running.
        return discovery.llamacpp(config.server_source_url or config.upstream_url)
    return getattr(discovery, config.upstream)(config.upstream_url)


def resolve(store, model=None):
    models = entries(store)
    if model:
        row = find(store, model)
        if not row:
            raise ValueError(f"Unknown model: {model}")
        return row["id"]
    if len(models) == 1:
        return models[0]["id"]
    if models:
        raise ValueError("Choose a model: songe undo <model>")
    return None


def pending_work(config, scoped):
    from ..practice.pool import pending

    return pending(config, scoped)


def summaries(config, store):
    result = []
    for row in entries(store):
        scoped = store.scoped(row["id"])
        nights = scoped.nights()
        latest = next(
            (n for n in reversed(nights) if n["status"] in {"accepted", "rejected"}),
            None,
        )
        result.append(
            {
                "id": row["id"],
                "enabled": row["enabled"],
                "auto_dream": auto_dream(store, row),
                "learning_level": row["learning_level"],
                "learning_cutoff": row["learning_cutoff"],
                "support": row["support"],
                "status": "unsupported"
                if row["support"] == "unsupported"
                else "off"
                if not row["enabled"]
                else "learning",
                "reason": scoped.get("disk_wait")
                or scoped.get("child_error")
                or row["reason"],
                "pending": pending_work(model_config(config, store, row["id"]), scoped),
                "version": scoped.version(),
                "versions": scoped.versions(),
                "can_undo": bool(scoped.get("previous")),
                "last_result": (latest["record"].get("reason") or latest["status"])
                if latest
                else None,
                "last_trained": scoped.get("last_completed", 0),
                "last_update": scoped.get("last_completed") or latest["created"]
                if latest
                else None,
                "last_status": latest["status"] if latest else None,
            }
        )
    return result


def prepare(config, store, platform):
    """Called only inside the guarded calibration child, in an idle gap."""
    from ..backends import resolve_kind
    from ..platform import Rooted
    from . import ModelRef, trainable_base

    if not config.model_ref:
        if config.model and Path(config.model).is_dir():
            return  # Legacy installs already persist their native training base.
        raise ValueError("Local weights are not discoverable")
    from ..artifacts.storage import artifact_root

    ref = ModelRef(**(config.model_ref | {"path": Path(config.model_ref["path"])}))
    config.model = str(
        trainable_base(
            ref,
            resolve_kind(config, platform),
            Rooted(platform, store.root),
            artifact_directory=artifact_root(config, store),
            download=bool(store.get("download_original")),
        )
    )
    config.save(store.root)
