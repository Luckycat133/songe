"""Tests for reporting the running night's canonical model_id in api.snapshot and status.activity."""

import json
from types import SimpleNamespace

from songe.api import snapshot
from songe.models import registry
from songe.status import activity


def _register_two_models(config, store):
    registry.migrate(config, store)
    registry.observe(config, store, "org/model-a")
    registry.observe(config, store, "org/model-b")
    registry.support(store, "org/model-a", "trainable")
    registry.support(store, "org/model-b", "trainable")
    with store.connect() as db:
        row = db.execute("SELECT config FROM models WHERE id=?", ("org/model-b",)).fetchone()
        merged = json.loads(row["config"]) | {"accumulation": 7}
        db.execute("UPDATE models SET config=? WHERE id=?", (json.dumps(merged), "org/model-b"))


def test_snapshot_prefers_running_night_model_id_over_missing_or_stale_scheduler_model(config, store):
    _register_two_models(config, store)
    store.scoped("org/model-b").night(
        None,
        status="running",
        phase="train",
        progress=0.5,
        record={"data_progress": {"phase": "train", "completed": 14, "total": 28}},
    )

    # Scheduler has no active_model
    snap_none = snapshot(
        config,
        store,
        scheduler=SimpleNamespace(active_model=None, process=object(), reason="Working"),
        live=True,
    )
    assert snap_none["training"]["step"] == 2
    assert snap_none["training"]["total_steps"] == 4
    assert "model-b" in snap_none["training_model"]
    assert "model-b" in snap_none["activity"]["model"]

    # Scheduler still holds stale model-a while night is running model-b
    snap_stale = snapshot(
        config,
        store,
        scheduler=SimpleNamespace(active_model="org/model-a", process=object(), reason="Working"),
        live=True,
    )
    assert snap_stale["training"]["step"] == 2
    assert "model-b" in snap_stale["training_model"]
    assert "model-b" in snap_stale["activity"]["model"]


def test_snapshot_uses_canonical_model_id_not_alias_for_config_lookup(config, store, monkeypatch):
    _register_two_models(config, store)
    store.scoped("org/model-b").night(
        None,
        status="running",
        phase="train",
        progress=0.25,
        record={"data_progress": {"phase": "train", "completed": 7, "total": 21}},
    )
    monkeypatch.setattr(
        "songe.models.names.catalog",
        lambda _cfg, _store: {"org/model-a": "songe/alias-a", "org/model-b": "songe/alias-b"},
    )
    snap = snapshot(
        config,
        store,
        scheduler=SimpleNamespace(active_model=None, process=object(), reason="Working"),
        live=True,
    )
    # Must look up org/model-b's accumulation=7 (not fallback default=4) and alias on output.
    assert snap["training"]["step"] == 1
    assert snap["training"]["total_steps"] == 3
    assert snap["training_model"] == "songe/alias-b"
    assert snap["training"]["model"] == "songe/alias-b"
    assert snap["activity"]["model"] == "songe/alias-b"


def test_ready_night_and_calibrating_precedence(config, store):
    _register_two_models(config, store)
    models = [
        {"id": "org/model-a", "name": "model-a", "enabled": True, "support": "trainable"},
        {"id": "org/model-b", "name": "model-b", "enabled": True, "support": "trainable"},
    ]
    # Ready night takes precedence over active_model and scheduler.active_model.
    act_ready = activity(
        config,
        store,
        SimpleNamespace(active_model="org/model-a", reason="Ready"),
        None,
        models,
        live=True,
        ready={"model_id": "org/model-b", "status": "ready"},
        active_model="org/model-a",
    )
    assert act_ready["model"] == "org/model-b"

    # When calibrating with no running night, scheduler.active_model is used.
    snap_cal = snapshot(
        config,
        store,
        scheduler=SimpleNamespace(
            active_model="org/model-a",
            process=object(),
            calibrating=True,
            reason="Calibrating",
        ),
        live=True,
    )
    assert snap_cal["training"]["phase"] == "calibrate"
    assert "model-a" in snap_cal["training_model"]
    assert "model-a" in snap_cal["activity"]["model"]
