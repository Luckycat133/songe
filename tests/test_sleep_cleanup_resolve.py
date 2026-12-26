import json

from songe.config import Config
from songe.log import Store
from songe.sleep.cleanup import collect_derived, collect_work


def test_collect_work_resolves_symlinked_adapter_path_in_library(tmp_path):
    root = tmp_path / "data"
    store = Store(root)
    identity = store.get("installation_id")
    models_dir = tmp_path / "models"
    config = Config(models_dir=str(models_dir), publisher="songe")

    night_id = store.night(None, status="rejected")
    work = root / "versions" / f"night-{night_id}"
    work.mkdir(parents=True)
    real_adapter = work / "adapter"
    real_adapter.mkdir()
    (work / "songe_work.json").write_text(
        json.dumps({"installation_id": identity, "night": night_id}), encoding="utf-8"
    )

    # Create a symlink pointing to the work directory (mirrors /var -> /private/var).
    alias_root = tmp_path / "work-alias"
    alias_root.symlink_to(work, target_is_directory=True)
    aliased_adapter = alias_root / "adapter"

    artifact = models_dir / "songe" / "stale-fusion"
    artifact.mkdir(parents=True)
    (artifact / "songe_owned.json").write_text(
        json.dumps({"installation_id": identity, "adapter": str(aliased_adapter)}),
        encoding="utf-8",
    )

    collect_work(store, config)

    assert not artifact.exists()
    assert not work.exists()


def test_collect_derived_skips_symlinked_conversion_marker(tmp_path):
    root = tmp_path / "data"
    Store(root)
    work = root / "versions" / "night-1"
    work.mkdir(parents=True)

    real_marker_dir = tmp_path / "real"
    real_marker_dir.mkdir()
    real_marker = real_marker_dir / "songe_conversion.json"
    real_marker.write_text(json.dumps({"source": str(work)}), encoding="utf-8")

    decoy = root / "models" / "decoy"
    decoy.mkdir(parents=True)
    (decoy / "songe_conversion.json").symlink_to(real_marker)

    collect_derived(root, work.resolve(), [], set())

    assert decoy.exists()
