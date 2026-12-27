import json
from pathlib import Path
from types import SimpleNamespace

from songe.artifacts.storage import MARKER, artifact_roots, collect_scratch


def _make_store(tmp_path: Path, installation_id: str = "inst-1"):
    root = tmp_path / "data_root"
    root.mkdir()
    (root / "store.json").write_text(
        json.dumps({"installation_id": installation_id}), encoding="utf-8"
    )
    return SimpleNamespace(
        root=root,
        get=lambda key: installation_id if key == "installation_id" else None,
    )


def test_artifact_roots_skips_symlink_root_and_symlink_marker(tmp_path: Path):
    from songe.log import Store

    store = _make_store(tmp_path)
    root = store.root
    installation_id = Store(root).get("installation_id")
    external_root = tmp_path / "external_root"
    external_root.mkdir()
    valid_marker = external_root / MARKER
    valid_marker.write_text(
        json.dumps({"installation_id": installation_id, "data_root": str(root.resolve())}),
        encoding="utf-8",
    )

    symlink_root = tmp_path / "symlink_root"
    symlink_root.symlink_to(external_root, target_is_directory=True)

    symlink_marker_dir = tmp_path / "symlink_marker_dir"
    symlink_marker_dir.mkdir()
    (symlink_marker_dir / MARKER).symlink_to(valid_marker)

    valid_root = tmp_path / "valid_root"
    valid_root.mkdir()
    (valid_root / MARKER).write_text(
        json.dumps({"installation_id": installation_id, "data_root": str(root.resolve())}),
        encoding="utf-8",
    )

    (root / "artifact-roots.json").write_text(
        json.dumps([str(symlink_root), str(symlink_marker_dir), str(valid_root)]),
        encoding="utf-8",
    )

    roots = list(artifact_roots(root))
    assert roots == [root.resolve(), valid_root]


def test_collect_scratch_refuses_lexical_traversal_fusing_destination(tmp_path: Path):
    store = _make_store(tmp_path)
    root = store.root
    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "target"
    target.mkdir()
    (target / "keep.txt").write_text("do not delete", encoding="utf-8")

    staging = root / ".target-abc"
    staging.mkdir()
    traversal_dest = root / ".." / ".." / "outside" / "target"
    (staging / "songe_fusing.json").write_text(
        json.dumps(
            {
                "adapter": str(root / "missing_work" / "adapter"),
                "destination": str(traversal_dest),
            }
        ),
        encoding="utf-8",
    )

    collect_scratch(store)

    assert staging.exists()


def test_collect_scratch_refuses_symlink_fusing_and_symlink_work_marker(tmp_path: Path):
    store = _make_store(tmp_path)
    root = store.root

    # Case 1: songe_fusing.json is a symlink
    outside_marker = tmp_path / "outside_fusing.json"
    outside_marker.write_text(
        json.dumps(
            {
                "adapter": str(root / "missing" / "adapter"),
                "destination": str(root / "dest1"),
            }
        ),
        encoding="utf-8",
    )
    staging1 = root / ".dest1-111"
    staging1.mkdir()
    (staging1 / "songe_fusing.json").symlink_to(outside_marker)

    # Case 2: work/songe_work.json is a symlink pointing to an owned lease
    owned_lease = tmp_path / "owned_work.json"
    owned_lease.write_text(json.dumps({"installation_id": "inst-1"}), encoding="utf-8")
    work_dir = root / "work2"
    work_dir.mkdir()
    (work_dir / "songe_work.json").symlink_to(owned_lease)
    staging2 = root / ".dest2-222"
    staging2.mkdir()
    (staging2 / "songe_fusing.json").write_text(
        json.dumps(
            {
                "adapter": str(work_dir / "adapter"),
                "destination": str(root / "dest2"),
            }
        ),
        encoding="utf-8",
    )

    collect_scratch(store)

    assert staging1.exists()
    assert staging2.exists()


def test_collect_scratch_removes_legitimate_local_fusing_with_missing_work(tmp_path: Path):
    store = _make_store(tmp_path)
    root = store.root
    staging = root / ".model-999"
    staging.mkdir()
    (staging / "songe_fusing.json").write_text(
        json.dumps(
            {
                "adapter": str(root / "gone_work" / "adapter"),
                "destination": str(root / "model"),
            }
        ),
        encoding="utf-8",
    )

    collect_scratch(store)

    assert not staging.exists()
