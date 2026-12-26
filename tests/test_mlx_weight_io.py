"""Pure-CPU tests for MLX weight I/O helpers, sharded mmap, and precompute."""

import json
import struct
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from songe.backends import mlx_weight_io as wio


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]):
    header = {}
    offset = 0
    chunks = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    header_bytes = json.dumps(header).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(chunks)
    path.write_bytes(payload)


def test_no_top_level_mlx_or_numpy_imports():
    mod_file = Path(wio.__file__).read_text(encoding="utf-8")
    for line in mod_file.splitlines():
        stripped = line.lstrip()
        if line == stripped and (
            stripped.startswith("import mlx")
            or stripped.startswith("from mlx")
            or stripped.startswith("import numpy")
            or stripped.startswith("from numpy")
        ):
            pytest.fail(f"Unexpected top-level import: {line}")


def test_drop_unused_vision():
    inner = types.SimpleNamespace(vision_tower="vt", visual="vis", vision_model=None)
    model = types.SimpleNamespace(model=inner, vision_tower="top_vt")
    assert wio._drop_unused_vision(model) is True
    assert inner.vision_tower is None
    assert inner.visual is None
    assert model.vision_tower is None
    assert wio._drop_unused_vision(model) is False


def test_indexed_safetensors_files(tmp_path: Path):
    assert wio.indexed_safetensors_files(tmp_path) is None
    index = {
        "weight_map": {
            "a.weight": "model-00001-of-00002.safetensors",
            "b.weight": "engram8-000.safetensors",
            "c.weight": "model-00001-of-00002.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    assert wio.indexed_safetensors_files(tmp_path) == [
        "engram8-000.safetensors",
        "model-00001-of-00002.safetensors",
    ]


def test_index_aware_weight_files_scopes_glob(tmp_path: Path):
    (tmp_path / "model-00001.safetensors").write_bytes(b"")
    index = {
        "weight_map": {
            "w0": "model-00001.safetensors",
            "w1": "engram8-000.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    import glob as std_glob

    fake_glob = types.SimpleNamespace(glob=std_glob.glob)
    fake_utils = types.SimpleNamespace(glob=fake_glob)
    fake_mlx_lm = types.SimpleNamespace(utils=fake_utils)
    with patch.dict(
        sys.modules,
        {"mlx_lm": fake_mlx_lm, "mlx_lm.utils": fake_utils},
    ):
        with wio.index_aware_weight_files(tmp_path):
            matched = fake_utils.glob.glob(str(tmp_path / "model*.safetensors"))
            assert matched == [
                str(tmp_path / "engram8-000.safetensors"),
                str(tmp_path / "model-00001.safetensors"),
            ]
        assert fake_utils.glob is fake_glob


def test_checkpoint_base_candidates_and_layer_index():
    cands = wio._checkpoint_base_candidates("model.layers.3.ple_embedding")
    assert "layers.3.ple_embedding" in cands
    assert "language_model.model.layers.3.ple_embedding" in cands
    assert wio._layer_index_of("language_model.model.layers.12.ple_embedding") == 12
    assert wio._layer_index_of("no_layer_here") is None


def test_shard_params_and_config_quantization(tmp_path: Path):
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization": {"group_size": 128, "bits": 8, "mode": "affine"}})
    )
    quant_map, defaults = wio._load_config_quantization(tmp_path)
    assert defaults == (128, 8, "affine")
    assert quant_map["bits"] == 8

    table = types.SimpleNamespace()
    qmap = {"base.ngram_embedding.shards.1": {"group_size": 32, "bits": 4, "mode": "affine"}}
    assert wio._shard_params(table, "prefix", "base", 1, qmap, defaults) == (32, 4, "affine")
    assert wio._shard_params(table, "prefix", "base", 0, qmap, defaults) == (128, 8, "affine")


def test_mmap_ngram_embeddings_missing_or_small(tmp_path: Path):
    fake_mx = types.SimpleNamespace()
    model = types.SimpleNamespace(named_modules=lambda: [])
    assert wio.mmap_ngram_embeddings(fake_mx, model, tmp_path) == 0
    (tmp_path / "model.safetensors.index.json").write_text('{"weight_map": {}}')
    assert wio.mmap_ngram_embeddings(fake_mx, model, tmp_path) == 0


def test_mmap_ngram_embeddings_without_mlx_returns_zero(tmp_path: Path):
    (tmp_path / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a.weight": "model-00001.safetensors"}}'
    )
    large_tensor = types.SimpleNamespace(
        weight=types.SimpleNamespace(nbytes=wio._NGRAM_MMAP_MIN_BYTES),
        scales=types.SimpleNamespace(nbytes=0),
        biases=types.SimpleNamespace(nbytes=0),
    )
    mod = types.SimpleNamespace(ngram_embedding=[large_tensor])
    model = types.SimpleNamespace(named_modules=lambda: [("m", mod)])
    fake_mx = types.SimpleNamespace()
    with patch.dict(sys.modules, {"mlx": None, "mlx.nn": None}):
        assert wio.mmap_ngram_embeddings(fake_mx, model, tmp_path) == 0


def test_precompute_ngram_embeddings_context_lifecycle():
    eval_calls = []

    class FakeMX:
        @staticmethod
        def stop_gradient(x):
            return x

        @staticmethod
        def eval(*args):
            eval_calls.append(args)

    class FakeEmb:
        _songe_mmapped = True
        _songe_precomputed = None

        def __call__(self, ids, cache=None):
            return ("emb", ids, cache)

    emb_mod = FakeEmb()
    layer = types.SimpleNamespace(ple=types.SimpleNamespace(ple_embedding=emb_mod))
    model = types.SimpleNamespace(layers=[layer])
    cache = ["c0"]

    with wio.precompute_ngram_embeddings(FakeMX, model, "ids", cache):
        assert emb_mod._songe_precomputed == ("emb", "ids", "c0")
        assert len(eval_calls) == 1

    assert emb_mod._songe_precomputed is None


def test_load_eager_bounded_non_darwin_falls_back(tmp_path: Path):
    called = []

    def fake_load(path):
        called.append(path)
        return ("model", "tok")

    with patch.object(sys, "platform", "linux"):
        res = wio.load_eager_bounded(types.SimpleNamespace(), fake_load, tmp_path)
    assert res == ("model", "tok")
    assert called == [tmp_path]


def test_uncached_weight_reads_non_darwin_noop(tmp_path: Path):
    fake_mx = types.SimpleNamespace(load=lambda *a, **kw: None)
    with patch.object(sys, "platform", "linux"):
        with wio.uncached_weight_reads(fake_mx, tmp_path) as report:
            assert report["enabled"] is False
            assert report["reads"] == []


def test_uncached_weight_reads_repo_id_degrades_cleanly():
    fake_mx = types.SimpleNamespace(load=lambda *a, **kw: None)
    with patch.object(sys, "platform", "darwin"):
        with wio.uncached_weight_reads(fake_mx, "mlx-community/nonexistent-repo-id") as report:
            assert report["enabled"] is False
            assert report["reads"] == []
    assert fake_mx.load is not None
