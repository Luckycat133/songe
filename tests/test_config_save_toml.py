from songe.config import Config


def test_save_load_model_ref_omits_none(tmp_path):
    cfg = Config(model_ref={"path": "/tmp/m", "revision": None})
    cfg.save(tmp_path)
    loaded = Config.load(tmp_path)
    assert loaded.model_ref == {"path": "/tmp/m"}


def test_save_load_nested_dict_round_trip(tmp_path):
    cfg = Config(
        model_ref={
            "path": "/tmp/m",
            "meta": {"arch": "qwen", "bits": 4, "extra": None},
        }
    )
    cfg.save(tmp_path)
    loaded = Config.load(tmp_path)
    assert loaded.model_ref == {
        "path": "/tmp/m",
        "meta": {"arch": "qwen", "bits": 4},
    }


def test_save_load_served_contexts_special_keys(tmp_path):
    cfg = Config(served_contexts={"org/model:latest": 8192})
    cfg.save(tmp_path)
    loaded = Config.load(tmp_path)
    assert loaded.served_contexts == {"org/model:latest": 8192}
