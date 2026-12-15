"""Config schema 7: the measured Deep Dream settings and the passes setting."""

import json
from collections import Counter
from dataclasses import replace

import pytest

from songe.backends import Interrupted
from songe.backends.training import sample_plan, train
from songe.config import OLD_DEFAULTS_7, TRAINING_KEYS, Config
from songe.log import Store
from songe.memory import Snapshot
from songe.models import registry
from songe.sleep import worker
from songe.sleep.calibration_state import can_train, policy_key
from songe.sleep.sizing import choose_size
from songe.storage import private_dir
from tests.test_data_cycles import ScalarBackend, steps
from tests.test_data_cycles import cycle as cycle  # noqa: F401 (fixture)
from tests.test_dreams_cycle import Model
from tests.test_dreams_cycle import dreams as dreams  # noqa: F401 (fixture)

NEW = {
    "learning_rate": 6e-5,
    "response_tokens": 512,
    "hindsight_tokens": 2048,
    "practice_per_signal": 8,
}


def test_new_defaults():
    config = Config()
    assert {k: getattr(config, k) for k in NEW} == NEW
    assert config.passes == 4 and config.config_schema == 7
    assert "passes" in TRAINING_KEYS


def test_schema_7_moves_saved_old_defaults_and_keeps_choices(tmp_path):
    path = tmp_path / "config.toml"
    # Config.save writes every field, so an untouched installation carries
    # copies of the old defaults; they follow the new ones.
    Config(**OLD_DEFAULTS_7, config_schema=6).save(tmp_path)
    assert "learning_rate = 5e-06" in path.read_text(encoding="utf-8")
    config = Config.load(tmp_path)
    assert {k: getattr(config, k) for k in NEW} == NEW
    assert config.config_schema == 7
    # Explicit choices survive.
    path.write_text(
        "config_schema = 6\nlearning_rate = 2e-5\nresponse_tokens = 256\n"
        "hindsight_tokens = 1024\npractice_per_signal = 5\n",
        encoding="utf-8",
    )
    chosen = Config.load(tmp_path)
    assert (
        chosen.learning_rate,
        chosen.response_tokens,
        chosen.hindsight_tokens,
        chosen.practice_per_signal,
    ) == (2e-5, 256, 1024, 5)
    # Migrations run once: on schema 7 the old values are explicit choices.
    path.write_text(
        "config_schema = 7\nlearning_rate = 5e-6\nresponse_tokens = 128\n",
        encoding="utf-8",
    )
    kept = Config.load(tmp_path)
    assert (kept.learning_rate, kept.response_tokens) == (5e-6, 128)


def test_passes_is_validated(tmp_path):
    (tmp_path / "config.toml").write_text("passes = 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="passes"):
        Config.load(tmp_path)
    (tmp_path / "config.toml").write_text("passes = 2\n", encoding="utf-8")
    assert Config.load(tmp_path).passes == 2


def test_a_models_saved_response_window_follows_the_new_default(tmp_path):
    """A model's row saves every MODEL_FIELDS value; its copy of 128 would
    otherwise outrank the new 512 for good."""
    root = tmp_path / "old"
    root.mkdir()
    old = Config(model=str(root / "weights"), base_identifier="legacy", response_tokens=128)
    store = Store(root)
    registry.migrate(old, store)
    assert registry.find(store, "legacy")["config"]["response_tokens"] == 128
    # As an installation from before schema 7: neither migration has run.
    store.set(registry.SETTINGS_SCHEMA_KEY, 0)
    old.config_schema = 6
    old.save(root)
    registry.migrate(Config.load(root), store)
    assert "response_tokens" not in registry.find(store, "legacy")["config"]
    assert Config.for_model(root, "legacy").response_tokens == 512
    # An installation-wide choice of 128 applies to the model again.
    (root / "config.toml").write_text(
        (root / "config.toml").read_text(encoding="utf-8").replace(
            "config_schema = 6", "config_schema = 7"
        ),
        encoding="utf-8",
    )
    assert Config.for_model(root, "legacy").response_tokens == 128
    # Once only: a value saved after the migration is the model's own.
    with store.connect() as db:
        db.execute(
            "UPDATE models SET config=? WHERE id=?",
            (json.dumps({"response_tokens": 128}), "legacy"),
        )
    registry.migrate(Config.load(root), store)
    assert registry.find(store, "legacy")["config"]["response_tokens"] == 128


# ---- passes ----------------------------------------------------------------


def test_plan_is_passes_times_the_pool_with_rehearsal_in_every_pass():
    pool, anchors = steps(6), steps(10, 100)
    one = sample_plan(pool, anchors, 0.25)
    four = sample_plan(pool, anchors, 0.25, 4)
    practice = [index for anchor, index in four if not anchor]
    assert practice == list(range(6)) * 4
    # Rehearsal keeps its share of each pass, moving on through the anchors.
    assert sum(a for a, _ in four) == 4 * sum(a for a, _ in one) == 8
    per_pass = [
        sum(a for a, _ in four[i * len(four) // 4 : (i + 1) * len(four) // 4])
        for i in range(4)
    ]
    assert per_pass == [2, 2, 2, 2]
    assert [i for a, i in four if a] == list(range(8))
    # A full share is one pass over the anchors per pass over the pool.
    assert sum(a for a, _ in sample_plan(pool, anchors, 1, 3)) == 30
    assert sample_plan(pool, anchors, 0.25, 1) == one


def test_passes_train_each_scene_again_under_its_own_id(config, tmp_path):
    config.accumulation, config.anchor_fraction, config.passes = 2, 0, 3
    pool, clock = steps(4), [0]
    backend = ScalarBackend(config, clock)
    result = train(backend, pool, [], private_dir(tmp_path / "work"), lambda *_: None)
    assert result["iterations"] == 6 and result["samples_trained"] == 12
    # The same scenes each pass, each time with a fresh seed (fresh answer).
    assert [sid for sid, _ in backend.seen] == [s["id"] for s in pool] * 3
    assert len({seed for _, seed in backend.seen}) == 12
    # What is marked trained is the scene's own id, once.
    assert result["steps_learned"] == 4
    assert result["trained_revisions"] == {s["id"]: s["source_id"] for s in pool}


def test_a_run_interrupted_mid_pass_resumes_there(config, tmp_path):
    config.accumulation, config.anchor_fraction, config.passes = 2, 0.25, 4
    pool, anchors, clock = steps(5), steps(3, 100), [0]
    backend = ScalarBackend(config, clock)
    work = private_dir(tmp_path / "work")
    calls = []

    def interrupt(completed, total, live=None):
        calls.append(completed)
        if len(calls) == 5:  # inside the second pass
            raise Interrupted("traffic")

    with pytest.raises(Interrupted):
        train(backend, pool, anchors, work, interrupt)
    cursor = json.loads((work / "checkpoint.json").read_text(encoding="utf-8"))["sample_cursor"]
    plan = sample_plan(pool, anchors, 0.25, 4)
    assert 5 < sum(not anchor for anchor, _ in plan[:cursor]) < 10
    # A later slice (even with another passes value: the saved plan is fixed)
    # takes up the same plan at the same place.
    resumed = ScalarBackend(replace(config, passes=1), clock)
    result = train(resumed, pool, anchors, work, lambda *_: None)
    seen = backend.seen + resumed.seen
    assert len(seen) == len(plan) == 27
    assert Counter(sid for sid, _ in seen if int(sid) < 100) == {s["id"]: 4 for s in pool}
    assert [seed for _, seed in seen] == list(range(7613, 7613 + len(plan)))
    assert result["steps_learned"] == 5
    assert sorted(result["trained_revisions"]) == sorted(s["id"] for s in pool)


def test_a_dream_trains_its_pool_passes_times_and_marks_scene_ids(dreams):  # noqa: F811
    config, store = dreams
    config.passes = 3
    result = worker.run(config, store)
    (trained,) = Model.pools
    # The pool handed to training is one entry per scene; the plan repeats it.
    assert sorted(trained) == ["practice:sig0#v1", "practice:sig1#v1", "practice:sig2#v1"]
    record = store.nights()[-1]["record"]
    assert record["samples"]["practice"] == 3 * 3 and record["samples"]["passes"] == 3
    assert record["pool_size"] == 3
    assert set(record["practice_revisions"]) == set(trained)
    assert result["iterations"] > 0


def test_hindsight_cycles_train_once(cycle, config, store):  # noqa: F811
    """passes is a Deep Dream setting; a hindsight cycle keeps one pass
    (replay across cycles plays that role)."""
    config.passes = 4
    assert config.learning == "hindsight"
    worker.run(config, store)
    samples = store.nights()[-1]["record"]["samples"]
    assert samples["passes"] == 1 and samples["practice"] == 3


# ---- sizing with the larger answer window ----------------------------------


def rows(response):
    return [
        {
            "sequence": n,
            "response_tokens": response,
            "token_chunk": c,
            "accumulation": 1,
            "host_peak_bytes": 1000 + 10 * n + 20 * response + c,
            "device_peak_bytes": 0,
            "step_seconds": 1.0,
        }
        for n in (1024, 4096)
        for c in (1, 32)
    ]


def test_a_larger_answer_window_is_measured_before_it_trains(config, monkeypatch):
    monkeypatch.setattr("songe.sleep.sizing.RAM_RESERVE_FRACTION", 0)
    config = replace(config, max_sequence=4096, response_tokens=512, token_chunk=32)
    old = replace(config, response_tokens=128)
    # Calibration for 128 is stale for 512: the policy changes, so it is
    # measured again, and until then nothing is admitted (no guessing).
    assert policy_key(old) != policy_key(config)
    measured_old = {"rows": rows(128)}
    assert not can_train(config, measured_old)
    assert choose_size(config, measured_old, Snapshot(10**6, 10**6), {}) is None
    # Measured at 512: the whole window is reserved, and it costs more memory
    # than the 128 window at the same length.
    measured = {"rows": rows(512)}
    assert can_train(config, measured)
    big = choose_size(config, measured, Snapshot(10**6, 10**6), {})
    small = choose_size(old, measured_old, Snapshot(10**6, 10**6), {})
    assert big["response_tokens"] == 512
    assert big["max_sequence"] >= 1024 - 512 + 512
    assert big["host_bytes"] > small["host_bytes"]
    # Where only the short window fits (its smallest measured size needs
    # 13,801 bytes here, the long one's 21,481), the long one waits for
    # memory rather than training with a cut answer.
    tight = 15_000
    assert choose_size(old, measured_old, Snapshot(10**6, tight), {}) is not None
    assert choose_size(config, measured, Snapshot(10**6, tight), {}) is None
    assert choose_size(config, measured, Snapshot(10**6, 21_481), {})["max_sequence"] == 1024
