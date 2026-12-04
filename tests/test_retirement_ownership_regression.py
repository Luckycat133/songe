"""Retirement rebuild decisions use the same actual learner ownership as training."""

import json
import tempfile
import unittest
from pathlib import Path

from songe.config import Config
from songe.log import Store
from songe.schedule import rebuild_reason

A, B = "cpu-fixture/q36", "cpu-fixture/q38"


class RetirementOwnership(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.store = Store(Path(self.temp.name) / "installation")
        with self.store.connect() as db:
            for model in (A, B):
                db.execute(
                    "INSERT INTO models(id,config,enabled,support,learning_level) "
                    "VALUES (?,?,1,'trainable','all')",
                    (model, json.dumps({"public_model": model})),
                )
        self.a, self.b = self.store.scoped(A), self.store.scoped(B)
        self.config = Config(model_key=A, learning="dreams")

    def step(self, model, name, *, retired=None, recorded=50):
        exchange = self.store.record(
            "/v1/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "CPU fixture"}]},
            {
                "model": model,
                "choices": [
                    {"message": {"role": "assistant", "content": "CPU fixture"}}
                ],
            },
            binding=model + ":base",
        )
        with self.store.connect() as db:
            db.execute(
                "UPDATE exchanges SET recorded_at=? WHERE id=?", (recorded, exchange)
            )
            db.execute(
                "INSERT INTO steps(id,conversation,split,payload,retired_at) VALUES (?,?,'train',?,?)",
                (
                    name,
                    name,
                    json.dumps(
                        {
                            "id": name,
                            "conversation": name,
                            "source_id": exchange,
                            "hindsight": [{"role": "user", "content": "CPU feedback"}],
                        }
                    ),
                    retired,
                ),
            )

    def test_foreign_retirement_never_rebuilds_this_model(self):
        self.step(A, "own-active")
        self.step(B, "foreign-retired", retired=100)
        self.assertEqual(self.a.retirement_fraction(), 0)
        self.assertEqual(self.b.retirement_fraction(), 1)
        self.assertIsNone(rebuild_reason(self.config, self.a))

    def test_own_retirement_still_triggers_at_original_threshold(self):
        self.step(A, "own-active")
        self.step(A, "own-retired", retired=100)
        self.step(B, "foreign-active")
        self.assertEqual(self.a.retirement_fraction(), 0.5)
        self.assertEqual(
            rebuild_reason(self.config, self.a), "many experiences retired"
        )
        self.assertEqual(self.b.retirement_fraction(), 0)

    def test_retirement_before_last_rebuild_does_not_retrigger(self):
        self.step(A, "own-active")
        self.step(A, "already-rebuilt", retired=100)
        self.a.set("rebuilt_at", 100)
        self.assertEqual(self.a.retirement_fraction(), 0)
        self.assertIsNone(rebuild_reason(self.config, self.a))

    def test_learning_cutoff_and_disabled_scope_are_respected(self):
        self.step(A, "before-cutoff", retired=100, recorded=10)
        self.step(A, "after-cutoff", recorded=30)
        with self.store.connect() as db:
            db.execute(
                "UPDATE models SET learning_level='new',learning_cutoff=20 WHERE id=?",
                (A,),
            )
        self.assertEqual(self.a.retirement_fraction(), 0)
        with self.store.connect() as db:
            db.execute("UPDATE models SET learning_level='off' WHERE id=?", (A,))
        self.assertEqual(self.a.retirement_fraction(), 0)

    def test_unscoped_administrative_history_remains_global(self):
        self.step(A, "own-active")
        self.step(B, "foreign-retired", retired=100)
        self.assertEqual(self.store.retirement_fraction(), 0.5)


if __name__ == "__main__":
    unittest.main()
