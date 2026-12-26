from songe.config import Config
from songe.cycle import checks, dream_report, gate_entries, result
from songe.log import Store


def test_cycle_helpers_tolerate_malformed_scale_evaluations(tmp_path):
    store = Store(tmp_path)
    config = Config()
    record = {
        "reason": "No adapter scale passed all checks",
        "gate_values": {
            "before-0": {"held_out": 1.0, "general": 0.0, "count": 4},
            "scale-0.5-1": {"held_out": 0.6, "general": 0.01, "count": 4},
            "scale-bad-2": {"held_out": 0.9, "general": 0.02, "count": 4},
        },
        "scale_evaluations": {
            "bad-scale": {"reason": "Not clearly better: better on 0, worse on 2", "heldout_change": "n/a"},
            "1.0": "corrupt-non-dict",
            "0.5": {
                "reason": "Looping answers increased",
                "heldout_change": 0.4,
                "general_drift": 0.01,
                "judged": [],
            },
            "0.25": {
                "reason": "Not clearly better: better on 1, worse on 1",
                "heldout_change": 0.1,
                "general_drift": 0.01,
                "judged": [],
            },
        },
    }

    before, after = gate_entries(record)
    assert before == record["gate_values"]["before-0"]
    assert after == record["gate_values"]["scale-0.5-1"]

    check_rows = checks(record, config, finished=True)
    health = next(row for row in check_rows if row["key"] == "health")
    assert health["passed"] is False
    assert health["text"] == "Looping answers increased"

    res = result({"status": "rejected", "record": record}, finished=True)
    assert res["outcome"] == "kept"
    assert res["reason"] == "repetition"

    report = dream_report(record, store, drift_limit=config.general_drift_limit)
    assert report is not None
    assert [entry["strength"] for entry in report["refused"]] == ["0.5", "0.25", "bad-scale"]


def test_cycle_helpers_handle_non_dict_scale_evaluations_container(tmp_path):
    store = Store(tmp_path)
    config = Config()
    record = {"reason": "No adapter scale passed all checks", "scale_evaluations": ["corrupt"]}

    assert gate_entries(record) == (None, None)
    assert checks(record, config, finished=True)
    res = result({"status": "rejected", "record": record}, finished=True)
    assert res["outcome"] == "kept"
    assert dream_report(record, store, drift_limit=config.general_drift_limit) is None
