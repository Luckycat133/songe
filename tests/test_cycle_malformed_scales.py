from songe.cycle import gate_entries


def test_gate_entries_ranks_zero_heldout_change_ahead_of_negative_and_none():
    record = {
        "gate_values": {
            "before-0": {"held_out": 1.0, "general": 0.0, "count": 4},
            "scale-0.25-1": {"held_out": 0.8, "general": 0.01, "count": 4},
            "scale-0.5-1": {"held_out": 0.95, "general": 0.01, "count": 4},
            "scale-1.0-1": {"held_out": 0.6, "general": 0.02, "count": 4},
        },
        "scale_evaluations": {
            "1.0": {"heldout_change": None},
            "0.5": {"heldout_change": -0.05},
            "0.25": {"heldout_change": 0.0},
        },
    }

    before, after = gate_entries(record)
    assert before == record["gate_values"]["before-0"]
    assert after == record["gate_values"]["scale-0.25-1"]
