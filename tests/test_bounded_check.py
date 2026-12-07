"""The Deep Dream check scores and judges a stable sample of each
conversation's moments, not all of them and not only the last ones."""

from songe.practice.pool import MOMENTS_PER_CONVERSATION, gate_moments, sampled
from songe.sleep import judged


def conversation(name, n):
    return [{"id": f"{name}-{i}", "conversation": name} for i in range(n)]


def test_a_stable_sample_spread_over_each_conversation():
    steps = conversation("a", 40) + conversation("b", 40) + conversation("c", 2)
    kept = gate_moments(steps)
    per = {}
    for s in kept:
        per.setdefault(s["conversation"], []).append(int(s["id"].split("-")[1]))
    assert {k: len(v) for k, v in per.items()} == {"a": 3, "b": 3, "c": 2}
    # Order kept; not simply the last moments.
    assert all(v == sorted(v) for v in per.values()) and per["a"] != [37, 38, 39]
    # The same choice every time.
    assert [s["id"] for s in gate_moments(steps)] == [s["id"] for s in kept]
    # 12 long conversations (live: 1,495 steps): 36 moments, not 1,495.
    many = [s for c in range(12) for s in conversation(str(c), 125)]
    assert len(gate_moments(many)) == 12 * MOMENTS_PER_CONVERSATION


def test_scoring_and_judging_use_the_same_moments():
    steps = conversation("a", 30) + conversation("b", 30)
    scored = {s["id"] for s in gate_moments(steps, judged.PER_UNIT)}
    assert {s["id"] for s in judged.moments(steps)} <= scored
    assert sampled(steps[:2], 3) == steps[:2]


def test_judged_filters_harness_and_tool_only_hindsight_and_interleaves_practice():
    bg_step = {
        "id": "r-bg",
        "conversation": "c-bg",
        "context": [
            {"role": "user", "content": "Run the test suite"},
            {"role": "user", "content": "<system-update>Today's date is now: Wed</system-update>"},
        ],
        "hindsight": [
            {
                "role": "user",
                "content": '<background-result kind="shell" id="sh_1" status="completed">ok</background-result>',
            }
        ],
    }
    tool_only = {
        "id": "r-tool",
        "conversation": "c-tool",
        "context": [{"role": "user", "content": "Check status"}],
        "hindsight": [{"role": "tool", "content": '{"exit_code": 0}'}],
    }
    mixed_real = {
        "id": "r-mixed",
        "conversation": "c-mixed",
        "context": [{"role": "user", "content": "Install packages"}],
        "hindsight": [
            {
                "role": "user",
                "content": "<system-reminder>hook</system-reminder>\nPlease use uv instead of pip.",
            }
        ],
    }
    html_user = {
        "id": "r-html",
        "conversation": "c-html",
        "context": [{"role": "user", "content": "Fix <div> layout"}],
        "hindsight": [{"role": "user", "content": "Keep the <div> semantic."}],
    }
    assert judged.guide_of(bg_step) == ""
    assert judged.request_of(bg_step) == "Run the test suite"
    assert judged.guide_of(tool_only) == ""
    assert judged.guide_of(mixed_real) == "Please use uv instead of pip."
    assert judged.guide_of(html_user) == "Keep the <div> semantic."

    many_real = [
        {
            "id": f"real-{i}",
            "conversation": f"rc-{i}",
            "hindsight": [{"role": "user", "content": f"feedback {i}"}],
        }
        for i in range(30)
    ]
    practice_units = [
        {
            "id": f"prac-{i}",
            "conversation": f"signal:s{i}",
            "practice": True,
            "lesson": f"lesson {i}",
            "hindsight": [{"role": "user", "content": f"teacher note {i}"}],
        }
        for i in range(6)
    ]
    picked = judged.moments([bg_step, tool_only] + many_real + practice_units)
    picked_ids = {s["id"] for s in picked}
    assert "r-bg" not in picked_ids
    assert "r-tool" not in picked_ids
    assert len(picked) == judged.MOMENTS
    assert {f"prac-{i}" for i in range(6)} <= picked_ids

