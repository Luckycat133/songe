"""Regression tests for check resume persistence (kept_back / judged_as / shown
scale / 0.0 tie selection), fused-evaluation cloud-judge field preservation, and
parser-aware + <think>-safe tool-call health checks."""

import json
from types import SimpleNamespace

import pytest

from songe import quick
from songe.platform import Accel
from songe.sleep import evaluate, examples, gate, judged, worker
from songe.sleep.gate import Decision
from tests.test_schedule import good
from tests.test_worker import Backend


def _setup_dreams_env(config, store, monkeypatch, *, backend_cls, wake_scales=(1.0,)):
    config.learning = "dreams"
    config.upstream, config.calibration_available = "mlx", True
    config.min_train = config.min_heldout = config.min_new = 1
    config.slice_limit = 100
    config.wake_scales = wake_scales

    real = {
        "id": "real",
        "source_id": 5,
        "conversation": "real",
        "split": "train",
        "context": [{"role": "user", "content": "Fix this"}],
        "hindsight": [{"role": "user", "content": "Always use uv."}],
        "tools": [],
    }
    held = real | {"id": "held", "conversation": "held", "split": "heldout"}
    store.sync_steps([real, held])

    with store.connect() as db:
        for i in range(3):
            row = {
                "id": f"sig{i}#v1",
                "signal_id": f"sig{i}",
                "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"scene {i}"}],
                "tools": [],
                "teacher_note": "Always use uv.",
            }
            db.execute(
                'INSERT INTO practice(id,model_id,signal_id,payload,kept,"drop",created) VALUES (?,?,?,?,1,NULL,0)',
                (row["id"], store.model_id, row["signal_id"], json.dumps(row)),
            )

    monkeypatch.setattr(worker, "probe", lambda: good())
    monkeypatch.setattr(
        worker,
        "current",
        lambda: SimpleNamespace(name="darwin", accelerators=lambda: [Accel("metal", "stand-in")]),
    )
    monkeypatch.setattr(worker, "choose", lambda *a: backend_cls)
    monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
    anchors = worker.general_steps()[:1]
    monkeypatch.setattr(worker, "general_steps", lambda: anchors)


def test_check_resume_preserves_kept_back_and_judged_as(config, store, monkeypatch):
    class TrackingBackend(Backend):
        kind = "mlx"
        scaled_calls = []

        def scale_delta(self, baseline, trained, scale):
            type(self).scaled_calls.append(scale)
            return super().scale_delta(baseline, trained, scale)

    _setup_dreams_env(config, store, monkeypatch, backend_cls=TrackingBackend, wake_scales=(1.0,))
    config.upstream = "mlx"  # mlx-adapter path: skip fused export

    lesson = {"id": "les-uv", "text": "Always use uv.", "signals": ["sig-uv"]}
    store.set(quick.KEY, {"version": 1, "updated_at": 1.0, "lessons": [lesson], "removed": []})
    with store.connect() as db:
        sig = {"id": "sig-uv", "session": "held", "type": "correction", "lesson": "Always use uv."}
        db.execute(
            "INSERT INTO signals VALUES (?,?,?,?,?,NULL)",
            (sig["id"], store.model_id, "held", 1, json.dumps(sig)),
        )

    answer_calls = []

    def fake_answers(backend, journal, steps, name, check, kept_as=None, notes=""):
        answer_calls.append((name, notes))
        return {
            s["id"]: {"tokens": [1], "text": f"{name}:{bool(notes)}", "tool_calls": [], "valid": True}
            for s in steps
        }

    def fake_judge(backend, journal, steps, before, after, name, check, store=None):
        # Without the note ("scale-1.0"), the lesson's own conversation regresses (loss);
        # once kept back ("scale-1.0-kept-1"), the candidate wins.
        out = "loss" if name == "scale-1.0" else "win"
        return [
            {"id": s["id"], "conversation": s["conversation"], "outcome": out, "by": "judge"}
            for s in steps
        ]

    def fake_learned(backend, journal, s, name, check):
        return [
            {"id": "les-uv", "text": "Always use uv.", "signals": ["sig-uv"], "scenes": 1, "follows": 1, "learned": True}
        ]

    monkeypatch.setattr(judged, "answers", fake_answers)
    monkeypatch.setattr(judged, "judge", fake_judge)
    monkeypatch.setattr(judged, "learned_lessons", fake_learned)

    # Interrupt right after choose_scale has journaled scale-result-1.0 (before report/absorption).
    interrupted_once = [False]
    real_choose_scale = gate.choose_scale

    def interrupting_choose_scale(scaled, before, scales, **kwargs):
        result = real_choose_scale(scaled, before, scales, **kwargs)
        if not interrupted_once[0]:
            interrupted_once[0] = True
            raise worker.Interrupted("simulated pause after scale-result")
        return result

    monkeypatch.setattr(gate, "choose_scale", interrupting_choose_scale)
    monkeypatch.setattr(
        gate,
        "decide",
        lambda before, adapted, **kw: Decision(True, "Accepted", heldout_change=0.5, general_drift=0.0),
    )

    first = worker.run(config, store)
    assert first == {"interrupted": True}

    # Clear tracking before resume: resumed slice loads scale-result-1.0 from journal.
    answer_calls.clear()
    resumed = worker.run(config, store)
    assert resumed["accepted"] is True

    # Report answer lookup must reuse the persisted kept-back name and notes (with the lesson kept).
    report_calls = [(n, notes) for n, notes in answer_calls if n != "before"]
    assert report_calls == [("scale-1.0-kept-1", quick.block([lesson]))]

    # Kept-back lesson must NOT be falsely absorbed on resume.
    assert resumed["learned"][0]["kept_back"] is True
    assert resumed["learned"][0]["learned"] is False
    assert resumed["absorbed_signals"] == []


def test_rejected_report_prefers_zero_over_negative_and_loads_shown_scale(config, store, monkeypatch):
    class TrackingBackend(Backend):
        kind = "mlx"
        scaled_calls = []

        def scale_delta(self, baseline, trained, scale):
            type(self).scaled_calls.append(scale)
            return super().scale_delta(baseline, trained, scale)

    _setup_dreams_env(config, store, monkeypatch, backend_cls=TrackingBackend, wake_scales=(1.0, 0.5))
    config.upstream = "mlx"

    seen_on_report = []

    def fake_answers(backend, journal, steps, name, check, kept_as=None, notes=""):
        if name != "before":
            seen_on_report.append((name, TrackingBackend.scaled_calls[-1] if TrackingBackend.scaled_calls else None))
        return {s["id"]: {"tokens": [1], "text": name, "tool_calls": [], "valid": True} for s in steps}

    monkeypatch.setattr(judged, "answers", fake_answers)
    monkeypatch.setattr(judged, "learned_lessons", lambda *a, **kw: [])

    # Reject both scales: 1.0 tied at 0.0, 0.5 was worse at -0.5.
    def reject_both(scaled, before, scales, **kw):
        before()
        # Leave backend at scale 0.5 to prove report explicitly loads shown=1.0 before judged.answers.
        return (
            None,
            Decision(False, "No adapter scale passed the real gate"),
            {
                "1.0": {
                    "heldout_change": 0.0,
                    "judged": [{"id": "held", "conversation": "held", "outcome": "tie", "by": "same"}],
                },
                "0.5": {
                    "heldout_change": -0.5,
                    "judged": [{"id": "held", "conversation": "held", "outcome": "loss", "by": "judge"}],
                },
            },
        )

    monkeypatch.setattr(gate, "choose_scale", reject_both)

    result = worker.run(config, store)
    assert result["accepted"] is False
    assert seen_on_report == [("scale-1.0", 1.0)]
    assert result["judged"] == [{"id": "held", "conversation": "held", "outcome": "tie", "by": "same"}]


def test_fused_evaluation_preserves_cloud_judge_fields(config, store, monkeypatch):
    class FusedBackend(Backend):
        kind = "mlx"

    from songe.sleep import fuse

    _setup_dreams_env(config, store, monkeypatch, backend_cls=FusedBackend, wake_scales=(1.0,))
    fused_evaluated = [False]
    monkeypatch.setattr(fuse, "candidate_kind", lambda config, backend: "mlx-fused")
    monkeypatch.setattr(
        fuse,
        "export_candidate",
        lambda config, kind, adapter, dest, check, platform=None: (dest.mkdir(parents=True, exist_ok=True), str(dest))[1],
    )

    def fake_eval_model(config, kind, artifact, platform, check):
        fused_evaluated[0] = True
        return artifact

    monkeypatch.setattr(fuse, "evaluation_model", fake_eval_model)
    monkeypatch.setattr("songe.sleep.calibrate.admit_phase", lambda *a, **kw: None)

    monkeypatch.setattr(
        judged,
        "answers",
        lambda backend, journal, steps, name, check, kept_as=None, notes="": {
            s["id"]: {"tokens": [1], "text": name, "tool_calls": [], "valid": True} for s in steps
        },
    )
    monkeypatch.setattr(
        judged,
        "judge",
        lambda backend, journal, steps, before, after, name, check, store=None: [
            {
                "id": s["id"],
                "conversation": s["conversation"],
                "outcome": "win",
                "by": "judge",
                "judge": "cloud",
                "local": "tie",
            }
            for s in steps
        ],
    )
    monkeypatch.setattr(judged, "learned_lessons", lambda *a, **kw: [])
    monkeypatch.setattr(
        gate,
        "decide",
        lambda before, adapted, **kw: Decision(True, "Accepted", heldout_change=0.5, general_drift=0.0),
    )

    result = worker.run(config, store)
    assert fused_evaluated[0] is True
    assert result["accepted"] is True
    assert result["judged"][0]["judge"] == "cloud"
    assert result["judged"][0]["local"] == "tie"
    assert result["improved"]["judges"] == {
        "cloud": 2,
        "local": 0,
        "disagreed": 2,
        "cloud_unavailable": None,
    }


def test_tool_parser_delimiters_and_think_stripping():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]

    # 1. Parser with empty end delimiter (like Mistral's [TOOL_CALLS]).
    def parse_json_list(segment, _tools):
        return json.loads(segment)

    no_end_tok = SimpleNamespace(
        tool_parser=parse_json_list, tool_call_start="[TOOL_CALLS]", tool_call_end=""
    )
    ans_no_end = examples.answer(
        '[TOOL_CALLS][{"name": "bash", "arguments": {"command": "pytest -q"}}]',
        no_end_tok,
        tools,
    )
    assert ans_no_end["valid"] is True
    assert ans_no_end["tool_calls"] == [{"name": "bash", "arguments": {"command": "pytest -q"}}]

    ans_no_end_broken = examples.answer('[TOOL_CALLS]{"name": "bash", "arguments": ', no_end_tok, tools)
    assert ans_no_end_broken["valid"] is False
    assert ans_no_end_broken["tool_calls"] == []

    # 2. Parser with non-default start/end delimiters (like FunctionGemma / MiniMax).
    custom_tok = SimpleNamespace(
        tool_parser=lambda seg, _tools: json.loads(seg),
        tool_call_start="<start_function_call>",
        tool_call_end="<end_function_call>",
    )
    ans_custom = examples.answer(
        '<start_function_call>{"name": "bash", "arguments": {"command": "pytest -q"}}<end_function_call>',
        custom_tok,
        tools,
    )
    assert ans_custom["valid"] is True
    assert ans_custom["tool_calls"] == [{"name": "bash", "arguments": {"command": "pytest -q"}}]

    # 3. <think> block mentioning <tool_call> must neither break a real call nor
    #    false-trigger tool validation on a plain text answer.
    qwen_tok = SimpleNamespace(chat_template="<tool_call></tool_call>")
    think_then_call = (
        "<think>I should emit a <tool_call> to run tests.</think>"
        '<tool_call>{"name": "bash", "arguments": {"command": "pytest -q"}}</tool_call>'
    )
    ans_think_call = examples.answer(think_then_call, qwen_tok, tools)
    assert ans_think_call["valid"] is True
    assert ans_think_call["tool_calls"] == [{"name": "bash", "arguments": {"command": "pytest -q"}}]

    think_then_prose = "<think>Maybe a <tool_call> is not needed here.</think>All tests already pass."
    assert evaluate.has_tool_call(think_then_prose, qwen_tok) is False
    ans_think_prose = examples.answer(think_then_prose, qwen_tok, tools)
    assert ans_think_prose["valid"] is True
    assert ans_think_prose["tool_calls"] == []


def test_mlx_lm_tool_parsers_mistral_and_function_gemma():
    mistral = pytest.importorskip("mlx_lm.tool_parsers.mistral")
    function_gemma = pytest.importorskip("mlx_lm.tool_parsers.function_gemma")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]

    mistral_tok = SimpleNamespace(tool_parser=mistral.parse_tool_call)
    ans_json = examples.answer(
        '[TOOL_CALLS][{"name": "bash", "arguments": {"command": "pytest -q"}}]',
        mistral_tok,
        tools,
    )
    assert ans_json["valid"] is True
    assert ans_json["tool_calls"] == [{"name": "bash", "arguments": {"command": "pytest -q"}}]

    ans_header = examples.answer(
        '[TOOL_CALLS]bash[ARGS]{"command": "pytest -q"}', mistral_tok, tools
    )
    assert ans_header["valid"] is True
    assert ans_header["tool_calls"] == [{"name": "bash", "arguments": {"command": "pytest -q"}}]

    ans_broken = examples.answer('[TOOL_CALLS]bash[ARGS]{"command": "unclosed', mistral_tok, tools)
    assert ans_broken["valid"] is False
    assert ans_broken["tool_calls"] == []

    fg_tok = SimpleNamespace(tool_parser=function_gemma.parse_tool_call)
    fg_text = "<start_function_call>call:bash{command:<escape>pytest -q<escape>}<end_function_call>"
    ans_fg = examples.answer(fg_text, fg_tok, tools)
    assert ans_fg["valid"] is True
    assert ans_fg["tool_calls"] == [{"name": "bash", "arguments": {"command": "pytest -q"}}]


def test_strip_thinking_guards_prose_quoting_and_tag_only_answers():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]
    qwen_tok = SimpleNamespace(chat_template="<tool_call></tool_call>")

    # Prose quoting </think> mid-sentence must stay intact.
    quoted = "Use the </think> tag. Then answer."
    assert evaluate.strip_thinking(quoted) == quoted
    assert evaluate.health(quoted, qwen_tok, tools, tool_step=False)["empty"] == 0

    # Tag-only text must not become empty.
    for tag_only in ("</think>", "   </think>   "):
        assert evaluate.strip_thinking(tag_only) == tag_only
        assert evaluate.health(tag_only, qwen_tok, tools, tool_step=False)["empty"] == 0

    # Closed <think>...</think> followed by prose quoting </think> must not cut at the quote.
    closed_then_quoted = "<think>plan</think>Use the </think> tag."
    assert evaluate.strip_thinking(closed_then_quoted) == "Use the </think> tag."

    # Real thinking-template outputs (prompt opened <think>) still strip leading reasoning.
    tpl_prose = "Let me check <tool_call> first.\n</think>\nAll tests pass."
    assert evaluate.strip_thinking(tpl_prose).strip() == "All tests pass."
    assert evaluate.has_tool_call(tpl_prose, qwen_tok) is False
    assert evaluate.health(tpl_prose, qwen_tok, tools, tool_step=False)["empty"] == 0

    tpl_then_call = (
        'Looking.</think><tool_call>{"name": "bash", "arguments": {"command": "ls"}}</tool_call>'
    )
    ans = examples.answer(tpl_then_call, qwen_tok, tools)
    assert ans["valid"] is True
    assert ans["tool_calls"] == [{"name": "bash", "arguments": {"command": "ls"}}]

    tpl_empty_think = "\n\n</think>\n\nDone."
    assert evaluate.strip_thinking(tpl_empty_think).strip() == "Done."

    prefilled_prose_mention = (
        "reasoning...\n</think>\nMentioning <think> in prose"
    )
    assert evaluate.strip_thinking(prefilled_prose_mention).strip() == "Mentioning <think> in prose"


def test_has_tool_call_ors_parser_delimiters_with_legacy_regex():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]
    mistral_tok = SimpleNamespace(
        tool_parser=lambda seg, _tools: json.loads(seg),
        tool_call_start="[TOOL_CALLS]",
        tool_call_end="",
    )

    # Bare legacy tool-call tags must still be detected (and fail tool validation
    # rather than slipping through as valid prose) even when a custom parser is installed.
    for legacy_text in (
        "<function=bash><parameter=command>ls</parameter></function>",
        "<|tool_call_start|>bash<|tool_call_end|>",
    ):
        assert evaluate.has_tool_call(legacy_text, mistral_tok) is True
        ans = examples.answer(legacy_text, mistral_tok, tools)
        assert ans["valid"] is False
        assert ans["tool_calls"] == []


def test_empty_start_with_non_empty_end_delimiter_does_not_false_malform():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }
    ]
    end_only_tok = SimpleNamespace(
        tool_parser=lambda seg, _tools: json.loads(seg),
        tool_call_start="",
        tool_call_end="</tool_call>",
    )

    ok_text = '{"name": "bash", "arguments": {"command": "pytest -q"}}</tool_call>'
    h = evaluate.health(ok_text, end_only_tok, tools, tool_step=True)
    assert h["tool_valid"] == 1
    assert h["calls"] == [{"name": "bash", "arguments": {"command": "pytest -q"}}]

    empty_call = evaluate.health("</tool_call>", end_only_tok, tools, tool_step=True)
    assert empty_call["tool_valid"] == 0


def test_health_version_bump_invalidates_old_r2_caches_and_judged_answers(
    config, store, monkeypatch, tmp_path
):
    from songe.steps import revision_id

    assert evaluate.HEALTH_VERSION != "r2"

    # 1. Pre-seed an old "r2" KeptMeasurements folder under gate-incumbent and an
    #    old "answer300" judged answer entry; neither may be reused under HEALTH_VERSION.
    _setup_dreams_env(config, store, monkeypatch, backend_cls=Backend, wake_scales=(1.0,))
    config.upstream = "mlx"
    base = worker.base_fingerprint(config)
    old_kept = evaluate.KeptMeasurements(
        store.root / "gate-incumbent",
        [
            base,
            "original",
            "base",
            "r2",
            "mlx",
            config.response_tokens,
            config.repetition_ngram,
            config.teacher_chunk,
            worker.GATE_READ_CHUNK,
            sorted((config.torch_options or {}).items()),
        ],
    )
    stale_row = {"id": "held", "kl": 999.0, "tool_valid": 0, "tool_supported": 1, "empty": 1}
    old_kept.put("row", ["held", "stale"], stale_row)

    # Pre-seed an old unversioned judged answer in the SAME KeptMeasurements cache
    # to prove judged.answers() uses the versioned answer kind and ignores old entries.
    step = {
        "id": "held",
        "source_id": 5,
        "conversation": "held",
        "split": "heldout",
        "context": [{"role": "user", "content": "Fix this"}],
        "hindsight": [{"role": "user", "content": "Always use uv."}],
        "tools": [],
    }
    fresh_kept = evaluate.KeptMeasurements(store.root / "kept-answers", ["same-fp"])
    fresh_kept.put(
        f"answer{judged.ANSWER_TOKENS}",
        [step["id"], revision_id(step)],
        {"tokens": [0], "text": "STALE_PRE_UPGRADE_ANSWER", "tool_calls": [], "valid": False},
    )
    write_calls = []

    def fake_write(backend, s, notes=""):
        write_calls.append(s["id"])
        return {"tokens": [1], "text": "FRESH_R3_ANSWER", "tool_calls": [], "valid": True}

    monkeypatch.setattr(judged, "write", fake_write)
    j = worker.Journal(tmp_path / "j", lambda: None, store, "slice-v")
    ans = judged.answers(
        Backend(config, lambda: None), j, [step], "before", lambda: None, kept_as=fresh_kept
    )
    assert write_calls == ["held"]
    assert ans["held"]["text"] == "FRESH_R3_ANSWER"

    # 2. Run worker.run and confirm gate pass_name and gate-incumbent folder both
    #    use HEALTH_VERSION (not "r2"), so old "r2" rows/checkpoints are never reused.
    seen_pass_names = []
    real_eval = evaluate.evaluate

    def spy_eval(*args, **kwargs):
        kept_as = kwargs.get("kept_as")
        if kept_as is not None:
            assert kept_as.folder != old_kept.folder
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(evaluate, "evaluate", spy_eval)
    monkeypatch.setattr(
        judged,
        "answers",
        lambda backend, journal, steps, name, check, kept_as=None, notes="": {
            s["id"]: {"tokens": [1], "text": name, "tool_calls": [], "valid": True}
            for s in steps
        },
    )
    monkeypatch.setattr(
        judged,
        "judge",
        lambda backend, journal, steps, before, after, name, check, store=None: [
            {"id": s["id"], "conversation": s["conversation"], "outcome": "win", "by": "judge"}
            for s in steps
        ],
    )
    monkeypatch.setattr(judged, "learned_lessons", lambda *a, **kw: [])
    monkeypatch.setattr(
        gate,
        "decide",
        lambda before, adapted, **kw: Decision(True, "Accepted", heldout_change=0.5, general_drift=0.0),
    )

    result = worker.run(config, store)
    seen_pass_names.extend(result.get("gate_values", {}).keys())
    assert seen_pass_names
    assert all(f"-{evaluate.HEALTH_VERSION}-" in name for name in seen_pass_names)
    assert all("-r2-" not in name for name in seen_pass_names)
