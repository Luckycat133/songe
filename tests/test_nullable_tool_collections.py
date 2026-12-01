"""Optional OpenAI collections may be omitted, null, or empty arrays."""

import copy
import json

import pytest

from songe.sleep.lessons import groups
from songe.sleep.prompts import UnusableStep, paired_prompts
from songe.steps import UNLINKED, extract, valid_action

MISSING = object()


def exchange(i, messages, action, tools=MISSING):
    request = {"model": "songe/test", "messages": messages}
    if tools is not MISSING:
        request["tools"] = tools
    return {
        "id": i,
        "path": "/v1/chat/completions",
        "request": request,
        "response": {"choices": [{"message": action}]},
        "status": 200,
        "complete": True,
    }


def assistant(calls=MISSING, text="A synthetic answer"):
    message = {"role": "assistant", "content": text}
    if calls is not MISSING:
        message["tool_calls"] = calls
    return message


@pytest.mark.parametrize("tools", [MISSING, None, []], ids=["omitted", "null", "empty"])
@pytest.mark.parametrize("calls", [MISSING, None, []], ids=["omitted", "null", "empty"])
def test_extract_accepts_optional_collections_without_mutating_recordings(tools, calls):
    row = exchange(1, [{"role": "user", "content": "A synthetic task"}], assistant(calls), tools)
    recorded = copy.deepcopy(row)
    out = extract([row])
    assert len(out) == 1
    assert out[0].tools == []
    assert out[0].signal is None
    assert out[0].retired_at is None
    assert row == recorded


def test_null_and_empty_request_tools_have_the_same_step_identity():
    messages = [{"role": "user", "content": "A synthetic task"}]
    out = extract([exchange(1, messages, assistant(), None), exchange(2, messages, assistant(), [])])
    assert len(out) == 1
    assert out[0].tools == []


def test_null_tool_calls_in_later_hindsight_preserve_the_correction():
    messages = [{"role": "user", "content": "Write a synthetic greeting"}]
    first = assistant(text="The first answer")
    correction = {"role": "user", "content": "Actually, make it shorter."}
    second = assistant(None, "The second answer")
    again = {"role": "user", "content": "Wrong, use the requested style."}
    out = extract(
        [
            exchange(1, messages, first),
            exchange(2, messages + [first, correction], second),
            exchange(3, messages + [first, correction, second, again], assistant(None)),
        ]
    )
    assert len(out) == 3
    assert out[0].hindsight == [correction, second, again]
    assert out[0].observed_id == 3
    assert out[0].signal == "user_correction"


def test_parts_store_reconstructs_null_collections_instead_of_skipping_them(store, caplog):
    messages = [{"role": "user", "content": "A synthetic task"}]
    first = assistant(None)
    correction = {"role": "user", "content": "That should use the requested format."}
    for row in [
        exchange(1, messages, first, None),
        exchange(2, messages + [first, correction], assistant(None, "Corrected"), None),
    ]:
        store.record(row["path"], row["request"], row["response"])
    with store.connect() as db:
        raw_before = [tuple(row) for row in db.execute("SELECT * FROM exchanges ORDER BY id")]
    store.reconstruct()
    with store.connect() as db:
        assert raw_before == [tuple(row) for row in db.execute("SELECT * FROM exchanges ORDER BY id")]
        assert db.execute("SELECT COUNT(*) FROM reconstructed WHERE resolved=1").fetchone()[0] == 2
    out = store.active_steps()
    assert len(out) == 2
    assert all(step["tools"] == [] for step in out)
    parent = next(step for step in out if step["source_id"] == 1)
    assert parent["hindsight"] == [correction]
    assert parent["signal"] == "user_correction"
    assert "reconstruct_unreadable" not in caplog.text


@pytest.mark.parametrize("tools", [False, 0, "", {}, {"type": "function"}])
def test_non_list_request_tools_remain_a_visible_error(tools):
    row = exchange(1, [{"role": "user", "content": "Synthetic"}], assistant(), tools)
    with pytest.raises(ValueError, match="tools must be an array or null"):
        extract([row])


@pytest.mark.parametrize("calls", [False, 0])
def test_falsey_non_null_tool_calls_are_not_silently_emptied(calls):
    with pytest.raises(TypeError):
        valid_action(assistant(calls), [])


def test_null_calls_do_not_bypass_real_tool_validation():
    assert valid_action(assistant(None), [])
    call = {"id": "synthetic-call", "function": {"name": "Read", "arguments": "{}"}}
    assert not valid_action(assistant([call]), [])
    assert not valid_action(assistant([None]), [])
    tools = [{"type": "function", "function": {"name": "Read", "parameters": {"type": "object"}}}]
    assert valid_action(assistant([call]), tools)
    call["function"]["arguments"] = "{"
    assert not valid_action(assistant([call]), tools)


def test_nullable_collections_do_not_admit_unrecorded_history():
    messages = [
        {"role": "user", "content": "An earlier synthetic task"},
        assistant(None, "Not a captured response"),
        {"role": "user", "content": "Actually, a new correction."},
    ]
    row = exchange(1, messages, assistant(None), None)
    assert extract([row]) == []
    out = extract([row], unlinked=True)
    assert len(out) == 1
    assert out[0].retired_at is not None
    assert out[0].retired_reason == UNLINKED


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8")

    def apply_chat_template(self, messages, **kwargs):
        return self.encode(json.dumps(messages, ensure_ascii=False))


@pytest.mark.parametrize("calls", [MISSING, None, []], ids=["omitted", "null", "empty"])
def test_prompt_pair_accepts_optional_context_tool_calls(config, calls):
    step = {
        "context": [
            {"role": "user", "content": "A synthetic task"},
            assistant(calls),
            {"role": "user", "content": "A synthetic follow-up"},
        ],
        "tools": [],
        "hindsight": [{"role": "user", "content": "Actually, use the requested format."}],
    }
    before = copy.deepcopy(step)
    student, teacher = paired_prompts(Tokenizer(), step, config)
    assert student and teacher
    assert step == before
    assert json.loads(bytes(student).decode())[1]["content"] == "A synthetic answer"


def test_prompt_pair_still_rejects_malformed_logged_arguments(config):
    step = {
        "context": [assistant([{"function": {"name": "Read", "arguments": "{"}}])],
        "tools": [],
        "hindsight": [],
    }
    with pytest.raises(UnusableStep, match="Malformed logged tool arguments"):
        paired_prompts(Tokenizer(), step, config)


@pytest.mark.parametrize("calls", [False, 0])
def test_prompt_pair_does_not_silently_empty_invalid_context_calls(config, calls):
    step = {"context": [assistant(calls)], "tools": [], "hindsight": []}
    with pytest.raises(TypeError):
        paired_prompts(Tokenizer(), step, config)


def failing_null_step(step_id="step-null-tool-calls", source_id=1):
    return {
        "id": step_id,
        "source_id": source_id,
        "conversation": "task-1",
        "split": "train",
        "retired_at": None,
        "action": {"role": "assistant", "content": "The first answer", "tool_calls": None},
        "context": [{"role": "user", "content": "Write a synthetic greeting"}],
        "tools": [],
        "env_fingerprint": "",
        "hindsight": [{"role": "user", "content": "Actually, make it shorter."}],
        "evidence": [],
        "signal": "user_correction",
        "strength": 0.8,
        "answer_hint": None,
    }


def test_groups_keeps_a_null_tool_calls_step_with_a_failure_signal():
    first = failing_null_step()
    later = dict(
        first,
        id="step-null-tool-calls-later",
        source_id=2,
        observed_id=2,
        signal="later_success",
        action={"role": "assistant", "content": "The shorter greeting", "tool_calls": None},
        hindsight=[],
    )
    result = groups([first, later])
    assert len(result) == 1
    assert result[0]["failures"] == [first["action"]]
    assert result[0]["successes"] == [later["action"]]


def test_scoreboard_refresh_does_not_crash_on_null_tool_calls(store):
    exchange_id = store.record(
        "/v1/chat/completions",
        {"model": "songe/test", "messages": [{"role": "user", "content": "Write a synthetic greeting"}]},
        {"choices": [{"role": "assistant", "content": "The first answer", "tool_calls": None}]},
    )
    store.sync_steps([failing_null_step(source_id=exchange_id)])
    rows = store.scoreboard()
    assert isinstance(rows, list)
    with store.connect() as db:
        assert (
            db.execute(
                "SELECT COUNT(*) FROM observations WHERE step_id=?",
                ("step-null-tool-calls",),
            ).fetchone()[0]
            == 1
        )
