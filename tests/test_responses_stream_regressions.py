import json

from songe.responses import StreamTranslator, to_chat


def _sse(*chunks, done=True, raw_frames=()):
    parts = []
    for chunk in chunks:
        parts.append(b"data: " + json.dumps(chunk).encode() + b"\n\n")
    for raw in raw_frames:
        parts.append(raw if isinstance(raw, bytes) else raw.encode())
    if done:
        parts.append(b"data: [DONE]\n\n")
    return b"".join(parts)


def _delta(finish=None, **fields):
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}]}


def _events(body):
    out = []
    for block in body.decode().split("\n\n"):
        for line in block.split("\n"):
            if line.startswith("data: "):
                payload = line[6:]
                if payload != "[DONE]":
                    out.append(json.loads(payload))
    return out


def _translate(wire, names=None):
    tr = StreamTranslator("songe/test", names or {})
    body = tr.start() + tr.feed(wire) + tr.end()
    return _events(body)


def test_delayed_custom_tool_name_emits_custom_tool_call():
    _, names = to_chat({
        "model": "songe/test",
        "input": [],
        "tools": [{"type": "custom", "name": "apply_patch"}],
    })
    wire = _sse(
        _delta(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "", "arguments": ""}}]),
        _delta(tool_calls=[{"index": 0, "function": {"name": "apply_patch"}}]),
        _delta("tool_calls", tool_calls=[{"index": 0, "function": {"arguments": '{"input":"patch"}'}},]),
    )
    found = _translate(wire, names)
    assert [e["sequence_number"] for e in found] == list(range(len(found)))

    added = [e for e in found if e["type"] == "response.output_item.added"]
    assert len(added) == 1
    assert added[0]["item"]["type"] == "custom_tool_call"
    assert added[0]["item"]["id"] == "ctc_c1"
    assert added[0]["item"]["name"] == "apply_patch"

    done = [e for e in found if e["type"] == "response.output_item.done"]
    assert len(done) == 1
    assert done[0]["item"] == added[0]["item"] | {"status": "completed", "input": "patch"}

    assert not any(e["type"] == "response.function_call_arguments.delta" for e in found)
    final_output = found[-1]["response"]["output"]
    assert final_output == [done[0]["item"]]



def test_split_function_tool_name_across_chunks():
    wire = _sse(
        _delta(tool_calls=[{"index": 0, "id": "c2", "function": {"name": "get_", "arguments": ""}}]),
        _delta(tool_calls=[{"index": 0, "function": {"name": "weather"}}]),
        _delta("tool_calls", tool_calls=[{"index": 0, "function": {"arguments": '{"city":"SF"}'}},]),
    )
    found = _translate(wire)
    assert [e["sequence_number"] for e in found] == list(range(len(found)))

    added = [e for e in found if e["type"] == "response.output_item.added"][0]["item"]
    done = [e for e in found if e["type"] == "response.output_item.done"][0]["item"]
    assert added["name"] == "get_weather"
    assert done["name"] == "get_weather"



def test_zero_argument_tool_call_still_emits_added_before_done():
    wire = _sse(
        _delta("tool_calls", tool_calls=[{"index": 0, "id": "c3", "function": {"name": "noop"}}]),
    )
    found = _translate(wire)
    kinds = [e["type"] for e in found]
    assert kinds.index("response.output_item.added") < kinds.index("response.output_item.done")
    assert [e["sequence_number"] for e in found] == list(range(len(found)))



def test_malformed_sse_json_followed_by_eof_emits_failed():
    wire = _sse(done=False, raw_frames=["data: {bad json\n\n"])
    found = _translate(wire)
    kinds = [e["type"] for e in found]
    assert "response.failed" in kinds
    assert "response.completed" not in kinds



def test_malformed_sse_json_followed_by_done_emits_failed():
    wire = _sse(done=True, raw_frames=["data: {bad json\n\n"])
    found = _translate(wire)
    kinds = [e["type"] for e in found]
    assert "response.failed" in kinds
    assert "response.completed" not in kinds
