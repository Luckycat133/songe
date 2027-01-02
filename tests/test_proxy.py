import asyncio
import json
import re
import threading
import types

import httpx
import pytest

from songe.proxy import (
    LOOP_GUARD_NOTE,
    _apply_tool_loop_guard,
    create_app,
    decode_response,
)
from tests.test_store import version


class Chunks(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk

    async def aclose(self):
        self.closed = True


def sse():
    chunks = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "shell", "arguments": '{"cmd":'},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "function": {"arguments": '"pytest"}'}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
    ]
    return (
        b"".join(b"data: " + json.dumps(c).encode() + b"\r\n\r\n" for c in chunks)
        + b"data: [DONE]\r\n\r\n"
    )


async def pair(config, store, handler):
    upstream = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(config, store, client=upstream)
    return app, upstream


async def test_streaming_tools_byte_faithful_and_capture(config, store):
    wire = sse()
    seen = []
    stream = Chunks([wire[i : i + 7] for i in range(0, len(wire), 7)])

    async def handler(request):
        seen.append(request)
        return httpx.Response(
            200,
            stream=stream,
            headers={"content-type": "text/event-stream", "x-custom": "kept"},
        )

    store.add_version(version("night-1", 1))
    store.swap("night-1", None)
    app, upstream = await pair(config, store, handler)
    payload = {
        "model": "songe/test",
        "stream": True,
        "messages": [{"role": "user", "content": "Test"}],
        "tools": [
            {
                "type": "function",
                "function": {"name": "shell", "parameters": {"type": "object"}},
            }
        ],
        "temperature": 0.3,
        "extra": {"keep": True},
    }
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        response = await client.post(
            "/v1/chat/completions",
            json=payload,
            headers={"authorization": "Bearer secret"},
        )
        assert response.content == wire
        assert response.headers["x-custom"] == "kept"
    await upstream.aclose()
    forwarded = json.loads(seen[0].content)
    assert forwarded == payload | {"model": "night-1"}
    assert seen[0].headers["authorization"] == "Bearer secret"
    logged = store.exchanges()[0]
    assert logged["request"] == payload
    assert logged["response"]["choices"][0]["message"]["tool_calls"][0]["function"] == {
        "name": "shell",
        "arguments": '{"cmd":"pytest"}',
    }
    assert "secret" not in store.path.read_bytes().decode(errors="ignore")
    assert stream.closed


@pytest.mark.parametrize("streaming", [True, False])
async def test_replies_name_the_model_the_agent_asked_for(config, store, streaming):
    """Live run: a request for songe/<model> came back as songe/<model>/night-1."""
    if streaming:
        wire = b"".join(
            b"data: " + json.dumps({"id": "x", "model": "night-1", "choices": [
                {"index": 0, "delta": {"content": t}, "finish_reason": None}]}).encode() + b"\n\n"
            for t in ("Hel", "lo")
        ) + b"data: [DONE]\n\n"
        kind = "text/event-stream"
    else:
        wire = json.dumps({"id": "x", "model": "night-1", "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "Hello"},
             "finish_reason": "stop"}]}, separators=(",", ":")).encode()
        kind = "application/json"
    # Three-byte chunks split the name at every position.
    stream = Chunks([wire[i : i + 3] for i in range(0, len(wire), 3)])

    async def handler(request):
        return httpx.Response(200, stream=stream, headers={"content-type": kind,
                                                           "content-length": str(len(wire))})

    store.add_version(version("night-1", 1))
    store.swap("night-1", None)
    app, upstream = await pair(config, store, handler)
    payload = {"model": "songe/test", "stream": streaming,
               "messages": [{"role": "user", "content": "Hi"}]}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        response = await client.post("/v1/chat/completions", json=payload)
    await upstream.aclose()
    assert b"night-1" not in response.content
    assert response.content == wire.replace(b'"model": "night-1"', b'"model": "songe/test"').replace(
        b'"model":"night-1"', b'"model":"songe/test"')
    assert "content-length" not in response.headers or int(response.headers["content-length"]) == len(response.content)


@pytest.mark.parametrize(
    "path,method",
    [
        ("/v1/chat/completions", "POST"),
        ("/v1/completions", "POST"),
        ("/v1/embeddings", "POST"),
    ],
)
async def test_upstream_errors_and_unmapped_bytes_unchanged(
    config, store, path, method
):
    raw = b'{ "model": "unrelated", "input": "unchanged" }'
    error = b'{"error":"bad request","details":[1,2]}'

    async def handler(request):
        if method == "POST":
            assert request.content == raw
        assert request.url.query == b"test=yes"
        return httpx.Response(
            429,
            stream=Chunks([error]),
            headers={"retry-after": "3", "content-type": "application/json"},
        )

    app, upstream = await pair(config, store, handler)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        response = await client.request(
            method, path + "?test=yes", content=raw if method == "POST" else None
        )
        assert response.status_code == 429
        assert response.content == error
        assert response.headers["retry-after"] == "3"
    await upstream.aclose()


@pytest.mark.parametrize(
    "raw",
    [
        b'{"model":"unrelated","messages":[{"role":"user","content":"hi"}]}',
        b'{"messages":[{"role":"user","content":"hi"}]}',
        b"{not json",
    ],
)
async def test_unmapped_requests_reach_the_users_server(config, store, raw):
    # The owned server runs only while Songe needs it (#10); the user's own
    # server is always up and answers what no version claims.
    config.upstream = "llamacpp"
    config.upstream_url = "http://127.0.0.1:41001/v1"
    config.server_source_url = "http://127.0.0.1:8080/v1"
    config.server_owned = True

    async def handler(request):
        if request.url.port != 8080:
            raise httpx.ConnectError("refused", request=request)
        assert request.content == raw
        return httpx.Response(200, stream=Chunks([b'{"choices":[]}']))

    app, upstream = await pair(config, store, handler)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        response = await client.post("/v1/chat/completions", content=raw)
        assert response.status_code == 200
    await upstream.aclose()


async def test_logging_failure_does_not_break_proxy(config, store, monkeypatch, caplog):
    def fail(*a):
        raise OSError("disk full")

    monkeypatch.setattr(store, "record", fail)

    async def handler(request):
        return httpx.Response(
            200,
            stream=Chunks(
                [b'{"choices":[{"message":{"role":"assistant","content":"Okay"}}]}']
            ),
        )

    app, upstream = await pair(config, store, handler)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        for _ in range(2):
            response = await client.post(
                "/v1/chat/completions", json={"model": "songe/test", "messages": []}
            )
            assert response.status_code == 200
    await upstream.aclose()
    # #67: the log names the cause, not only that a recording was lost.
    assert "experience_write_failed" in caplog.text
    assert "disk full" in caplog.text


async def test_fallback_explicit_base_path_and_adapter(config, store):
    config.upstream = "mlx"

    async def handler(request):
        payload = json.loads(request.content)
        assert payload["model"] == config.model
        assert "adapters" in payload and payload["adapters"] is None
        return httpx.Response(200, stream=Chunks([b'{"choices":[]}']))

    app, upstream = await pair(config, store, handler)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        assert (
            await client.post(
                "/v1/completions", json={"model": "songe/test", "prompt": "Hi"}
            )
        ).status_code == 200
    await upstream.aclose()


def test_partial_sse_is_not_training_data():
    with pytest.raises(ValueError, match="Incomplete"):
        decode_response(b'data: {"choices":[]}\n\n', True)


def test_a_streamed_answer_keeps_its_reasoning_under_either_name():
    """vLLM streams reasoning as "reasoning"; other servers as
    "reasoning_content". Dropped, a recorded answer of a reasoning server
    read as a direct answer."""
    def stream(field):
        events = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"index": 0, "delta": {field: "two and "}}]},
            {"choices": [{"index": 0, "delta": {field: "two"}}]},
            {"choices": [{"index": 0, "delta": {"content": "4"}, "finish_reason": "stop"}]},
        ]
        body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        return decode_response(body.encode(), True)["choices"][0]["message"]

    assert stream("reasoning") == {"role": "assistant", "content": "4", "reasoning": "two and two"}
    assert stream("reasoning_content")["reasoning_content"] == "two and two"


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_a_streamed_answer_keeps_text_python_would_split_lines_at(separator, ending):
    """Servers that do not escape their JSON (llama.cpp, LM Studio, vLLM) send
    U+2028 and its kind as they are inside a string. They are not line ends
    in a stream: only CRLF, LF and CR are."""
    text = f"first{separator}second"
    events = [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}]},
        {"choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": "stop"}]},
    ]
    body = "".join(f"data: {json.dumps(e, ensure_ascii=False)}{ending}{ending}" for e in events)
    body += f"data: [DONE]{ending}{ending}"
    assert separator in body
    message = decode_response(body.encode(), True)["choices"][0]["message"]
    assert message == {"role": "assistant", "content": text + "!"}


async def test_ui_contract_origin_and_assets(config, store):
    app = create_app(config, store)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        state = (await client.get("/api/state")).json()
        assert state["schema"] == 1 and state["nights"] == []
        html = await client.get("/")
        assert "frame-ancestors 'none'" in html.headers["content-security-policy"]
        # Asset URLs carry a content hash so a cached older script never runs.
        assert re.search(r'src="/assets/next\.js\?v=[0-9a-f]{12}"', html.text)
        assert re.search(r'href="/assets/next\.css\?v=[0-9a-f]{12}"', html.text)
        # The draft's old address leads to the dashboard, query kept.
        moved = await client.get("/next?key=abc")
        assert moved.status_code == 308 and moved.headers["location"] == "/?key=abc"
        assert html.headers["cache-control"] == "no-cache"
        font = await client.get("/assets/outfit.woff2")
        assert font.status_code == 200
        assert font.headers["cache-control"] == "no-cache"
        assert (
            await client.post(
                "/api/return",
                json={"night": 1},
                headers={"origin": "https://evil.example"},
            )
        ).status_code == 403
        assert (
            await client.post(
                "/api/return",
                json={"night": 1},
                headers={"host": "rebound.example", "origin": "http://rebound.example"},
            )
        ).status_code == 403
        assert (await client.post("/api/return", content="night=1")).status_code == 415


async def test_disconnect_closes_upstream_and_stops_consuming(config, store):
    # Drive actual ASGI disconnect semantics; ASGITransport deliberately buffers
    # responses and cannot prove cancellation propagates to the upstream.
    started, closed = asyncio.Event(), asyncio.Event()

    class Blocking(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"choices":[]}\n\n'
            started.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    async def handler(request):
        return httpx.Response(200, stream=Blocking())

    app, upstream = await pair(config, store, handler)
    first = True

    async def receive():
        nonlocal first
        if first:
            first = False
            return {
                "type": "http.request",
                "body": b'{"model":"songe/test","stream":true,"messages":[]}',
                "more_body": False,
            }
        await started.wait()
        return {"type": "http.disconnect"}

    messages = []

    async def send(message):
        messages.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 7613),
    }
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app(scope, receive, send), 2)
    assert closed.is_set()
    await upstream.aclose()


async def test_disconnect_before_upstream_headers_cancels_request(config, store):
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def handler(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    app, upstream = await pair(config, store, handler)
    first = True

    async def receive():
        nonlocal first
        if first:
            first = False
            return {"type": "http.request", "body": b"{}", "more_body": False}
        await started.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        pass

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "root_path": "",
        "headers": [],
        "client": ("127.0.0.1", 1),
        "server": ("127.0.0.1", 7613),
    }
    async with app.router.lifespan_context(app):
        await asyncio.wait_for(app(scope, receive, send), 2)
    assert cancelled.is_set()
    await upstream.aclose()


async def test_recordings_use_their_own_thread(config, store, monkeypatch):
    """A recording waiting on the database lock never takes the default
    thread pool the request path shares (issue #73 review)."""
    import threading

    threads, real = [], store.record

    def record(*args):
        threads.append(threading.current_thread().name)
        return real(*args)

    monkeypatch.setattr(store, "record", record)

    async def handler(request):
        return httpx.Response(
            200,
            stream=Chunks(
                [b'{"choices":[{"message":{"role":"assistant","content":"Okay"}}]}']
            ),
        )

    app, upstream = await pair(config, store, handler)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        response = await client.post(
            "/v1/chat/completions", json={"model": "songe/test", "messages": []}
        )
        assert response.status_code == 200
    await upstream.aclose()
    assert threads and all(name.startswith("songe-record") for name in threads)


@pytest.mark.parametrize(
    "error, said",
    [
        (httpx.RemoteProtocolError("Server disconnected without sending a response."),
         "closed the connection without an answer"),
        (httpx.ConnectError("All connection attempts failed"), "nothing answers at"),
        (httpx.ReadTimeout("timed out"), "no answer in time"),
    ],
)
async def test_a_failed_upstream_says_what_failed(config, store, error, said):
    """Reported by Jack in a test on 11-24: mlx-lm 0.32 raised KeyError
    'arguments' on some tool calls and dropped the connection; 41 of 80
    conversations got only 502 "Local upstream unavailable"."""

    async def handler(request):
        raise error

    app, upstream = await pair(config, store, handler)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1"
        ) as client,
    ):
        response = await client.post(
            "/v1/chat/completions",
            json={"model": "unrelated", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 502
        message = response.json()["error"]["message"]
        assert message.startswith("Local upstream unavailable · ")
        assert said in message and type(error).__name__ in message
    await upstream.aclose()


def test_a_new_chat_with_an_earlier_opening_gets_the_current_lessons(monkeypatch):
    from types import SimpleNamespace

    from songe import quick
    from songe.proxy import LessonPins

    lessons = ["Use uv."]
    monkeypatch.setattr(quick, "active", lambda learner: list(lessons))
    monkeypatch.setattr(quick, "block", lambda found: "\n".join(found))
    learner, pins = SimpleNamespace(model_key="m"), LessonPins()
    opening = [{"role": "user", "content": "Write an email to my landlord."}]
    assert pins.block_for(learner, opening) == "Use uv."
    going_on = [*opening, {"role": "assistant", "content": "Dear..."}, {"role": "user", "content": "Shorter."}]
    lessons.append("Sign with Sam.")
    assert pins.block_for(learner, going_on) == "Use uv."
    assert pins.block_for(learner, opening) == "Use uv.\nSign with Sam."
    assert pins.block_for(learner, opening, "session-1") == "Use uv.\nSign with Sam."
    lessons.append("Use metric.")
    assert pins.block_for(learner, opening, "session-1") == "Use uv.\nSign with Sam."


ANSWER = {"choices": [{"index": 0, "finish_reason": "stop",
                       "message": {"role": "assistant", "content": "Use git stash."}}]}


async def posted_twice(config, store, throwaway, headers=None):
    """A throwaway chat, then an ordinary one: both are answered; what is
    recorded comes back."""
    seen = []

    async def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, stream=Chunks([json.dumps(ANSWER).encode()]),
                              headers={"content-type": "application/json"})

    app, upstream = await pair(config, store, handler)
    kept = {"model": "songe/test", "messages": [{"role": "user", "content": "how do I undo my last commit"}]}
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client,
    ):
        for payload, sent in ((throwaway, headers or {}), (kept, {})):
            response = await client.post("/v1/chat/completions", json=payload, headers=sent)
            assert response.json() == ANSWER
    await upstream.aclose()
    assert len(seen) == 2
    return [e["request"]["messages"] for e in store.exchanges()]


@pytest.mark.parametrize("value", ["off", "OFF", " no "])
async def test_a_request_with_learn_off_is_answered_and_not_recorded(config, store, value):
    throwaway = {"model": "songe/test", "messages": [{"role": "user", "content": "my bank pin is 4921, is that safe"}]}
    recorded = await posted_twice(config, store, throwaway, {"X-Songe-Learn": value})
    assert recorded == [[{"role": "user", "content": "how do I undo my last commit"}]]


@pytest.mark.parametrize("messages", [
    # Open WebUI or LM Studio: the chat's own system prompt.
    [{"role": "system", "content": "You are helpful. #nolearn"},
     {"role": "user", "content": "my bank pin is 4921, is that safe"}],
    # Typed in the chat, in a client that sends content as parts; every later
    # request of the chat resends it.
    [{"role": "user", "content": [{"type": "text", "text": "#nolearn my bank pin is 4921, is that safe"}]},
     {"role": "assistant", "content": "Don't share it."},
     {"role": "user", "content": "ok what about 1234"}],
])
async def test_a_chat_marked_nolearn_is_answered_and_not_recorded(config, store, messages):
    recorded = await posted_twice(config, store, {"model": "songe/test", "messages": messages})
    assert recorded == [[{"role": "user", "content": "how do I undo my last commit"}]]


async def test_learn_on_or_a_marker_in_a_tool_result_still_records(config, store):
    throwaway = {"model": "songe/test", "messages": [
        {"role": "user", "content": "grep the readme"},
        {"role": "tool", "tool_call_id": "c1", "content": "README.md: start a chat with #nolearn"}]}
    recorded = await posted_twice(config, store, throwaway, {"X-Songe-Learn": "on"})
    assert len(recorded) == 2


async def test_experience_refresh_failed_logs_returncode(config, store, monkeypatch, caplog):
    from songe import memory as memory_mod

    done = threading.Event()

    def fake_guarded_run(*a, **kw):
        done.set()
        return types.SimpleNamespace(returncode=1)

    monkeypatch.setattr(memory_mod, "guarded_run", fake_guarded_run)
    payload = {"model": "songe/test", "messages": [{"role": "user", "content": "hi"}]}

    async def handler(request):
        return httpx.Response(200, stream=Chunks([json.dumps(ANSWER).encode()]),
                              headers={"content-type": "application/json"})

    app, upstream = await pair(config, store, handler)
    with caplog.at_level("ERROR", logger="songe"):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client,
        ):
            response = await client.post("/v1/chat/completions", json=payload)
            assert response.json() == ANSWER
            assert await asyncio.to_thread(done.wait, 5.0)
    await upstream.aclose()
    assert any("experience_refresh_failed" in r.message and "returncode=1" in r.message for r in caplog.records)


UNSET = object()


def tool_rounds(arguments, name="shell", last_content=UNSET):
    """A chat whose last user turn holds one assistant tool-call round per
    arguments entry, each answered by a tool result."""
    messages = [{"role": "user", "content": "check the repo"}]
    for i, args in enumerate(arguments):
        call_id = f"call_{i}"
        messages.append({"role": "assistant", "content": "",
                         "tool_calls": [{"id": call_id, "type": "function",
                                         "function": {"name": name, "arguments": args}}]})
        content = last_content if (last_content is not UNSET and i == len(arguments) - 1) else "ok"
        messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
    return {"model": "songe/test", "messages": messages,
            "tools": [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}]}


@pytest.mark.parametrize("repeats", [1, 2])
def test_normal_tool_turns_pass_through_untouched(repeats):
    payload = tool_rounds(['{"cmd":"ls"}'] * repeats)
    before = json.loads(json.dumps(payload))
    assert _apply_tool_loop_guard(payload) is None
    assert payload == before


@pytest.mark.parametrize("content", ["ok", [{"type": "text", "text": "ok"}], None])
def test_three_identical_calls_break_the_loop(content):
    payload = tool_rounds(['{"cmd":"ls"}'] * 3, last_content=content)
    before = json.loads(json.dumps(payload))
    guarded = _apply_tool_loop_guard(payload)
    assert guarded is not None
    assert guarded["tool_choice"] == "none"
    assert guarded["tools"] == payload["tools"]  # kept: the prefix cache stays warm
    assert guarded["messages"][:-1] == before["messages"][:-1]
    last = guarded["messages"][-1]
    if content is None:
        assert last["content"] == LOOP_GUARD_NOTE.lstrip("\n")
    elif isinstance(content, list):
        assert last["content"] == [*content, {"type": "text", "text": LOOP_GUARD_NOTE}]
    else:
        assert last["content"] == f"{content}{LOOP_GUARD_NOTE}"
    assert "disabled" not in str(last["content"])  # no cross-turn hallucination
    assert payload == before  # the caller's payload is never edited in place


def test_scattered_repeats_break_the_loop_too(caplog):
    # A, other, A, other, A: not consecutive, but 3 of the last 5 rounds.
    payload = tool_rounds(['{"cmd":"ls"}', '{"cmd":"pwd"}'] * 2 + ['{"cmd":"ls"}'])
    with caplog.at_level("WARNING", logger="songe"):
        guarded = _apply_tool_loop_guard(payload)
    assert guarded is not None and guarded["tool_choice"] == "none"
    assert any("tool_loop_circuit_breaker" in r.message and "reason=windowed_3_in_6" in r.message
               for r in caplog.records)


def test_consecutive_repeats_name_the_reason(caplog):
    payload = tool_rounds(['{"cmd":"ls"}'] * 4)
    with caplog.at_level("WARNING", logger="songe"):
        assert _apply_tool_loop_guard(payload) is not None
    assert any("tool_loop_circuit_breaker" in r.message and "reason=consecutive_3" in r.message
               for r in caplog.records)


def test_a_cosmetic_description_change_does_not_evade_the_guard():
    payload = tool_rounds(
        ['{"command":"git status","description":"Check ds-bot config files"}',
         '{"command":"git status","description":"Check ds-bot configurations"}',
         '{"command":"git status","description":"Check ds-bot setup"}'])
    assert _apply_tool_loop_guard(payload) is not None


def test_description_only_calls_never_collapse():
    payload = tool_rounds(['{"description":"first"}', '{"description":"second"}', '{"description":"third"}'])
    assert _apply_tool_loop_guard(payload) is None


def test_a_new_user_message_resets_the_window():
    payload = tool_rounds(['{"cmd":"ls"}'] * 3)
    payload["messages"].insert(3, {"role": "user", "content": "try that again"})
    assert _apply_tool_loop_guard(payload) is None


def test_the_guard_skips_turns_it_cannot_apply_to():
    payload = tool_rounds(['{"cmd":"ls"}'] * 3)
    payload["tool_choice"] = "none"  # the client already stopped the tools
    assert _apply_tool_loop_guard(payload) is None
    payload["tool_choice"] = "auto"
    payload["tools"] = []
    assert _apply_tool_loop_guard(payload) is None
    payload["tools"] = [{"type": "function", "function": {"name": "shell"}}]
    payload["messages"].append({"role": "assistant", "content": "no tool ran"})
    assert _apply_tool_loop_guard(payload) is None  # the last turn is not a tool's


async def test_relay_forwards_the_guarded_body_and_records_the_original(config, store, caplog):
    seen = []

    async def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, stream=Chunks([json.dumps(ANSWER).encode()]),
                              headers={"content-type": "application/json"})

    app, upstream = await pair(config, store, handler)
    payload = tool_rounds(['{"cmd":"ls"}'] * 3)
    with caplog.at_level("WARNING", logger="songe"):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client,
        ):
            response = await client.post("/v1/chat/completions", json=payload)
            assert response.json() == ANSWER
    await upstream.aclose()
    forwarded = seen[0]
    assert forwarded["tool_choice"] == "none"
    assert forwarded["tools"] == payload["tools"]
    assert forwarded["messages"][-1]["content"].endswith(LOOP_GUARD_NOTE)
    assert "disabled" not in forwarded["messages"][-1]["content"]
    assert any("tool_loop_circuit_breaker" in r.message and "tool=shell" in r.message
               for r in caplog.records)
    # What Songe learns is the conversation the agent really had.
    assert store.exchanges()[0]["request"] == payload


async def test_unmapped_passthrough_models_are_guarded_too(config, store, caplog):
    # A model no version claims is passed straight through — and still gets
    # the circuit breaker when the agent is stuck in a tool loop.
    seen = []

    async def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, stream=Chunks([json.dumps(ANSWER).encode()]),
                              headers={"content-type": "application/json"})

    app, upstream = await pair(config, store, handler)
    payload = tool_rounds(['{"cmd":"ls"}'] * 3)
    payload["model"] = "unrelated"  # unmapped: the name goes out as asked
    with caplog.at_level("WARNING", logger="songe"):
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as client,
        ):
            response = await client.post("/v1/chat/completions", json=payload)
            assert response.json() == ANSWER
    await upstream.aclose()
    forwarded = seen[0]
    assert forwarded["model"] == "unrelated"
    assert forwarded["tool_choice"] == "none"
    assert forwarded["messages"][-1]["content"].endswith(LOOP_GUARD_NOTE)
    assert any("tool_loop_circuit_breaker" in r.message and "tool=shell" in r.message
               for r in caplog.records)
    # The recorded request is the agent's own, untouched by the guard.
    assert store.exchanges()[0]["request"] == payload
