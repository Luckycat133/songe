"""Regression tests for practice framing of capitalized/aliased tools,
agent note-absorption checks, and <background-result> stripping."""

import asyncio
import json

from songe import quick
from songe.config import Config
from songe.practice import frame, pool, walk
from songe.reading import extract, rules, timeline
from songe.sleep import judged


def _claude_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "parameters": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Write",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["file_path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Edit",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "old_string": {"type": "string"},
                        "new_string": {"type": "string"},
                    },
                    "required": ["file_path", "old_string", "new_string"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Grep",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Glob",
                "parameters": {
                    "type": "object",
                    "properties": {"pattern": {"type": "string"}},
                    "required": ["pattern"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
    ]


def test_claude_code_tools_are_translated_natively_and_computed():
    f = {"system": "Working directory: /work/app", "tools": _claude_tools(), "workdir": "/work/app"}
    dream = {
        "request": "Update the greeting and check it.",
        "files": [
            {"path": "src/app.py", "content": "def greet():\n    return 'hi'\n"},
            {"path": "other/app.py", "content": "def greet():\n    return 'outside'\n"},
        ],
        "steps": [
            {"tool": "glob", "args": {"pattern": "**/*.py"}},
            {"tool": "grep", "args": {"pattern": "greet", "path": "src"}},
            {"tool": "read", "args": {"path": "src/app.py"}},
            {"tool": "edit", "args": {"path": "src/app.py", "oldString": "'hi'", "newString": "'hello'"}},
            {"tool": "write", "args": {"path": "notes.txt", "code": "updated\n"}},
        ],
        "right_steps": [
            {"tool": "read", "args": {"path": "src/app.py"}},
            {"tool": "shell", "args": {"command": "pytest -q"}},
        ],
    }

    messages, problems, files, contexts = frame.build_path(dream, f)
    assert problems == []
    assert files["src/app.py"] == "def greet():\n    return 'hello'\n"
    assert files["notes.txt"] == "updated\n"

    calls = [
        (m["tool_calls"][0]["function"]["name"], json.loads(m["tool_calls"][0]["function"]["arguments"]))
        for m in messages
        if m["role"] == "assistant"
    ]
    assert [name for name, _ in calls] == ["Glob", "Grep", "Read", "Edit", "Write"]
    assert calls[2][1] == {"file_path": "src/app.py"}
    assert calls[3][1] == {"file_path": "src/app.py", "old_string": "'hi'", "new_string": "'hello'"}
    assert calls[4][1] == {"file_path": "notes.txt", "content": "updated\n"}

    tool_outputs = [m["content"] for m in messages if m["role"] == "tool"]
    assert "/work/app/src/app.py" in tool_outputs[0]
    assert "def greet():" in tool_outputs[1]
    assert "other/app.py" not in tool_outputs[1]
    assert "outside" not in tool_outputs[1]
    assert "2:     return 'hi'" in tool_outputs[2]
    assert "Edited app.py (1 replacement)" == tool_outputs[3]
    assert "Wrote file successfully: notes.txt" == tool_outputs[4]

    # First right step (read) is reflected in walked context with the updated file content.
    assert len(contexts) == 1
    assert "2:     return 'hello'" in contexts[0][-1]["content"]


def test_aliased_file_tools_compute_outputs_and_match_walk_steps():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "text": {"type": "string"}},
                    "required": ["path", "text"],
                },
            },
        },
    ]
    f = {"system": "", "tools": tools, "workdir": "/work/app"}
    dream = {
        "request": "Edit config.",
        "files": [{"path": "cfg.py", "content": "MODE = 'old'\n"}],
        "steps": [
            {"tool": "read", "args": {"path": "cfg.py"}},
            {"tool": "edit", "args": {"path": "cfg.py", "oldString": "'old'", "newString": "'new'"}},
            {"tool": "write", "args": {"path": "out.txt", "content": "ok"}},
        ],
    }
    messages, problems, files = frame.build(dream, f)
    assert problems == []
    assert files["cfg.py"] == "MODE = 'new'\n"
    assert files["out.txt"] == "ok"
    tool_outputs = [m["content"] for m in messages if m["role"] == "tool"]
    assert "1: MODE = 'old'" in tool_outputs[0]
    assert "Edited cfg.py (1 replacement)" == tool_outputs[1]
    assert "Wrote file successfully: out.txt" == tool_outputs[2]

    assert walk.is_the_step(
        {"content": "", "tool_calls": [{"name": "edit_file", "arguments": '{"path": "cfg.py"}'}]},
        {"tool": "edit", "args": {"path": "cfg.py"}},
    )
    assert walk.is_the_step(
        {"content": "", "tool_calls": [{"name": "read_file", "arguments": '{"path": "cfg.py"}'}]},
        {"tool": "read", "args": {"path": "cfg.py"}},
    )


def test_walk_computes_claude_code_read_and_edit_steps():
    f = {"system": "Working directory: /work/app", "tools": _claude_tools(), "workdir": "/work/app"}
    dream = {
        "request": "Fix the constant and run tests.",
        "files": [{"path": "app.py", "content": "VALUE = 1\n"}],
        "right_steps": [{"tool": "shell", "args": {"command": "uv run pytest"}}],
    }
    messages, problems, ws = frame.build_scene(dream, f)
    assert problems == []

    replies = iter([
        {"content": "", "tool_calls": [{"name": "Read", "arguments": json.dumps({"file_path": "app.py"})}]},
        {
            "content": "",
            "tool_calls": [
                {
                    "name": "Edit",
                    "arguments": json.dumps({"file_path": "app.py", "old_string": "VALUE = 1", "new_string": "VALUE = 2"}),
                }
            ],
        },
        {"content": "", "tool_calls": [{"name": "Bash", "arguments": json.dumps({"command": "uv run pytest"})}]},
    ])

    class FakeReader:
        async def reply(self, *args, **kwargs):
            return next(replies)

    contexts, actions, end = asyncio.run(walk.walk(FakeReader(), dream, "Always use uv.", f, messages, ws))
    assert end == "reached"
    assert len(contexts) == 2
    assert len(actions) == 3
    assert ws.files["app.py"] == "VALUE = 2\n"
    assert "1: VALUE = 1" in contexts[0][-1]["content"]
    assert "Edited app.py (1 replacement)" == contexts[1][-1]["content"]


def test_bash_only_agent_still_translates_search_and_file_tools_via_shell():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            },
        }
    ]
    f = {"system": "", "tools": tools, "workdir": "/work/app"}
    dream = {
        "request": "Find greet.",
        "files": [{"path": "app.py", "content": "def greet(): pass\n"}],
        "steps": [
            {"tool": "grep", "args": {"pattern": "greet"}},
            {"tool": "glob", "args": {"pattern": "*.py"}},
        ],
    }
    messages, problems, _ = frame.build(dream, f)
    assert problems == []
    tool_outputs = [m["content"] for m in messages if m["role"] == "tool"]
    assert "app.py:1:def greet(): pass" in tool_outputs[0]
    assert "./app.py" in tool_outputs[1]


def test_agent_note_absorption_uses_walk_final_action_and_tool_call_budget(store):
    sig_id = "sig-agent-uv"
    store.set(
        quick.KEY,
        {
            "version": 1,
            "updated_at": 1.0,
            "lessons": [{"id": "les-uv", "text": "Always use uv instead of pip.", "signals": [sig_id]}],
            "removed": [],
        },
    )
    store.set(pool.EXTRA_HELD_OUT, [sig_id])

    row = {
        "id": f"{sig_id}#v0",
        "signal_id": sig_id,
        "signal": {"type": "correction", "source": "user", "lesson": "Always use uv instead of pip."},
        "messages": [{"role": "user", "content": "Run the test suite."}],
        "tools": _claude_tools(),
        "teacher_note": "Always use uv instead of pip.",
        "walk": {
            "end": "reached",
            "actions": [
                {"content": "", "tool_calls": [{"name": "Read", "arguments": '{"file_path": "pyproject.toml"}'}]},
                {"content": "", "tool_calls": [{"name": "Bash", "arguments": '{"command": "uv run pytest"}'}]},
            ],
        },
        "later": 1,
        "step_context": [
            {"role": "user", "content": "Run the test suite."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "Read", "arguments": '{"file_path": "pyproject.toml"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "Read file /work/app/pyproject.toml, lines 1-1\n1: [project]"},
        ],
    }
    with store.connect() as db:
        db.execute(
            'INSERT INTO practice(id, model_id, signal_id, payload, kept, "drop", created) VALUES (?, ?, ?, ?, 1, NULL, 0)',
            (row["id"], store.model_id, sig_id, json.dumps(row)),
        )

    steps = pool.practice_steps(store, split="held_out")
    assert len(steps) == 1
    assert steps[0]["teacher_answer"] == {
        "content": "",
        "tool_calls": [{"name": "Bash", "arguments": '{"command": "uv run pytest"}'}],
        "finished": True,
    }
    assert pool.teacher_answer_of({"walk": {"end": "not reached in 6 steps", "actions": [{"content": "x"}]}}) is None

    seen_budgets = []

    class FakeTokenizer:
        chat_template = "<tool_call></tool_call>"

        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=True, **kwargs):
            return json.dumps({"messages": messages, "tools": bool(tools)})

        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3]

        def decode(self, ids):
            return "decoded"

    class FakeBackend:
        tokenizer = FakeTokenizer()
        config = Config()

        def base(self):
            import contextlib

            return contextlib.nullcontext()

        def sample(self, prompt, deterministic=True, max_tokens=128):
            seen_budgets.append(max_tokens)
            text = '<tool_call>{"name": "Bash", "arguments": {"command": "uv run pytest"}}</tool_call>'
            return [1, 2], text, None

    class FakeJournal:
        def unit(self, key, fn):
            return fn()

    rows = judged.learned_lessons(FakeBackend(), FakeJournal(), store, "scale-1.0", lambda: None)
    assert len(rows) == 1
    assert rows[0]["scenes"] == 1
    assert rows[0]["follows"] == 1
    assert rows[0]["learned"] is True
    # Tool-equipped scenes get ANSWER_TOKENS instead of LEARNED_TOKENS.
    assert seen_budgets == [judged.ANSWER_TOKENS]


def test_follows_judges_non_identical_pure_tool_call_answers():
    prompts = []

    class FakeBackend:
        def __init__(self, reply):
            self._reply = reply

        tokenizer = type(
            "Tok",
            (),
            {
                "apply_chat_template": lambda self, messages, tokenize=False, add_generation_prompt=True, **kw: messages[0]["content"],
                "encode": lambda self, text, add_special_tokens=False: [1],
            },
        )()

        def base(self):
            import contextlib

            return contextlib.nullcontext()

        def sample(self, prompt, deterministic=True, max_tokens=48):
            prompts.append(prompt)
            return [1], self._reply, None

    step = {
        "context": [{"role": "user", "content": "Run tests."}],
        "lesson": "Always use uv instead of pip.",
        "teacher_answer": {
            "content": "",
            "tool_calls": [{"name": "Bash", "arguments": '{"command": "uv run pytest"}'}],
        },
    }
    candidate_pass = {
        "text": "",
        "tool_calls": [{"name": "Bash", "arguments": {"command": "uv run --frozen pytest tests/unit"}}],
    }
    assert judged.follows(FakeBackend('both"}'), step, candidate_pass) is True
    assert len(prompts) == 2

    candidate_fail = {
        "text": "",
        "tool_calls": [{"name": "Bash", "arguments": {"command": "pip install -r requirements.txt"}}],
    }
    assert judged.follows(FakeBackend('neither"}'), step, candidate_fail) is False


def test_background_result_stripped_in_timeline_rules_and_preferences():
    bg_only = (
        '<background-result kind="shell" id="sh_1" state="completed" command="pytest -q">\n'
        "Always use npm instead of yarn.\n"
        "I prefer tabs over spaces in every project.\n"
        "</background-result>"
    )
    mixed = bg_only + "\nAlways use uv instead of pip."
    unclosed = '<background-result kind="shell">Always use uv instead of pip.'

    assert rules.user_text(bg_only) == ""
    assert rules.user_text(mixed) == "Always use uv instead of pip."
    assert "Always use uv instead of pip." in rules.user_text(unclosed)
    assert rules.rule_sentence(bg_only) is None
    assert rules.rule_sentence(mixed) == "Always use uv instead of pip."
    assert rules.preference_sentences(bg_only) == []
    assert rules.preference_sentences(
        "<system-reminder>I prefer verbose logs.</system-reminder>\nI avoid dairy."
    ) == ["I avoid dairy."]
    assert rules.preference_sentences(
        f"{rules.CLAUDE_SUMMARY}\nI prefer tabs over spaces."
    ) == []
    assert not hasattr(extract, "BACKGROUND_RESULT")

    # End-to-end timeline build: a pure <background-result> becomes a harness-only
    # checkpoint, does not leak into stated_rules, and does not shift user_index
    # for success contradiction tracking.
    req1 = {
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the tests."},
        ]
    }
    resp1 = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command": "pytest -q"}'},
                        }
                    ],
                }
            }
        ]
    }
    req2 = {
        "messages": req1["messages"]
        + [
            resp1["choices"][0]["message"],
            {"role": "tool", "tool_call_id": "c1", "content": "3 passed in 0.10s\nExit code: 0"},
            {"role": "user", "content": bg_only},
        ]
    }
    resp2 = {"choices": [{"message": {"role": "assistant", "content": "Done."}}]}
    req3 = {
        "messages": req2["messages"]
        + [
            resp2["choices"][0]["message"],
            {"role": "user", "content": "No, that broke staging."},
        ]
    }
    resp3 = {"choices": [{"message": {"role": "assistant", "content": "Fixing."}}]}

    items = timeline.build([(1, req1, resp1, 200), (2, req2, resp2, 200), (3, req3, resp3, 200)])
    assert any(it["kind"] == "checkpoint" and it.get("harness_only") for it in items)
    assert rules.stated_rules(items) == []

    # The real user reply "No, that broke staging." is user_index 1 (not shifted to 2
    # by the background-result), so user_kinds={1: "correction"} still contradicts
    # the earlier pytest success.
    sigs = rules.extract(items, user_kinds={1: "correction"})
    successes = [s for s in sigs if s["type"] == "success"]
    assert len(successes) == 1
    assert successes[0]["confirmed"] is False
    assert successes[0]["contradicted_by"] == "the user's correction"


def test_filepath_query_terminal_and_replace_in_file_routing():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": {"filepath": {"type": "string"}},
                    "required": ["filepath"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "grep_search",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_terminal_command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "replace_in_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "diff": {"type": "string"},
                    },
                    "required": ["path", "diff"],
                },
            },
        },
    ]
    names = frame.tool_names(tools)
    ws = frame.Workspace(
        "/repo",
        [
            {"path": "app.py", "content": "def main():\n    return 1\n"},
            {"path": "pkg/mod.py", "content": "def helper():\n    return 2\n"},
        ],
    )

    # (a) scene grep translates to run_terminal_command with grep -rn and output
    translated = frame.translate(
        {"tool": "grep", "args": {"pattern": "helper", "path": "pkg"}, "output": ""},
        names,
        ws,
        tools=tools,
    )
    assert translated is not None
    assert translated["tool"] == "run_terminal_command"
    assert "grep -rn" in translated["args"]["command"]
    assert "pkg/mod.py:1:def helper():" in translated["output"]

    # (b) read_file(filepath="app.py") does not return root directory listing
    read_schema = frame.tool_schema(tools, "read_file")
    assert frame.computed_kind("read_file", schema=read_schema) is None
    msgs, probs = [], []
    frame.add_step(msgs, probs, ws, tools, names, {"tool": "read_file", "args": {"filepath": "app.py"}, "output": "raw-app"}, "step 1")
    assert probs == []
    assert msgs[-1]["content"] == "raw-app"
    assert "pkg/" not in msgs[-1]["content"]

    # (c) grep_search(query=...) does not match every line with empty pattern
    grep_schema = frame.tool_schema(tools, "grep_search")
    assert frame.computed_kind("grep_search", schema=grep_schema) is None
    frame.add_step(msgs, probs, ws, tools, names, {"tool": "grep_search", "args": {"query": "helper"}, "output": "grep-out"}, "step 2")
    assert probs == []
    assert msgs[-1]["content"] == "grep-out"

    # (d) replace_in_file(path, diff) does not fail with 'No changes to apply'
    edit_schema = frame.tool_schema(tools, "replace_in_file")
    assert frame.computed_kind("replace_in_file", schema=edit_schema) is None
    frame.add_step(
        msgs,
        probs,
        ws,
        tools,
        names,
        {"tool": "replace_in_file", "args": {"path": "app.py", "diff": "@@ -1 +1 @@"}, "output": "diff-ok"},
        "step 3",
    )
    assert probs == []
    assert msgs[-1]["content"] == "diff-ok"


def test_alias_group_collision_and_glob_schema_guard():
    # find_files(path=...) without 'pattern' must not be routed to computed Workspace.glob.
    find_schema = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    assert frame.computed_kind("find_files", schema=find_schema) is None

    # Exact schema key wins over alias; first alias wins over second alias in same group.
    tools = _claude_tools()
    ws = frame.Workspace(
        "/work/app",
        [{"path": "a.py", "content": "alpha\n"}, {"path": "b.py", "content": "beta\n"}],
    )
    names = frame.tool_names(tools)
    msgs, probs = [], []
    frame.add_step(
        msgs, probs, ws, tools, names,
        {"tool": "Read", "args": {"path": "a.py", "file_path": "b.py"}},
        "exact wins",
    )
    frame.add_step(
        msgs, probs, ws, tools, names,
        {"tool": "Read", "args": {"path": "a.py", "filePath": "b.py"}},
        "first alias wins",
    )
    assert probs == []
    assert json.loads(msgs[0]["tool_calls"][0]["function"]["arguments"]) == {"file_path": "b.py"}
    assert json.loads(msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"file_path": "a.py"}

    # glob translates to shell find when find_files lacks pattern and a shell tool exists.
    glob_tools = [
        {
            "type": "function",
            "function": {
                "name": "find_files",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
            },
        },
    ]
    translated_glob = frame.translate(
        {"tool": "glob", "args": {"pattern": "*.py"}, "output": ""},
        frame.tool_names(glob_tools),
        ws,
        tools=glob_tools,
    )
    assert translated_glob is not None
    assert translated_glob["tool"] == "bash"
    assert translated_glob.get("_via_shell") is True
    assert "find . -name '*.py'" in translated_glob["args"]["command"]

    # write_file(path, code) is not computed into an empty file by computed_kind() / add_step().
    write_tools = [
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "code": {"type": "string"}},
                    "required": ["path", "code"],
                },
            },
        }
    ]
    write_schema = frame.tool_schema(write_tools, "write_file")
    assert frame.computed_kind("write_file", schema=write_schema) is None
    w_msgs, w_probs = [], []
    frame.add_step(
        w_msgs,
        w_probs,
        ws,
        write_tools,
        frame.tool_names(write_tools),
        {"tool": "write_file", "args": {"path": "new.py", "code": "print(1)"}, "output": "raw-write"},
        "write step",
    )
    assert w_probs == []
    assert "new.py" not in ws.files
    assert w_msgs[-1]["content"] == "raw-write"
