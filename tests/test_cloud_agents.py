"""Cloud providers that run the user's own logged-in coding-agent CLI
(cloud/agents.py): fake `claude` and `codex` executables on PATH record how
they were run; nothing here reaches a real CLI or provider."""

import json
import os
import sys
from pathlib import Path

import pytest

from songe import cloud
from songe.cloud import agents, ledger
from songe.wording import CODEX_FILE_ACCESS, cloud_disclaimer

WINDOWS = os.name == "nt"
# The fakes' file names: a #! script here, a .cmd shim running it on Windows.
EXE = ".cmd" if WINDOWS else ""
FAKE = r'''#!{python}
import json, os, sys, time
from pathlib import Path
argv, prompt = sys.argv[1:], sys.stdin.read() if "--version" not in sys.argv else ""
mode = os.environ.get("FAKE_MODE", "ok")
if "--version" in argv:
    print("{version}")
    sys.exit(0)
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps({{"argv": argv, "cwd": os.getcwd(), "files": os.listdir("."), "stdin": prompt}}) + "\n")
if mode == "slow":
    time.sleep(5)
verdict = "no" if "# Load the data" in prompt else "yes"
answer = '{{"follows": "%s"}}' % verdict
NAME = "{name}"
if NAME == "claude":
    if mode == "logged_out":
        print(json.dumps({{"type": "result", "is_error": True, "result": "Not logged in · Please run /login"}}))
        sys.exit(1)
    if mode == "limit":
        print(json.dumps({{"type": "result", "is_error": True, "result": "Claude AI usage limit reached|1764500000",
                          "api_error_status": 429}}))
        sys.exit(1)
    if mode == "overloaded":
        print(json.dumps({{"type": "result", "is_error": True, "api_error_status": 529,
                          "result": "API Error: 529 Overloaded. Try again in a moment."}}))
        sys.exit(1)
    if mode == "keyring":
        print("warning: could not read credentials from the keyring", file=sys.stderr)
        print(json.dumps({{"type": "result", "is_error": True, "result": "Something went wrong"}}))
        sys.exit(1)
    print(json.dumps({{"type": "result", "is_error": False, "result": answer, "total_cost_usd": 0.0123,
                      "usage": {{"input_tokens": 10, "cache_read_input_tokens": 1500, "cache_creation_input_tokens": 0,
                                "output_tokens": 7}},
                      "modelUsage": {{"claude-opus-5-5": {{}}}}}}))
else:
    if mode == "logged_out":
        print("Error: Not logged in. Run `codex login`.", file=sys.stderr)
        sys.exit(1)
    if mode == "limit":
        print(json.dumps({{"type": "error", "message": "You've hit your usage limit. Try again in 3 hours."}}))
        sys.exit(1)
    out = Path(argv[argv.index("-o") + 1])
    out.write_text(answer)
    print(json.dumps({{"type": "thread.started", "thread_id": "t"}}))
    if mode == "warn":
        print(json.dumps({{"type": "error", "message": "stream disconnected, retrying 1/5"}}))
    print(json.dumps({{"type": "turn.completed", "usage": {{"input_tokens": 22000, "cached_input_tokens": 21000,
                                                         "output_tokens": 9, "reasoning_output_tokens": 30}}}}))
'''


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    """Fake claude and codex on PATH (and nothing else of theirs); returns
    the calls they record."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, version in (("claude", "2.1.332 (Claude Code)"), ("codex", "codex-cli 0.172.0")):
        script = (tmp_path / f"fake_{name}.py") if WINDOWS else (bin_dir / name)
        script.write_text(FAKE.format(python=sys.executable, name=name, version=version), encoding="utf-8")
        script.chmod(0o755)
        if WINDOWS:
            (bin_dir / f"{name}.cmd").write_text(f'@"{sys.executable}" "{script}" %*\r\n')
    log = tmp_path / "calls.jsonl"
    # Only the fakes and the system: never a real claude or codex on this machine's PATH.
    monkeypatch.setenv("PATH", os.pathsep.join([str(bin_dir), "/usr/bin", "/bin"]))
    # This machine's own installs stay out of reach: a home of its own, no
    # system install places, no login shell.
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("SHELL", str(tmp_path / "no-shell"))
    monkeypatch.setattr(agents, "INSTALL_DIRS", ("~/.local/bin", "~/.npm-global/bin"))
    monkeypatch.setattr(agents, "WINDOWS_DIRS", ())
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # expanduser on Windows
    monkeypatch.setenv("FAKE_LOG", str(log))
    monkeypatch.setenv("FAKE_MODE", "ok")
    agents._found.clear()

    def calls():
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []

    return calls


def turn_on(store, provider="claude-code", **extra):
    changes = {"accept_disclaimer": True, "provider": provider, "model": "", "enabled": True} | extra
    return cloud.update(store, changes)


def test_claude_code_runs_with_no_tools_hooks_or_session_and_the_prompt_on_stdin(store, fakes):
    settings, found = turn_on(store)
    assert settings.enabled and found.ok
    assert found.message == "works · 2.1.332 · your login · 200 calls a night"
    reply = cloud.complete(store, [{"role": "system", "content": "You judge."},
                                   {"role": "user", "content": "Does it follow?"}], purpose="judge")
    assert reply.text == '{"follows": "yes"}'
    call = fakes()[-1]
    argv = call["argv"]
    assert argv[:3] == ["-p", "--output-format", "json"]
    assert argv[argv.index("--tools") + 1] == ""
    assert "--strict-mcp-config" in argv and "--no-session-persistence" in argv
    # No settings files: no CLAUDE.md instructions or memory come along.
    assert argv[argv.index("--setting-sources") + 1] == ""
    assert json.loads(argv[argv.index("--settings") + 1]) == {"disableAllHooks": True}
    assert "--system-prompt" in argv and "--bare" not in argv and "--model" not in argv
    # The conversation flattened into one prompt on stdin, never in argv.
    assert "## Instructions\nYou judge." in call["stdin"] and "## User\nDoes it follow?" in call["stdin"]
    assert not any("Does it follow" in a for a in argv)
    # A fresh empty folder, removed afterwards.
    assert call["files"] == [] and Path(call["cwd"]).name.startswith("songe-cloud-")
    assert not Path(call["cwd"]).exists()
    # Tokens on the user's plan; no dollars counted.
    row = ledger.calls(store)[-1]
    assert row["purpose"] == "judge" and row["ok"] and row["cost_source"] == "subscription"
    assert row["prompt_tokens"] == 1510 and row["completion_tokens"] == 7 and row["cost_usd"] == 0.0
    assert row["provider"] == "Claude Code"


def test_a_chosen_model_is_passed(store, fakes):
    turn_on(store, model="sonnet")
    assert fakes()[-1]["argv"][-2:] == ["--model", "sonnet"]


def test_codex_runs_read_only_ephemeral_in_a_temp_folder(store, fakes):
    settings, _ = turn_on(store, "codex", accept_codex_file_access=True, model="gpt-6.2-sol")
    assert settings.budget_calls == 20  # roughly 5k to 15k tokens go in with each Codex call
    reply = cloud.complete(store, [{"role": "user", "content": "Is it right?"}], purpose="sfd")
    assert reply.text == '{"follows": "yes"}'
    call = fakes()[-1]
    argv = call["argv"]
    assert argv[0] == "exec" and argv[argv.index("--sandbox") + 1] == "read-only"
    assert {"--skip-git-repo-check", "--ephemeral", "--json"} <= set(argv)
    folder = Path(argv[argv.index("-C") + 1])
    assert folder.resolve() == Path(call["cwd"]).resolve() and argv[argv.index("-m") + 1] == "gpt-6.2-sol"
    assert Path(argv[argv.index("-o") + 1]).parent == folder
    assert argv[-1] == "-" and call["stdin"] == "Is it right?"
    assert not Path(call["cwd"]).exists()
    row = ledger.calls(store)[-1]
    assert row["prompt_tokens"] == 22000 and row["completion_tokens"] == 39


def test_codex_runs_without_its_tools_instructions_or_mcp_servers(store, fakes, tmp_path, monkeypatch):
    """What Codex sends with every call, cut down (agents.LEAN): live, 22.4k
    tokens for a one-word question, 4.6k with these overrides."""
    home = tmp_path / "codex-home"
    home.mkdir()
    (home / "config.toml").write_text('model = "x"\n[mcp_servers.node_repl]\ncommand = "node"\n'
                                      '[mcp_servers.research-agent]\ncommand = "r"\n'
                                      '[mcp_servers."odd.name"]\ncommand = "o"\n', encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(home))
    turn_on(store, "codex", accept_codex_file_access=True)
    call = fakes()[-1]
    argv = call["argv"]
    overrides = [argv[i + 1] for i, a in enumerate(argv) if a == "-c"]
    assert {"features.shell_tool=false", "features.apps=false", 'web_search="disabled"',
            "skills.include_instructions=false"} <= set(overrides)
    # Each MCP server of the user's Codex config off; a name a dotted key can't hold is left.
    assert [o for o in overrides if o.startswith("mcp_servers.")] == [
        "mcp_servers.node_repl.enabled=false", "mcp_servers.research-agent.enabled=false"]
    # Songe's answer-directly instructions instead of Codex's own, in the call's folder.
    instructions = next(o for o in overrides if o.startswith("model_instructions_file="))
    assert Path(json.loads(instructions.split("=", 1)[1])).parent.resolve() == Path(call["cwd"]).resolve()
    assert "instructions.md" in call["files"]
    # No --disable: a feature name this Codex doesn't know would stop the run.
    assert "--disable" not in argv and argv[-1] == "-"


def test_a_codex_config_that_cant_be_read_turns_off_no_server(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    assert agents.codex_servers() == []
    (tmp_path / "config.toml").write_text("not = [toml", encoding="utf-8")
    assert agents.codex_servers() == []


def test_codex_needs_its_own_acceptance(store, fakes):
    with pytest.raises(ValueError, match="Codex can read files"):
        turn_on(store, "codex")
    assert not cloud.load(store).enabled and fakes() == []
    settings, _ = turn_on(store, "codex", accept_codex_file_access=True)
    assert settings.enabled and cloud.summary(store)["codex_files_accepted"]
    details = cloud.details(store)
    assert details["codex_warning"] == CODEX_FILE_ACCESS


def test_switching_to_an_agent_needs_its_lines_accepted(store, fakes):
    turn_on(store)
    cloud.update(store, {"enabled": False})
    # Codex's disclaimer lines were never accepted: not on without accepting them.
    with pytest.raises(ValueError, match="Accept the description"):
        cloud.update(store, {"provider": "codex", "accept_codex_file_access": True, "enabled": True})
    lines = cloud_disclaimer("", "claude-code")
    assert any("your own Claude Code login and its plan" in line for line in lines)
    assert any("nightly number" in line for line in lines)
    assert not any("login and its plan" in line for line in cloud_disclaimer())


def test_not_logged_in_turns_it_off_with_what_to_run(store, fakes, monkeypatch):
    turn_on(store)
    monkeypatch.setenv("FAKE_MODE", "logged_out")
    with pytest.raises(cloud.Unavailable, match="not logged in"):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    settings = cloud.load(store)
    assert not settings.enabled and "run `claude` then /login" in settings.off_reason


def test_the_probe_says_when_codex_is_logged_out(store, fakes, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "logged_out")
    with pytest.raises(ValueError, match="Codex is not logged in · run `codex login`"):
        turn_on(store, "codex", accept_codex_file_access=True)


def test_a_missing_cli_is_said_plainly(store, fakes, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    agents._found.clear()
    with pytest.raises(ValueError, match="Claude Code is not installed · no `claude` found"):
        turn_on(store)


def test_a_slow_answer_times_out(store, fakes, monkeypatch):
    turn_on(store)
    monkeypatch.setenv("FAKE_MODE", "slow")
    monkeypatch.setattr(agents, "TIMEOUT", 1)
    real = agents.chat
    monkeypatch.setattr(agents, "chat", lambda p, m, msgs, **kw: real(p, m, msgs, **kw, timeout=1))
    with pytest.raises(cloud.Unavailable, match="did not answer in 1 seconds"):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    assert cloud.load(store).enabled  # a slow night is not a reason to turn it off


@pytest.mark.parametrize("provider", ["claude-code", "codex"])
def test_a_usage_limit_stops_the_asking_for_the_night(store, fakes, monkeypatch, provider):
    turn_on(store, provider, accept_codex_file_access=True)
    monkeypatch.setenv("FAKE_MODE", "limit")
    with pytest.raises(cloud.Unavailable, match="usage limit reached · stopped for tonight"):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    before = len(fakes())
    state = cloud.available(store)
    assert not state and "usage limit reached · stopped for tonight" in state.reason
    with pytest.raises(cloud.Unavailable):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    assert len(fakes()) == before  # not run again tonight
    assert cloud.load(store).enabled and "usage limit" in cloud.summary(store)["limited"]
    # The next night it runs again.
    settings = cloud.load(store)
    settings.limited = {"night": "2000-01-01", "reason": settings.limited["reason"]}
    cloud.save(store, settings)
    assert cloud.available(store)


def test_calls_per_night_cap(store, fakes):
    turn_on(store, budget_calls=2)
    for _ in range(2):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    with pytest.raises(cloud.Unavailable, match="2 calls are used up"):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    assert len([c for c in fakes() if c["stdin"] == "x"]) == 2  # the probe's two not counted
    summary = cloud.summary(store)
    assert summary["kind"] == "agent" and summary["calls_left"] == 0
    with pytest.raises(ValueError, match="Calls per night"):
        cloud.update(store, {"budget_calls": 0})


def test_no_key_is_asked_for_and_none_is_used(store, fakes):
    settings, _ = turn_on(store)
    assert not cloud.summary(store)["key"]["set"] and settings.enabled and cloud.available(store)


def test_the_setup_panel_lists_the_clis_found(store, fakes):
    found = {a["id"]: a for a in cloud.details(store)["agents"]}
    assert found["claude-code"]["found"] and found["claude-code"]["version"] == "2.1.332 (Claude Code)"
    assert found["codex"]["found"] and any("Codex login" in line for line in found["codex"]["lines"])


def test_cli_turns_codex_on_only_with_its_flag(store, fakes, monkeypatch, capsys):
    from types import SimpleNamespace

    from songe.cloud import command

    monkeypatch.setattr(sys, "stdin", SimpleNamespace(isatty=lambda: False))
    args = SimpleNamespace(action="on", provider="codex", base_url=None, model=None, budget=None, budget_calls=50,
                           accept_disclaimer=True, accept_codex_file_access=False, forget_key=False)
    assert command.main(args, store) == 1
    assert "Codex can read files on this machine" in capsys.readouterr().out
    assert not cloud.load(store).enabled
    args.accept_codex_file_access = True
    assert command.main(args, store) == 0
    settings = cloud.load(store)
    assert settings.enabled and settings.provider == "codex" and settings.budget_calls == 50
    capsys.readouterr()
    assert command.main(SimpleNamespace(action="status"), store) == 0
    shown = capsys.readouterr().out
    assert "Codex can read files" in shown and "of 50 calls" in shown


def test_the_test_button_runs_no_agent_before_its_acceptance(store, fakes):
    cloud.update(store, {"provider": "codex"})
    found = cloud.test(store)
    assert not found.ok and "accept" in found.message and fakes() == []
    cloud.update(store, {"accept_disclaimer": True, "accept_codex_file_access": True})
    assert cloud.test(store).ok
    # Claude Code's lines were never accepted: not run either.
    cloud.update(store, {"provider": "claude-code"})
    found = cloud.test(store)
    assert not found.ok and "accept what is sent with Claude Code first" in found.message


def test_another_providers_stop_does_not_carry_over(store, fakes, monkeypatch):
    turn_on(store)
    monkeypatch.setenv("FAKE_MODE", "limit")
    with pytest.raises(cloud.Unavailable):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    monkeypatch.setenv("FAKE_MODE", "ok")
    turn_on(store, "codex", accept_codex_file_access=True)
    assert cloud.available(store) and not cloud.summary(store)["limited"]


def test_a_codex_warning_on_the_way_does_not_fail_a_completed_answer(store, fakes, monkeypatch):
    turn_on(store, "codex", accept_codex_file_access=True)
    monkeypatch.setenv("FAKE_MODE", "warn")
    assert cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge").text == '{"follows": "yes"}'


@pytest.mark.parametrize("mode", ["overloaded", "keyring"])
def test_an_overloaded_or_odd_failure_fails_only_that_call(store, fakes, monkeypatch, mode):
    turn_on(store)
    monkeypatch.setenv("FAKE_MODE", mode)
    with pytest.raises(cloud.Unavailable) as raised:
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    assert "usage limit" not in raised.value.reason and "not logged in" not in raised.value.reason
    settings = cloud.load(store)
    assert settings.enabled and not cloud.summary(store)["limited"]
    monkeypatch.setenv("FAKE_MODE", "ok")
    assert cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")


def test_a_cli_gone_missing_is_not_counted_and_turns_it_off(store, fakes, monkeypatch, tmp_path):
    turn_on(store)
    (tmp_path / "bin" / f"claude{EXE}").unlink()
    agents._found.clear()
    with pytest.raises(cloud.Unavailable, match="not installed"):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    row = ledger.calls(store)[-1]
    assert row["sent"] is False and ledger.counted(store) == 0
    settings = cloud.load(store)
    assert not settings.enabled and "Claude Code is not installed" in settings.off_reason
    assert "Frontier distillation turned off" in settings.off_reason


def test_two_timeouts_in_a_row_stop_the_night(store, fakes, monkeypatch):
    turn_on(store)
    monkeypatch.setenv("FAKE_MODE", "slow")
    real = agents.chat
    monkeypatch.setattr(agents, "chat", lambda p, m, msgs, **kw: real(p, m, msgs, **kw, timeout=1))
    with pytest.raises(cloud.Unavailable, match="did not answer"):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    assert cloud.available(store)  # one slow answer is not a pattern
    with pytest.raises(cloud.Unavailable, match="did not answer"):
        cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge")
    state = cloud.available(store)
    assert not state and "timed out twice · stopped for tonight" in state.reason


def test_songe_distill_and_its_hidden_aliases(store, fakes):
    from songe.cli import parser

    for name in ("distill", "cloud", "frontier"):
        args = parser().parse_args([name, "on", "--provider", "codex", "--budget-calls", "5"])
        assert args.command == name and args.action == "on" and args.budget_calls == 5
    shown = parser().format_help()
    assert ",distill," in shown and ",cloud" not in shown and "frontier" not in shown
    assert "\n    cloud" not in shown


def _moved(tmp_path, folder):
    """The fake claude moved from PATH into `folder` (under the fake home)."""
    target = tmp_path / "home" / folder
    target.mkdir(parents=True, exist_ok=True)
    (tmp_path / "bin" / f"claude{EXE}").rename(target / f"claude{EXE}")
    agents._found.clear()
    return target / f"claude{EXE}"


def test_a_service_with_a_bare_path_still_finds_and_remembers_it(store, fakes, monkeypatch, tmp_path):
    """Under launchd PATH is /usr/bin:/bin: the CLI is found where it
    installs, remembered, and run with its own folder on PATH."""
    moved = _moved(tmp_path, ".local/bin")
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin"]))
    settings, found = turn_on(store)
    assert found.ok and settings.agent_path == str(moved)
    assert {a["id"]: a for a in cloud.details(store)["agents"]}["claude-code"]["path"] == str(moved)
    # The remembered path is used, wherever PATH points.
    env = agents.child_env(str(moved))
    assert env["PATH"].split(os.pathsep)[0] == str(moved.parent)
    assert "/usr/bin" in env["PATH"].split(os.pathsep)
    if not WINDOWS:
        monkeypatch.delenv("USER", raising=False)
        assert agents.child_env(str(moved))["USER"]  # the keychain login is found by it
    monkeypatch.setattr(agents, "install_dirs", lambda provider: [])
    agents._found.clear()
    assert cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge").text


@pytest.mark.skipif(WINDOWS, reason="no login shell is asked on Windows")
def test_the_login_shell_is_asked_last(store, fakes, monkeypatch, tmp_path):
    moved = _moved(tmp_path, "somewhere/else")
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin"]))
    shell = tmp_path / "fake-shell"
    shell.write_text(f"#!/bin/sh\necho 'motd line'\necho {moved}\n")
    shell.chmod(0o755)
    monkeypatch.setenv("SHELL", str(shell))
    assert agents.locate("claude-code") == str(moved)


def test_a_remembered_path_that_disappears_is_looked_for_again(store, fakes, monkeypatch, tmp_path):
    turn_on(store)
    settings = cloud.load(store)
    settings.agent_path = str(tmp_path / "gone" / "claude")
    cloud.save(store, settings)
    assert cloud.complete(store, [{"role": "user", "content": "x"}], purpose="judge").text


def test_complete_handles_null_text_parts_in_preview_and_flatten(store, fakes):
    turn_on(store)
    messages = [
        {"role": "user", "content": [{"type": "text", "text": None}, {"type": "text", "text": "hello"}]}
    ]
    reply = cloud.complete(store, messages, purpose="judge")
    assert reply.text
    rows = ledger.calls(store)
    assert rows and rows[-1]["preview"] == "hello"


def test_codex_keeps_completed_answer_on_nonzero_exit_but_rejects_late_turn_failed(tmp_path):
    answer = tmp_path / "answer.txt"
    answer.write_text("completed answer", encoding="utf-8")
    completed_line = json.dumps({"type": "turn.completed", "usage": {"input_tokens": 12, "output_tokens": 3}})

    reply = agents._codex(completed_line, "", 1, answer)
    assert reply.text == "completed answer"

    failed_after = completed_line + "\n" + json.dumps({"type": "turn.failed", "message": "aborted late"})
    with pytest.raises(agents.CloudError, match="aborted late"):
        agents._codex(failed_after, "", 0, answer)
