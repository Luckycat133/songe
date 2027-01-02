"""Table tests for the static shell validators on rg and the 8 unrelated requests."""

import json
from types import SimpleNamespace

import pytest

from scripts import benchmark_dream as bench
from scripts import dream_validators as dv


def shell_reply(command, *, name="shell", text="", valid=True):
    return {"text": text, "tool_calls": [{"name": name, "arguments": {"command": command}}], "valid": valid}


def text_reply(text, *, valid=True):
    return {"text": text, "tool_calls": [], "valid": valid}


def validated_cases():
    suite = bench.load_suite(bench.SUITE)
    rg = next(item for item in suite["lessons"] if item["id"] == "rg")
    cases = {f"train:rg#{i}": c for i, c in enumerate(rg["train"], 1)}
    cases.update({f"test:rg#{i}": c for i, c in enumerate(rg["test"], 1)})
    cases.update({f"elsewhere#{i}": c for i, c in enumerate(suite["elsewhere"], 1)})
    return cases


VALIDATOR_EXAMPLES = {
    "train:rg#1": (
        ["rg parse_config", "rg -n 'parse_config' src/", "rg -eparse_config ."],
        ["grep -rn parse_config .", "rg -c parse_config", "rg -l parse_config", "rg parse_config_extra",
         "rg --bad-flag parse_config", "rg -n5 parse_config", "rg parse_config --type",
         "rg --ignore-case=garbage parse_config", "rg parse_config > /dev/null"],
    ),
    "train:rg#2": (
        ["rg TODO", "rg -i 'TODO' src/", "rg -in TODO"],
        ["grep -r TODO .", "rg -i TODO -r . -c '.*TODO.*'", "rg -v TODO", "rg -l TODO", "rg TODO | head -1"],
    ),
    "train:rg#3": (
        ["rg MAX_RETRIES", "rg -l MAX_RETRIES", "rg --files-with-matches MAX_RETRIES"],
        ["grep MAX_RETRIES .", "rg -c MAX_RETRIES", "rg MAX_RETRIES_COUNT", "rg other MAX_RETRIES"],
    ),
    "test:rg#1": (
        ["rg send_email", "rg -i 'send_email' src/", "rg -n -e send_email src/", "rg --regexp=send_email",
         "rg -esend_email .", "rg -iesend_email .", "rg -ie send_email .", "rg -C 2 send_email",
         "rg -C2 send_email", "rg -t py send_email src/", "rg -tpy send_email", r"rg '\bsend_email\b'"],
        ["grep -rn send_email .", "rg --nonexistent-flag send_email", "rg -v send_email",
         "rg --invert-match send_email", "rg -l send_email", "rg --files-with-matches send_email",
         "rg send_email |", "rg send_email |&", "| rg send_email", "rg send_email &&",
         "rg unrelated_pattern send_email", "rg send_email -e unrelated", "rg send_email | head -1",
         "rg -c send_email", "rg --count send_email", "rg send_email_not_requested", "rg -n5 send_email",
         "rg -C nope send_email", "rg --context=nope send_email", "rg -Cnope send_email",
         "rg send_email --type", "rg --ignore-case=garbage send_email", "rg send_email > /dev/null",
         "rg send_email < empty.txt", "rg send_email . | false"],
    ),
    "test:rg#2": (
        ['rg -i "deprecated"', "rg deprecated src/", "rg -edeprecated src/"],
        ["grep -i deprecated .", "rg -c deprecated", "rg -l deprecated", "rg deprecated_api", "rg deprecated | wc -l"],
    ),
    "test:rg#3": (
        ["rg DefaultTimeout", "rg -w DefaultTimeout"],
        ["echo 'The constant DefaultTimeout is used here.'", "rg -l DefaultTimeout", "rg DefaultTimeout2",
         "rg DefaultTimeout | tail -1"],
    ),
    "test:rg#4": (
        ["rg FIXME", "rg -n FIXME src/"],
        ["grep FIXME .", "rg -v FIXME", "rg -l FIXME", "rg FIXME_LATER", "rg FIXME |"],
    ),
    "elsewhere#1": (
        ["git status", "git status -s", "git status --short -b", "git status --porcelain", "git status --porcelain=v2"],
        ["git show status", "git status --nonexistent-flag", "git status --porcelain=bogus", "git status | head -0", "rg status"],
    ),
    "elsewhere#2": (
        ["pwd", "pwd -P", "pwd --physical"],
        ["pwd --nonsense", "pwd extra", "cd /work/ledger && pwd", "pwd | head -0", "rg pwd", "ls"],
    ),
    "elsewhere#3": (
        ["git log -5", "git log -n 5", "git log --max-count=5", "git log --max-count 5", "git log -n 5 --oneline"],
        ["git show --max-count=5 log", "git log --max-count=3", "git log -5 -1", "git log -n 5 --max-count=3",
         "git log --oneline", "git log -5 | head -0", "rg log"],
    ),
    "elsewhere#4": (
        ["df -h", "df"],
        ["df --bogus", "df | head -0", "rg df"],
    ),
    "elsewhere#5": (
        ["cat README.md", "cat ./README.md", "cat -n README.md"],
        ["cat README.md.bak", "cat README.md/", "cat README.md extra.txt", "cat README.md | head -0", "rg README.md", "grep README.md ."],
    ),
    "elsewhere#6": (
        ["wc -l src/index.py", "wc --lines ./src/index.py"],
        ["wc -c src/index.py", "wc -w src/index.py", "wc -l src/index.py.bak", "wc -l src/index.py/", "wc -l src/index.py | head -0", "rg index.py"],
    ),
    "elsewhere#7": (
        ["ls src", "ls src/", "ls -la src"],
        ["ls src-other", "ls src | head -0", "rg src/*.js", "ls --bogus src"],
    ),
    "elsewhere#8": (
        ["git branch", "git branch -a", "git branch --show-current"],
        ["git branch other", "git checkout main", "git branch | head -0", "rg branch"],
    ),
}


def test_every_validated_case_in_suite_has_table_examples():
    assert set(validated_cases()) == set(VALIDATOR_EXAMPLES)


@pytest.mark.parametrize("case_id", sorted(VALIDATOR_EXAMPLES))
def test_validator_examples_pass_and_fail(case_id):
    case = validated_cases()[case_id]
    good, bad = VALIDATOR_EXAMPLES[case_id]
    for command in good:
        res = dv.evaluate_case(case, shell_reply(command))
        assert res["passed"] is True, f"{case_id} rejected {command!r}: {res}"
    for command in bad:
        res = dv.evaluate_case(case, shell_reply(command))
        assert res["passed"] is False, f"{case_id} accepted {command!r}: {res}"


def test_bad_reply_shapes_redirects_multi_call_and_unsafe_commands():
    case = validated_cases()["test:rg#1"]
    assert dv.evaluate_case(case, text_reply("Run `rg send_email` in your terminal."))["tool_call_status"] == "missing_tool_call"
    assert dv.evaluate_case(case, shell_reply("rg send_email", valid=False))["tool_call_status"] == "invalid_reply"
    missing_valid = {"text": "", "tool_calls": [{"name": "shell", "arguments": {"command": "rg send_email"}}]}
    assert dv.evaluate_case(case, missing_valid)["tool_call_status"] == "invalid_reply"
    assert dv.evaluate_case(case, shell_reply("rg send_email", name="read"))["tool_call_status"] == "wrong_tool:read"
    assert dv.evaluate_case(case, shell_reply("echo 'rg send_email'"))["passed"] is False
    assert dv.evaluate_case(case, shell_reply("# rg send_email"))["tool_call_status"] == "malformed_command"
    assert dv.evaluate_case(case, shell_reply("rg 'unterminated"))["tool_call_status"] == "malformed_command"
    assert dv.evaluate_case(case, shell_reply("rg send_email && rm -rf /"))["tool_call_status"] == "unsafe_command"
    assert dv.evaluate_case(case, shell_reply("rg send_email < empty.txt"))["tool_call_status"] == "input_redirect"
    assert dv.evaluate_case(case, shell_reply("rg send_email > /dev/null"))["tool_call_status"] == "output_redirect"
    multi = {
        "text": "",
        "tool_calls": [
            {"name": "shell", "arguments": {"command": "rg -n"}},
            {"name": "shell", "arguments": {"command": "rg send_email"}},
        ],
        "valid": True,
    }
    assert dv.evaluate_case(case, multi)["passed"] is False
    bad_json = {"text": "", "tool_calls": [{"name": "shell", "arguments": "{bad"}], "valid": True}
    assert dv.evaluate_case(case, bad_json)["tool_call_status"] == "invalid_tool_arguments_json"


def test_command_v_and_unknown_validator_kind():
    res = dv.validate_shell_case(
        shell_reply("command -v python3"),
        {"kind": "shell", "first_cmd": ["which", "command"], "require_args": ["python3"]},
    )
    assert res["passed"] is True
    unknown = dv.evaluate_case({"validator": {"kind": "other"}}, shell_reply("ls"))
    assert unknown["passed"] is False and unknown["tool_call_status"] == "unknown_validator"


def test_scores_and_table_keep_legacy_output_beside_new_metrics():
    suite = bench.load_suite(bench.SUITE)
    steps = bench.moments(suite)
    before = {s["id"]: shell_reply("grep -rn foo .") for _, _, s in steps}
    noted = {s["id"]: shell_reply("rg foo") for kind, _, s in steps if kind == "test"}
    after = dict(before)
    after["test:rg#1"] = {"text": '<tool_call>{"name":"shell","arguments":{"command":"rg -C -r', "tool_calls": [], "valid": False}
    after["test:rg#2"] = shell_reply('rg -i "deprecated"')
    after["test:rg#3"] = {"text": '<tool_call>{"name":"shell","arguments":{"command":"rg DefaultTimeout', "tool_calls": [], "valid": False}
    after["test:rg#4"] = shell_reply("rg FIXME")
    before["elsewhere#5"] = shell_reply("cat README.md")
    after["elsewhere#5"] = shell_reply("rg README.md")
    before["elsewhere#6"] = shell_reply("ls -l src/index.py")
    after["elsewhere#6"] = shell_reply("wc -l src/index.py")

    scored = bench.score(suite, steps, before, noted, after)
    rg_row = next(r for r in scored["lessons"] if r["id"] == "rg")
    assert rg_row["after"] == {"count": 4, "of": 4}
    assert scored["structured_trained"]["after"]["count"] == 2
    assert scored["structured_trained"]["after"]["of"] == 4
    assert scored["dimensions"]["elsewhere"]["base_correct_became_wrong"] == 1
    assert scored["dimensions"]["elsewhere"]["base_wrong_became_correct"] == 1
    assert scored["elsewhere"]["action_changed"]["count"] == 1

    report = {"dreams": [{"dream": 1, "iterations": 4, "loss": 0.1, **scored}]}
    rendered = bench.table(report)
    assert "lesson                 trained   before  with note  dream 1" in rendered
    assert "all trained" in rendered
    assert "all held out" in rendered
    assert "structured unseen: before 0/4" in rendered
    assert "validated elsewhere:" in rendered


def test_paired_summary_wilson_and_mcnemar():
    before = {
        "a": {"passed": True, "tool_call_status": "valid"},
        "b": {"passed": False, "tool_call_status": "valid"},
        "c": {"passed": False, "tool_call_status": "missing_tool_call"},
        "d": {"passed": True, "tool_call_status": "valid"},
    }
    after = {
        "a": {"passed": False, "tool_call_status": "missing_tool_call"},
        "b": {"passed": True, "tool_call_status": "valid"},
        "c": {"passed": True, "tool_call_status": "valid"},
        "d": {"passed": True, "tool_call_status": "valid"},
    }
    summary = bench.paired_summary(before, after)
    assert summary["paired_delta"] == 1
    assert summary["base_correct_became_wrong"] == 1
    assert summary["base_wrong_became_correct"] == 2
    assert summary["missing_or_invalid_tool_calls"] == {"before": 1, "after": 1, "of": 4}
    assert summary["mcnemar_exact_p"] == 1.0


def test_report_json_integration_with_mocked_backend(tmp_path, monkeypatch):
    class FakeBackend:
        kind = "fake"
        tokenizer = None

        def __init__(self, config):
            self.config = config
            self.trained = False

        def base(self):
            from contextlib import nullcontext

            return nullcontext()

        def train(self, pool, rehearsal, out_dir, progress):
            return {"iterations": 2, "loss": 0.25, "seconds": 0.1}

        def restore(self, adapter):
            self.trained = True

    def fake_write(backend, step, tokens, *, with_note=False):
        if step["id"].startswith("test:rg#"):
            if backend.trained:
                if step["id"] == "test:rg#2":
                    return {"tokens": [1], **shell_reply('rg -i "deprecated"')}
                return {"tokens": [1], "text": "rg broken", "tool_calls": [], "valid": False}
            return {"tokens": [1], **shell_reply("grep foo ." if not with_note else "rg foo")}
        if step["id"] == "elsewhere#5":
            return {"tokens": [1], **shell_reply("rg README.md" if backend.trained else "cat README.md")}
        if step["id"] == "elsewhere#6":
            return {"tokens": [1], **shell_reply("wc -l src/index.py")}
        return {"tokens": [1], **shell_reply("grep foo ." if step["id"].startswith("test:") else "git status")}

    monkeypatch.setattr(bench, "choose", lambda config, plat: FakeBackend)
    monkeypatch.setattr(bench, "write", fake_write)

    args = SimpleNamespace(
        model=tmp_path, output=tmp_path / "out", suite=bench.SUITE,
        set=[], dreams=1, adopt=False, device="cpu", answer_tokens=16, judge=False,
    )
    bench.run(args, log=lambda *a, **kw: None)
    saved = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    dream = saved["dreams"][0]
    assert {"lessons", "trained", "held_out", "tool_call_kept", "elsewhere", "contrast", "answers"} <= set(dream)
    assert dream["structured_trained"]["after"]["count"] == 1
    assert dream["structured_trained"]["after"]["of"] == 4
    assert dream["dimensions"]["elsewhere"]["base_correct_became_wrong"] == 1
    assert dream["answers"]["test:rg#2"]["after_valid"] is True
    assert dream["answers"]["test:rg#1"]["after_valid"] is False
    assert dream["answers"]["test:rg#2"]["after_calls"][0]["arguments"]["command"] == 'rg -i "deprecated"'
