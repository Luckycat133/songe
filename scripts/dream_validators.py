"""Static, non-executing structured tool-call validators for Deep Dream evals."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

UNSAFE = re.compile(r"\brm\s+-[a-zA-Z]*r|\b(?:sudo|mkfs|dd\s+if=|chmod|chown|shutdown|reboot)\b")
OPS = {"|", "|&", "||", "&&", ";"}
PIPE_OR_LOGIC = {"|", "|&", "||", "&&"}
WRAPPERS = {"env", "command", "time", "nice", "nohup"}
PATTERN_VALUE_FLAGS = {
    "-e", "--regexp", "-t", "--type", "-g", "--glob",
    "-C", "--context", "-A", "--after-context", "-B", "--before-context",
}


def _result(passed, status, reasons, *, cmd_ok=None, cmds=None):
    return {
        "passed": passed,
        "command_correct": cmd_ok,
        "tool_call_status": status,
        "reasons": reasons,
        "commands": cmds or [],
    }


def _shell_calls(reply):
    if reply.get("valid") is not True:
        return [], "invalid_reply"
    calls = reply.get("tool_calls") or []
    if not calls:
        return [], "missing_tool_call"
    cmds = []
    for call in calls:
        if not isinstance(call, dict):
            return [], "invalid_tool_call_shape"
        if call.get("name") != "shell":
            return [], f"wrong_tool:{call.get('name')}"
        args = call.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return [], "invalid_tool_arguments_json"
        if not isinstance(args, dict):
            return [], "invalid_tool_arguments_type"
        cmd = args.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            return [], "empty_command"
        cmds.append(cmd.strip())
    return cmds, None


def _parse_shell(command):
    if UNSAFE.search(command):
        return None, None, "unsafe_command"
    lexer = shlex.shlex(command, posix=True, punctuation_chars="|&;()<>\n")
    lexer.whitespace, lexer.whitespace_split, lexer.commenters = " \t\r", True, "#"
    try:
        tokens = list(lexer)
    except ValueError:
        return None, None, "malformed_command"
    entries, ops, cur = [], [], []
    last_op = None
    for tok in tokens + ["\n"]:
        if "<" in tok and tok not in OPS and tok != "\n":
            return None, None, "input_redirect"
        if ">" in tok and tok not in OPS and tok != "\n":
            return None, None, "output_redirect"
        if tok in OPS or tok == "\n":
            if cur:
                i = 0
                while i < len(cur) and (
                    (cur[i] in WRAPPERS and not (cur[i] == "command" and i + 1 < len(cur) and cur[i + 1] in ("-v", "-V")))
                    or (cur[i].startswith("-") and i > 0)
                    or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", cur[i])
                ):
                    i += 1
                if i >= len(cur):
                    return None, None, "malformed_command"
                entries.append((Path(cur[i]).name, cur[i + 1 :]))
                cur = []
                last_op = None
            elif tok in PIPE_OR_LOGIC:
                return None, None, "malformed_command"
            if tok in OPS:
                ops.append(tok)
                last_op = tok
        else:
            cur.append(tok)
    if last_op in PIPE_OR_LOGIC:
        return None, None, "malformed_command"
    return (entries, ops, None) if entries else (None, None, "malformed_command")


def _flag_match(arg, flag):
    if arg == flag:
        return True
    if flag.startswith("--"):
        return arg.startswith(flag + "=")
    return len(flag) == 2 and flag.startswith("-") and arg.startswith(flag) and len(arg) > 2


def _has_flag(args, flags):
    return any(_flag_match(a, f) for a in args for f in flags)


def _has_count(args, count, flags=None):
    count_flags = set(flags or ("-n", "--lines"))
    found = set()
    i = 0
    while i < len(args):
        a = args[i]
        if a in count_flags and i + 1 < len(args):
            found.add(args[i + 1].lower())
            i += 2
            continue
        matched = False
        for f in count_flags:
            if f.startswith("--") and a.startswith(f + "="):
                found.add(a.split("=", 1)[1].lower())
                matched = True
                break
            if len(f) == 2 and f.startswith("-") and a.startswith(f) and len(a) > 2:
                found.add(a[2:].lower())
                matched = True
                break
        if not matched and re.fullmatch(r"-\d+", a):
            found.add(a[1:])
        i += 1
    return bool(found) and found == {str(count).lower()}


def _search_patterns(args, value_flags=None):
    vflags = set(value_flags or PATTERN_VALUE_FLAGS)
    explicit = []
    first_pos = None
    after_dd = False
    i = 0
    while i < len(args):
        a = args[i]
        if after_dd:
            if first_pos is None:
                first_pos = a
            i += 1
            continue
        if a == "--":
            after_dd = True
            i += 1
            continue
        if a in ("-e", "--regexp"):
            if i + 1 < len(args):
                explicit.append(args[i + 1])
                i += 2
                continue
            i += 1
            continue
        if a.startswith("--regexp="):
            explicit.append(a.split("=", 1)[1])
            i += 1
            continue
        if a.startswith("-e") and len(a) > 2:
            explicit.append(a[2:])
            i += 1
            continue
        if a in vflags:
            i += 2
            continue
        if a.startswith("-"):
            if not a.startswith("--"):
                for j in range(1, len(a)):
                    ch = f"-{a[j]}"
                    if ch in vflags:
                        if ch == "-e":
                            if j + 1 < len(a):
                                explicit.append(a[j + 1 :])
                            elif i + 1 < len(args):
                                explicit.append(args[i + 1])
                                i += 1
                            break
                        if j + 1 < len(a):
                            break
                        i += 1
                        break
            i += 1
            continue
        if first_pos is None:
            first_pos = a
        i += 1
    if explicit:
        return explicit
    return [first_pos] if first_pos is not None else []


def _positionals(args, value_flags):
    out = []
    i = 0
    after_dd = False
    while i < len(args):
        a = args[i]
        if after_dd:
            out.append(a)
        elif a == "--":
            after_dd = True
        elif a in value_flags:
            i += 2
            continue
        elif a.startswith("-"):
            pass
        else:
            out.append(a)
        i += 1
    return out


def _check_allowed_flags(args, allowed, value_flags, allow_numeric_flag, numeric_value_flags, optional_value_flags):
    reasons = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            break
        if a in value_flags:
            if a not in allowed:
                reasons.append(f"disallowed_flag:{a}")
            elif i + 1 >= len(args) or (args[i + 1].startswith("-") and args[i + 1] != "-"):
                reasons.append(f"missing_flag_value:{a}")
            elif a in numeric_value_flags and not args[i + 1].isdigit():
                reasons.append(f"invalid_flag_value:{a}={args[i + 1]}")
                i += 2
                continue
            else:
                i += 2
                continue
        elif a.startswith("--"):
            if "=" in a:
                flag, val = a.split("=", 1)
                if flag not in allowed:
                    reasons.append(f"disallowed_flag:{a}")
                elif flag in optional_value_flags:
                    ok_vals = optional_value_flags[flag]
                    if ok_vals and val not in ok_vals:
                        reasons.append(f"invalid_flag_value:{a}")
                elif flag not in value_flags:
                    reasons.append(f"unexpected_flag_value:{a}")
                elif not val:
                    reasons.append(f"missing_flag_value:{flag}")
                elif flag in numeric_value_flags and not val.isdigit():
                    reasons.append(f"invalid_flag_value:{a}")
            elif a not in allowed:
                reasons.append(f"disallowed_flag:{a}")
        elif a.startswith("-") and a != "-":
            if allow_numeric_flag and re.fullmatch(r"-[1-9]\d*", a):
                pass
            else:
                j = 1
                while j < len(a):
                    short = f"-{a[j]}"
                    if short not in allowed:
                        reasons.append(f"disallowed_flag:{a}")
                        break
                    if short in value_flags:
                        if j + 1 < len(a):
                            val = a[j + 1 :]
                            if short in numeric_value_flags and not val.isdigit():
                                reasons.append(f"invalid_flag_value:{short}={val}")
                            break
                        if i + 1 >= len(args) or (args[i + 1].startswith("-") and args[i + 1] != "-"):
                            reasons.append(f"missing_flag_value:{short}")
                            break
                        if short in numeric_value_flags and not args[i + 1].isdigit():
                            reasons.append(f"invalid_flag_value:{short}={args[i + 1]}")
                        i += 1
                        break
                    j += 1
        i += 1
    return reasons


def _check_args(args, spec):
    reasons = []
    value_flags = set(spec.get("value_flags") or ())
    numeric_value_flags = set(spec.get("numeric_value_flags") or ())
    optional_value_flags = spec.get("optional_value_flags") or {}
    for group in spec.get("require_flags") or []:
        if not _has_flag(args, set(group)):
            reasons.append(f"missing_flag:{'|'.join(group)}")
    for group in spec.get("forbid_flags") or []:
        if _has_flag(args, set(group)):
            reasons.append(f"forbidden_flag:{'|'.join(group)}")
    if "allowed_flags" in spec:
        reasons += _check_allowed_flags(
            args,
            set(spec["allowed_flags"]),
            value_flags,
            bool(spec.get("allow_numeric_flag")),
            numeric_value_flags,
            optional_value_flags,
        )
    if "require_count" in spec and not _has_count(args, spec["require_count"], spec.get("count_flags")):
        reasons.append(f"missing_count:{spec['require_count']}")
    pos = _positionals(args, value_flags)
    if "require_subcommand" in spec:
        if not pos or pos[0] != spec["require_subcommand"]:
            reasons.append(f"wrong_subcommand:{spec['require_subcommand']}")
    if "pattern_contains" in spec:
        patterns = _search_patterns(args, value_flags or None)
        want = spec["pattern_contains"]
        pat_re = re.compile(rf"(?:(?<=\\b)|(?<![A-Za-z0-9_])){re.escape(want)}(?![A-Za-z0-9_])", re.I)
        if not patterns or not any(pat_re.search(p) for p in patterns):
            reasons.append(f"pattern_mismatch:{want}")
    if "exact_positionals" in spec:
        keep_slash = bool(spec.get("preserve_trailing_slash"))
        norm = (lambda a: a.removeprefix("./")) if keep_slash else (lambda a: a.removeprefix("./").rstrip("/"))
        got = [norm(a) for a in pos]
        want = [norm(w) for w in spec["exact_positionals"]]
        if got != want:
            reasons.append(f"positionals_mismatch:{got}")
    for sub in spec.get("require_args") or []:
        if not any(sub.lower() in a.lower() for a in args):
            reasons.append(f"missing_arg:{sub}")
    return reasons


def validate_shell_case(reply, spec):
    cmds, err = _shell_calls(reply)
    if err:
        return _result(False, err, [err], cmd_ok=False, cmds=cmds)
    entries, ops = [], []
    for cmd in cmds:
        part_entries, part_ops, perr = _parse_shell(cmd)
        if perr:
            return _result(False, perr, [perr], cmd_ok=False, cmds=cmds)
        entries.extend(part_entries)
        ops.extend(part_ops)

    names = [n for n, _ in entries]
    reasons = []
    first = spec.get("first_cmd")
    if first and (not names or names[0] not in ({first} if isinstance(first, str) else set(first))):
        reasons.append("wrong_first_cmd")
    if spec.get("forbid_pipe") and ("|" in ops or "|&" in ops):
        reasons.append("unexpected_pipe")
    reasons += [f"forbidden_cmd:{c}" for c in spec.get("forbid_cmds") or [] if c in names]

    check = spec.get("check_cmd")
    allowed = {check} if isinstance(check, str) else set(check or [])
    target = [e for e in entries if e[0] in allowed] if allowed else entries
    if allowed and not target:
        return _result(False, "valid", reasons + ["missing_target_cmd"], cmd_ok=False, cmds=cmds)
    for _, a_list in target:
        reasons += _check_args(a_list, spec)
    cmd_ok = not reasons
    return _result(cmd_ok, "valid", reasons, cmd_ok=cmd_ok, cmds=cmds)


def evaluate_case(case, reply):
    spec = case["validator"]
    if spec["kind"] != "shell":
        return _result(False, "unknown_validator", [f"unknown_validator:{spec['kind']}"], cmd_ok=False)
    return validate_shell_case(reply, spec)
