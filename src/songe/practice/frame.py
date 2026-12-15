"""Turn a practice scene (the model's JSON) into a request the agent could have
sent (ported from scripts/dream/frame.py).

The frame is real: the system prompt and tool definitions come from the
logged request at the signal's responsible step, with the working directory
swapped for the dream's project folder. The conversation is built by code:

- read, grep, glob, edit and write are computed from the dream's files, in
  opencode's own result formats, so these results are always consistent;
- a step whose tool the agent lacks is translated to the agent's own tool
  (pi has bash, not grep, glob or shell: see translate), its output computed
  from the files as that command would print it;
- shell and execute results are the model's text (nothing is ever run),
  except `ls` and `cat`, which are computed from the files too.

A dream ends where the agent must act next; the last message is the user's
request or a tool result.
"""

import copy
import fnmatch
import json
import re
import shlex
import uuid
from pathlib import PurePosixPath

ROOT = "/tmp/work"  # used only when the logged prompt names no working directory


def frame_from_request(request, project):
    """System prompt and tools of a logged request, moved to a new folder.
    A request without a system message (a plain chat client) gives none."""
    raw_messages = request.get("messages")
    first = raw_messages[0] if isinstance(raw_messages, list) and raw_messages else {}
    if not isinstance(first, dict):
        first = {}
    system = (first.get("content") or "") if first.get("role") == "system" else ""
    if isinstance(system, list):
        system = "\n".join(
            str(p.get("text", "") or "") for p in system if isinstance(p, dict)
        )
    elif not isinstance(system, str):
        system = ""
    # A sibling of the real project folder, so paths look like the user's own.
    found = re.search(r"(?:Working directory|Workspace root folder): (\S+)", system)
    parent = str(PurePosixPath(found.group(1)).parent) if found else ROOT
    workdir = f"{parent.rstrip('/')}/{project}"
    system = re.sub(r"(Working directory: )\S+", lambda m: m.group(1) + workdir, system)
    system = re.sub(r"(Workspace root folder: )\S+", lambda m: m.group(1) + workdir, system)
    raw_tools = request.get("tools")
    return {"system": system, "tools": raw_tools if isinstance(raw_tools, list) else [], "workdir": workdir}


def tool_names(tools):
    if not isinstance(tools, list):
        return set()
    return {t["function"]["name"] for t in tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict) and t["function"].get("name")}


def tool_schema(tools, name):
    if not isinstance(tools, list):
        return None
    for t in tools:
        if isinstance(t, dict) and isinstance(t.get("function"), dict) \
                and t["function"].get("name") == name:
            parameters = t["function"].get("parameters")
            return parameters if isinstance(parameters, dict) else {}
    return None


def error(message):
    return json.dumps({"error": {"type": "tool.execution", "message": message}, "content": []})


def local(path):
    """A path without the "./" and "/" it may start with. Only those: a
    leading dot is part of the name (.env, .github/workflows/ci.yml), and
    lstrip("./") took it off as well."""
    while path.startswith(("./", "/")):
        path = path[2:] if path.startswith("./") else path[1:]
    return path


class Workspace:
    """The dream's files, changed by its edit and write steps."""

    def __init__(self, workdir, files):
        self.workdir = workdir
        self.files = {}
        if isinstance(files, list):
            for f in files:
                if isinstance(f, dict) and f.get("path"):
                    content = f.get("content")
                    self.files[self.rel(f["path"])] = content if isinstance(content, str) else str(content or "")

    def rel(self, path):
        path = str(path or "").strip()
        # Inside the working directory, not beside it (/work/app2 with /work/app).
        if path == self.workdir or path.startswith(self.workdir.rstrip("/") + "/"):
            path = path[len(self.workdir):]
        return str(PurePosixPath("/" + local(path))).lstrip("/")

    def abs(self, rel):
        return f"{self.workdir}/{rel}"

    def read(self, args):
        rel = self.rel(args.get("path") or args.get("filePath"))
        inside = sorted({r[len(rel) + 1:].split("/")[0] if rel else r.split("/")[0]
                         for r in self.files if not rel or r.startswith(rel + "/")})
        if rel not in self.files and inside:  # a folder: list it
            return f"Directory {self.abs(rel) if rel else self.workdir}\n" + "\n".join(inside), True
        if rel not in self.files:
            return error(f"File not found: {self.abs(rel)}"), False
        lines = self.files[rel].splitlines() or [""]
        body = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
        return f"Read file {self.abs(rel)}, lines 1-{len(lines)}\n{body}", True

    def write(self, args):
        rel = self.rel(args.get("path") or args.get("filePath"))
        self.files[rel] = args.get("content") or ""
        return f"Wrote file successfully: {PurePosixPath(rel).name}", True

    def edit(self, args):
        rel = self.rel(args.get("path") or args.get("filePath"))
        old, new = args.get("oldString") or "", args.get("newString") or ""
        if rel not in self.files:
            return error(f"File not found: {self.abs(rel)}"), False
        if old == new:
            return error("No changes to apply: oldString and newString are identical."), False
        n = self.files[rel].count(old) if old else 0
        if n == 0:
            return error(f"Could not find oldString in {self.abs(rel)}. It must match exactly, including whitespace and indentation."), False
        self.files[rel] = self.files[rel].replace(old, new)
        return f"Edited {PurePosixPath(rel).name} ({n} replacement{'s' if n > 1 else ''})", True

    def grep(self, args):
        try:
            pattern = re.compile(args.get("pattern") or "")
        except re.error:
            return error("Invalid regular expression"), False
        out, n = [], 0
        for rel, text in sorted(self.files.items()):
            hits = [(i, line) for i, line in enumerate(text.splitlines(), 1) if pattern.search(line)]
            if hits:
                n += len(hits)
                out.append(f"{self.abs(rel)}:\n" + "\n".join(f"  Line {i}: {line}" for i, line in hits) + "\n")
        return (f"Found {n} matches\n" + "\n".join(out)) if n else "No files found", True

    def glob(self, args):
        pattern = local(args.get("pattern") or "*")
        hits = [self.abs(r) for r in sorted(self.files)
                if fnmatch.fnmatch(r, pattern) or fnmatch.fnmatch(r, pattern.replace("**/", ""))]
        return "\n".join(hits) if hits else "No files found", True

    def grep_lines(self, pattern, path=""):
        """`grep -rn` output (path:line:text), from the files."""
        try:
            rx = re.compile(pattern or "")
        except re.error:
            return f"grep: Invalid regular expression: {pattern}"
        base = self.rel(path) if path else ""
        out = []
        for rel, text in sorted(self.files.items()):
            if base and rel != base and not rel.startswith(base + "/"):
                continue
            out += [f"{rel}:{i}:{line}" for i, line in enumerate(text.splitlines(), 1) if rx.search(line)]
        return "\n".join(out)

    def find_lines(self, pattern):
        """`find` output (./path per line) for a glob pattern, from the files."""
        pattern = local(pattern or "*")
        return "\n".join(f"./{r}" for r in sorted(self.files)
                         if fnmatch.fnmatch(r, pattern) or fnmatch.fnmatch(r, pattern.replace("**/", ""))
                         or ("/" not in pattern and fnmatch.fnmatch(PurePosixPath(r).name, pattern)))

    def shell(self, command, output):
        """ls and cat from the files; anything else is the dream's own text."""
        cmd = re.sub(r"^\s*cd \S+\s*&&\s*", "", command or "").strip()
        if re.fullmatch(r"ls( -[a-zA-Z]+)?( \.)?", cmd):
            return "\n".join(sorted({r.split("/")[0] for r in self.files})), True
        m = re.fullmatch(r"cat (\S+)", cmd)
        if m and self.rel(m.group(1)) in self.files:
            return self.files[self.rel(m.group(1))], True
        return output or "", True


# Generic argument names in a scene, and what a real tool may call them.
ALIASES = {
    "path": ("filePath", "file_path", "path", "filename", "file"),
    "content": ("content", "text", "contents"),
    "command": ("command", "cmd", "script"),
}

COMPUTED = {"read": "read", "write": "write", "edit": "edit", "grep": "grep", "glob": "glob"}

# The agent's own names for the generic steps a scene may use.
SHELLS = ("bash", "shell", "run_shell_command", "run_command", "execute_command", "terminal")
READS = ("read", "read_file", "view")
WRITES = ("write", "write_file", "create_file")


def generic_args(step):
    if not isinstance(step, dict):
        return {}
    given = step.get("args") or {}
    if isinstance(given, list):  # name/value pairs
        given = {a.get("name"): a.get("value") for a in given if isinstance(a, dict)}
    if not isinstance(given, dict):
        return {}
    return {k: v for k, v in given.items() if v not in (None, "")}


def own_tool(names, aliases, like=None):
    """The agent's own name for a generic tool: an alias as it is, then in
    any case (Bash, Read), then for a shell any name like one (run_shell)."""
    found = next((n for n in aliases if n in names), None)
    if found is None:
        lower = {n.lower(): n for n in sorted(names)}
        found = next((lower[n] for n in aliases if n in lower), None)
    if found is None and like:
        found = next((n for n in sorted(names) if re.search(like, n, re.I)), None)
    return found


def translate(step, names, ws):
    """A scene step whose tool this agent lacks, as the agent's own call:
    pi has bash but no grep, glob or shell, so `grep def main src/` becomes
    bash `grep -rn 'def main' src`, its output computed from the files as
    grep would print it. None when the agent has nothing equivalent."""
    if not isinstance(step, dict):
        return None
    name, args = step.get("tool"), generic_args(step)
    shell = own_tool(names, SHELLS, r"bash|shell|terminal")
    path = args.get("path") or ""

    def via_shell(command, output):
        return {**step, "tool": shell, "args": {"command": command}, "output": output}

    if name in ("shell", "execute") and shell:
        if name == "execute":
            return via_shell("python3 - <<'EOF'\n" + (args.get("code") or "") + "\nEOF", step.get("output") or "")
        command = args.get("command") or ""
        return via_shell(command, ws.shell(command, step.get("output"))[0])
    if name == "grep" and shell:
        pattern = args.get("pattern") or ""
        command = f"grep -rn {shlex.quote(pattern)} {shlex.quote(path) if path else '.'}"
        return via_shell(command, ws.grep_lines(pattern, path))
    if name == "glob" and shell:
        pattern = args.get("pattern") or "*"
        flag = "-path" if "/" in pattern.strip("./") else "-name"
        target = f"./{pattern.lstrip('./')}" if flag == "-path" else pattern
        return via_shell(f"find . {flag} {shlex.quote(target)}", ws.find_lines(pattern))
    if name == "read":
        real = own_tool(names, READS)
        if real:
            return {**step, "tool": real}
        if shell:
            rel = ws.rel(path)
            return via_shell(f"cat {shlex.quote(path)}", ws.files.get(rel, f"cat: {path}: No such file or directory"))
    if name == "write":
        real = own_tool(names, WRITES)
        if real:
            return {**step, "tool": real}
        if shell:
            content = args.get("content") or args.get("code") or ""
            ws.write({"path": path, "content": content})
            return via_shell(f"cat > {shlex.quote(path)} <<'EOF'\n{content}\nEOF", "")
    return None


def coerce(value, spec):
    """A value written as text, typed as the tool schema says; a value that
    already has a type (the teacher's own call) is kept as it is."""
    if not isinstance(value, str):
        return value
    kind = (spec if isinstance(spec, dict) else {}).get("type")
    if kind == "integer":
        return int(value)
    if kind == "number":
        return float(value)
    if kind == "boolean":
        return str(value).lower() in ("true", "1", "yes")
    if kind in ("array", "object"):
        return json.loads(value)
    return value


def build(dream, frame):
    """(messages, problems, files): the dream as chat messages, what is wrong
    with it, and the files as they end up. The dream ends on its moment: the
    tool result or user message right before the choice the lesson is about."""
    messages, problems, files, _ = build_path(dream, frame)
    return messages, problems, files


def build_path(dream, frame):
    """build, and what the agent sees before each right step after the
    first: the earlier right steps done with their outputs (a file tool's
    computed from the files, a shell's as the dream wrote it). The first
    right step is taken where the dream's messages end; the last one is the
    step the lesson is about, the scene's one training sample, so it is
    practised even when doing it right takes a step or two first (the steps
    before it are context, never trained: see practice.pool.practice_steps).
    Nothing is run. (messages, problems, files, contexts)."""
    if not isinstance(dream, dict):
        dream = {}
    messages, problems, ws = _build(dream, frame)
    tools = frame["tools"]
    names = tool_names(tools)
    raw_steps = dream.get("right_steps")
    steps = [s for s in raw_steps if isinstance(s, dict)] if isinstance(raw_steps, list) else []
    contexts, walked = [], copy.deepcopy(messages)
    for n, step in enumerate(steps[:-1], 1):
        if str(step.get("tool") or "").strip().lower() in ("", "none", "null"):
            # A reply before the last step: the user has to answer it, and
            # the dream says nothing of what they answer.
            problems.append(f"right step {n}: a reply before the last step")
            break
        add_step(walked, problems, ws, tools, names, step, f"right step {n}")
        contexts.append(copy.deepcopy(walked))
    return messages, problems, ws.files, contexts


def walked(contexts):
    """What a row keeps of the contexts before its later steps: how many
    there are, and the last one (the context at the step its lesson is
    about), the only ones read (practice.pool, checks, sfd)."""
    return {"later": len(contexts)} | ({"step_context": contexts[-1]} if contexts else {})


def later_steps(row):
    """How many steps a row's scene takes before the one its lesson is about."""
    return row["later"] if "later" in row else len(row.get("path") or [])  # path: rows before walked()


def at_step(row):
    """The context at the step a row's lesson is about."""
    return row.get("step_context") or (row.get("path") or [None])[-1] or row["messages"]


def build_scene(dream, frame):
    """(messages, problems, workspace): the dream up to its moment, with the
    workspace as it stands there (practice/walk goes on from it)."""
    return _build(dream, frame)


def _build(dream, frame):
    if not isinstance(dream, dict):
        dream = {}
    tools, problems = frame["tools"], []
    names = tool_names(tools)
    ws = Workspace(frame["workdir"], dream.get("files") or [])
    messages = [{"role": "system", "content": frame["system"]}] if frame["system"] else []
    request = dream.get("request")
    request = request if isinstance(request, str) else ""
    messages.append({"role": "user", "content": request})
    if not request.strip():
        problems.append("no user request")
    raw_steps = dream.get("steps")
    steps = [s for s in raw_steps if isinstance(s, dict)] if isinstance(raw_steps, list) else []
    moment = dream.get("moment")
    if not isinstance(moment, dict):
        moment = None
    for n, step in enumerate(steps, 1):
        add_step(messages, problems, ws, tools, names, step, f"step {n}")
    if moment:
        if moment.get("kind") == "user_message":
            user_message = moment.get("user_message")
            user_message = user_message if isinstance(user_message, str) else ""
            if not user_message.strip():
                problems.append("moment: no user message")
            agent_said = moment.get("agent_said")
            messages.append({"role": "assistant", "content": agent_said if isinstance(agent_said, str) else ""})
            messages.append({"role": "user", "content": user_message})
        else:
            # A failing call is allowed here: an error can be the moment.
            add_step(messages, problems, ws, tools, names, moment.get("step") or {}, "moment", may_fail=True)
    return messages, problems, ws


def add_step(messages, problems, ws, tools, names, step, label, may_fail=False):
    if not isinstance(step, dict):
        problems.append(f"{label}: malformed step")
        return
    name = step.get("tool")
    if str(name or "").strip().lower() in ("", "none", "null"):
        return  # no call at this step (live: tool "none"): skipped, not a failure
    translated = False
    if name not in names:
        # The scene's generic step in this agent's own tools (pi: bash).
        step = translate(step, names, ws)
        if step is None:
            problems.append(f"{label}: no tool named {name!r}")
            return
        name, translated = step["tool"], True
    schema = tool_schema(tools, name) or {}
    props = schema.get("properties")
    props = props if isinstance(props, dict) else {}
    args = {}
    given = step.get("args") or {}
    if isinstance(given, list):  # name/value pairs
        given = {a.get("name"): a.get("value") for a in given if isinstance(a, dict)}
    if not isinstance(given, dict):
        problems.append(f"{label}: args is not an object")
        given = {}
    given = dict(given)
    raw = given.pop("json", None)
    if raw not in (None, ""):
        # Any other tool's arguments, as one JSON object (a mail agent's
        # archive(id, folder)): taken as the tool's schema types them.
        try:
            extra = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            extra = None
        if not isinstance(extra, dict):
            problems.append(f"{label}: {name}.json is not a JSON object")
            extra = {}
        for key, value in extra.items():
            if key in props:
                args[key] = value
    for key, value in given.items():
        if value in (None, ""):
            continue
        if key not in props and key in ALIASES:
            # The scene names arguments generically; agents differ (opencode
            # has used both path and filePath). Use the tool's own name.
            key = next((a for a in ALIASES[key] if a in props), key)
        if key not in props:
            # The dream format has one set of fields for every tool; a field
            # this tool does not take is dropped (write's text may arrive as
            # code instead of content).
            # Every field is always present (empty ones dropped), so an empty
            # content must not block it (live: 47 writes "missing content").
            if name in WRITES and key == "code" and not given.get("content"):
                args[next((a for a in ALIASES["content"] if a in props), "content")] = value
            continue
        try:
            args[key] = coerce(value, props[key])
        except (ValueError, TypeError):
            kind = props[key].get("type") if isinstance(props[key], dict) else None
            problems.append(f"{label}: {name}.{key} is not a valid {kind}")
    # A code tool given a command, or a shell given code, gets it in the
    # field it takes (live: 134 execute steps "missing code", the code
    # written as command).
    for want, have in (("code", "command"), ("command", "code")):
        if want in props and want not in args and given.get(have):
            args[want] = given[have]
    required = schema.get("required")
    for key in required if isinstance(required, list) else []:
        if key not in args:
            problems.append(f"{label}: {name} is missing required argument {key!r}")
    if translated and name not in COMPUTED:
        result, ok = step.get("output") or "", True  # computed in translate
    elif name in COMPUTED:
        result, ok = getattr(ws, COMPUTED[name])(args)
        if not ok and not may_fail:
            problems.append(f"{label}: {name} failed: {json.loads(result)['error']['message'][:120]}")
    elif name == "shell" or name in SHELLS:
        # The agent's own shell (pi: bash) like the scene's: ls and cat from the files.
        result, ok = ws.shell(args.get("command"), step.get("output"))
    else:
        result, ok = step.get("output") or "", True
    call_id = uuid.uuid4().hex[:24]
    messages.append({"role": "assistant", "content": step.get("say") or "",
                     "tool_calls": [{"id": call_id, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args)}}]})
    messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
