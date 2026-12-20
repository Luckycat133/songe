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
    first = (request.get("messages") or [{}])[0]
    system = (first.get("content") or "") if first.get("role") == "system" else ""
    if not isinstance(system, str):
        system = "\n".join(p.get("text", "") for p in system if isinstance(p, dict))
    # A sibling of the real project folder, so paths look like the user's own.
    found = re.search(r"(?:Working directory|Workspace root folder): (\S+)", system)
    parent = str(PurePosixPath(found.group(1)).parent) if found else ROOT
    workdir = f"{parent.rstrip('/')}/{project}"
    system = re.sub(r"(Working directory: )\S+", lambda m: m.group(1) + workdir, system)
    system = re.sub(r"(Workspace root folder: )\S+", lambda m: m.group(1) + workdir, system)
    return {"system": system, "tools": request.get("tools") or [], "workdir": workdir}


def tool_names(tools):
    return {t["function"]["name"] for t in tools if "function" in t}


def tool_schema(tools, name):
    for t in tools:
        if t.get("function", {}).get("name") == name:
            return t["function"].get("parameters") or {}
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
        self.files = {self.rel(f["path"]): f["content"] for f in files if f.get("path")}

    def rel(self, path):
        path = str(path or "").strip()
        # Inside the working directory, not beside it (/work/app2 with /work/app).
        if path == self.workdir or path.startswith(self.workdir.rstrip("/") + "/"):
            path = path[len(self.workdir):]
        return str(PurePosixPath("/" + local(path))).lstrip("/")

    def abs(self, rel):
        return f"{self.workdir}/{rel}"

    def read(self, args):
        rel = self.rel(_first(args, ALIASES["path"]))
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
        rel = self.rel(_first(args, ALIASES["path"]))
        self.files[rel] = _first(args, ALIASES["content"])
        return f"Wrote file successfully: {PurePosixPath(rel).name}", True

    def edit(self, args):
        rel = self.rel(_first(args, ALIASES["path"]))
        old, new = _first(args, ALIASES["oldString"]), _first(args, ALIASES["newString"])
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
        path = _first(args, ALIASES["path"])
        base = self.rel(path) if path else ""
        out, n = [], 0
        for rel, text in sorted(self.files.items()):
            if base and rel != base and not rel.startswith(base + "/"):
                continue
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
    "oldString": ("oldString", "old_string", "old_text"),
    "newString": ("newString", "new_string", "new_text"),
}
ALIAS_GROUP = {alias: group for group in ALIASES.values() for alias in group}

COMPUTED = {"read": "read", "write": "write", "edit": "edit", "grep": "grep", "glob": "glob"}

# The agent's own names for the generic steps a scene may use.
SHELLS = ("bash", "shell", "run_shell_command", "run_command", "execute_command", "terminal")
READS = ("read", "read_file", "view")
WRITES = ("write", "write_file", "create_file")
EDITS = ("edit", "edit_file", "replace_in_file")
GREPS = ("grep", "grep_search")
GLOBS = ("glob", "find_files")


def _first(args, keys):
    for key in keys:
        if args.get(key) not in (None, ""):
            return args[key]
    return ""


def _has_any(props, keys):
    return any(k in props for k in keys)


def _schema_supports(kind, props):
    if not props:
        return False
    has_path = _has_any(props, ALIASES["path"])
    if kind == "read":
        return has_path
    if kind == "write":
        return has_path and _has_any(props, ALIASES["content"])
    if kind == "edit":
        return has_path and _has_any(props, ALIASES["oldString"]) and _has_any(
            props, ALIASES["newString"]
        )
    if kind == "grep":
        return "pattern" in props
    if kind == "glob":
        return "pattern" in props
    return False


def computed_kind(name, schema=None):
    """The Workspace method name for a file/search tool in any agent's naming
    or case (Read, read_file, Edit, edit_file, Grep, Glob), or None."""
    low = str(name or "").lower()
    if low in COMPUTED:
        kind = COMPUTED[low]
    elif low in READS:
        kind = "read"
    elif low in WRITES:
        kind = "write"
    elif low in EDITS:
        kind = "edit"
    elif low in GREPS:
        kind = "grep"
    elif low in GLOBS:
        kind = "glob"
    else:
        return None
    if schema is not None:
        props = (schema or {}).get("properties") or {}
        if not _schema_supports(kind, props):
            return None
    return kind


def generic_args(step):
    given = step.get("args") or {}
    if isinstance(given, list):  # name/value pairs
        given = {a.get("name"): a.get("value") for a in given}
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


def translate(step, names, ws, tools=None):
    """A scene step whose tool this agent lacks, as the agent's own call:
    pi has bash but no grep, glob or shell, so `grep def main src/` becomes
    bash `grep -rn 'def main' src`, its output computed from the files as
    grep would print it. None when the agent has nothing equivalent."""
    name, args = step.get("tool"), generic_args(step)
    low = str(name or "").lower()
    shell = own_tool(names, SHELLS, r"bash|shell|terminal")
    path = _first(args, ALIASES["path"])

    def via_shell(command, output):
        return {**step, "tool": shell, "args": {"command": command}, "output": output, "_via_shell": True}

    def _has_pattern(tool_name):
        if not tools:
            return True
        props = (tool_schema(tools, tool_name) or {}).get("properties") or {}
        return "pattern" in props

    if low in ("shell", "execute") and shell:
        if low == "execute":
            return via_shell("python3 - <<'EOF'\n" + (args.get("code") or "") + "\nEOF", step.get("output") or "")
        command = _first(args, ALIASES["command"])
        return via_shell(command, ws.shell(command, step.get("output"))[0])
    if low == "grep":
        real = own_tool(names, GREPS)
        if real and _has_pattern(real):
            return {**step, "tool": real}
        if shell:
            pattern = args.get("pattern") or ""
            command = f"grep -rn {shlex.quote(pattern)} {shlex.quote(path) if path else '.'}"
            return via_shell(command, ws.grep_lines(pattern, path))
        if real:
            return {**step, "tool": real}
    if low == "glob":
        real = own_tool(names, GLOBS)
        if real and _has_pattern(real):
            return {**step, "tool": real}
        if shell:
            pattern = args.get("pattern") or "*"
            flag = "-path" if "/" in pattern.strip("./") else "-name"
            target = f"./{pattern.lstrip('./')}" if flag == "-path" else pattern
            return via_shell(f"find . {flag} {shlex.quote(target)}", ws.find_lines(pattern))
        if real:
            return {**step, "tool": real}
    if low == "read":
        real = own_tool(names, READS)
        if real:
            return {**step, "tool": real}
        if shell:
            rel = ws.rel(path)
            return via_shell(f"cat {shlex.quote(path)}", ws.files.get(rel, f"cat: {path}: No such file or directory"))
    if low == "write":
        real = own_tool(names, WRITES)
        if real:
            return {**step, "tool": real}
        if shell:
            content = _first(args, ALIASES["content"]) or args.get("code") or ""
            ws.write({"path": path, "content": content})
            return via_shell(f"cat > {shlex.quote(path)} <<'EOF'\n{content}\nEOF", "")
    if low == "edit":
        real = own_tool(names, EDITS)
        if real:
            return {**step, "tool": real}
    return None


def coerce(value, spec):
    """A value written as text, typed as the tool schema says; a value that
    already has a type (the teacher's own call) is kept as it is."""
    if not isinstance(value, str):
        return value
    kind = (spec or {}).get("type")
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
    messages, problems, ws = _build(dream, frame)
    tools = frame["tools"]
    names = tool_names(tools)
    steps = [s for s in dream.get("right_steps") or [] if isinstance(s, dict)]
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
    tools, problems = frame["tools"], []
    names = tool_names(tools)
    ws = Workspace(frame["workdir"], dream.get("files") or [])
    messages = [{"role": "system", "content": frame["system"]}] if frame["system"] else []
    messages.append({"role": "user", "content": dream.get("request") or ""})
    if not (dream.get("request") or "").strip():
        problems.append("no user request")
    steps = list(dream.get("steps") or [])
    moment = dream.get("moment")
    for n, step in enumerate(steps, 1):
        add_step(messages, problems, ws, tools, names, step, f"step {n}")
    if moment:
        if moment.get("kind") == "user_message":
            if not (moment.get("user_message") or "").strip():
                problems.append("moment: no user message")
            messages.append({"role": "assistant", "content": moment.get("agent_said") or ""})
            messages.append({"role": "user", "content": moment.get("user_message") or ""})
        else:
            # A failing call is allowed here: an error can be the moment.
            add_step(messages, problems, ws, tools, names, moment.get("step") or {}, "moment", may_fail=True)
    return messages, problems, ws


def add_step(messages, problems, ws, tools, names, step, label, may_fail=False):
    name = step.get("tool")
    if str(name or "").strip().lower() in ("", "none", "null"):
        return  # no call at this step (live: tool "none"): skipped, not a failure
    translated = False
    if name not in names:
        # The scene's generic step in this agent's own tools (pi: bash).
        step = translate(step, names, ws, tools=tools)
        if step is None:
            problems.append(f"{label}: no tool named {name!r}")
            return
        name, translated = step["tool"], True
    schema = tool_schema(tools, name)
    props = schema.get("properties") or {}
    args = {}
    given = step.get("args") or {}
    if isinstance(given, list):  # name/value pairs
        given = {a.get("name"): a.get("value") for a in given}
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
        if key not in props and key in ALIAS_GROUP:
            # The scene names arguments generically; agents differ (opencode
            # has used both path and filePath, Claude Code uses file_path and
            # old_string/new_string). Use the tool's own name without clobbering
            # an explicit schema key or an earlier alias in the same group.
            target = next((a for a in ALIAS_GROUP[key] if a in props), None)
            if target is None or given.get(target) not in (None, "") or target in args:
                continue
            key = target
        if key not in props:
            # The dream format has one set of fields for every tool; a field
            # this tool does not take is dropped (write's text may arrive as
            # code instead of content).
            # Every field is always present (empty ones dropped), so an empty
            # content must not block it (live: 47 writes "missing content").
            if computed_kind(name) == "write" and key == "code" and not given.get("content"):
                args[next((a for a in ALIASES["content"] if a in props), "content")] = value
            continue
        try:
            args[key] = coerce(value, props[key])
        except (ValueError, TypeError):
            problems.append(f"{label}: {name}.{key} is not a valid {props[key].get('type')}")
    # A code tool given a command, or a shell given code, gets it in the
    # field it takes (live: 134 execute steps "missing code", the code
    # written as command).
    for want, have in (("code", "command"), ("command", "code")):
        if want in props and want not in args and given.get(have):
            args[want] = given[have]
    for key in schema.get("required") or []:
        if key not in args:
            problems.append(f"{label}: {name} is missing required argument {key!r}")
    via_shell = bool(step.get("_via_shell"))
    kind = computed_kind(name, schema=schema)
    if translated and via_shell:
        result, ok = step.get("output") or "", True  # computed in translate
    elif kind:
        result, ok = getattr(ws, kind)(args)
        if not ok and not may_fail:
            problems.append(f"{label}: {name} failed: {json.loads(result)['error']['message'][:120]}")
    elif str(name or "").lower() in SHELLS:
        # The agent's own shell (pi: bash, Claude Code: Bash) like the scene's: ls and cat from the files.
        result, ok = ws.shell(_first(args, ALIASES["command"]), step.get("output"))
    else:
        result, ok = step.get("output") or "", True
    call_id = uuid.uuid4().hex[:24]
    messages.append({"role": "assistant", "content": step.get("say") or "",
                     "tool_calls": [{"id": call_id, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args)}}]})
    messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
