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
import ntpath
import posixpath
import re
import shlex
import uuid
from pathlib import PurePosixPath, PureWindowsPath

ROOT = "/tmp/work"  # used only when the logged prompt names no working directory


def path_module(path):
    return ntpath if PureWindowsPath(str(path)).is_absolute() else posixpath


def absolute_path(path):
    return PurePosixPath(str(path)).is_absolute() or PureWindowsPath(str(path)).is_absolute()


def frame_from_request(request, project):
    """System prompt and tools of a logged request, moved to a new folder."""
    systems = []
    for message in request.get("messages") or []:
        if message.get("role") != "system":
            continue
        content = message.get("content")
        if isinstance(content, str):
            systems.append(content)
        elif isinstance(content, list):
            systems.append("\n".join(
                part["text"] for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ))
    system = "\n".join(systems)
    # A sibling of the real project folder, so paths look like the user's own.
    cwd_pattern = re.compile(
        r"(?im)(\b(?:(?:Primary |Current )?working directory|Workspace root folder):[ \t]*)([^\r\n<]+)"
        r"|(<cwd>)([^<\r\n]+)(</cwd>)"
    )
    found = cwd_pattern.search(system)
    original = (found.group(2) or found.group(4)).strip() if found else ""
    paths = path_module(original)
    parent = paths.dirname(original) if absolute_path(original) else ROOT
    workdir = paths.join(parent, project)
    originals = {m.group(2) or m.group(4) for m in cwd_pattern.finditer(system)}
    # The same cwd may also occur in environment prose. Do not retain the real
    # project path there, or replace a generic relative marker such as '.'.
    for old in sorted(originals, key=len, reverse=True):
        old = old.strip()
        if absolute_path(old) and len(old) > 3:
            system = system.replace(old, workdir)
    system = cwd_pattern.sub(
        lambda m: (m.group(1) or m.group(3)) + workdir + (m.group(5) or ""), system
    )
    return {"system": system, "tools": request.get("tools") or [], "workdir": workdir}


def tool_names(tools):
    return {t["function"]["name"] for t in tools if "function" in t}


def tool_schema(tools, name):
    for t in tools:
        if t.get("function", {}).get("name") == name:
            return t["function"].get("parameters") or {}
    return None


def tool_description(tools, name):
    return next((t["function"].get("description") or "" for t in tools
                 if t.get("function", {}).get("name") == name), "")


def requires_read(description):
    """Use the attached tool contract, not the originating client name."""
    text = description.lower().replace("`", "").replace("**", "")
    return bool(re.search(
        r"(?:must|need to|required to)\s+(?:use\s+)?(?:the\s+)?read\s+(?:tool\s+)?[^.\n]*(?:first|before|at least once)"
        r"|(?:will|shall) fail[^.\n]*(?:not|n't|never)[^.\n]*read"
        r"|(?:haven't|have not|not|n't|never)[^.\n]*read[^.\n]*will fail", text
    ))


def filesystem_operation(name):
    name = name.lower()
    if name in READS:
        return "read"
    if name in WRITES:
        return "write"
    return COMPUTED.get(name)


def map_filesystem_paths(args, props, description, operation, ws):
    """Only the known file-tool path argument can be rebased. Commands, URL
    fields, glob patterns and unrelated tools' 'path' fields are left intact."""
    if operation not in ("read", "write", "edit", "grep", "glob"):
        return
    for key in ALIASES["path"]:
        if key not in args or not isinstance(args[key], str):
            continue
        property_text = (props.get(key) or {}).get("description") or ""
        absolute = re.search(r"\babsolute\s+(?:file\s+)?path\b", property_text, re.I)
        # Tool-level rules must refer to this argument, rather than some other
        # path mentioned in a usage example.
        absolute = absolute or re.search(
            rf"`?{re.escape(key)}`?[^.\n]*\bmust be an? absolute path\b", description, re.I
        )
        if re.search(r"absolute[^.\n]*(?:or|and)[^.\n]*relative|relative[^.\n]*(?:or|and)[^.\n]*absolute", property_text, re.I):
            absolute = False
        if absolute and not absolute_path(args[key]):
            args[key] = ws.abs(ws.rel(args[key]))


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
        self.read_files = set()
        self.written_files = set()

    def rel(self, path):
        path = str(path or "").strip()
        paths = path_module(self.workdir)
        if absolute_path(path) and path_module(path) is not paths:
            return path_module(path).normpath(path)
        full = paths.normpath(path if absolute_path(path) else paths.join(self.workdir, path))
        root = paths.normpath(self.workdir)
        comparable, base = paths.normcase(full), paths.normcase(root)
        if comparable == base:
            return ""
        if comparable.startswith(base.rstrip(paths.sep) + paths.sep):
            return full[len(root.rstrip(paths.sep)) + 1:].replace("\\", "/")
        # An absolute path outside the synthetic project has its own VFS key;
        # it must not alias a similarly named project file or touch the host.
        return full

    def abs(self, rel):
        paths = path_module(self.workdir)
        return rel if absolute_path(rel) else paths.normpath(paths.join(self.workdir, rel))

    def read(self, args, allow_directory=True):
        rel = self.rel(args.get("path") or args.get("filePath"))
        inside = sorted({r[len(rel) + 1:].split("/")[0] if rel else r.split("/")[0]
                         for r in self.files if not rel or r.startswith(rel + "/")})
        if rel not in self.files and inside:  # a folder: list it
            if not allow_directory:
                return error(f"Cannot read a directory: {self.abs(rel)}"), False
            return f"Directory {self.abs(rel) if rel else self.workdir}\n" + "\n".join(inside), True
        if rel not in self.files:
            return error(f"File not found: {self.abs(rel)}"), False
        lines = self.files[rel].splitlines() or [""]
        self.read_files.add(rel)
        body = "\n".join(f"{i}: {line}" for i, line in enumerate(lines, 1))
        return f"Read file {self.abs(rel)}, lines 1-{len(lines)}\n{body}", True

    def write(self, args, require_read=False):
        rel = self.rel(args.get("path") or args.get("filePath"))
        if require_read and rel in self.files and rel not in self.read_files:
            return error(f"Read the existing file before writing: {self.abs(rel)}"), False
        self.files[rel] = args.get("content") or ""
        self.written_files.add(rel)
        return f"Wrote file successfully: {PurePosixPath(rel).name}", True

    def edit(self, args, require_read=False, require_unique=False):
        rel = self.rel(args.get("path") or args.get("filePath"))
        old, new = args.get("oldString") or "", args.get("newString") or ""
        if rel not in self.files:
            return error(f"File not found: {self.abs(rel)}"), False
        if require_read and rel not in self.read_files:
            return error(f"Read the file before editing: {self.abs(rel)}"), False
        if old == new:
            return error("No changes to apply: oldString and newString are identical."), False
        n = self.files[rel].count(old) if old else 0
        if n == 0:
            return error(f"Could not find oldString in {self.abs(rel)}. It must match exactly, including whitespace and indentation."), False
        if n > 1 and require_unique and not args.get("replaceAll"):
            return error(f"oldString must identify a unique location in {self.abs(rel)}; found {n} matches."), False
        self.files[rel] = self.files[rel].replace(old, new)
        self.written_files.add(rel)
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
    "oldString": ("oldString", "old_string"),
    "newString": ("newString", "new_string"),
    "replaceAll": ("replaceAll", "replace_all"),
}

COMPUTED = {"read": "read", "write": "write", "edit": "edit", "grep": "grep", "glob": "glob"}

# The agent's own names for the generic steps a scene may use.
SHELLS = ("bash", "shell", "run_shell_command", "run_command", "execute_command", "terminal")
READS = ("read", "read_file", "view")
WRITES = ("write", "write_file", "create_file")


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


def translate(step, names, ws):
    """A scene step whose tool this agent lacks, as the agent's own call:
    pi has bash but no grep, glob or shell, so `grep def main src/` becomes
    bash `grep -rn 'def main' src`, its output computed from the files as
    grep would print it. None when the agent has nothing equivalent."""
    name, args = str(step.get("tool") or "").lower(), generic_args(step)
    direct = own_tool(names, (name,))
    if direct:
        return {**step, "tool": direct}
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
            return {**via_shell(f"cat > {shlex.quote(path)} <<'EOF'\n{content}\nEOF", ""),
                    "_synthetic_write": {"path": path, "content": content}}
    return None


def coerce(value, spec):
    """A value written as text, typed as the tool schema says; a value that
    already has a type (the teacher's own call) is kept as it is."""
    kind = (spec or {}).get("type")
    if kind == "integer":
        if isinstance(value, bool) or isinstance(value, float) and not value.is_integer():
            raise ValueError("not an integer")
        value = int(value)
    elif kind == "number":
        if isinstance(value, bool):
            raise ValueError("not a number")
        value = float(value)
    elif kind == "boolean":
        text = str(value).lower()
        if text not in ("true", "1", "yes", "false", "0", "no"):
            raise ValueError("not a boolean")
        value = text in ("true", "1", "yes")
    elif kind in ("array", "object"):
        value = json.loads(value) if isinstance(value, str) else value
        if not isinstance(value, list if kind == "array" else dict):
            raise ValueError("wrong JSON type")
    elif kind == "string" and not isinstance(value, str):
        raise ValueError("not a string")
    for bound, compare in (("minimum", lambda a, b: a < b), ("maximum", lambda a, b: a > b),
                           ("exclusiveMinimum", lambda a, b: a <= b), ("exclusiveMaximum", lambda a, b: a >= b)):
        if bound in spec and compare(value, spec[bound]):
            raise ValueError("outside schema bounds")
    if "minLength" in spec and len(value) < spec["minLength"]:
        raise ValueError("too short")
    if "enum" in spec and value not in spec["enum"]:
        raise ValueError("not an allowed value")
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
        step = translate(step, names, ws)
        if step is None:
            problems.append(f"{label}: no tool named {name!r}")
            return
        name, translated = step["tool"], True
    schema = tool_schema(tools, name)
    props = schema.get("properties") or {}
    description = tool_description(tools, name)
    validation_errors = []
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
        if value is None or value == "" and (
            key not in (*ALIASES["content"], *ALIASES["newString"])
            or key in ALIASES["content"] and given.get("code")
        ):
            continue
        if key not in props:
            # The scene names arguments generically; agents differ (opencode
            # has used both path and filePath). Use the tool's own name.
            aliases = next((aliases for generic, aliases in ALIASES.items()
                            if key == generic or key in aliases), ())
            key = next((a for a in aliases if a in props), key)
        if key not in props:
            # The dream format has one set of fields for every tool; a field
            # this tool does not take is dropped (write's text may arrive as
            # code instead of content).
            # Every field is always present (empty ones dropped), so an empty
            # content must not block it (live: 47 writes "missing content").
            if name.lower() in WRITES and key == "code" and not given.get("content"):
                target = next((a for a in ALIASES["content"] if a in props), "content")
                try:
                    args[target] = coerce(value, props.get(target) or {})
                except (ValueError, TypeError):
                    validation_errors.append(f"{name}.{target} is not a valid {props.get(target, {}).get('type')}")
            continue
        try:
            args[key] = coerce(value, props[key])
        except (ValueError, TypeError):
            validation_errors.append(f"{name}.{key} is not a valid {props[key].get('type')}")
    # A code tool given a command, or a shell given code, gets it in the
    # field it takes (live: 134 execute steps "missing code", the code
    # written as command).
    for want, have in (("code", "command"), ("command", "code")):
        if want in props and want not in args and given.get(have):
            try:
                args[want] = coerce(given[have], props[want])
            except (ValueError, TypeError):
                validation_errors.append(f"{name}.{want} is not a valid {props[want].get('type')}")
    for key in schema.get("required") or []:
        if key not in args:
            validation_errors.append(f"{name} is missing required argument {key!r}")
    normalized_name = name.lower()
    computed = filesystem_operation(name)
    if computed in ("read", "write", "edit"):
        key = next((key for key in ALIASES["path"] if key in args), None)
        if key is not None and (not isinstance(args[key], str) or not args[key].strip()):
            validation_errors.append(f"{name}.{key} must be a nonempty filesystem path")
    map_filesystem_paths(args, props, description, computed, ws)
    if validation_errors:
        # An invalid call cannot have a successful historical receipt or change
        # the VFS. Invalid tool syntax is also invalid at the teaching moment.
        problems.extend(f"{label}: {message}" for message in validation_errors)
        result, ok = error("; ".join(validation_errors)), False
    elif translated and not computed:
        result, ok = step.get("output") or "", True  # computed in translate
        if ok and "_synthetic_write" in step:
            ws.write(step["_synthetic_write"])
    elif computed:
        simulated_args = dict(args)
        for generic, aliases in ALIASES.items():
            if generic not in simulated_args:
                for alias in aliases:
                    if alias in args:
                        simulated_args[generic] = args[alias]
                        break
        if computed == "edit":
            unique = bool(re.search(r"unique|exactly once|multiple matches fail", description, re.I))
            result, ok = ws.edit(simulated_args, require_read=requires_read(description), require_unique=unique)
        elif computed == "write":
            result, ok = getattr(ws, computed)(simulated_args, require_read=requires_read(description))
        elif computed == "read":
            directory_error = bool(re.search(r"reading a directory[^.\n]*(?:error|reminder)", description, re.I))
            result, ok = ws.read(simulated_args, allow_directory=not directory_error)
        else:
            result, ok = getattr(ws, computed)(simulated_args)
    elif normalized_name in SHELLS:
        # The agent's own shell (pi: bash) like the scene's: ls and cat from the files.
        result, ok = ws.shell(args.get("command"), step.get("output"))
    else:
        result, ok = step.get("output") or "", True
    if not ok and not may_fail and not validation_errors:
        problems.append(f"{label}: {name} failed: {json.loads(result)['error']['message'][:120]}")
    call_id = uuid.uuid4().hex[:24]
    messages.append({"role": "assistant", "content": step.get("say") or "",
                     "tool_calls": [{"id": call_id, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args)}}]})
    messages.append({"role": "tool", "tool_call_id": call_id, "content": result})
