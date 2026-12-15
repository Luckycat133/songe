"""Cloud providers that run the user's own logged-in coding-agent CLI
(Claude Code, Codex) instead of an API: no key, the user's plan and login.

Only songe.cloud calls this, with messages already redacted. Each call is
one non-interactive run: the conversation flattened into one prompt on
stdin, in a fresh empty temporary folder (removed afterwards), with the
environment Songe runs in and nothing added.

- Claude Code: `claude -p --output-format json --tools ""` and no MCP
  servers, hooks, saved session or settings files: with no tools it cannot
  read files (live: a canary file's contents were out of reach), and with
  `--setting-sources ""` no CLAUDE.md instructions or memory come along
  (live: a canary CLAUDE.md above the folder was quoted without it, not with
  it). Not --bare: that turns off the subscription login ("Not logged in").
- Codex: `codex exec --sandbox read-only --ephemeral`. Its shell can't be
  turned off, and the read-only sandbox blocks writing and network access by
  commands, not reading (live: it read a canary file outside its folder).
  So Codex needs its own acceptance (songe.cloud, CODEX_FILE_ACCESS).
  What it sends with every call is cut down by config overrides (LEAN):
  live, a one-word question went in as 22.4k tokens of the user's plan, as
  4.6k with them (codex-cli 0.172.0, 2026-11-30).

Finding them: the Songe service runs under launchd (systemd) with a bare
PATH, and these CLIs install in the user's own folders (~/.local/bin, brew,
npm, nvm...). So detect() looks on PATH, then in the usual install places,
then asks the user's login shell; songe.cloud remembers the path it found,
and the CLI runs with its own folder (and node's) on PATH.

Neither reports its plan's limits in this mode: a limit shows up as a
failed call, and songe.cloud stops asking for the rest of the night.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path

from .catalog import AGENTS
from .client import CloudError, Reply

TIMEOUT = 180  # seconds for one answer
VERSION_TIMEOUT = 10
SYSTEM = (
    "Answer the request below directly and only from what it contains. Do not"
    " use tools, read files or run commands. Reply with the answer alone."
)

# What the CLIs say when the plan's limit is reached, or the login is
# missing or expired. Anything else (overloaded, a 5xx) fails only that call.
LIMIT = re.compile(
    r"usage limit|limit reached|hit your (?:usage )?limit|rate limit reached|out of extra usage",
    re.I,
)
LOGIN = re.compile(
    r"not logged in|please run /login|run `?codex login|invalid api key|oauth token has expired"
    r"|authentication_error",
    re.I,
)

_found: dict = {}


def is_agent(provider: str) -> bool:
    return provider in AGENTS


def label(provider: str) -> str:
    return AGENTS[provider]["label"]


# Where these CLIs install, besides PATH ("~" is the user's home).
INSTALL_DIRS = ("~/.local/bin", "~/.claude/local", "~/.claude/bin", "/opt/homebrew/bin", "/usr/local/bin",
                "~/.npm-global/bin", "~/.bun/bin", "~/.volta/bin")
# Windows: npm's global folder and the user's own programs.
WINDOWS_DIRS = ("%APPDATA%\\npm", "%LOCALAPPDATA%\\Programs\\claude", "%LOCALAPPDATA%\\Microsoft\\WindowsApps")
SHELL_TIMEOUT = 5
WINDOWS = os.name == "nt"


def _extensions() -> list[str]:
    return [e.lower() for e in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";") if e]


def _executable(path) -> bool:
    if not path or not os.path.isfile(path):
        return False
    if WINDOWS:  # runnable by its extension (claude.cmd, codex.exe)
        return os.path.splitext(path)[1].lower() in _extensions()
    return os.access(path, os.X_OK)


def _names(command: str) -> list[str]:
    """The file names a command may have here: claude, or claude.exe / claude.cmd on Windows."""
    return [command + e for e in _extensions()] if WINDOWS else [command]


def install_dirs(provider: str) -> list[str]:
    """The usual install places for an agent CLI, newest nvm node included."""
    dirs = [os.path.expanduser(d) for d in INSTALL_DIRS]
    if WINDOWS:
        dirs += [os.path.expandvars(d) for d in WINDOWS_DIRS if "%" not in os.path.expandvars(d)]
    nvm = sorted(Path(os.path.expanduser("~/.nvm/versions/node")).glob("*/bin"),
                 key=lambda p: [int(x) if x.isdigit() else 0 for x in p.parent.name.lstrip("v").split(".")])
    if nvm:
        dirs.append(str(nvm[-1]))
    if provider == "codex":
        dirs.append(os.path.expanduser("~/.codex/packages/standalone/current/bin"))
    return [os.path.normpath(d) for d in dirs]  # one kind of separator on Windows


def _login_shell(command: str) -> str:
    """Where the user's login shell finds a command ('' if it doesn't)."""
    shell = os.environ.get("SHELL") or ("/bin/zsh" if os.path.exists("/bin/zsh") else "")
    if not shell or WINDOWS:
        return ""
    try:
        done = subprocess.run([shell, "-lc", f"command -v {command}"], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=SHELL_TIMEOUT, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    found = next((line.strip() for line in reversed(done.stdout.splitlines()) if line.strip().startswith("/")), "")
    return found if _executable(found) else ""


def locate(provider: str, remembered: str = "") -> str:
    """The agent CLI's absolute path: the one remembered while it still runs,
    else on PATH, else in the usual install places, else the login shell's."""
    if _executable(remembered):
        return remembered
    command = AGENTS[provider]["command"]
    found = shutil.which(command)
    if found:
        return os.path.abspath(found)
    for folder in install_dirs(provider):
        for name in _names(command):
            candidate = os.path.join(folder, name)
            if _executable(candidate):
                return candidate
    return _login_shell(command)


def child_env(path: str) -> dict:
    """The environment Songe runs in, with the CLI's own folder (where a
    node-based CLI's node sits), its real folder and the usual install
    places ahead on PATH (a launchd service's PATH has none of them), and
    USER and LOGNAME when the service has none."""
    folders = [os.path.dirname(path), os.path.dirname(os.path.realpath(path))]
    folders += [d for d in (os.path.expanduser(x) for x in INSTALL_DIRS) if os.path.isdir(d)]
    env = dict(os.environ)
    seen, out = set(), []
    for folder in [*folders, *env.get("PATH", "").split(os.pathsep)]:
        if folder and folder not in seen:
            seen.add(folder)
            out.append(folder)
    env["PATH"] = os.pathsep.join(out)
    # Claude Code finds its login in the macOS keychain by the user's name:
    # with no USER it answers "Not logged in" (live, env -i).
    try:
        import pwd

        name = pwd.getpwuid(os.getuid()).pw_name
    except (ImportError, KeyError, AttributeError):
        name = ""
    if name:
        env.setdefault("USER", name)
        env.setdefault("LOGNAME", name)
    return env


def detect(provider: str, *, fresh: bool = False, remembered: str = "") -> dict:
    """{found, path, version} of an agent CLI (kept for a minute)."""
    cached = _found.get(provider)
    if cached and not fresh and cached["remembered"] == remembered and time.time() - cached["at"] < 60 \
            and (not cached["info"]["path"] or _executable(cached["info"]["path"])):
        return cached["info"]
    path = locate(provider, remembered)
    info = {"found": False, "path": path or "", "version": ""}
    if path:
        try:
            done = subprocess.run([path, "--version"], capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=VERSION_TIMEOUT, stdin=subprocess.DEVNULL,
                                  env=child_env(path))
            words = (done.stdout or done.stderr).strip().splitlines()
            info = {"found": done.returncode == 0, "path": path, "version": words[0][:80] if words else ""}
            if done.returncode != 0:
                info["error"] = " ".join((done.stderr or done.stdout).split())[:200] or f"exit {done.returncode}"
        except (OSError, subprocess.TimeoutExpired) as exc:
            info["error"] = str(exc)[:200]
    _found[provider] = {"remembered": remembered, "at": time.time(), "info": info}
    return info


def flatten(messages) -> str:
    """The conversation as one prompt: each turn under its role, tool calls
    and their results written out."""
    out = []
    for m in messages:
        role, content = m.get("role") or "user", m.get("content")
        if isinstance(content, list):
            content = "\n".join(
                p["text"]
                for p in content
                if isinstance(p, dict) and isinstance(p.get("text"), str)
            )
        text = str(content or "").strip()
        for call in m.get("tool_calls") or []:
            f = call.get("function") or call
            args = f.get("arguments")
            args = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
            text += ("\n" if text else "") + f"[tool call] {f.get('name')}({args})"
        name = {"system": "Instructions", "user": "User", "assistant": "Assistant", "tool": "Tool result"}.get(role, role)
        if len(messages) == 1 and role == "user":
            return text
        out.append(f"## {name}\n{text}")
    return "\n\n".join(out)


# Codex config overrides for a call that needs no tools, each measured live
# by the tokens a one-word question sent (codex-cli 0.172.0, 2026-11-30):
# 22.4k as it comes; 14.7k without its optional tools (apps, plugins,
# browser, computer use, image generation, sub-agents...); 11.6k without the
# shell and web search; 7.5k with SYSTEM as its instructions instead of
# Codex's own; 4.6k without the skills list and the permissions and
# environment notes. `-c features.<name>=false`, not `--disable <name>`: a
# name this version doesn't know is ignored, where --disable stops the run.
LEAN_FEATURES = ("apps", "plugins", "remote_plugin", "browser_use", "browser_use_external", "in_app_browser",
                 "computer_use", "image_generation", "view_image", "multi_agent", "goals", "skill_search",
                 "tool_suggest", "sleep_tool", "shell_tool", "unified_exec")
LEAN = ['web_search="disabled"', "include_permissions_instructions=false", "include_environment_context=false",
        "skills.include_instructions=false", "skills.bundled.enabled=false"]
INSTRUCTIONS = "instructions.md"  # SYSTEM, in the call's folder: Codex's model_instructions_file


def codex_servers() -> list[str]:
    """The MCP servers in the user's Codex config. Each is turned off for the
    call (Claude Code: --strict-mcp-config): live, Codex read a canary file
    with a configured node_repl server after its shell was off, and could
    not with the servers off. A name a dotted -c key can't hold is left."""
    home = Path(os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex"))
    try:
        servers = tomllib.loads((home / "config.toml").read_text(encoding="utf-8")).get("mcp_servers")
    except (OSError, ValueError):
        return []
    return [n for n in servers if re.fullmatch(r"[A-Za-z0-9_-]+", n)] if isinstance(servers, dict) else []


def command(provider: str, path: str, model: str, folder: Path) -> list[str]:
    if provider == "claude-code":
        cmd = [path, "-p", "--output-format", "json", "--tools", "", "--strict-mcp-config",
               "--no-session-persistence", "--setting-sources", "", "--settings", '{"disableAllHooks": true}',
               "--system-prompt", SYSTEM]
        return cmd + (["--model", model] if model else [])
    cmd = [path, "exec", "--sandbox", "read-only", "--skip-git-repo-check", "--ephemeral", "-C", str(folder),
           "--json", "-o", str(folder / "answer.txt")]
    lean = [*(f"features.{f}=false" for f in LEAN_FEATURES), *LEAN,
            f"model_instructions_file={json.dumps(str(folder / INSTRUCTIONS))}",
            *(f"mcp_servers.{n}.enabled=false" for n in codex_servers())]
    cmd += [arg for value in lean for arg in ("-c", value)]
    return cmd + (["-m", model] if model else []) + ["-"]


def _failure(provider: str, text: str, status=None) -> CloudError:
    name = label(provider)
    text = " ".join(str(text or "").split())
    if LIMIT.search(text) or status == 429:
        return CloudError(f"{name} usage limit reached · stopped for tonight", status=status, limit=True)
    if LOGIN.search(text) or status == 401:
        return CloudError(f"{name} is not logged in · {AGENTS[provider]['login']}", auth=True, status=status)
    return CloudError(f"{name} failed: {text[:160] or 'no answer'}", status=status)


def _unsent(reason):
    """A failure before anything left the machine."""
    error = CloudError(reason)
    error.sent = False
    return error


def _claude(stdout: str, stderr: str, code: int) -> Reply:
    data = None
    for line in reversed((stdout or "").strip().splitlines()):
        try:
            data = json.loads(line)
            break
        except ValueError:
            continue
    if not isinstance(data, dict):
        if code != 0:
            raise _failure("claude-code", f"{stdout} {stderr}")
        raise CloudError("Claude Code sent an answer Songe couldn't read")
    if data.get("is_error") or code != 0:
        raise _failure("claude-code", f"{data.get('result')} {stderr}", data.get("api_error_status"))
    usage = data.get("usage") or {}
    prompt = sum(int(usage.get(k) or 0) for k in
                 ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
    models = list((data.get("modelUsage") or {}).keys())
    return Reply(text=str(data.get("result") or ""), prompt_tokens=prompt,
                 completion_tokens=int(usage.get("output_tokens") or 0), cost_usd=0.0,
                 cost_source="subscription", model=models[0] if models else "",
                 raw_usage=usage | {"notional_cost_usd": data.get("total_cost_usd")})


def _codex(stdout: str, stderr: str, code: int, answer: Path) -> Reply:
    usage, errors, completed = {}, [], False
    for line in (stdout or "").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = str(event.get("type") or "")
        if kind == "turn.completed":
            usage, completed = event.get("usage") or usage, True
        elif kind in ("error", "turn.failed"):
            if kind == "turn.failed":
                completed = False
            detail = event.get("message") or event.get("error") or ""
            errors.append(detail.get("message", "") if isinstance(detail, dict) else str(detail))
    text = answer.read_text(encoding="utf-8", errors="replace") if answer.exists() else ""
    # An error event on the way (a retried stream) is only a warning when the
    # turn still completed with an answer.
    if not (completed and text.strip()):
        raise _failure("codex", (" ".join(errors) + " " + (stderr or "")[-600:]).strip() or "no answer")
    return Reply(text=text.strip(), prompt_tokens=int(usage.get("input_tokens") or 0),
                 completion_tokens=int(usage.get("output_tokens") or 0)
                 + int(usage.get("reasoning_output_tokens") or 0),
                 cost_usd=0.0, cost_source="subscription", raw_usage=usage)


def chat(provider: str, model: str, messages, *, timeout: float = TIMEOUT, path: str = "") -> Reply:
    """One answer from the agent CLI (at `path`, the one remembered, while it
    is there), or CloudError with a plain reason (`auth`: not logged in;
    `limit`: its plan's usage limit; `sent` False: it isn't there)."""
    path = locate(provider, path)
    name, executable = label(provider), AGENTS[provider]["command"]
    if not path:
        raise _unsent(f"{name} is not installed · no `{executable}` found")
    folder = Path(tempfile.mkdtemp(prefix="songe-cloud-"))
    try:
        if provider == "codex":
            (folder / INSTRUCTIONS).write_text(SYSTEM, encoding="utf-8")
        try:
            done = subprocess.run(command(provider, path, model, folder), input=flatten(messages),
                                  capture_output=True, text=True, encoding="utf-8", errors="replace",
                                  timeout=timeout, cwd=folder, env=child_env(path))
        except subprocess.TimeoutExpired as exc:
            error = CloudError(f"{name} did not answer in {int(timeout)} seconds")
            error.timeout = True
            raise error from exc
        except OSError as exc:
            raise _unsent(f"{name} could not start: {exc.strerror or exc}") from exc
        if provider == "claude-code":
            reply = _claude(done.stdout, done.stderr, done.returncode)
        else:
            reply = _codex(done.stdout, done.stderr, done.returncode, folder / "answer.txt")
        if not reply.model:
            reply.model = model or name
        reply.raw_usage = dict(reply.raw_usage or {}) | {"path": path}
        return reply
    finally:
        shutil.rmtree(folder, ignore_errors=True)
