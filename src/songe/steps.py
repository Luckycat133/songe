"""Prefix linking uses only protocol messages, never session IDs or tool execution."""

import hashlib
import json
import time
from dataclasses import asdict, dataclass, fields


def canonical(value, legacy=False):
    """A message history in the form agents agree on. Agents echo the
    model's turns back differently (live: LM Studio replied "\n\n" before a
    tool call, pi sent it back as null), so whitespace-only reply text is
    empty, reasoning is dropped and streaming-only tool-call fields (index,
    type) are ignored. legacy: the form before whitespace and tool-call
    normalising, for links stored then."""
    if isinstance(value, dict):
        if "name" in value and isinstance(value.get("arguments"), str):
            try:
                value = value | {"arguments": json.loads(value["arguments"])}
            except ValueError:
                pass
        skip = {"reasoning_content", "reasoning", "annotations"}
        if not legacy and "function" in value:
            skip |= {"index", "type"}
        out = {k: canonical(v, legacy) for k, v in value.items() if v is not None and k not in skip}
        if out.get("role") == "assistant":
            out.setdefault("content", "")
            if not legacy and isinstance(out["content"], str) and not out["content"].strip():
                out["content"] = ""
        return out
    if isinstance(value, list):
        if (
            all(isinstance(v, dict) and v.get("type") == "text" for v in value)
            and value
        ):
            return "".join(v["text"] for v in value)
        return [canonical(v, legacy) for v in value]
    return value


def digest(value, legacy=False):
    return hashlib.sha256(
        json.dumps(
            canonical(value, legacy), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode()
    ).hexdigest()


def prefix_keys(messages):
    """The keys a history prefix may be stored under: the normalised one,
    and the older form (links stored before it) when that differs."""
    keys = [digest(messages)]
    old = digest(messages, legacy=True)
    return keys if old == keys[0] else keys + [old]


def all_prefix_keys(messages):
    """Compute prefix_keys(messages[:n]) for all n = 1..len(messages) in O(N)."""
    if not messages:
        return []
    if all(isinstance(v, dict) and v.get("type") == "text" for v in messages):
        return [prefix_keys(messages[:n]) for n in range(1, len(messages) + 1)]
    h_norm = hashlib.sha256(b"[")
    h_leg = hashlib.sha256(b"[")
    out = []
    for idx, msg in enumerate(messages):
        sep = b"" if idx == 0 else b","
        s_norm = json.dumps(
            canonical(msg, False),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        h_norm.update(sep)
        h_norm.update(s_norm)
        c_norm = h_norm.copy()
        c_norm.update(b"]")
        k_norm = c_norm.hexdigest()

        s_leg = json.dumps(
            canonical(msg, True),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        h_leg.update(sep)
        h_leg.update(s_leg)
        c_leg = h_leg.copy()
        c_leg.update(b"]")
        k_leg = c_leg.hexdigest()

        out.append([k_norm] if k_leg == k_norm else [k_norm, k_leg])
    return out


def split_for(conversation):
    """New conversations wait; Store.assign_splits picks tests once there is
    enough data, so tests resemble what will be trained."""
    return "pending"


@dataclass
class Step:
    id: str
    conversation: str
    split: str
    context: list
    tools: list
    action: dict
    hindsight: list
    source_id: int
    observed_id: int = 0
    signal: str | None = None
    strength: float = 0.0
    evidence: list | None = None
    answer_hint: dict | None = None
    env_fingerprint: str = ""
    retired_at: float | None = None
    retired_reason: str | None = None
    task: str = ""

    def dict(self):
        return asdict(self)

    @classmethod
    def load(cls, payload):
        """A stored step; keys added by later stages (e.g. clean's
        "repeated") are ignored rather than crashing reconstruction."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in payload.items() if k in names})


# After a compaction some agents (pi) resend the kept turns with the summary
# inserted before them as a user message.
CONTINUED = ("The conversation history before this point was compacted",)


def _said(content):
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content if isinstance(content, str) else ""


def unsummarised(messages):
    """The history without an inserted compaction summary; the kept turns
    then match the session they came from. None when there is none."""
    kept = [
        m for m in messages
        if not (m.get("role") == "user" and _said(m.get("content")).lstrip().startswith(CONTINUED))
    ]
    return kept if len(kept) != len(messages) else None


# A conversation whose earlier turns were never recorded (the agent trimmed
# its history, or the chat was open before Songe started): read for notes and
# practice, never a training context or a test moment (#263).
UNLINKED = "history not recorded"


def extract(
    exchanges,
    public_model=None,
    *,
    prefixes=None,
    steps=None,
    unlinked=False,
    ancestor_meta=None,
    load_parent=None,
    return_dirty=False,
    message_prefix_keys=None,
    bare_prefix_keys=None,
):
    """Reconstruct roots chronologically; all branches inherit the original split.

    On prefix compaction/mutation there is no evidence of continuity; such turns
    are excluded if their history contains assistant turns we cannot link. This
    avoids accidentally training the held-out continuation of a known thread.

    `unlinked`: such a turn has waited long enough for its parent. It starts a
    conversation of its own, so it is read; its steps, and every step after
    them, are retired (UNLINKED), so they are never trained or tested.
    """
    from .reading.timeline import kind_of

    prefixes = {} if prefixes is None else prefixes
    steps = {} if steps is None else steps
    dirty_ids = set()

    def _is_unlinked(parent_id):
        loaded = steps.get(parent_id)
        if loaded is not None:
            return getattr(loaded, "retired_reason", None) == UNLINKED
        if ancestor_meta and parent_id in ancestor_meta:
            return ancestor_meta[parent_id].get("retired_reason") == UNLINKED
        return False

    def _hindsight_len(parent_id):
        loaded = steps.get(parent_id)
        if loaded is not None:
            return len(loaded.hindsight)
        if ancestor_meta and parent_id in ancestor_meta:
            return ancestor_meta[parent_id].get("hindsight_len", 0)
        return 0

    def _hindsight_ends_user(parent_id):
        loaded = steps.get(parent_id)
        if loaded is not None:
            return _ends_in_user(loaded.hindsight)
        if ancestor_meta and parent_id in ancestor_meta:
            return ancestor_meta[parent_id].get("hindsight_ends_user", False)
        return False

    single_row = len(exchanges) == 1
    for row in exchanges:
        req, resp = row["request"], row["response"]
        if (
            row["path"] != "/v1/chat/completions"
            or not row["complete"]
            or row["status"] != 200
        ):
            continue
        if public_model and req.get("model") != public_model:
            continue
        messages = req.get("messages", [])
        if not messages or not isinstance(resp, dict):
            continue
        # A chat client's own request (a title, a summary of the chat): not a
        # step, and not what followed the last answer.
        if kind_of(req) == "client":
            continue
        choices = resp.get("choices", [])
        if len(choices) != 1 or not isinstance(choices[0].get("message"), dict):
            continue
        action = choices[0]["message"]
        if action.get("role") != "assistant":
            continue
        tools = req.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise ValueError("Logged request tools must be an array or null")
        tools = [] if tools is None else tools
        root, ancestors, linked = None, [], []
        msg_keys = (
            message_prefix_keys
            if (single_row and message_prefix_keys is not None)
            else all_prefix_keys(messages)
        )
        for length in range(len(messages), 0, -1):
            key = next((k for k in msg_keys[length - 1] if k in prefixes), None)
            if key:
                parent_id, root = prefixes[key]
                ancestors.append((parent_id, length))
                linked.append(parent_id)
        bare = unsummarised(messages) if root is None else None
        if bare:
            # A continuation after a compaction: the kept turns, without the
            # summary, link it to the session it continues.
            b_keys = (
                bare_prefix_keys
                if (single_row and bare_prefix_keys is not None)
                else all_prefix_keys(bare)
            )
            for length in range(len(bare), 0, -1):
                key = next((k for k in b_keys[length - 1] if k in prefixes), None)
                if key:
                    root = prefixes[key][1]
                    linked.append(prefixes[key][0])
                    break
        retire = any(_is_unlinked(parent_id) for parent_id in linked)
        if root is None:
            if bare is None and any(m.get("role") == "assistant" for m in messages):
                if not unlinked:
                    continue
                retire = True
            # A new session, or a continuation whose kept turns are unknown
            # (the reading timeline joins it through its summary).
            root = digest(messages)
        # Read through the sub-task, including intervening assistant actions.
        # A fresh user instruction ends it; explicit corrections/retries and
        # approvals are consequences of the current task, not a new task.
        # The window stays bounded, but it always closes with the reply that
        # ends the task, even when that reply is past the cap.
        if ancestors:
            n_msgs = len(messages)
            end_idx = [n_msgs - 1] * n_msgs
            boundary_idx = None
            for idx in range(n_msgs - 1, -1, -1):
                msg = messages[idx]
                if msg.get("role") == "user" and user_signal(msg) not in {
                    "user_correction",
                    "retry",
                }:
                    boundary_idx = idx
                if boundary_idx is not None:
                    end_idx[idx] = boundary_idx
            for parent_id, length in ancestors:
                ends_user, span = False, 0
                if length < n_msgs:
                    end = end_idx[length]
                    span = end - length + 1
                    ends_user = messages[end].get("role") == "user"
                after_len = min(span, MAX_HINDSIGHT_MESSAGES)
                if after_len > _hindsight_len(parent_id) or (
                    ends_user and not _hindsight_ends_user(parent_id)
                ):
                    if ends_user and span > MAX_HINDSIGHT_MESSAGES:
                        # The reply that ends the task is past the cap: keep
                        # the bounded head and close the window with it.
                        after = (
                            messages[length : length + MAX_HINDSIGHT_MESSAGES - 1]
                            + [messages[end]]
                        )
                    else:
                        after = messages[length : length + after_len]
                    if steps.get(parent_id) is None and load_parent is not None:
                        steps[parent_id] = load_parent(parent_id)
                    stored = steps.get(parent_id)
                    # The reply itself is the evidence (review.pending and the
                    # correction/approval signals all read it): a tail that
                    # ends with it replaces a stored one that does not, even
                    # when the window is not any longer.
                    if stored is not None and (
                        after_len > len(stored.hindsight)
                        or (ends_user and not _ends_in_user(stored.hindsight))
                    ):
                        stored.hindsight = after
                        stored.observed_id = row["id"]
                        dirty_ids.add(parent_id)
        sid = digest(
            {
                "root": root,
                "messages": messages,
                "action": action,
                "tools": tools,
            }
        )
        if sid not in steps or steps[sid] is None:
            steps[sid] = Step(
                sid,
                root,
                split_for(root),
                messages,
                tools,
                action,
                [],
                row["id"],
            )
            if retire:
                steps[sid].retired_at = time.time()
                steps[sid].retired_reason = UNLINKED
            dirty_ids.add(sid)
        prefixes[digest(messages + [action])] = (sid, root)
    for step in steps.values():
        if step is None:
            continue
        for index in range(len(step.context) - 1, -1, -1):
            message = step.context[index]
            if message.get("role") == "user" and user_signal(message) is None:
                step.task = digest(step.context[: index + 1])
                break
        # One session is cut at each new instruction. That part, not the whole
        # session, is what is counted, cleaned and set aside for tests: people
        # work in one session all day, and it would never yield a third one.
        step.conversation = step.task or step.conversation
        step.env_fingerprint = digest(step.tools)
        step.signal, step.strength, step.evidence, step.answer_hint = signal_for(step)
    result = [s for s in steps.values() if s is not None]
    if return_dirty:
        return result, dirty_ids
    return result


# Ordinal evidence confidence, rather than a threshold for accepting training.
SIGNAL_STRENGTH = {
    "later_success": 1.0,
    "tool_error": 0.8,
    "exec_failure": 0.8,
    "user_correction": 0.8,
    "loop": 0.8,
    "static_invalid": 0.5,
    "retry": 0.25,
    "approval": 0.1,
}
CORRECTIONS = (
    "wrong",
    "incorrect",
    "should be",
    "should have",
    "instead",
    "fix",
    "actually",
    "that should",
    "不对",
    "应该",
    "改成",
)
RETRIES = ("try again", "retry", "again", "再试", "重试")
APPROVALS = (
    "thanks",
    "thank you",
    "correct",
    "works",
    "looks good",
    "great",
    "好了",
    "谢谢",
)


# What the local model read each user reply as (see songe.review); the phrase
# lists below are only a fallback until a reply has been reviewed.
REVIEWED = {}
# The review's issue and lesson for each reply; organises the teacher's hindsight.
REVIEW_NOTES = {}


def message_key(message):
    content = message.get("content", "")
    if not isinstance(content, str):
        content = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return digest(" ".join(content.split()))


def _ends_in_user(hindsight):
    """Whether a hindsight ends with the user's reply; `$.hindsight[#-1].role`
    in SQL reads the same thing (the last message stays in the skeleton)."""
    return bool(hindsight) and hindsight[-1].get("role") == "user"


def reply_key(step):
    """One reply event: the reply plus the message it answered. Steps ending at
    the same event share it; the same words in another conversation do not."""
    hindsight = step.get("hindsight") or []
    if not hindsight:
        return ""
    prior = hindsight[-2] if len(hindsight) > 1 else step.get("action") or {}
    return digest([message_key(hindsight[-1]), message_key(prior)])


def user_signal(message):
    key = message_key(message)
    if key in REVIEWED:
        return REVIEWED[key]
    text = str(message.get("content", "")).strip().lower()
    for kind, phrases in (
        ("user_correction", CORRECTIONS),
        ("retry", RETRIES),
        ("approval", APPROVALS),
    ):
        if any(
            text.startswith(p) or (" " + p + " ") in (" " + text + " ") for p in phrases
        ):
            return kind
    return None


MAX_HINDSIGHT_MESSAGES = 64


def subtask_tail(messages):
    """What followed an action: tool results and later steps, up to and
    including the user's next message, whatever it says. The teacher reads
    that reply itself; no phrase list decides whether it is evidence."""
    tail = []
    for index, message in enumerate(messages):
        tail.append(message)
        # A correction or retry keeps the same task going (so a later fix
        # still counts); any other reply ends it, but is itself included.
        if message.get("role") == "user" and user_signal(message) not in {
            "user_correction",
            "retry",
        }:
            return tail
        if len(tail) >= MAX_HINDSIGHT_MESSAGES:
            # The window filled before the task ended: keep scanning for the
            # reply that ends it, and close the bounded window with that
            # reply (or the conversation's last message, when that is the
            # user's), so the cap never drops the user's answer.
            for later in messages[index + 1 :]:
                if later.get("role") == "user" and user_signal(later) not in {
                    "user_correction",
                    "retry",
                }:
                    return tail[:-1] + [later]
            if messages and messages[-1].get("role") == "user":
                return tail[:-1] + [messages[-1]]
            return tail
    return tail


def tool_outcome(message):
    content = message.get("content", "")
    try:
        value = json.loads(content) if isinstance(content, str) else content
    except (ValueError, TypeError):
        value = None
    if isinstance(value, dict):
        code = value.get("exit_code", value.get("exitCode", value.get("returncode")))
        if code is not None:
            return "success" if code == 0 else "exec_failure"
        if value.get("error") or value.get("isError"):
            return "tool_error"
    text = str(content).lower()
    if any(
        t in text
        for t in ("file not found", "traceback", "error:", "failed", "exception")
    ):
        return "tool_error"
    return None


def tool_calls(action):
    """An omitted or null optional collection has no calls; keep other values."""
    calls = action.get("tool_calls")
    return [] if calls is None else calls


def valid_action(action, tools):
    schemas = {
        t.get("function", {}).get("name"): t.get("function", {}).get("parameters", {})
        for t in tools
    }
    for call in tool_calls(action):
        if not isinstance(call, dict):
            return False
        fn = call.get("function", {})
        if not isinstance(fn, dict):
            return False
        if fn.get("name") not in schemas:
            return False
        try:
            args = (
                json.loads(fn.get("arguments", "{}"))
                if isinstance(fn.get("arguments"), str)
                else fn.get("arguments")
            )
        except (TypeError, ValueError):
            return False
        if not valid_schema(args, schemas[fn["name"]]):
            return False
    return True


def valid_schema(value, schema):
    """Validate local JSON Schema, including constraints and local references.

    Never retrieve a remote reference from a logged/user-supplied schema.
    Unsupported or unresolvable schemas fail the gate rather than passing.
    """
    from jsonschema import Draft202012Validator, SchemaError, ValidationError
    from referencing import Registry
    from referencing.exceptions import Unresolvable

    try:
        json.dumps(value, allow_nan=False)
        Draft202012Validator.check_schema(schema)
        Draft202012Validator(schema, registry=Registry()).validate(value)
        return True
    except (SchemaError, ValidationError, Unresolvable, ValueError, TypeError):
        return False


def signal_for(step):
    evidence, failures, hint = [], [], None
    action = step.action
    seen = {digest(c.get("function", c)) for c in tool_calls(action)}
    loop = False
    success_seen = False
    for message in step.hindsight:
        role = message.get("role")
        if role == "assistant":
            action = message
            for call in tool_calls(action):
                key = digest(call.get("function", call))
                if key in seen:
                    loop = True
                    evidence.append(message)
                seen.add(key)
        elif role == "tool":
            outcome = tool_outcome(message)
            if outcome:
                evidence.append(message)
                if outcome == "success":
                    success_seen = True
                    hint = action
                else:
                    failures.append(outcome)
        elif role == "user" and user_signal(message):
            evidence.append(message)
            failures.append(user_signal(message))
            if user_signal(message) == "approval":
                hint = action
    if hint is not None:
        kind = (
            "later_success"
            if success_seen or any(k != "approval" for k in failures)
            else "approval"
        )
    elif loop:
        kind = "loop"
    elif not valid_action(step.action, step.tools):
        kind = "static_invalid"
        evidence.append(step.action)
    else:
        kind = next(
            (
                k
                for k in (
                    "exec_failure",
                    "tool_error",
                    "user_correction",
                    "retry",
                    "approval",
                )
                if k in failures
            ),
            None,
        )
    return kind, SIGNAL_STRENGTH.get(kind, 0.0), evidence, hint


def revision_id(step):
    return max(step.get("source_id", 0), step.get("observed_id", 0))
