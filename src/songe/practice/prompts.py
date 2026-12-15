"""What the model is asked to write: one practice scene per call, worked
backwards from the moment a lesson matters (ported unchanged from
scripts/dream/generate.py, v4: lesson plus a short summary of the original,
never its step-by-step source, which the model copied).
"""

import copy

TOPICS = [
    "a todo-list command-line tool", "an invoice calculator", "a weather data importer",
    "a recipe website backend", "a bank account library", "a log file analyzer",
    "a music playlist manager", "a URL shortener service", "a fitness tracker app",
    "a markdown-to-HTML converter", "an inventory spreadsheet exporter", "a chat bot",
]

DISTANCE = {
    "task": "of the same kind as the original, but in a different project with different file names, function names and values. It must not be the same task.",
    "kind": "of the same kind of task as the original (the same kind of game, the same kind of code change), in a different project with different names and values.",
    "always": "of any kind of work this agent does where the lesson still applies, in a different project. If it fits, set it in {topic}.",
}

# The arguments the dreamed steps may use, as plain named fields; empty ones are dropped.
ARG_FIELDS = ["path", "pattern", "command", "code", "content", "json"]
DREAM_TOOLS = ["read", "grep", "glob", "write", "shell", "execute"]

STEP = {"type": "object", "properties": {
    "say": {"type": "string"},
    "tool": {"type": "string"},
    "args": {"type": "object", "properties": {k: {"type": "string"} for k in ARG_FIELDS},
             "required": list(ARG_FIELDS)},
    "output": {"type": "string"},
}, "required": ["say", "tool", "args", "output"]}

# The model commits to the decision point first (the mistake, the right
# steps and the moment just before them), then writes the lead-up.
# Properties are generated in this order. Code ends every dream on that
# moment; the right steps are the actions trained from there.
DREAM_SCHEMA = {
    "type": "object",
    "properties": {
        "mistake": {"type": "string"},
        "right_action": {"type": "string"},
        "right_steps": {"type": "array", "items": STEP},
        "moment": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["tool_result", "user_message"]},
            "step": STEP,
            "agent_said": {"type": "string"},
            "user_message": {"type": "string"},
        }, "required": ["kind", "step", "agent_said", "user_message"]},
        "project": {"type": "string"},
        "files": {"type": "array", "items": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
        "request": {"type": "string"},
        "steps": {"type": "array", "items": STEP},
    },
    "required": ["mistake", "right_action", "right_steps", "moment", "project", "files", "request", "steps"],
}


def _args(**given):
    return {k: given.get(k, "") for k in ARG_FIELDS}


EMPTY_STEP = {"say": "", "tool": "", "args": _args(), "output": ""}

# Format only. Concrete worked examples were copied: with a "port 8000 in
# use" example, 25 of 38 dreams were that example whatever the lesson.
TEMPLATE = {
    "mistake": "<what an agent without the lesson would do at the step the lesson is about>",
    "right_action": "<that step done the way the lesson says, in one sentence>",
    "right_steps": [{"say": "<...>", "tool": "<tool name>", "args": _args(command="<...>"),
                     "output": "<what was printed, for shell or execute>"},
                    {"say": "<...>", "tool": "<tool name>", "args": _args(command="<...>"), "output": ""}],
    "moment": {"kind": "tool_result",
               "step": {"say": "<short sentence or empty>", "tool": "<tool name>",
                        "args": _args(path="<...>", command="<...>"), "output": "<what was printed, for shell or execute>"},
               "agent_said": "", "user_message": ""},
    "project": "<folder-name>",
    "files": [{"path": "<file>", "content": "<full content>"}],
    "request": "<the user's first message>",
    "steps": [{"say": "<...>", "tool": "<tool name>", "args": _args(path="<...>"), "output": ""}],
}

DREAM = """You write practice situations for an AI agent.

The agent learned this lesson:
{lesson}

What happened originally, in short (do not copy it; invent a new situation):
{instance}

Write one NEW situation {distance} This is variant {variant}; make it different from other variants.

Work backwards from the step the lesson is about: the action whose result the lesson governs (the commit message itself, the file as written, the final reply), not a check or a look around before it.
- mistake: what an agent that does NOT know the lesson would do at that step.
- right_action: that step done the way the lesson says, in one sentence.
- right_steps: the agent's actions from the moment on if it follows the lesson, 1 to 3 steps, ending with that step. Include a step only if doing it right needs it; preparation the lesson does not ask for (reading files, checking settings, looking at the log or the diff) belongs in the lead-up steps instead, so the first right step is as close to that step as possible. The last right step must show the lesson applied (the actual commit command with its message, the write with the file's content); if it is the agent's reply to the user, leave its tool empty and put the reply in say.
- moment: what the agent sees right before the first right step. Either
  kind "tool_result": step is the tool call the agent just made, and its output is what makes the choice come up (a test result, an error, a game's answer, a file it just wrote), or
  kind "user_message": agent_said is what the agent just told the user and user_message is the user's reply that makes the choice come up.
  Leave the fields of the other kind empty.
Then the lead-up:
- project: a short folder name (lowercase-with-dashes)
- files: the files that exist at the start, path relative to the project and full content, each under 40 lines
- request: the user's first message, in their own words. It must ask for the step the lesson is about (to commit, to write the README, to report back), so taking that step is what the user wants; never a step they did not ask for
- steps: 0 to 3 steps the agent took before the moment.
A step (in steps and right_steps) has say (one short sentence, or empty), tool (read, grep, glob, write, shell or execute; the agent's own name for one of these, such as bash for shell, works too; or one of the agent's other tools listed below), args (path for read, write, grep and glob; pattern for grep and glob; command for shell; code for execute; content for write, the whole new file; for the agent's other tools, json: all their arguments as one JSON object; leave unused fields empty), and output (for shell, execute and the agent's other tools: exactly what they returned; empty for read, write, grep and glob, whose results are computed from the files). To change a file, use write.
The files and steps must lead to the moment, and each right step's output to the next. Never mention the lesson in the files, request or steps. Do not reuse the original's file names, function names, values or wording.

{tools}

The shape of the answer (placeholders only; fill in your own situation):
{examples}

Answer with JSON only."""


def teacher_note(signal):
    """What the teacher sees: the lesson as the user's standing expectation.

    It was framed as at worst irrelevant ("Note from an earlier, different
    task (it may not apply here)", then the feedback quoted, then the
    lesson), and the teacher checked whether it applied before acting: at a
    commit scene's commit step it committed 1 time in 10 (git status, git
    log, git config first); framed as the user's expectation, 5 in 10, each
    commit right (frontier lessontest, Qwen3.8-27B, 2026-11-28). A scene is
    written for its lesson, so the lesson applies there."""
    return f"The user expects this in all their work:\n{signal['lesson']}"


# A client that sends no tools (a plain chat): the scene is a conversation.
NO_TOOLS = """The agent has no tools: it can only answer in text. Leave files, steps and right_steps empty, and use a moment of kind "user_message": agent_said is the agent's previous answer and user_message the user's next question, where the lesson matters. mistake and right_action are answers, not tool calls."""


# A plain chat's practice: new messages of the same kind as the one the user
# sent before their feedback. The writer sees that message and never the
# lesson, so a scene cannot state it. (Live, Qwen3.5-4B, three-message scenes:
# of 92 kept ones the model followed the lesson on 38 with no note, mostly
# because the scene's user said it again, "... but remember to use pnpm
# instead of npm". There is nothing to learn from a scene like that.)
LIKE = """A user sent an assistant this message:
{asked}

Write {count} new messages the same user might send in other conversations. Each is the same kind of request about something different, worded differently from this one and from each other, and complete on its own.

Answer with JSON only: {{"messages": ["...", "..."]}}"""

# The writer also sees the answer the user's feedback was about, when it is
# logged: a lesson about the form of an answer ("just the code", "no comments")
# is practised only on a request whose answer has that form, and "the same
# kind of request" alone also gave questions about code, answered in prose,
# where the note changes nothing. (Measured, Qwen3.5-4B writing 384 scenes
# for 16 lessons: the scenes that teach, where the answer with the note
# follows the lesson and the plain one does not, went from 158 to 208.)
LIKE_ANSWER = """A user sent an assistant this message:
{asked}

The assistant answered:
{answer}

Write {count} new messages the same user might send in other conversations. Each asks for the same kind of thing about something different, so that a good answer to it has the same form as the answer above. Worded differently from this one and from each other, and complete on its own.

Answer with JSON only: {{"messages": ["...", "..."]}}"""

LIKE_SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {"type": "string"}}},
    "required": ["messages"],
}

# The plain-chat check's question (checks.changes): which of two answers does
# what the user's feedback asks. Not the gate's judge wording: asked which
# answer "better follows it", a 4B judge often picked the longer, more
# complete one (bare SQL lost to an explained query under "Only the query
# please"). Measured on 480 scenes whose habits have a mechanical check: of
# the 317 where the note changed the answer to the lesson, the gate's wording
# with "the answer with the note in both orders" kept 194, this wording with
# "in one order at least, the other answer in none" 246; of the 76 where the
# teacher did not follow the lesson 25 and 34.
CHANGES = """A user asked an assistant:
{request}

The user's feedback on an earlier answer of this kind:
{guide}

Two answers the assistant could give now:

Answer A:
{a}

Answer B:
{b}

Judge each answer independently against the feedback, within its scope and the current request. First decide whether each already satisfies the requested behaviour. If both do, return "both", even if one is shorter, more direct, more polished or uses different wording. A missing-source acknowledgement already satisfies a request to admit missing information; shortening that acknowledgement is not a correction. Brevity only matters when the feedback actually specifies a durable length or format requirement. An earlier lesson cannot override explicit conditions in the current request. An answer that invents facts, changes a requested condition or drops requested information does not follow the feedback. Do not select a relative favourite when both answers satisfy it. Reply as JSON: {{"follows": "A"}}, {{"follows": "B"}}, {{"follows": "both"}} or {{"follows": "neither"}}."""


def tools_section(request_tools, tools):
    """What the scene writer is told about the agent's tools: the ones a
    scene can use, or, for a client that sends none, that there are none."""
    if not request_tools:
        return NO_TOOLS
    names = {str(t.get("function", {}).get("name", "")).lower() for t in request_tools}
    if not names & FILE_TOOLS:
        # A mail or calendar agent: its scenes called read and shell, which
        # it lacks, and did not build (persona run: 19 of 21 scenes).
        return ("The agent has no file or shell tools: every step calls one of these, its arguments"
                " in args.json, its output what the tool returned:\n" + tool_lines(tools))
    return "The agent's tools (it also has others):\n" + tool_lines(tools)


# Names of file and shell tools a scene's generic steps map to (frame.py).
FILE_TOOLS = {
    "read", "grep", "glob", "write", "edit", "shell", "execute", "bash", "terminal", "view",
    "read_file", "write_file", "create_file", "run_shell_command", "run_command", "execute_command",
}



def scene_schema(request_tools, tools):
    """A service agent has exactly its listed tools, not the generic file
    tools used by the scene template. Keep those aliases for file agents,
    where frame translates them to the agent's names (read to Read, etc.).
    """
    names = {str(t.get("function", {}).get("name", "")).lower() for t in request_tools or []}
    if not request_tools or names & FILE_TOOLS:
        return DREAM_SCHEMA
    schema = copy.deepcopy(DREAM_SCHEMA)
    allowed = sorted({""} | {name for t in tools
                              if isinstance(name := t.get("function", {}).get("name"), str) and name})
    properties = schema["properties"]
    for step in (properties["steps"]["items"], properties["right_steps"]["items"],
                 properties["moment"]["properties"]["step"]):
        step["properties"]["tool"]["enum"] = allowed
    return schema

def tool_lines(tools):
    out = []
    for t in tools:
        f = t.get("function", {})
        args = ", ".join((f.get("parameters") or {}).get("properties", {}))
        out.append(f"- {f.get('name')}({args}): {' '.join((f.get('description') or '').split())[:120]}")
    return "\n".join(out)
