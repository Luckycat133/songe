"""Ask the model already loaded on the model server one question at a time.

Answers are JSON with a fixed schema. Servers that support structured output
(response_format json_schema) are held to it; a server that refuses the field
is asked again without it, and the JSON is read from the text. Answers are
cached in the store by (model, question), so a reading stopped because the
user came back resumes without asking again.
"""

import asyncio
import hashlib
import json
import logging
import re
import time

import httpx
from jsonschema import Draft202012Validator, SchemaError, ValidationError

logger = logging.getLogger(__name__)

# Servers whose chat template takes enable_thinking per request.
TEMPLATE_SWITCH = {"vllm", "mlx", "llamacpp"}
# Reasoning tokens allowed on vLLM: more for questions meant to think
# (classify), little for the others.
THINKING_BUDGET = {True: 2048, False: 1024}
# A forced answer: the reasoning so far it is shown (its tail, where the
# conclusions are) and the room it gets for the JSON alone.
FORCE_CONTEXT = 6000
FORCE_TOKENS = 4096
# Asked of every reader question.
BRIEF = "\nKeep your reasoning short. Answer with the JSON only."
# (server url, model) that refused thinking_token_budget: not sent it again.
NO_BUDGET = set()
# (server url, model) that refused reasoning_effort (e.g. Qwen4 chat template
# rejecting OpenAI's "none" in favor of enable_thinking=False): not sent again.
NO_REASONING_EFFORT = set()
# (server url, model) -> the model's whole window in tokens, once the server
# named it in a refusal (send): no request asks for more.
WINDOW = {}
# vLLM, asked for more tokens than the model's window: "max_tokens=6000 cannot
# be greater than max_model_len=4096".
OVER_WINDOW = re.compile(r"max_model_len=(\d+)")
# vLLM names the window and the prompt's tokens when the two do not fit:
# 0.34.0, a prompt longer than the window: "This model's maximum context
# length is 4096 tokens. However, your prompt contains at least 4097 input
# tokens"; older releases also when the prompt fits but max_tokens does not:
# "This model's maximum context length is 4096 tokens and your request has 100
# input tokens (6000 > 4096 - 100)", "However, you requested 6100 tokens (100
# in the messages, 6000 in the completion)", "However, you requested 5000
# tokens in the messages".
CONTEXT = re.compile(r"maximum context length is (\d+) tokens")
PROMPT_TOKENS = re.compile(r"(\d+) input tokens|\((\d+) in the messages|requested (\d+) tokens in the messages")


def room(refusal):
    """(window, prompt tokens) a refusal names, else None."""
    window, prompt = CONTEXT.search(refusal), PROMPT_TOKENS.search(refusal)
    if not window or not prompt:
        return None
    return int(window[1]), int(next(g for g in prompt.groups() if g))


def over_window(response):
    """The prompt alone is longer than the model's window. Only then: a
    refusal for max_tokens that the prompt leaves no room for (older vLLM
    words it the same way) is not a reason to give the moment up for good."""
    if response.status_code != 400:
        return False
    named = room(response.text)
    return bool(named) and named[1] >= named[0]


class Stopped(Exception):
    """The user came back (or reading was otherwise told to stop)."""


def parse(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        return None
    try:
        value = json.loads(match[0])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


class Reader:
    def __init__(
        self,
        store,
        url,
        model,
        *,
        still_idle=None,
        think=("classify", "turn"),
        max_tokens=6000,
        timeout=600,
        client=None,
        server="",
    ):
        self.store, self.url, self.model = store, url.rstrip("/"), model
        # Per-request reasoning controls, probed per server with reasoning
        # models (research/scripts/memory/probe_reasoning.py):
        # - vLLM, mlx-lm and llama.cpp pass chat_template_kwargs.enable_thinking
        #   to the chat template (mlx-lm, Granite 4.2 3B: 274 -> 44 tokens;
        #   llama.cpp, Qwen3 0.6B: 332 -> 43), so questions not meant to
        #   think get none;
        # - only vLLM caps reasoning with thinking_token_budget;
        # - reasoning_effort "none" (sent to every server) also stops
        #   llama.cpp's; on Ollama it empties the reasoning field, but Qwen3
        #   4B then rambled in the answer until the limit;
        # - LM Studio ignored every field tried (identical output).
        # Where nothing bounds it, a cut-off answer is forced (ask).
        self.server = server
        self.template_switch = server in TEMPLATE_SWITCH
        self.still_idle = still_idle
        # Which questions the model thinks about first: slower, steadier.
        # Measured on the answer key: thinking helps classify only. The turn
        # question (prompts.TURN) needs it too: see there.
        self.think = set(think)
        self.max_tokens = max_tokens
        self.client = client or httpx.AsyncClient(timeout=timeout, trust_env=False)
        self.calls = self.cached = 0
        self.forced = self.cut_off = self.tokens_out = 0
        self.seconds = 0.0
        # Live (mlx_lm.server 0.32.2): accepts response_format with HTTP 200
        # while ignoring the schema, so start mlx in plain mode directly.
        self.structured = server != "mlx"
        self._off_schema = 0
        # vLLM takes thinking_token_budget only when it was started with a
        # reasoning parser (see send); a server that refused it is remembered.
        self.budget = (self.url, self.model) not in NO_BUDGET
        self.reasoning_effort = (self.url, self.model) not in NO_REASONING_EFFORT

    def log_stats(self, stage):
        """What a stage cost so far (cumulative), for comparing models and
        settings. Logged after reading and after practice: one reader serves
        both, and a Dream's practice can take hours (live: no stats while it
        ran)."""
        if self.calls == getattr(self, "_logged_calls", 0):
            return
        self._logged_calls = self.calls
        logger.info(
            "reader_stats stage=%s calls=%s cached=%s seconds=%.0f tokens_out=%s per_call=%s cut_off=%s forced=%s",
            stage, self.calls, self.cached, self.seconds, self.tokens_out,
            self.tokens_out // max(1, self.calls), self.cut_off, self.forced,
        )

    async def close(self):
        self.log_stats("close")  # only what came after the last stage line
        await self.client.aclose()

    def key(self, prompt, schema, name, temperature=0):
        # Verified serving revision may namespace cache without changing wire model.
        parts = [getattr(self, "cache_identity", self.model), name in self.think, prompt, schema]
        # Verified Splash routes inherit the family's official sampling for
        # ordinary reader questions. Do not reuse the old greedy answers.
        if getattr(self, "inherit_sampling_defaults", False) is True:
            parts.append("splash-reader-inherit-sampling-defaults-v1")
        # A sampled answer (practice scenes) is cached by its temperature too.
        parts += [temperature] if temperature else []
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    async def ask(self, prompt, schema, name, *, temperature=0, max_tokens=None):
        key = self.key(prompt, schema, name, temperature)
        cached = await asyncio.to_thread(cache_get, self.store, key)
        if cached is not None:
            self.cached += 1
            return cached
        if self.still_idle is not None and not self.still_idle():
            raise Stopped()
        think = name in self.think
        body = {
            "model": self.model,
            # Reasoning models think even when asked not to (Inkling); a
            # short reasoning is asked for in words too.
            "messages": [{"role": "user", "content": prompt + BRIEF}],
            "temperature": temperature,
            "max_tokens": (max_tokens or self.max_tokens) * (3 if think else 1),
            "stream": False,
        }
        if getattr(self, "inherit_sampling_defaults", False) is True and temperature == 0:
            # Zero is Reader's internal default, not a daily chat override.
            # Leave it out so Splash uses its verified family's defaults;
            # explicit sampled practice (for example 0.8) stays unchanged.
            body.pop("temperature")
        if hasattr(self, "native_adapter"):
            adapter = self.native_adapter
            if adapter is not None and not isinstance(adapter, str):
                raise ValueError("Native Reader adapter must be a path or null")
            body["adapters"] = adapter
        if not think:
            body["reasoning_effort"] = "none"
        if self.template_switch:
            body["chat_template_kwargs"] = {"enable_thinking": think}
            # vLLM's hard cap on reasoning tokens, after which the model still
            # writes its answer (probed live on Inkling-2-Mini: 1,024 halved
            # the generated tokens and the time, JSON complete). Effort "none"
            # alone did not bound reasoning on long prompts (~8,100 tokens).
            if self.server == "vllm" and self.budget:
                body["thinking_token_budget"] = THINKING_BUDGET[think]
        started = time.monotonic()
        # max_tokens caps the reasoning and the answer together: a model that
        # reasons too long (Inkling reasons even when asked not to) stops
        # before or inside its JSON. Then the answer is forced: one short
        # follow-up with the reasoning so far, reasoning off, small room, so
        # only the reasoning was cut and nothing is thought through twice.
        # Forced and still unreadable, the moment is given up (remembered, so
        # the next read does not pay for it again).
        answer, finish, used, thought = await self.post(body, prompt + BRIEF, schema, name)
        self.tokens_out += used
        if finish == "window":
            # The question alone is longer than the model's window: no answer
            # can come, now or on a later read. Live (Phi-3-mini-4k, window
            # 4,096): one such session stopped all reading for 3 users of 20.
            answer = {"error": "the question is longer than the model's window", "gave_up": True}
            logger.warning("reader_gave_up %s: the question is longer than the model's window", name)
        elif "error" in answer and finish == "length":
            self.cut_off += 1
            self.forced += 1
            forced_prompt = (
                prompt
                + "\n\nYour reasoning so far (it was cut off):\n"
                + (thought or "(none)")[-FORCE_CONTEXT:]
                + "\n\nStop reasoning now. Answer with the JSON only."
            )
            forced = body | {
                "messages": [{"role": "user", "content": forced_prompt}],
                "max_tokens": min(body["max_tokens"], FORCE_TOKENS),
                "reasoning_effort": "none",
            }
            if self.template_switch:
                forced["chat_template_kwargs"] = {"enable_thinking": False}
            answer, finish, used, _ = await self.post(forced, forced_prompt, schema, name)
            self.tokens_out += used
            if "error" in answer:
                answer = {"error": f"cut off, then no answer when forced ({finish})", "gave_up": True}
                logger.warning("reader_gave_up %s: cut off, forced answer unreadable", name)
        self.calls += 1
        self.seconds += time.monotonic() - started
        if "error" in answer and not answer.get("gave_up"):
            # Not cached: a later read asks again (a cached failure would be
            # reused for good). A moment given up on is cached: asking the
            # same question again runs out of room again.
            self.errors = getattr(self, "errors", 0) + 1
        else:
            await asyncio.to_thread(cache_put, self.store, key, name, answer)
        return answer


    async def reply(self, messages, *, max_tokens, temperature=0, think=None, tools=None):
        """The served model's own next message in a conversation, asked the
        way its users ask: no schema and none of the reasoning switches the
        reader's questions set. think=False sets those switches, for a server
        whose reasoning left no room for the reply. tools: the agent's tools,
        for a scene where its next action can be a call. Not cached.
        {"content", "tool_calls", "finished", "reasoned"}; a call as
        {"name", "arguments"}."""
        if self.still_idle is not None and not self.still_idle():
            raise Stopped()
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if tools:
            body["tools"] = tools
        if think is False:
            body["reasoning_effort"] = "none"
            if self.template_switch:
                body["chat_template_kwargs"] = {"enable_thinking": False}
        started = time.monotonic()
        response = await self.send(body)
        response.raise_for_status()
        choice = (response.json().get("choices") or [{}])[0]
        message = choice.get("message") or {}
        self.calls += 1
        self.seconds += time.monotonic() - started
        self.tokens_out += usage(response)
        content = message.get("content")
        content = content if isinstance(content, str) else ""
        calls = [
            {"name": (c.get("function") or {}).get("name"), "arguments": (c.get("function") or {}).get("arguments")}
            for c in message.get("tool_calls") or []
            if isinstance(c, dict)
        ]
        return {
            "content": content,
            "tool_calls": calls,
            # A turn that ends on a tool call is finished too.
            "finished": choice.get("finish_reason") in ("stop", "tool_calls"),
            # Reasoning in its own field (servers name it either way) or
            # left in the text.
            "reasoned": "<think>" in content
            or any(
                isinstance(message.get(k), str) and message[k].strip()
                for k in ("reasoning_content", "reasoning")
            ),
        }

    async def send(self, payload):
        """One request to the model server. A request vLLM refuses for
        something this server or model does not take is asked again in a form
        it takes, and that is remembered for this server and model:
        - thinking_token_budget, on a server started without a reasoning
          parser (400, "thinking_token_budget is set but reasoning_config is
          not configured"). Live (vLLM 0.34.0 with its defaults,
          Mistral-7B-Instruct-v0.2): every reader question was refused, the
          first refusal was taken for "no structured output", the plain
          question was refused as well, and no session was ever read.
        - more tokens than the model's whole window (400, "max_tokens=6000
          cannot be greater than max_model_len=4096"). Live (same server,
          Phi-3-mini-4k, window 4,096): the same end. Up to the window the
          server takes any number and gives what the prompt leaves.
        A model with a small window and no reasoning parser is refused for
        both, one after the other: three requests at most.
        Older vLLM refuses max_tokens beyond what the prompt leaves ("your
        request has 100 input tokens (6000 > 4096 - 100)"): that request is
        asked again for what is left (for this prompt only)."""
        for _ in range(3):
            payload = self.fitted(payload)
            response = await self.client.post(self.url + "/chat/completions", json=payload)
            if response.status_code == 400:
                payload = self.learn(payload, response.text)
            elif (
                response.status_code == 500
                and "reasoning_effort" in payload
                and self._refused_reasoning_effort(response.text)
            ):
                payload = self.learn(payload, response.text)
            else:
                break
            if payload is None:
                break
        return response

    @staticmethod
    def _refused_reasoning_effort(refusal):
        lowered = (refusal or "").lower()
        return "reasoning_effort" in lowered or "reasoning effort" in lowered

    def fitted(self, payload):
        """The request without what this server and model refused before."""
        if not self.budget and "thinking_token_budget" in payload:
            payload = {k: v for k, v in payload.items() if k != "thinking_token_budget"}
        if not self.reasoning_effort and "reasoning_effort" in payload:
            payload = {k: v for k, v in payload.items() if k != "reasoning_effort"}
        window = WINDOW.get((self.url, self.model))
        if window and payload.get("max_tokens", 0) > window:
            payload = payload | {"max_tokens": window}
        return payload

    def learn(self, payload, refusal):
        """The request to ask again when a refusal named something to leave
        out or to lower, else None."""
        if "thinking_token_budget" in payload and "thinking_token_budget" in refusal:
            self.budget = False
            NO_BUDGET.add((self.url, self.model))
            logger.info("reader_no_thinking_budget the model server refused thinking_token_budget; asking without it")
            return payload
        if "reasoning_effort" in payload and self._refused_reasoning_effort(refusal):
            self.reasoning_effort = False
            NO_REASONING_EFFORT.add((self.url, self.model))
            logger.info("reader_no_reasoning_effort the model server refused reasoning_effort; asking without it")
            return payload
        window = OVER_WINDOW.search(refusal)
        if window and 0 < int(window.group(1)) < payload.get("max_tokens", 0):
            WINDOW[(self.url, self.model)] = int(window.group(1))
            logger.info("reader_window the model's window is %s tokens; asking for no more", window.group(1))
            return payload
        named = room(refusal)
        if named and 0 < named[0] - named[1] < payload.get("max_tokens", 0):
            return payload | {"max_tokens": named[0] - named[1]}
        return None

    async def post(self, body, prompt, schema, name):
        """One question: (answer, finish reason, generated tokens, reasoning
        text). Structured output when the
        server takes it, else asked plainly with the schema in the prompt.
        A prompt longer than the model's window comes back as an error with
        the finish reason "window"."""
        used = 0
        if self.structured:
            response = await self.send(
                body
                | {
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": name, "strict": True, "schema": schema},
                    }
                }
            )
            if over_window(response):
                return {"error": "longer than the model's window"}, "window", 0, ""
            unsupported = 400 <= response.status_code < 500
            if response.status_code == 500 and hasattr(self, "native_adapter"):
                # MLX-VLM reports this known preflight incompatibility as 500,
                # before it enqueues generation. Other 5xx remain real errors.
                message = "Structured response_format is not supported with speculative decoding."
                try:
                    payload = response.json()
                except ValueError:
                    payload = None
                detail = payload.get("detail") if isinstance(payload, dict) else None
                unsupported = isinstance(detail, str) and detail in {
                    message, "Generation failed: " + message,
                    "An unexpected error occurred: " + message,
                }
            if unsupported:
                # Existing Songe fallback: keep the schema in the prompt.
                self.structured = False
                logger.info(
                    "reader_no_structured server=%s refused structured output (%s); asking with the schema in the prompt",
                    self.server or "unknown",
                    response.status_code,
                )
            else:
                response.raise_for_status()
                answer, finish, used, thought = (
                    read(response, schema),
                    finish_reason(response),
                    usage(response),
                    reasoning_of(response),
                )
                if finish == "length":
                    return answer, finish, used, thought
                if matches_schema(answer, schema):
                    self._off_schema = 0
                    return answer, finish, used, thought
                # Retry this single question with the schema in the prompt. Only
                # switch off structured mode for the rest of the run once two
                # consecutive 200 answers violate the schema (so one transient
                # miss on an enforcing server like vLLM/llama.cpp does not turn
                # structured output off).
                self._off_schema += 1
                if self._off_schema >= 2:
                    self.structured = False
                    logger.info(
                        "reader_no_structured server=%s answered 200 off-schema %s times in a row; asking with the schema in the prompt",
                        self.server or "unknown",
                        self._off_schema,
                    )
        response = await self.send(
            body
            | {
                "messages": [
                    {
                        "role": "user",
                        "content": prompt + "\nThe JSON must match this schema: " + json.dumps(schema),
                    }
                ]
            }
        )
        if over_window(response):
            return {"error": "longer than the model's window"}, "window", used, ""
        response.raise_for_status()
        return read(response, schema), finish_reason(response), used + usage(response), reasoning_of(response)


def matches_schema(answer, schema):
    """Whether a structured-output response parsed cleanly and conforms to schema."""
    if not isinstance(answer, dict) or "error" in answer:
        return False
    try:
        Draft202012Validator(schema).validate(answer)
    except (ValidationError, SchemaError):
        return False
    return True


def reasoning_of(response):
    """The reasoning an answer carried: the reasoning field, or <think> text
    in the content (servers differ)."""
    try:
        message = ((response.json().get("choices") or [{}])[0]).get("message") or {}
    except ValueError:
        return ""
    for field in ("reasoning_content", "reasoning"):
        if isinstance(message.get(field), str) and message[field].strip():
            return message[field]
    content = message.get("content") or ""
    match = re.search(r"<think>(.*?)(</think>|$)", content, re.S)
    return match[1] if match else content


def usage(response):
    """Generated tokens of an answer (0 when the server does not say)."""
    try:
        return int(((response.json().get("usage") or {}).get("completion_tokens")) or 0)
    except (ValueError, TypeError):
        return 0


def finish_reason(response):
    try:
        return ((response.json().get("choices") or [{}])[0]).get("finish_reason")
    except ValueError:
        return None


def only_list(schema):
    """The name of the list a schema asks for, when that list is all it
    requires (classify's parts, review's signals), else None."""
    required = (schema or {}).get("required") or []
    if len(required) == 1 and ((schema.get("properties") or {}).get(required[0]) or {}).get("type") == "array":
        return required[0]
    return None


def read(response, schema=None):
    choice = (response.json().get("choices") or [{}])[0]
    message = choice.get("message") or {}
    # A bare list is read as the object holding it when that list is all the
    # schema requires. Live (mlx-lm, Qwen3-4B-Instruct-2507): mlx-lm takes
    # response_format but does not hold the model to it, so the prompt did
    # not spell the format out, and the model answered classify with the bare
    # list its examples show; 39 of 39 sessions were unreadable.
    name = only_list(schema)
    # The answer, else the reasoning channel (live: LM Studio with Granite
    # MLX ignored "reasoning off" and put the structured JSON there, content
    # empty; every reading answer failed).
    for text in (message.get("content"), message.get("reasoning_content"), message.get("reasoning")):
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            value = json.loads(text)
        except ValueError:
            value = parse(text)
        if isinstance(value, list) and name:
            value = {name: value}
        if isinstance(value, dict):
            return value
    return {"error": f"no JSON (finish: {choice.get('finish_reason')})"}


def _parse_cloud_json(text, schema=None):
    """Parse JSON from a frontier cloud model's reply (plain or fenced)."""
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    name = only_list(schema)
    try:
        value = json.loads(cleaned)
    except ValueError:
        value = parse(cleaned)
    if isinstance(value, list) and name:
        value = {name: value}
    return value if isinstance(value, dict) else None


class CloudReader:
    """Ask the configured frontier cloud model (songe.cloud) to read sessions.

    Zero local GPU usage: only implements the structured JSON `ask()` contract
    used by `reading.read()` (extract/retire/fold), sharing `reading_cache`
    across all local learners by cloud provider + model identity.
    """

    def __init__(self, store, *, still_idle=None, max_tokens=4096):
        from .. import cloud

        self.store = store
        self.still_idle = still_idle
        self.max_tokens = max_tokens
        settings = cloud.load(store)
        self.model = settings.model
        self.cache_identity = f"cloud:{settings.provider}:{settings.model}"
        self.calls = self.cached = 0
        self.forced = self.cut_off = self.tokens_out = 0
        self.errors = 0
        self.seconds = 0.0
        self.unavailable = ""
        self.failed_sessions = []

    def log_stats(self, stage):
        if self.calls == getattr(self, "_logged_calls", 0):
            return
        self._logged_calls = self.calls
        logger.info(
            "cloud_reader_stats stage=%s model=%s calls=%s cached=%s seconds=%.0f tokens_out=%s errors=%s",
            stage, self.model, self.calls, self.cached, self.seconds, self.tokens_out, self.errors,
        )

    async def close(self):
        self.log_stats("close")

    def key(self, prompt, schema, name, temperature=0):
        parts = [self.cache_identity, name, prompt, schema]
        parts += [temperature] if temperature else []
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    async def ask(self, prompt, schema, name, *, temperature=0, max_tokens=None):
        from .. import cloud

        key = self.key(prompt, schema, name, temperature)
        cached = await asyncio.to_thread(cache_get, self.store, key)
        if cached is not None:
            self.cached += 1
            return cached
        if self.still_idle is not None and not self.still_idle():
            raise Stopped()
        budget = max(max_tokens or self.max_tokens, 2048)
        schema_json = json.dumps(schema)
        user_prompt = (
            prompt
            + BRIEF
            + "\nThe JSON must match this schema: "
            + schema_json
        )
        started = time.monotonic()
        answer = None
        for attempt in range(2):
            if attempt > 0 and self.still_idle is not None and not self.still_idle():
                raise Stopped()
            messages = [{"role": "user", "content": user_prompt}]
            try:
                reply = await asyncio.to_thread(
                    cloud.complete,
                    self.store,
                    messages,
                    purpose=f"read_{name}",
                    max_tokens=budget,
                    temperature=temperature,
                )
            except cloud.Unavailable as exc:
                self.unavailable = exc.reason
                logger.warning("cloud_reader_unavailable %s: %s", name, exc.reason)
                raise Stopped() from exc
            self.calls += 1
            self.tokens_out += int(reply.completion_tokens or 0)
            parsed = _parse_cloud_json(reply.text, schema)
            if matches_schema(parsed, schema):
                answer = parsed
                break
            user_prompt = (
                prompt
                + "\n\nYour previous reply did not match the required JSON schema. "
                + "Return ONLY one valid JSON object matching this schema:\n"
                + schema_json
            )
            answer = parsed if isinstance(parsed, dict) else None
        self.seconds += time.monotonic() - started
        if not matches_schema(answer, schema):
            self.errors += 1
            return {"error": "unreadable cloud JSON"}
        await asyncio.to_thread(cache_put, self.store, key, name, answer)
        return answer


def cache_get(store, key):
    with store.connect() as db:
        row = db.execute("SELECT answer FROM reading_cache WHERE key=?", (key,)).fetchone()
    answer = json.loads(row[0]) if row else None
    # Failures cached by older versions are asked again; a moment given up
    # on (cut off twice) is not.
    if isinstance(answer, dict) and "error" in answer and not answer.get("gave_up"):
        return None
    return answer


def cache_put(store, key, name, answer):
    with store.connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO reading_cache VALUES (?,?,?,?)",
            (key, name, json.dumps(answer, ensure_ascii=False), time.time()),
        )
