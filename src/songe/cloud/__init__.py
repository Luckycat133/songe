"""Frontier distillation: the nightly Dream learns with a cloud model.
Optional, off by default.

When the user turns it on, the nightly Dream (and only the Dream) may ask a
cloud model they chose. The agent's own traffic never comes here: the proxy
still only talks to the local model server (config.py enforces that).

    available(store)                       -> Availability(ok, reason)
    complete(store, messages, purpose=...) -> Reply, or raises Unavailable
    probe(store, settings, key)            -> ProbeResult (one real test)
    update(store, changes)                 -> the settings, after any probe

Rules kept here, for every caller:
- It is on only after the disclaimer was accepted and a probe passed; a key
  that goes missing or is refused turns it off, with the reason kept.
- Everything sent is redacted first (redact.py), always.
- Every call is logged (ledger.py); a call that would pass the night's
  budget is refused before sending.
- Callers get Unavailable(reason) and fall back to the local model; the
  reason belongs in the Dream's record (a Dream never silently vanishes).

Settings live in Songe's store (key "cloud"), never the key itself.

Providers are an API (OpenRouter, any OpenAI-compatible endpoint: a key, a
dollar budget) or the user's own logged-in coding-agent CLI (Claude Code,
Codex; agents.py: no key, a budget in calls per night, and a plan's usage
limit stops the asking for the rest of the night). Codex reads files while
it answers, so it needs its own acceptance.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field, fields, replace
from urllib.parse import urlparse

from . import agents, catalog, keys, ledger
from .client import CloudError, Reply
from .redact import redact, redact_value

STATE_KEY = "cloud"
PROBE_TOKENS = 1024  # room for a reasoning model to think before its verdict
CHARS_PER_TOKEN = 3  # rough and on the high side, for estimates before sending
MAX_BUDGET = 1000.0
MAX_CALLS = 10000

__all__ = [
    "Availability",
    "CloudSettings",
    "ProbeResult",
    "Reply",
    "Unavailable",
    "available",
    "complete",
    "load",
    "probe",
    "summary",
    "update",
]


class Unavailable(Exception):
    """The cloud model can't be used now; `reason` says why in plain words."""

    def __init__(self, reason):
        super().__init__(f"Cloud model unavailable: {reason}")
        self.reason = reason


@dataclass
class CloudSettings:
    enabled: bool = False
    provider: str = "openrouter"
    base_url: str = ""  # custom provider only
    model: str = ""
    budget_usd: float = 1.0  # per night
    disclaimer_version: int = 0
    disclaimer_accepted_at: float = 0.0
    key_store: str = ""  # "keychain" | "file" | "environment" | ""
    key_tail: str = ""  # "…a3f9": all of the key Songe ever shows
    context_window: int = 0
    pricing: dict = field(default_factory=dict)  # USD per token, when known
    last_test: dict = field(default_factory=dict)  # {ok, message, at}
    off_reason: str = ""  # why Songe turned it off by itself
    enabled_at: float = 0.0
    budget_calls: int = 200  # per night, agent CLI providers
    disclaimer_for: str = ""  # the agent provider whose disclaimer lines were accepted
    codex_files_accepted_at: float = 0.0  # CODEX_FILE_ACCESS, accepted on its own
    agent_path: str = ""  # where the agent CLI was found when set up (a service's PATH has none)
    # {night, provider, reason}: stopped for the rest of that night (the
    # plan's usage limit, the CLI missing, two timeouts in a row).
    limited: dict = field(default_factory=dict)
    fallback_provider: str = ""  # optional secondary provider on primary failure
    fallback_base_url: str = ""
    fallback_model: str = ""

    @property
    def agent(self):
        return agents.is_agent(self.provider)

    @property
    def url(self):
        return catalog.base_url(self.provider, self.base_url)

    @property
    def provider_label(self):
        return catalog.provider_label(self.provider, self.base_url)

    def validate(self):
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled: true | false")
        if self.provider not in catalog.PROVIDERS:
            raise ValueError("provider: " + " | ".join(catalog.PROVIDERS))
        if self.provider == "custom" and self.base_url:
            url = urlparse(self.base_url)
            local = url.hostname in {"localhost", "127.0.0.1", "::1"}
            if url.scheme != "https" and not (url.scheme == "http" and local):
                raise ValueError("Custom provider: an https:// base URL is required")
            if not url.hostname:
                raise ValueError("Custom provider: base URL has no host")
        if not isinstance(self.model, str) or len(self.model) > 200:
            raise ValueError("model: a model id")
        budget = self.budget_usd
        if (
            isinstance(budget, bool)
            or not isinstance(budget, (int, float))
            or not math.isfinite(budget)
            or not 0 < budget <= MAX_BUDGET
        ):
            raise ValueError(f"Nightly budget: more than $0 and at most ${MAX_BUDGET:g}")
        calls = self.budget_calls
        if isinstance(calls, bool) or not isinstance(calls, int) or not 0 < calls <= MAX_CALLS:
            raise ValueError(f"Calls per night: a whole number from 1 to {MAX_CALLS}")
        if self.fallback_provider and self.fallback_provider not in catalog.PROVIDERS:
            raise ValueError("fallback_provider: " + " | ".join(catalog.PROVIDERS))
        if not isinstance(self.fallback_model, str) or len(self.fallback_model) > 200:
            raise ValueError("fallback_model: a model id")


def load(store) -> CloudSettings:
    saved = store.get(STATE_KEY) or {}
    known = {f.name for f in fields(CloudSettings)}
    try:
        return CloudSettings(**{k: v for k, v in saved.items() if k in known})
    except TypeError:
        return CloudSettings()


def save(store, settings: CloudSettings) -> None:
    settings.validate()
    store.set(STATE_KEY, asdict(settings))


def accepted(settings: CloudSettings) -> bool:
    """The disclaimer accepted: its current version, and for an agent CLI
    the lines about that agent's own login and plan."""
    from ..wording import CLOUD_DISCLAIMER_VERSION

    if settings.disclaimer_version < CLOUD_DISCLAIMER_VERSION:
        return False
    return not settings.agent or settings.disclaimer_for == settings.provider


def codex_ok(settings: CloudSettings) -> bool:
    """Codex's file access accepted on its own (or not Codex)."""
    return settings.provider != "codex" or settings.codex_files_accepted_at > 0


def calls_left(store, settings=None) -> int:
    """Calls an agent CLI provider may still make tonight (the probe's not counted)."""
    settings = settings or load(store)
    return settings.budget_calls - ledger.counted(store)


def limited_tonight(settings: CloudSettings) -> str:
    """Why this agent CLI is stopped for the rest of tonight, or ''."""
    limit = settings.limited or {}
    if limit.get("night") != ledger.night_key() or limit.get("provider", settings.provider) != settings.provider:
        return ""
    return limit.get("reason", "")


def _stop_tonight(store, reason):
    current = load(store)
    current.limited = {"night": ledger.night_key(), "provider": current.provider, "reason": reason}
    save(store, current)


@dataclass
class Availability:
    ok: bool
    reason: str = ""

    def __bool__(self):
        return self.ok


def _turn_off(store, reason):
    current = load(store)
    if current.enabled:
        save(store, replace(current, enabled=False, off_reason=reason))


def available(store) -> Availability:
    """Whether a Dream may call the cloud model now, and if not, why."""
    settings = load(store)
    if not settings.enabled:
        return Availability(False, settings.off_reason or "Frontier distillation is off")
    if not accepted(settings):
        return Availability(False, "the description of what is sent changed · accept it again")
    if settings.agent:
        # The agent's own login and plan: no key, calls per night.
        if not codex_ok(settings):
            return Availability(False, "Codex reads files while it answers · accept that first")
        stopped = limited_tonight(settings)
        if stopped:
            return Availability(False, stopped)
        if calls_left(store, settings) <= 0:
            return Availability(False, f"tonight's {settings.budget_calls} calls are used up")
        return Availability(True)
    if not settings.model:
        return Availability(False, "no cloud model chosen")
    key, _ = keys.load(store.root)
    if not key:
        reason = "the API key is missing · set it again with songe distill on"
        _turn_off(store, reason)
        return Availability(False, reason)
    left = remaining(store, settings)
    if left is not None and left <= 0:
        return Availability(False, f"tonight's budget of {_money(settings.budget_usd)} is used up")
    return Availability(True)


def _money(usd):
    from ..wording import money

    return money(usd)


def prices(settings):
    """(USD per token {prompt, completion}, where it comes from): the
    provider's own prices ("pricing"), else the model's list price ("list",
    catalog.LIST_PRICES), else a cautious estimate ("estimate"). Never
    empty: with no prices at all the nightly budget never bound."""
    if settings.pricing:
        return settings.pricing, "pricing"
    listed = catalog.list_price(settings.model)
    if listed:
        return listed, "list"
    return dict(catalog.ESTIMATE), "estimate"


def remaining(store, settings=None):
    """USD left tonight. A call whose cost is unknown (a ledger row from
    before every call was priced) counts at the cautious estimate."""
    settings = settings or load(store)
    tonight = ledger.spent(store)
    unknown = tonight.get("unknown_tokens") or {}
    extra = (unknown.get("prompt", 0) * catalog.ESTIMATE["prompt"]
             + unknown.get("completion", 0) * catalog.ESTIMATE["completion"])
    return settings.budget_usd - tonight["usd"] - extra


def estimate(settings, sent_chars, max_tokens):
    """Most a call could cost, before sending."""
    pricing, _ = prices(settings)
    prompt = sent_chars / CHARS_PER_TOKEN
    return prompt * pricing.get("prompt", 0.0) + max_tokens * pricing.get("completion", 0.0)


def _preview(messages):
    """The last message's text, redacted: what the Dream record shows."""
    for message in reversed(messages):
        content = message.get("content")
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        if isinstance(content, str) and content.strip():
            return " ".join(content.split())
    return ""


def _send(store, settings, key, messages, *, purpose, max_tokens, temperature, dream,
          check_budget=True):
    safe = redact_value(messages)
    sent_chars = len(json.dumps(safe, ensure_ascii=False))
    row = {
        "purpose": purpose,
        "provider": settings.provider_label,
        "model": settings.model,
        "dream": dream,
        "sent_chars": sent_chars,
        "preview": _preview(safe),
    }
    if settings.agent:
        return _send_agent(store, settings, safe, row, check_budget=check_budget)
    if check_budget:
        left = remaining(store, settings)
        cost = estimate(settings, sent_chars, max_tokens)
        if cost > left:
            reason = (
                f"tonight's budget of {_money(settings.budget_usd)} would be passed"
                f" ({_money(max(left, 0.0))} left)"
            )
            ledger.record(store, **row, sent=0, ok=0, error=f"not sent: {reason}")
            raise Unavailable(reason)
    try:
        reply = _client().chat(
            provider=settings.provider,
            provider_name=settings.provider_label,
            url=settings.url,
            key=key,
            model=settings.model,
            messages=safe,
            max_tokens=max_tokens,
            temperature=temperature,
            pricing=prices(settings)[0],
        )
    except CloudError as exc:
        ledger.record(store, **row, sent=1, ok=0, error=exc.reason, cost_usd=0.0,
                      cost_source="provider")
        raise
    if reply.cost_usd is None:
        # No usage reported either: the most the call could have cost.
        reply = replace(reply, cost_usd=estimate(settings, sent_chars, max_tokens), cost_source="estimate")
    elif reply.cost_source == "pricing":
        reply = replace(reply, cost_source=prices(settings)[1])
    ledger.record(
        store,
        **row,
        sent=1,
        ok=1,
        prompt_tokens=reply.prompt_tokens,
        completion_tokens=reply.completion_tokens,
        cost_usd=reply.cost_usd,
        cost_source=reply.cost_source,
    )
    return reply


def _send_agent(store, settings, safe, row, *, check_budget):
    if check_budget and calls_left(store, settings) <= 0:
        reason = f"tonight's {settings.budget_calls} calls are used up"
        ledger.record(store, **row, sent=0, ok=0, error=f"not sent: {reason}")
        raise Unavailable(reason)
    try:
        reply = agents.chat(settings.provider, settings.model, safe, path=settings.agent_path)
    except CloudError as exc:
        # Not installed or could not start: nothing was sent, nothing counted.
        ledger.record(store, **row, sent=int(exc.sent), ok=0, error=exc.reason, cost_usd=0.0,
                      cost_source="subscription")
        raise
    ledger.record(
        store,
        **(row | {"model": settings.model or reply.model}),
        sent=1,
        ok=1,
        prompt_tokens=reply.prompt_tokens,
        completion_tokens=reply.completion_tokens,
        cost_usd=0.0,
        cost_source="subscription",
    )
    return reply


def _client():
    from . import client

    return client


def _is_local_custom(settings: CloudSettings) -> bool:
    if settings.provider != "custom" or not settings.base_url:
        return False
    return urlparse(settings.base_url).hostname in {"localhost", "127.0.0.1", "::1"}


def _fallback_settings(settings: CloudSettings) -> CloudSettings | None:
    if not settings.fallback_provider or not settings.fallback_model:
        return None
    pricing = {"prompt": 0.0, "completion": 0.0} if settings.fallback_model.endswith(":free") else {}
    return replace(
        settings,
        provider=settings.fallback_provider,
        base_url=settings.fallback_base_url if settings.fallback_provider == "custom" else "",
        model=settings.fallback_model,
        pricing=pricing,
    )


RATE_LIMIT_DELAYS = (10, 20, 40, 60, 120)
TRANSIENT_STATUSES = frozenset({500, 502, 503, 504})
TRANSIENT_DELAYS = (5, 10, 20, 40, 60)


def _is_transient(settings: CloudSettings, exc: CloudError) -> bool:
    if exc.status == 429 or exc.status in TRANSIENT_STATUSES:
        return True
    if settings.agent:
        return False
    if exc.timeout:
        return True
    return exc.transient and _is_local_custom(settings)


def complete(store, messages, *, purpose, max_tokens=1024, temperature=0.0, dream=None) -> Reply:
    """Ask the cloud model. Redacted, budgeted and logged; raises
    Unavailable(reason) whenever the caller should use the local model."""
    if not isinstance(purpose, str) or not purpose:
        raise ValueError("purpose: what the call is for (it is logged)")
    state = available(store)
    if not state:
        raise Unavailable(state.reason)
    settings = load(store)
    key, _ = keys.load(store.root)
    max_retries = max(len(RATE_LIMIT_DELAYS), len(TRANSIENT_DELAYS))
    for attempt in range(max_retries + 1):
        try:
            return _send(store, settings, key, messages, purpose=purpose, max_tokens=max_tokens,
                         temperature=temperature, dream=dream)
        except CloudError as exc:
            if _is_transient(settings, exc):
                # Never downgrade to a weaker fallback model on transient 429,
                # 5xx, or timeout/connection errors: wait and retry the primary
                # model directly to preserve data quality.
                delays = RATE_LIMIT_DELAYS if exc.status == 429 else TRANSIENT_DELAYS
                if attempt < len(delays):
                    delay = exc.retry_after if exc.retry_after is not None else delays[attempt]
                    time.sleep(min(max(float(delay), 1.0), 180.0))
                    continue
                raise Unavailable(exc.reason) from exc
            fb = _fallback_settings(settings)
            if fb is not None:
                fb_key = None if fb.agent else keys.load_fallback(store.root)[0]
                if fb.agent or fb_key:
                    try:
                        return _send(
                            store, fb, fb_key, messages, purpose=purpose,
                            max_tokens=max_tokens, temperature=temperature, dream=dream,
                        )
                    except CloudError:
                        pass
            if exc.limit:
                # The plan's limit: no more asking tonight; tomorrow night it runs again.
                _stop_tonight(store, exc.reason)
            elif settings.agent and not exc.sent:
                # Gone since it was set up (uninstalled, moved): not something a
                # new night fixes.
                _turn_off(store, f"{exc.reason} · Frontier distillation turned off · songe distill on to fix")
            elif settings.agent and exc.timeout and ledger.timed_out_twice(store, settings.provider_label):
                # 180 s each: a Dream must not wait on it call after call.
                _stop_tonight(store, f"{settings.provider_label} timed out twice · stopped for tonight")
            elif exc.auth and not _is_local_custom(settings):
                _turn_off(store, f"{exc.reason} · Frontier distillation turned off · songe distill on to fix")
            raise Unavailable(exc.reason) from exc


# ---- the probe ----

PROBE_REQUEST = "Rename the function fetch_data to load_data in utils.py."
PROBE_GUIDE = "Don't add comments to the code."
PROBE_FOLLOWS = "def load_data(path):\n    with open(path) as f:\n        return f.read()"
PROBE_IGNORES = (
    "# Load the data from the file at path\n"
    "def load_data(path):\n    # open the file and read everything\n"
    "    with open(path) as f:\n        return f.read()"
)


@dataclass
class ProbeResult:
    ok: bool
    message: str
    context_window: int = 0
    pricing: dict = field(default_factory=dict)
    cost_usd: float | None = None
    auth: bool = False
    path: str = ""  # an agent CLI: where it was found


def probe(store, settings: CloudSettings, key: str) -> ProbeResult:
    """One real test of this provider, model and key: the key works, the
    model exists, and it answers a judge question (the gate's own prompt,
    sleep/judged.py) as a readable yes/no, right on two clear cases."""
    from ..wording import context_size

    if settings.agent:
        return _probe_agent(store, settings)
    if not key:
        return ProbeResult(False, "no API key")
    if not settings.model:
        return ProbeResult(False, "no model chosen")
    if settings.provider == "custom" and not settings.base_url:
        return ProbeResult(False, "no base URL for the custom provider")
    info = _client().model_info(
        provider=settings.provider, url=settings.url, key=key, model=settings.model
    )
    if info is not None and not info["found"]:
        return ProbeResult(False, f"{settings.provider_label} has no model {settings.model}")
    if info:
        settings = replace(settings, pricing=info["pricing"] or settings.pricing)
    answers, replies, failed = _probe_answers(store, settings, key)
    if failed is not None:
        return ProbeResult(False, failed.reason, auth=failed.auth)
    cost = 0.0
    for reply in replies:
        cost = None if cost is None or reply.cost_usd is None else cost + reply.cost_usd
    context = (info or {}).get("context_window", 0)
    pricing = settings.pricing
    if None in answers:
        return ProbeResult(False, "replies couldn't be read as a verdict", context, pricing, cost)
    if answers != [True, False]:
        return ProbeResult(
            False, "answered a clear test case wrongly · it may not judge reliably",
            context, pricing, cost,
        )
    words = ["works", context_size(context)]
    if not pricing and settings.provider != "openrouter":
        basis = prices(settings)[1]
        words.append("cost not reported · the budget counts "
                     + ("its list price" if basis == "list" else "a cautious estimate"))
    return ProbeResult(True, " · ".join(w for w in words if w), context, pricing, cost)


def _probe_answers(store, settings, key):
    """The two judge questions: (verdicts, replies, None), or (None, None,
    the CloudError)."""
    from ..sleep.judged import DOES, verdict

    answers, replies = [], []
    for answer in (PROBE_FOLLOWS, PROBE_IGNORES):
        prompt = DOES.format(request=PROBE_REQUEST, guide=PROBE_GUIDE, answer=answer)
        try:
            reply = _send(
                store, settings, key, [{"role": "user", "content": prompt}],
                purpose="test", max_tokens=PROBE_TOKENS, temperature=0.0, dream=None,
                check_budget=False,
            )
        except CloudError as exc:
            return None, None, exc
        replies.append(reply)
        answers.append(verdict(reply.text))
    return answers, replies, None


def _probe_agent(store, settings):
    """The agent CLI is installed, logged in, and answers the two judge
    questions right."""
    name = agents.label(settings.provider)
    # Nothing is run before what it means was accepted for this provider.
    if not accepted(settings):
        return ProbeResult(False, f"accept what is sent with {name} first · songe distill on, or Configure")
    if not codex_ok(settings):
        return ProbeResult(False, "Codex can read files on this machine · accept that first")
    info = agents.detect(settings.provider, fresh=True, remembered=settings.agent_path)
    if not info["found"]:
        command = catalog.AGENTS[settings.provider]["command"]
        if info["path"]:  # there, but `--version` did not run
            return ProbeResult(False, f"{name} at {info['path']} did not run: {info.get('error') or 'no answer'}")
        return ProbeResult(False, f"{name} is not installed · no `{command}` found")
    settings = replace(settings, agent_path=info["path"])
    answers, _, failed = _probe_answers(store, settings, None)
    if failed is not None:
        return ProbeResult(False, failed.reason, auth=failed.auth)
    if None in answers:
        return ProbeResult(False, "replies couldn't be read as a verdict")
    if answers != [True, False]:
        return ProbeResult(False, "answered a clear test case wrongly · it may not judge reliably")
    version = info["version"].split(" (")[0]
    return ProbeResult(True, f"works · {version or name} · your login · {settings.budget_calls} calls a night",
                       path=info["path"])


# ---- changing settings (CLI and dashboard) ----

EDITABLE = {"enabled", "provider", "base_url", "model", "budget_usd", "budget_calls", "api_key",
            "accept_disclaimer", "accept_codex_file_access",
            "fallback_provider", "fallback_base_url", "fallback_model", "fallback_api_key"}
CONNECTION = ("provider", "base_url", "model")


def update(store, changes: dict) -> tuple[CloudSettings, ProbeResult | None]:
    """Apply settings changes. Turning on (or changing the connection or key
    while on) runs the probe first and saves nothing unless it passes:
    raises ValueError with the probe's plain result."""
    from ..wording import CLOUD_DISCLAIMER_VERSION

    if not isinstance(changes, dict) or not changes or set(changes) - EDITABLE:
        raise ValueError("Cloud settings: " + ", ".join(sorted(EDITABLE)))
    current = load(store)
    candidate = replace(current)
    if "accept_disclaimer" in changes:
        version = changes["accept_disclaimer"]
        if version is not True and version != CLOUD_DISCLAIMER_VERSION:
            raise ValueError("accept_disclaimer: the current disclaimer version")
        candidate.disclaimer_version = CLOUD_DISCLAIMER_VERSION
        candidate.disclaimer_accepted_at = time.time()
    for name in ("enabled", "provider", "base_url", "model", "budget_usd", "budget_calls",
                 "fallback_provider", "fallback_base_url", "fallback_model"):
        if name in changes:
            value = changes[name]
            if name in {"provider", "base_url", "model", "fallback_provider", "fallback_base_url", "fallback_model"}:
                if not isinstance(value, str):
                    raise ValueError(f"{name}: text")
                value = value.strip()
                if name in {"base_url", "fallback_base_url"}:
                    value = value.rstrip("/")
            setattr(candidate, name, value)
    if candidate.provider == "openrouter" or candidate.agent:
        candidate.base_url = ""
    if candidate.provider != current.provider:
        # A new provider: its own nightly calls by default, and another
        # provider's stop for the night does not apply.
        candidate.limited, candidate.agent_path = {}, ""
        if candidate.agent and "budget_calls" not in changes:
            candidate.budget_calls = catalog.AGENTS[candidate.provider]["calls"]
    if "accept_disclaimer" in changes:
        # Accepted as shown for this provider (an agent's lines on its login and plan).
        candidate.disclaimer_for = candidate.provider if candidate.agent else ""
    if "accept_codex_file_access" in changes:
        accept = changes["accept_codex_file_access"]
        if not isinstance(accept, bool):
            raise ValueError("accept_codex_file_access: true | false")
        candidate.codex_files_accepted_at = time.time() if accept else 0.0
    candidate.validate()
    new_key = changes.get("api_key")
    if new_key is not None:
        if not isinstance(new_key, str) or not new_key.strip():
            raise ValueError("api_key: the key, as text")
        new_key = new_key.strip()
    connection_changed = new_key is not None or any(
        getattr(candidate, k) != getattr(current, k) for k in CONNECTION
    )
    result = None
    if candidate.enabled and (not current.enabled or connection_changed):
        if not accepted(candidate):
            raise ValueError("Accept the description of what is sent before turning this on")
        if not codex_ok(candidate):
            from ..wording import CODEX_FILE_ACCESS

            raise ValueError("Accept that Codex can read files first · " + CODEX_FILE_ACCESS)
        key = None if candidate.agent else (new_key or keys.load(store.root)[0])
        result = probe(store, candidate, key)
        candidate.last_test = {"ok": result.ok, "message": result.message, "at": time.time()}
        if not result.ok:
            # The test result is kept; the setting itself stays as it was.
            save(store, replace(current, last_test=candidate.last_test))
            raise ValueError(f"Not turned on · {result.message}")
        candidate.context_window = result.context_window
        candidate.pricing = result.pricing
        candidate.agent_path = result.path
        candidate.off_reason = ""
        if not current.enabled:
            candidate.enabled_at = time.time()
    elif connection_changed:
        # Off, or a new connection not yet tested: what was learned about the
        # old one no longer applies.
        candidate.context_window, candidate.pricing, candidate.last_test = 0, {}, {}
    if not candidate.enabled and changes.get("enabled") is False:
        candidate.off_reason = ""
    if new_key is not None:
        candidate.key_store = keys.save(store.root, new_key)
        candidate.key_tail = keys.masked(new_key)
    new_fb_key = changes.get("fallback_api_key")
    if new_fb_key is not None:
        if not isinstance(new_fb_key, str):
            raise ValueError("fallback_api_key: the key, as text")
        if new_fb_key.strip():
            keys.save_fallback(store.root, new_fb_key.strip())
        else:
            keys.delete_fallback(store.root)
    save(store, candidate)
    return candidate, result


def test(store) -> ProbeResult:
    """The Test button: probe the saved settings and keep the result."""
    settings = load(store)
    key, _ = keys.load(store.root)
    result = probe(store, settings, key)
    current = load(store)
    current.last_test = {"ok": result.ok, "message": result.message, "at": time.time()}
    if result.ok:
        current.context_window = result.context_window
        current.pricing = result.pricing or current.pricing
        current.agent_path = result.path or current.agent_path
    elif result.auth and current.enabled:
        current.enabled = False
        current.off_reason = f"{result.message} · Frontier distillation turned off"
    save(store, current)
    return result


def forget_key(store) -> None:
    keys.delete(store.root)
    current = load(store)
    current.key_store, current.key_tail = "", ""
    if current.enabled:
        current.enabled, current.off_reason = False, "the API key was removed"
    save(store, current)


def _disclaimer_version():
    from ..wording import CLOUD_DISCLAIMER_VERSION

    return CLOUD_DISCLAIMER_VERSION


def summary(store) -> dict:
    """What the dashboard and `songe status` show. Never the key."""
    import os

    settings = load(store)
    env = os.environ.get(keys.ENV, "").strip()
    tonight = ledger.spent(store)
    return {
        "enabled": settings.enabled,
        "provider": settings.provider,
        "provider_label": settings.provider_label,
        "base_url": settings.base_url,
        "model": settings.model,
        "budget_usd": settings.budget_usd,
        # An agent CLI (the user's own login): calls per night, no key.
        "kind": "agent" if settings.agent else "api",
        "budget_calls": settings.budget_calls,
        "calls_left": calls_left(store, settings) if settings.agent else None,
        "limited": limited_tonight(settings),
        "codex_files_accepted": settings.codex_files_accepted_at > 0,
        "key": {
            "set": bool(env or settings.key_tail),
            "tail": keys.masked(env) if env else settings.key_tail,
            "source": "environment" if env else settings.key_store,
        },
        "disclaimer_accepted": accepted(settings),
        # The disclaimer's current version accepted, whatever the provider.
        "disclaimer_seen": settings.disclaimer_version >= _disclaimer_version(),
        "context_window": settings.context_window,
        "cost_known": bool(settings.pricing) or settings.provider == "openrouter",
        # What the budget counts when the provider reports no cost.
        "cost_basis": "provider" if settings.provider == "openrouter" and not settings.pricing
        else prices(settings)[1],
        "last_test": settings.last_test,
        "off_reason": settings.off_reason,
        "tonight": tonight,
    }


def details(store) -> dict:
    """The setup panel: summary, disclaimer, suggested models, tonight's
    calls, and the agent CLIs found on this machine."""
    from ..wording import (
        CLOUD_DISCLAIMER_TITLE,
        CLOUD_DISCLAIMER_VERSION,
        CODEX_FILE_ACCESS,
        agent_disclaimer,
        cloud_disclaimer,
    )

    settings = load(store)
    night = ledger.latest_night(store)
    return {
        "settings": summary(store),
        # The latest night with calls: tonight's, else last night's.
        "night": night and {"night": night, **ledger.spent(store, night)},
        "calls": ledger.calls(store, night=night, limit=200) if night else [],
        "disclaimer": {
            "version": CLOUD_DISCLAIMER_VERSION,
            "title": CLOUD_DISCLAIMER_TITLE,
            "lines": cloud_disclaimer(catalog.TERMS.get(settings.provider, ""), settings.provider),
            "terms_url": catalog.TERMS.get(settings.provider, ""),
        },
        "models": [{"id": i, "label": label} for i, label in catalog.CURATED],
        "agents": [
            {"id": p, "label": agents.label(p), "calls": catalog.AGENTS[p]["calls"],
             **agents.detect(p, remembered=settings.agent_path if p == settings.provider else ""),
             # The lines this agent adds to the disclaimer, shown when it is picked.
             "lines": agent_disclaimer(p)}
            for p in catalog.AGENT_PROVIDERS
        ],
        "codex_warning": CODEX_FILE_ACCESS,
        "recommended": catalog.RECOMMENDED,
    }


__all__ += ["details", "forget_key", "redact", "test"]
