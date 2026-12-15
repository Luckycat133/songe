"""OpenAI-compatible chat completions against the chosen cloud provider.

Only songe.cloud calls this, and only with messages already redacted.
Errors come back as CloudError with a plain reason; `auth` marks a refused
key (the caller turns cloud learning off rather than keep a broken key on).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import httpx

TIMEOUT = httpx.Timeout(120, connect=10)
# Tests replace this with an httpx.MockTransport; nothing here may reach a
# real provider from the test suite.
TRANSPORT = None


class CloudError(Exception):
    def __init__(self, reason, *, auth=False, status=None, limit=False):
        super().__init__(reason)
        self.reason = reason
        self.auth = auth
        self.status = status
        self.limit = limit  # a plan's usage limit (agent CLIs): stop for the night
        self.sent = True  # False: it failed before anything left the machine
        self.timeout = False


@dataclass
class Reply:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    cost_usd: float | None
    cost_source: str  # "provider" | "pricing" | "list" | "estimate" | "subscription" | "unknown"
    model: str = ""
    raw_usage: dict = field(default_factory=dict)


def http():
    return httpx.Client(timeout=TIMEOUT, transport=TRANSPORT, follow_redirects=False)


def _headers(provider, key):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if provider == "openrouter":
        # Names the app in the user's OpenRouter activity; carries no user data.
        headers["X-Title"] = "Songe"
    return headers


def _reason(response, provider_name, model):
    try:
        body = response.json()
        detail = body.get("error", {})
        detail = detail.get("message") if isinstance(detail, dict) else str(detail)
    except (ValueError, AttributeError):
        detail = ""
    detail = " ".join(str(detail or "").split())[:160]
    code = response.status_code
    if code in (401, 403):
        return CloudError(f"{provider_name} refused the API key ({code})", auth=True, status=code)
    if code == 402:
        return CloudError(f"the {provider_name} account is out of credit", status=code)
    if code == 404:
        return CloudError(f"{provider_name} has no model {model}", status=code)
    if code == 429:
        return CloudError(f"{provider_name} is rate limiting requests", status=code)
    if code >= 500:
        return CloudError(f"{provider_name} had an error ({code})", status=code)
    return CloudError(
        f"{provider_name} answered {code}" + (f": {detail}" if detail else ""), status=code
    )


def _text(message):
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, list):
        return "".join(
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and isinstance(p.get("text"), str)
        )
    return content if isinstance(content, str) else ""


def _number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
    else:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
    return parsed if math.isfinite(parsed) else None


def _nonnegative(value):
    parsed = _number(value)
    return parsed if parsed is not None and parsed >= 0 else None


def _tokens(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def adjusted(body, response):
    """Change the request in place for a model that refused one of its fields,
    and say whether to ask again. Live, OpenAI's GPT-6 models: "'max_tokens'
    is not supported with this model. Use 'max_completion_tokens' instead",
    and "'temperature' does not support 0 with this model"."""
    if response.status_code != 400:
        return False
    try:
        param = ((response.json().get("error") or {}).get("param")) or ""
    except (ValueError, AttributeError):
        return False
    if param == "max_tokens" and "max_tokens" in body:
        body["max_completion_tokens"] = body.pop("max_tokens")
        return True
    if param == "temperature" and "temperature" in body:
        del body["temperature"]
        return True
    return False


def chat(*, provider, provider_name, url, key, model, messages, max_tokens,
         temperature=0.0, pricing=None):
    """One completion. Messages must already be redacted."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if provider == "openrouter":
        body["usage"] = {"include": True}  # OpenRouter reports the call's cost
    try:
        with http() as client:
            for _ in range(3):
                response = client.post(
                    url.rstrip("/") + "/chat/completions", json=body, headers=_headers(provider, key)
                )
                if not adjusted(body, response):
                    break
    except httpx.TimeoutException as exc:
        raise CloudError(f"{provider_name} did not answer in time") from exc
    except httpx.HTTPError as exc:
        raise CloudError(f"can't reach {provider_name} (offline?)") from exc
    if not response.is_success:
        raise _reason(response, provider_name, model)
    try:
        data = response.json()
    except ValueError as exc:
        raise CloudError(f"{provider_name} sent a reply Songe couldn't read") from exc
    if not isinstance(data, dict):
        raise CloudError(f"{provider_name} sent a reply Songe couldn't read")
    error = data.get("error")
    if isinstance(error, dict):
        detail = " ".join(str(error.get("message") or "error").split()) or "error"
        raise CloudError(f"{provider_name}: {detail}"[:200])
    if isinstance(error, str) and error.strip():
        detail = " ".join(error.split())
        raise CloudError(f"{provider_name}: {detail}"[:200])
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise CloudError(f"{provider_name} sent a reply Songe couldn't read")
    choice = choices[0]
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    prompt = _tokens(usage.get("prompt_tokens"))
    completion = _tokens(usage.get("completion_tokens"))
    cost, source = _nonnegative(usage.get("cost")), "provider"
    if cost is None and isinstance(pricing, dict) and prompt is not None and completion is not None:
        prompt_price = _nonnegative(pricing.get("prompt", 0.0))
        completion_price = _nonnegative(pricing.get("completion", 0.0))
        if prompt_price is not None and completion_price is not None:
            cost = prompt * prompt_price + completion * completion_price
            source = "pricing"
    if cost is None:
        source = "unknown"
    response_model = data.get("model")
    return Reply(
        text=_text(choice.get("message")),
        prompt_tokens=prompt,
        completion_tokens=completion,
        cost_usd=cost,
        cost_source=source,
        model=response_model if isinstance(response_model, str) and response_model else model,
        raw_usage=usage,
    )


def model_info(*, provider, url, key, model):
    """{found, context_window, pricing} from the provider's model list, or
    None when the list could not be read (not every endpoint has one).
    OpenRouter's list is public: no key is sent for it."""
    try:
        with http() as client:
            response = client.get(
                url.rstrip("/") + "/models",
                headers=_headers(provider, None if provider == "openrouter" else key),
            )
        if not response.is_success:
            return None
        listed = response.json().get("data")
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    if not isinstance(listed, list):
        return None
    entry = next((m for m in listed if isinstance(m, dict) and m.get("id") == model), None)
    if entry is None:
        return {"found": False, "context_window": 0, "pricing": {}}
    top_provider = entry.get("top_provider")
    top_context = top_provider.get("context_length") if isinstance(top_provider, dict) else None
    context = 0
    for candidate in (
        entry.get("context_length"),
        entry.get("context_window"),
        entry.get("max_model_len"),
        top_context,
    ):
        parsed = _number(candidate)
        if parsed is not None and parsed > 0:
            context = int(parsed)
            break
    price = entry.get("pricing")
    pricing = {}
    if isinstance(price, dict):
        prompt_price = _nonnegative(price.get("prompt"))
        completion_price = _nonnegative(price.get("completion"))
        if prompt_price is not None and completion_price is not None:
            pricing = {"prompt": prompt_price, "completion": completion_price}
    return {"found": True, "context_window": context, "pricing": pricing}
