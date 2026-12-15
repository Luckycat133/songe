"""`songe distill on | off | status | test`: Frontier distillation
(`songe cloud` and `songe frontier` still work, unlisted).

With --provider claude-code or codex Songe runs that coding-agent CLI with
the user's own login (cloud/agents.py): no key, a budget in calls per night
(--budget-calls); Codex also needs --accept-codex-file-access.

`on` asks, in order: accept what is sent, the provider, the model, the key
(typed without echo, or SONGE_CLOUD_API_KEY) and the nightly budget; then
it runs the probe and turns Frontier distillation on only if the probe passes.
Every question has a flag for scripts; the key never does (flags end up in
shell history), so scripts give it through SONGE_CLOUD_API_KEY.
"""

from __future__ import annotations

import getpass
import sys
import time

from rich.text import Text

from .. import NAME
from ..terminal import console, error, facts, result, step
from . import agents, catalog, keys, ledger, load, summary, update
from . import test as run_test


def ask(prompt, default=""):
    shown = f"{prompt} [{default}] " if default else f"{prompt} "
    answer = input(shown).strip()
    return answer or default


def disclaimer(provider):
    from ..wording import CLOUD_DISCLAIMER_TITLE, cloud_disclaimer

    out = console()
    out.print(Text(CLOUD_DISCLAIMER_TITLE, style="bold"))
    for line in cloud_disclaimer(catalog.TERMS.get(provider, ""), provider):
        out.print(Text(f"  · {line}"))
    out.print()


def codex_warning():
    from ..wording import CODEX_FILE_ACCESS

    console().print(Text("Codex can read files", style="bold"))
    console().print(Text(f"  {CODEX_FILE_ACCESS}"))
    console().print()


def accept_codex(args, interactive):
    """Codex's file access, accepted on its own: True, or False to stop."""
    codex_warning()
    if args.accept_codex_file_access:
        return True
    if not interactive:
        raise ValueError("Codex can read files on this machine · accept it with --accept-codex-file-access")
    answer = input("Let Codex read files on this machine while it answers? (y/N) ")
    return answer.strip().lower() in {"y", "yes"}


def choose_provider(args, current, interactive):
    if args.provider:
        return args.provider
    if not interactive:
        return current.provider
    out = console()
    out.print(Text("Provider"))
    choices = ["openrouter", "custom"]
    out.print(Text("  1  OpenRouter · recommended, one key for many models"))
    out.print(Text("  2  Another OpenAI-compatible endpoint (base URL)"))
    for provider in catalog.AGENT_PROVIDERS:
        if agents.detect(provider)["found"]:
            choices.append(provider)
            note = " · can read files" if provider == "codex" else ""
            out.print(Text(f"  {len(choices)}  {agents.label(provider)} (your login){note}"))
    default = str(choices.index(current.provider) + 1) if current.provider in choices else "1"
    while True:
        answer = ask(f"Choose 1 to {len(choices)}", default)
        if answer.isdigit() and 1 <= int(answer) <= len(choices):
            return choices[int(answer) - 1]


def choose_base_url(args, current, provider, interactive):
    if provider != "custom":
        return ""
    if args.base_url:
        return args.base_url
    if not interactive:
        if current.base_url:
            return current.base_url
        raise ValueError("Custom provider: give its base URL · --base-url https://…/v1")
    return ask("Base URL (https://…/v1)", current.base_url)


def choose_model(args, current, provider, interactive):
    if args.model:
        return args.model
    if agents.is_agent(provider):
        # Blank: the CLI's own default model.
        default = current.model if current.provider == provider else ""
        return ask(f"Model (blank for {agents.label(provider)}'s default)", default) if interactive else default
    default = (current.model if current.provider == provider else "") or (
        catalog.RECOMMENDED if provider == "openrouter" else ""
    )
    if not interactive:
        if default:
            return default
        raise ValueError("Choose a model · --model <id>")
    out = console()
    if provider == "openrouter":
        out.print(Text("Model · a number from the list, or type any OpenRouter model id"))
        for index, (model, label) in enumerate(catalog.CURATED, 1):
            out.print(Text(f"  {index}  {model}  ", style="default").append(label, style="dim"))
    else:
        out.print(Text("Model · the id your endpoint uses"))
    while True:
        answer = ask("Model", default)
        if answer.isdigit() and provider == "openrouter":
            index = int(answer) - 1
            if 0 <= index < len(catalog.CURATED):
                return catalog.CURATED[index][0]
            continue
        if answer:
            return answer


def choose_key(store, interactive):
    """The new key to save, or None to keep the saved one."""
    env = keys.load(store.root)
    if env[1] == "environment":
        console().print(
            Text(f"Key from {keys.ENV} · saved to the keychain so the background service can use it",
                 style="dim")
        )
        return env[0]
    saved, where = keys.stored(store.root)
    if saved:
        if not interactive:
            return None
        answer = input(f"Keep the saved key {keys.masked(saved)} ({where})? (Y/n) ").strip().lower()
        if answer in {"", "y", "yes"}:
            return None
    elif not interactive:
        raise ValueError(f"No API key · set {keys.ENV} for scripts")
    while True:
        key = getpass.getpass("API key (not shown): ").strip()
        if key:
            return key


def choose_budget(args, current, interactive):
    if args.budget is not None:
        return args.budget
    if not interactive:
        return current.budget_usd
    while True:
        answer = ask("Nightly budget in USD", f"{current.budget_usd:.2f}").lstrip("$")
        try:
            return float(answer)
        except ValueError:
            continue


def choose_budget_calls(args, current, provider, interactive):
    if args.budget_calls is not None:
        return args.budget_calls
    # The agent's own default (Codex sends far more per call) unless it is the one set up.
    default = current.budget_calls if current.provider == provider else catalog.AGENTS[provider]["calls"]
    if not interactive:
        return default
    while True:
        answer = ask("Calls per night", str(default))
        if answer.isdigit():
            return int(answer)


def turn_on(args, store):
    interactive = sys.stdin.isatty()
    current = load(store)
    # The provider first: what is accepted is every line for that provider
    # (an agent CLI adds its login and plan), shown before the question.
    provider = choose_provider(args, current, interactive)
    disclaimer(provider)
    if not args.accept_disclaimer:
        if not interactive:
            raise ValueError("Accept what is sent first · --accept-disclaimer")
        name = "your endpoint" if provider == "custom" else catalog.provider_label(provider)
        answer = input(f"Send these moments to {name} during Dreams? (y/N) ")
        if answer.strip().lower() not in {"y", "yes"}:
            result("Nothing changed · Frontier distillation stays off")
            return 0
    changes = {
        "accept_disclaimer": True,
        "provider": provider,
        "model": choose_model(args, current, provider, interactive),
    }
    if agents.is_agent(provider):
        if provider == "codex":
            try:
                accepted = accept_codex(args, interactive)
            except ValueError as exc:
                error(exc, f"or choose another provider  {NAME} distill on --provider claude-code")
                return 1
            if not accepted:
                result("Nothing changed · Frontier distillation stays off")
                return 0
            changes["accept_codex_file_access"] = True
        changes["budget_calls"] = choose_budget_calls(args, current, provider, interactive)
    else:
        changes["base_url"] = choose_base_url(args, current, provider, interactive)
        key = choose_key(store, interactive)
        if key is not None:
            changes["api_key"] = key
        changes["budget_usd"] = choose_budget(args, current, interactive)
    changes["enabled"] = True
    shown = changes["model"] or catalog.provider_label(provider)
    try:
        with step(f"Testing {shown}", "Test passed"):
            settings, found = update(store, changes)
    except ValueError as exc:
        error(exc, f"try again  {NAME} distill on · details  {NAME} distill status")
        return 1
    result(f"Frontier distillation on · {settings.model or 'default model'} via {settings.provider_label} · {found.message}")
    facts([
        ("Budget", f"{settings.budget_calls} calls a night" if settings.agent else f"${settings.budget_usd:.2f} a night"),
        ("Calls", f"listed in each Dream's record · {NAME} distill status"),
        ("Stop", f"{NAME} distill off"),
    ])
    return 0


def show(store):
    from ..wording import context_size, money

    data = summary(store)
    settings = load(store)
    key = data["key"]
    tonight = data["tonight"]
    rows = [
        ("State", "on" if data["enabled"] else "off"),
    ]
    if data["off_reason"]:
        rows.append(("Turned off", data["off_reason"]))
    if settings.agent:
        rows.append(("Provider", f"{data['provider_label']} · your login"))
        rows.append(("Model", data["model"] or "the CLI's default"))
        rows.append(("Budget", f"{settings.budget_calls} calls a night"))
        rows.append(("Tonight", f"{tonight['calls_counted']} of {settings.budget_calls} calls"
                     f" · {tonight['tokens']:,} tokens on your plan"))
        if data["limited"]:
            rows.append(("Stopped", data["limited"]))
    else:
        if data["model"]:
            rows.append(("Model", f"{data['model']} via {data['provider_label']}"))
            if data["provider"] == "custom":
                rows.append(("Base URL", data["base_url"]))
        rows.append(("Key", f"{key['tail']} · {key['source']}" if key["set"] else "not set"))
        rows.append(("Budget", f"{money(data['budget_usd'])} a night"))
        spent = (("≈ " + money(tonight["usd"]) + " (estimated)") if tonight.get("estimated") else money(tonight["usd"])
                 ) if tonight["cost_known"] else "cost unknown"
        rows.append(("Tonight", f"{tonight['calls']} calls · {spent}"))
    if settings.context_window:
        rows.append(("Context", context_size(settings.context_window)))
    if data["last_test"]:
        test = data["last_test"]
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(test.get("at", 0)))
        rows.append(("Last test", f"{'passed' if test.get('ok') else 'failed'} · {test.get('message')} · {when}"))
    facts(rows)
    if settings.provider == "codex":
        console().print()
        codex_warning()
    night = ledger.latest_night(store)
    recent = ledger.calls(store, night=night, limit=20) if night else []
    if recent:
        console().print()
        console().print(Text(f"  Calls · night of {night}", style="dim"))
        for call in recent:
            when = time.strftime("%H:%M", time.localtime(call["at"]))
            state = "ok" if call["ok"] else (call["error"] or "failed")
            cost = money(call["cost_usd"]) if call["sent"] else "not sent"
            if call["sent"] and call["cost_source"] in ("list", "estimate"):
                cost = "≈ " + cost
            if call["sent"] and call["cost_source"] == "subscription":
                cost = f"{(call['prompt_tokens'] or 0) + (call['completion_tokens'] or 0):,} tokens"
            console().print(
                Text(f"  {when}  {call['purpose']:<8} {call['model']}  {call['sent_chars']} chars  {cost}  {state}")
            )
    return 0


def main(args, store):
    action = args.action or "status"
    if action == "on":
        return turn_on(args, store)
    if action == "off":
        update(store, {"enabled": False})
        if args.forget_key:
            from . import forget_key

            forget_key(store)
        result("Frontier distillation off · no more calls" + (" · key removed" if args.forget_key else ""))
        return 0
    if action == "test":
        with step("Testing the cloud model", "Test finished"):
            found = run_test(store)
        if found.ok:
            result(found.message)
            return 0
        error(found.message, f"change it  {NAME} distill on")
        return 1
    return show(store)
