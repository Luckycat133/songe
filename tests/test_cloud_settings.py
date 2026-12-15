"""Regression tests for cloud settings transitions and agent CLI key handling."""

import json

import httpx
import pytest

from songe import cloud
from songe.cloud import agents, client, keys, ledger

KEY = "sk-or-v1-" + "0123456789abcdef0123456789abcdef"


class _FakeProvider:
    def __init__(self, *, cost=0.0004, verdicts=("yes", "no")):
        self.cost = cost
        self.verdicts = list(verdicts)
        self.answered = 0

    def __call__(self, request):
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "anthropic/claude-sonnet-5.5",
                            "context_length": 200_000,
                            "pricing": {"prompt": "0.000002", "completion": "0.00001"},
                        },
                        {
                            "id": "anthropic/claude-opus-5.5",
                            "context_length": 1_000_000,
                        },
                        {
                            "id": "custom-model",
                            "max_model_len": 32768,
                        },
                    ]
                },
            )
        body = json.loads(request.content)
        text = '{"follows": "%s"}' % self.verdicts[self.answered % len(self.verdicts)]
        self.answered += 1
        usage = {"prompt_tokens": 120, "completion_tokens": 8}
        if self.cost is not None:
            usage["cost"] = self.cost
        return httpx.Response(
            200,
            json={
                "model": body["model"],
                "choices": [{"message": {"role": "assistant", "content": text}}],
                "usage": usage,
            },
        )


def test_switching_models_or_providers_clears_stale_pricing_before_probing(store, monkeypatch):
    fake = _FakeProvider(cost=0.0004)
    monkeypatch.setattr(client, "TRANSPORT", httpx.MockTransport(fake))

    first, _ = cloud.update(
        store,
        {
            "accept_disclaimer": True,
            "provider": "openrouter",
            "model": "anthropic/claude-sonnet-5.5",
            "api_key": KEY,
            "enabled": True,
        },
    )
    assert first.pricing == {"prompt": 2e-6, "completion": 1e-5}
    assert first.context_window == 200_000

    # Switching to another model without reported pricing must not inherit the old model's pricing.
    opus, opus_probe = cloud.update(store, {"model": "anthropic/claude-opus-5.5"})
    assert opus.pricing == {}
    assert opus_probe.pricing == {}
    assert opus.context_window == 1_000_000

    # Re-enable sonnet with pricing, then switch to a custom provider without pricing or reported cost.
    cloud.update(store, {"model": "anthropic/claude-sonnet-5.5"})
    fake.cost = None
    custom, custom_probe = cloud.update(
        store,
        {
            "provider": "custom",
            "base_url": "https://api.example.com/v1",
            "model": "custom-model",
        },
    )
    assert custom.pricing == {}
    assert custom_probe.pricing == {}
    assert "cost not reported" in custom_probe.message
    summary = cloud.summary(store)
    assert summary["cost_known"] is False
    assert summary["cost_basis"] == "estimate"
    assert [row["cost_source"] for row in ledger.calls(store)[-2:]] == ["estimate", "estimate"]


def test_failed_switch_preserves_previous_pricing_and_context(store, monkeypatch):
    fake = _FakeProvider(cost=0.0004)
    monkeypatch.setattr(client, "TRANSPORT", httpx.MockTransport(fake))

    cloud.update(
        store,
        {
            "accept_disclaimer": True,
            "provider": "openrouter",
            "model": "anthropic/claude-sonnet-5.5",
            "api_key": KEY,
            "enabled": True,
        },
    )
    fake.verdicts = ["no", "no"]
    with pytest.raises(ValueError, match="Not turned on"):
        cloud.update(store, {"model": "anthropic/claude-opus-5.5"})

    saved = cloud.load(store)
    assert saved.enabled is True
    assert saved.model == "anthropic/claude-sonnet-5.5"
    assert saved.pricing == {"prompt": 2e-6, "completion": 1e-5}
    assert saved.context_window == 200_000


def _stub_claude_agent(monkeypatch):
    answers = iter(['{"follows": "yes"}', '{"follows": "no"}'])

    def fake_detect(provider, *, fresh=False, remembered=""):
        return {"found": True, "path": "/fake/claude", "version": "2.1.0 (Claude Code)"}

    def fake_chat(provider, model, messages, *, path=""):
        try:
            text = next(answers)
        except StopIteration:
            text = '{"follows": "yes"}'
        return cloud.Reply(
            text=text,
            prompt_tokens=10,
            completion_tokens=4,
            cost_usd=0.0,
            cost_source="subscription",
            model="claude-opus-5-5",
        )

    monkeypatch.setattr(agents, "detect", fake_detect)
    monkeypatch.setattr(agents, "chat", fake_chat)


def test_forget_key_keeps_enabled_agent_provider_active(store, monkeypatch):
    _stub_claude_agent(monkeypatch)
    keys.save(store.root, KEY)
    cloud.update(
        store,
        {
            "accept_disclaimer": True,
            "provider": "claude-code",
            "model": "",
            "enabled": True,
        },
    )
    saved = cloud.load(store)
    saved.key_store, saved.key_tail = "keychain", keys.masked(KEY)
    cloud.save(store, saved)

    cloud.forget_key(store)

    after = cloud.load(store)
    assert keys.load(store.root) == ("", "")
    assert after.key_store == "" and after.key_tail == ""
    assert after.enabled is True
    assert after.off_reason == ""
    assert cloud.available(store)


def test_agent_complete_and_test_do_not_load_api_key(store, monkeypatch):
    _stub_claude_agent(monkeypatch)
    cloud.update(
        store,
        {
            "accept_disclaimer": True,
            "provider": "claude-code",
            "model": "",
            "enabled": True,
        },
    )

    def fail_load(_root):
        raise AssertionError("keys.load should not be called for agent CLI providers")

    monkeypatch.setattr(keys, "load", fail_load)

    reply = cloud.complete(store, [{"role": "user", "content": "hi"}], purpose="judge")
    assert reply.text == '{"follows": "yes"}'

    # Reset two probe verdicts for cloud.test().
    probe_answers = iter(['{"follows": "yes"}', '{"follows": "no"}'])
    monkeypatch.setattr(
        agents,
        "chat",
        lambda provider, model, messages, *, path="": cloud.Reply(
            text=next(probe_answers),
            prompt_tokens=10,
            completion_tokens=4,
            cost_usd=0.0,
            cost_source="subscription",
            model="claude-opus-5-5",
        ),
    )
    result = cloud.test(store)
    assert result.ok is True
