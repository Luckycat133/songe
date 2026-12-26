from __future__ import annotations

import json
import threading

import pytest

from songe import cloud
from songe.cloud import CloudSettings, Unavailable, ledger
from songe.cloud.client import Reply
from songe.log import Store


def test_concurrent_send_respects_budget_usd(tmp_path, monkeypatch):
    store = Store(tmp_path)
    messages = [{"role": "user", "content": "hi"}]
    probe = CloudSettings(
        enabled=True,
        provider="openrouter",
        model="test/model",
        pricing={"prompt": 0.0001, "completion": 0.0001},
    )
    est = cloud.estimate(probe, len(json.dumps(messages)), 5)
    settings = CloudSettings(
        enabled=True,
        provider="openrouter",
        model="test/model",
        budget_usd=est * 1.5,
        pricing={"prompt": 0.0001, "completion": 0.0001},
    )
    entered = threading.Event()
    release = threading.Event()
    call_count = 0
    lock = threading.Lock()

    def fake_chat(**kwargs):
        nonlocal call_count
        with lock:
            call_count += 1
        entered.set()
        release.wait(timeout=5)
        return Reply(
            text="ok",
            model="test/model",
            prompt_tokens=1,
            completion_tokens=1,
            cost_usd=est,
            cost_source="provider",
        )

    monkeypatch.setattr(cloud.client, "chat", fake_chat)

    results = []
    errors = []

    def worker1():
        results.append(
            cloud._send(
                store,
                settings,
                "secret",
                messages,
                purpose="distill",
                max_tokens=5,
                temperature=0.0,
                dream="d1",
            )
        )

    def worker2():
        try:
            results.append(
                cloud._send(
                    store,
                    settings,
                    "secret",
                    messages,
                    purpose="distill",
                    max_tokens=5,
                    temperature=0.0,
                    dream="d1",
                )
            )
        except Unavailable as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker1)
    t1.start()
    assert entered.wait(timeout=5)
    t2 = threading.Thread(target=worker2)
    t2.start()
    t2.join(timeout=5)
    release.set()
    t1.join(timeout=5)

    assert call_count == 1
    assert len(results) == 1
    assert len(errors) == 1
    assert "budget" in errors[0].reason
    assert ledger.spent(store)["calls"] == 1


def test_concurrent_send_agent_respects_budget_calls(tmp_path, monkeypatch):
    store = Store(tmp_path)
    agent_provider = next(iter(cloud.catalog.AGENTS))
    settings = CloudSettings(
        enabled=True,
        provider=agent_provider,
        model="test-agent-model",
        budget_calls=1,
    )
    entered = threading.Event()
    release = threading.Event()
    call_count = 0
    lock = threading.Lock()

    def fake_agent_chat(provider, model, messages, path=""):
        nonlocal call_count
        with lock:
            call_count += 1
        entered.set()
        release.wait(timeout=5)
        return Reply(
            text="ok",
            model=model or "test-agent-model",
            prompt_tokens=1,
            completion_tokens=1,
            cost_usd=0.0,
            cost_source="subscription",
        )

    monkeypatch.setattr(cloud.agents, "chat", fake_agent_chat)

    results = []
    errors = []

    def worker1():
        results.append(
            cloud._send(
                store,
                settings,
                None,
                [{"role": "user", "content": "hi"}],
                purpose="distill",
                max_tokens=5,
                temperature=0.0,
                dream="d1",
            )
        )

    def worker2():
        try:
            results.append(
                cloud._send(
                    store,
                    settings,
                    None,
                    [{"role": "user", "content": "hi"}],
                    purpose="distill",
                    max_tokens=5,
                    temperature=0.0,
                    dream="d1",
                )
            )
        except Unavailable as exc:
            errors.append(exc)

    t1 = threading.Thread(target=worker1)
    t1.start()
    assert entered.wait(timeout=5)
    t2 = threading.Thread(target=worker2)
    t2.start()
    t2.join(timeout=5)
    release.set()
    t1.join(timeout=5)

    assert call_count == 1
    assert len(results) == 1
    assert len(errors) == 1
    assert "1 calls are used up" in errors[0].reason
    assert ledger.spent(store)["calls"] == 1


def test_unexpected_exception_releases_reserved_cost(tmp_path, monkeypatch):
    store = Store(tmp_path)
    messages = [{"role": "user", "content": "hi"}]
    probe = CloudSettings(
        enabled=True,
        provider="openrouter",
        model="test/model",
        pricing={"prompt": 0.0001, "completion": 0.0001},
    )
    est = cloud.estimate(probe, len(json.dumps(messages)), 5)
    settings = CloudSettings(
        enabled=True,
        provider="openrouter",
        model="test/model",
        budget_usd=est * 2.0,
        pricing={"prompt": 0.0001, "completion": 0.0001},
    )

    def boom(**kwargs):
        raise RuntimeError("cancelled")

    monkeypatch.setattr(cloud.client, "chat", boom)

    with pytest.raises(RuntimeError, match="cancelled"):
        cloud._send(
            store,
            settings,
            "secret",
            messages,
            purpose="distill",
            max_tokens=5,
            temperature=0.0,
            dream="d1",
        )

    spent = ledger.spent(store)
    assert spent["calls"] == 0
    assert spent["usd"] == 0.0


def test_forget_clears_preview_and_error_preserves_accounting(tmp_path):
    store = Store(tmp_path)
    ledger.record(
        store,
        purpose="distill",
        provider="openrouter",
        model="test/model",
        sent=1,
        ok=0,
        error="400 Bad Request: echoed prompt secret",
        sent_chars=42,
        preview="redacted preview",
        prompt_tokens=10,
        completion_tokens=0,
        cost_usd=0.25,
        cost_source="provider",
    )

    store.forget()

    rows = ledger.calls(store, limit=10)
    assert len(rows) == 1
    assert rows[0]["preview"] == ""
    assert rows[0]["error"] is None
    assert rows[0]["sent"] is True
    assert rows[0]["cost_usd"] == 0.25
