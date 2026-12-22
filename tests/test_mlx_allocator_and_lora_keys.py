"""Tests for MLX Metal allocator cache bounding and safe hybrid LoRA target resolution."""

from __future__ import annotations

from types import SimpleNamespace

from songe.backends.mlx import (
    SPLASH_SAFE_HYBRID_LORA_KEYS,
    configure_metal_allocator,
    resolve_lora_keys,
)


def test_configure_metal_allocator_caps_cache_limit():
    seen = []
    fake_mx = SimpleNamespace(set_cache_limit=lambda n: seen.append(n))

    # Large host memory -> capped at 4 GB default
    limit = configure_metal_allocator(fake_mx, 48 * 10**9)
    assert limit == 4 * 10**9
    assert seen[-1] == 4 * 10**9

    # Smaller host memory -> bounded to 25% of memory_limit
    limit_small = configure_metal_allocator(fake_mx, 8 * 10**9)
    assert limit_small == 2 * 10**9
    assert seen[-1] == 2 * 10**9

    # Older MLX exposes mx.metal.set_cache_limit
    metal_seen = []
    legacy_mx = SimpleNamespace(metal=SimpleNamespace(set_cache_limit=lambda n: metal_seen.append(n)))
    assert configure_metal_allocator(legacy_mx, 16 * 10**9) == 4 * 10**9
    assert metal_seen == [4 * 10**9]


def test_resolve_lora_keys_respects_explicit_and_scopes_hybrid_gdn_models():
    class FakeHybridModel:
        def named_modules(self):
            return [
                ("layers.0.linear_attn.in_proj_qkv", object()),
                ("layers.0.linear_attn.in_proj_z", object()),
                ("layers.0.linear_attn.in_proj_a", object()),
                ("layers.0.linear_attn.in_proj_b", object()),
                ("layers.0.linear_attn.out_proj", object()),
                ("layers.0.mlp.shared_expert.gate_proj", object()),
                ("layers.3.self_attn.q_proj", object()),
                ("layers.3.self_attn.k_proj", object()),
                ("layers.3.self_attn.v_proj", object()),
                ("layers.3.self_attn.o_proj", object()),
            ]

    class FakeDenseModel:
        def named_modules(self):
            return [
                ("layers.0.self_attn.q_proj", object()),
                ("layers.0.self_attn.v_proj", object()),
            ]

    hybrid = FakeHybridModel()
    # Explicit config always wins.
    assert resolve_lora_keys(hybrid, ["self_attn.q_proj"]) == ["self_attn.q_proj"]
    # Hybrid GatedDeltaNet defaults to safe 7-projection whitelist (no in_proj_a/b, no shared_expert).
    keys = resolve_lora_keys(hybrid)
    assert keys == list(SPLASH_SAFE_HYBRID_LORA_KEYS)
    assert "linear_attn.in_proj_a" not in keys
    assert "linear_attn.in_proj_b" not in keys
    assert "mlp.shared_expert.gate_proj" not in keys
    # Standard non-GDN models fall back to mlx-lm defaults (None).
    assert resolve_lora_keys(FakeDenseModel()) is None
