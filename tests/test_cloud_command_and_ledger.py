from types import SimpleNamespace

import pytest

from songe.cloud import CloudSettings, catalog, command


def test_choose_model_does_not_carry_previous_providers_model():
    args = SimpleNamespace(model="")
    openrouter_settings = CloudSettings(
        provider="openrouter", model="anthropic/claude-sonnet-5.5"
    )
    with pytest.raises(ValueError, match="--model"):
        command.choose_model(args, openrouter_settings, "custom", interactive=False)

    custom_settings = CloudSettings(provider="custom", model="my-custom-model")
    assert (
        command.choose_model(args, custom_settings, "openrouter", interactive=False)
        == catalog.RECOMMENDED
    )
