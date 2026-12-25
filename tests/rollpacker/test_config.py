# SPDX-License-Identifier: Apache-2.0
"""Offline tests for RollPackerConfig and its integration into PPOConfig."""

from __future__ import annotations

import pytest

from tests.rollpacker._bootstrap import bootstrap

bootstrap()

from areal.api.cli_args import PPOConfig, RollPackerConfig  # noqa: E402


def test_rollpacker_config_defaults_disabled():
    """Test that RollPacker is disabled by default with zero oversubscription."""
    cfg = RollPackerConfig()
    assert cfg.enable is False
    assert cfg.extra_prompts == 0
    assert cfg.extra_samples == 0


def test_rollpacker_config_accepts_valid_values():
    """Test that valid extra_prompts/extra_samples values are accepted."""
    cfg = RollPackerConfig(enable=True, extra_prompts=2, extra_samples=1)
    assert cfg.enable is True
    assert cfg.extra_prompts == 2
    assert cfg.extra_samples == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"extra_prompts": -1},
        {"extra_samples": -1},
        {"extra_prompts": True},
        {"extra_samples": True},
        {"extra_prompts": 1.5},
        {"extra_samples": "2"},
    ],
)
def test_rollpacker_config_rejects_invalid_values(kwargs):
    """Test that invalid RollPacker config values raise ValueError."""
    with pytest.raises(ValueError):
        RollPackerConfig(**kwargs)


def test_ppo_config_embeds_default_rollpacker_config():
    """Test that PPOConfig exposes a default RollPackerConfig section."""
    assert "rollpacker" in PPOConfig.__dataclass_fields__
    default = PPOConfig.__dataclass_fields__["rollpacker"].default_factory()
    assert isinstance(default, RollPackerConfig)
    assert default.enable is False
