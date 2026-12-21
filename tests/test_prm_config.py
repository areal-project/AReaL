"""Small CPU-only tests for the rollout.agent.prm configuration contract."""

from __future__ import annotations

import pytest

from areal.api.cli_args import (
    AdvantageConfig,
    AdvantageFunctionConfig,
    PPOConfig,
    PRMAdvantageShapingConfig,
    PRMScorerConfig,
)


def _config_with_prm() -> PPOConfig:
    config = PPOConfig()
    config.rollout.agent.prm.scorers = [
        PRMScorerConfig(path="tests.fake_scorers.ToolFormatScorer")
    ]
    return config


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_prm_accepts_concat_agent_config(version):
    config = _config_with_prm()
    config.rollout._version = version
    config.rollout.agent.export_style = "concat"
    config.rollout.agent.chat_template_type = "concat"

    config.__post_init__()


@pytest.mark.parametrize("api_url", ["https://upstream.invalid/v1", ""])
def test_prm_rejects_v2_external_model_mode(api_url):
    """External v2 responses lack the token records needed for process rewards."""
    config = _config_with_prm()
    config.rollout._version = "v2"
    config.rollout.api_url = api_url
    config.rollout.agent.export_style = "concat"
    config.rollout.agent.chat_template_type = "concat"

    with pytest.raises(ValueError, match="PRM.*api_url.*token-backed"):
        config.__post_init__()


@pytest.mark.parametrize("inactive", ["disabled", "empty"])
def test_v2_external_model_mode_accepts_inactive_prm(inactive):
    """The new compatibility check must not change external mode without scorers."""
    config = _config_with_prm()
    config.rollout._version = "v2"
    config.rollout.api_url = "https://upstream.invalid/v1"
    if inactive == "disabled":
        config.rollout.agent.prm.enabled = False
    else:
        config.rollout.agent.prm.scorers = []

    config.__post_init__()


def test_prm_external_model_guard_leaves_v1_configuration_unchanged():
    """The v2-only rejection must not change v1's existing configuration contract."""
    config = _config_with_prm()
    config.rollout._version = "v1"
    config.rollout.api_url = "https://upstream.invalid/v1"
    config.rollout.agent.export_style = "concat"
    config.rollout.agent.chat_template_type = "concat"

    config.__post_init__()


def test_prm_rejects_folded_process_rewards_until_semantics_are_defined():
    """Configured scorers must not silently lose whole-turn reward magnitude."""
    config = _config_with_prm()
    config.rollout._version = "v1"
    config.rollout.agent.export_style = "concat"
    config.rollout.agent.chat_template_type = "concat"
    config.actor.token_rewards_as_adv = False

    with pytest.raises(ValueError, match="folded process rewards are not supported"):
        config.__post_init__()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("version", "v3", "rollout._version='v1' or 'v2'"),
        ("export_style", "individual", "export_style='concat'"),
        ("chat_template_type", "hf", "chat_template_type='concat'"),
    ],
)
def test_prm_rejects_unsupported_rollout_contract(field, value, message):
    config = _config_with_prm()
    config.rollout._version = "v1"
    config.rollout.agent.export_style = "concat"
    config.rollout.agent.chat_template_type = "concat"
    if field == "version":
        config.rollout._version = value
    else:
        setattr(config.rollout.agent, field, value)

    with pytest.raises(ValueError, match=message):
        config.__post_init__()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("negative_scale", -0.1),
        ("zero_penalty", float("inf")),
        ("zero_eps", float("nan")),
    ],
)
def test_gvpo_config_rejects_invalid_coefficients(field, value):
    with pytest.raises(ValueError, match=field):
        PRMAdvantageShapingConfig(**{field: value})


def test_gvpo_requires_direct_process_advantage_mode():
    config = PPOConfig()
    config.rollout.agent.prm.advantage_shaping.mode = "gvpo"
    config.actor.token_rewards_as_adv = False

    with pytest.raises(ValueError, match="token_rewards_as_adv=True"):
        config.__post_init__()


def test_process_weighting_config_accepts_direct_process_advantage_mode():
    """The new shaping mode is valid with direct per-token process rewards."""
    shaping = PRMAdvantageShapingConfig(mode="process_weighted")
    config = PPOConfig()
    config.rollout.agent.prm.advantage_shaping = shaping

    config.__post_init__()


def test_process_weighting_config_rejects_folded_process_rewards():
    """Process weighting cannot fold process rewards into GAE first."""
    config = PPOConfig()
    config.rollout.agent.prm.advantage_shaping.mode = "process_weighted"
    config.actor.token_rewards_as_adv = False

    with pytest.raises(ValueError, match="token_rewards_as_adv=True"):
        config.__post_init__()


def test_process_weighting_config_rejects_mask_no_eos_with_zero():
    """Process weighting cannot reuse a zero introduced by no-EOS masking."""
    config = PPOConfig()
    config.rollout.agent.prm.advantage_shaping.mode = "process_weighted"
    config.actor.mask_no_eos_with_zero = True

    with pytest.raises(ValueError, match="mask_no_eos_with_zero=True"):
        config.__post_init__()


@pytest.mark.parametrize("mode", ["additive", "gvpo"])
def test_existing_shaping_modes_allow_mask_no_eos_with_zero(mode):
    """The incompatibility is limited to process-weighted shaping."""
    config = PPOConfig()
    config.rollout.agent.prm.advantage_shaping.mode = mode
    config.actor.mask_no_eos_with_zero = True

    config.__post_init__()


def test_prm_import_does_not_load_math_verify():
    """SWE rollout images can load PRM without the mathematics reward stack."""
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.modules['math_verify'] = None; "
            "from areal.reward.prm import PRMRunner, PRMScorerResult",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("legacy", ["gvpo", "process_weighted"])
@pytest.mark.parametrize("compute_override", [False, True])
def test_actor_override_does_not_validate_unused_legacy_process_mode(
    legacy, compute_override
):
    """Actor-owned composition must win during config validation as at runtime."""
    config = PPOConfig()
    config.rollout.agent.prm.advantage_shaping.mode = legacy
    config.actor.token_rewards_as_adv = False
    config.actor.mask_no_eos_with_zero = True
    config.actor.advantage = (
        AdvantageConfig(
            compute=AdvantageFunctionConfig(implementation="my_plugins.compute")
        )
        if compute_override
        else AdvantageConfig(
            process_adv_shaping=AdvantageFunctionConfig(implementation="additive")
        )
    )
    config.__post_init__()


def test_process_auto_still_validates_legacy_mode():
    """Auto retains legacy selection and therefore its compatibility checks."""
    config = PPOConfig()
    config.actor.advantage = AdvantageConfig(
        process_adv_shaping=AdvantageFunctionConfig()
    )
    config.rollout.agent.prm.advantage_shaping.mode = "process_weighted"
    config.actor.mask_no_eos_with_zero = True
    with pytest.raises(ValueError, match="mask_no_eos_with_zero=True"):
        config.__post_init__()


def test_prm_runner_invokes_and_enforces_scorer_validation():
    from areal.reward.prm import BaseScorer, PRMConfig, PRMRunner

    class ValidatingScorer(BaseScorer):
        name = "validating"

        def validate_prm_config(self, config, *, training_enabled):
            self.validated = training_enabled
            if config.advantage_shaping.mode != "additive":
                raise ValueError("additive required")

        async def evaluate(self, interaction, ctx):
            return 0.0

    scorer = ValidatingScorer()
    runner = PRMRunner(PRMConfig(enabled=True, scorers=[scorer]))
    assert runner.supports_scorer_config_validation
    assert scorer.validated

    bad_config = PRMConfig(enabled=True, scorers=[ValidatingScorer()])
    bad_config.advantage_shaping.mode = "gvpo"
    with pytest.raises(ValueError, match="additive required"):
        PRMRunner(bad_config)
