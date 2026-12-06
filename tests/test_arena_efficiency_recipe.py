# SPDX-License-Identifier: Apache-2.0

"""Compose the checked-in efficiency overlay as the Arena launcher stages it."""

import shutil
from pathlib import Path

from omegaconf import OmegaConf

from examples.swe.utils import SWEPPOConfig

from areal.api.cli_args import PPOActorConfig, parse_cli_args, to_structured_cfg
from areal.trainer.ppo.advantage import resolve_advantage_fn


def test_arena_efficiency_profile_resolves_from_staged_train_yaml(
    tmp_path, monkeypatch
):
    """The existing launcher resolves the base profile and the composed objective."""
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("QWEN_REPO", str(repo))
    config_path = tmp_path / "train.yaml"
    shutil.copyfile(
        repo / "examples/swe/rl/qwen38_27b/train_efficiency.yaml", config_path
    )

    merged, _ = parse_cli_args(["--config", str(config_path)])
    config = to_structured_cfg(merged, SWEPPOConfig)
    assert not config.gconfig.reward_normalization
    assert config.econfig.arena_llm_route_mode == "session_gateway"
    assert config.rollout.agent.prefix_matcher.endswith(".swe_tool_id_prefix_matcher")
    assert config.rollout.agent.prm.scorers[0].kwargs.penalty == -0.1
    assert config.actor.gae_timestep_unit == "turn"
    assert config.actor.losses.policy.implementation == "policy"
    actor_cfg = PPOActorConfig(
        loss_aggregation=config.actor.loss_aggregation,
        advantage=OmegaConf.to_object(config.actor.advantage),
        reward_norm=OmegaConf.to_object(config.actor.reward_norm),
        losses=OmegaConf.to_object(config.actor.losses),
    )
    pipeline = resolve_advantage_fn(actor_cfg)

    options = pipeline.outcome.keywords["options"]
    assert options.combine == "min"
    assert options.reward_composition == "reward_weighted"
    assert options.success_threshold == 1e-6
    assert [(weight, opts.metric) for weight, opts in options.resolved_components] == [
        (0.5, "response_tokens"),
        (0.5, "turns"),
    ]
