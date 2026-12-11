# SPDX-License-Identifier: Apache-2.0

"""Numerical and pipeline checks for single-metric rollout efficiency shaping."""

import math
from statistics import median

import pytest
import torch

from examples.swe.efficiency import (
    EFFICIENCY_OUTCOME,
    REWARD_VALIDATION_FAILED,
    EfficiencyOptions,
    add_reward_validation_mask,
    collect_efficiency_costs,
    compose_efficiency_rewards,
    compute_efficiency_factors,
    validate_efficiency_options,
)
from tests.experimental.openai.test_response_reward_validation import _interaction

from areal.api.cli_args import (
    AdvantageConfig,
    AdvantageFunctionConfig,
    NormConfig,
    PPOActorConfig,
)
from areal.experimental.openai.proxy.server import (
    SessionData,
    deserialize_interactions,
    serialize_interactions,
)
from areal.experimental.openai.types import concat_tensor_interactions
from areal.infra.rpc.serialization import deserialize_value, serialize_value
from areal.trainer.ppo.actor import PPOActor
from areal.trainer.ppo.advantage import AdvantageInputs, resolve_advantage_fn
from areal.utils import stats_tracker
from areal.utils.data import RolloutGroup, TrajBatchMeta

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA unavailable"
        ),
    ),
]


@pytest.fixture(autouse=True, name="efficiency_stats")
def _efficiency_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> stats_tracker.DistributedStatsTracker:
    """Keep each test's efficiency diagnostics in its own tracker."""
    tracker = stats_tracker.DistributedStatsTracker()
    monkeypatch.setattr(stats_tracker, "scope", tracker.scope)
    monkeypatch.setattr(stats_tracker, "stat_compact", tracker.stat_compact)
    return tracker


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("formula", ["rational", "power"])
@pytest.mark.parametrize("composition", ["binary", "reward_weighted"])
def test_efficiency_matches_independent_group_reference(device, formula, composition):
    """Median, dead zone, clipping and success gating match the scalar formula."""
    rewards = [1.0, 0.8, 0.7, -0.2, 0.1, 1.0]
    costs = [2, 6, 0, 0, 99, 12]
    groups = [3, 2, 1]
    options = EfficiencyOptions(
        formula=formula,
        reward_composition=composition,
        success_threshold=0.8,
        relative_dead_zone=0.1,
        factor_min=0.92,
        factor_max=1.08,
    )
    expected_rewards = []
    expected_factors = []
    expected_references = []
    offset = 0
    for size in groups:
        members = list(
            zip(
                rewards[offset : offset + size],
                costs[offset : offset + size],
                strict=True,
            )
        )
        offset += size
        succeeded = [cost for reward, cost in members if reward >= 0.8]
        reference = median(succeeded) if succeeded else 0
        strength = 0.5 * (len(succeeded) + 1) / (size + 2)
        for reward, cost in members:
            factor = 1.0
            if reward >= 0.8:
                log_ratio = math.log(cost / reference)
                log_ratio = math.copysign(max(abs(log_ratio) - 0.1, 0.0), log_ratio)
                if formula == "rational":
                    factor = 1 / (1 + strength * (math.exp(log_ratio) - 1))
                else:
                    factor = math.exp(-strength * log_ratio)
                factor = max(0.92, min(1.08, factor))
            base = reward if composition == "reward_weighted" else float(reward >= 0.8)
            expected_rewards.append(base * factor)
            expected_factors.append(factor)
            expected_references.append(reference)

    values = torch.tensor(rewards, device=device)
    result = compute_efficiency_factors(
        values, torch.tensor(costs, device=device), groups, options
    )
    shaped = compose_efficiency_rewards(values, result.factors, options)
    for actual, expected in (
        (shaped, expected_rewards),
        (result.factors, expected_factors),
        (result.reference_costs, expected_references),
    ):
        torch.testing.assert_close(
            actual, actual.new_tensor(expected), rtol=1e-6, atol=1e-7
        )


def test_efficiency_counts_unshifted_rollout_support():
    """Turn IDs can cross masked observations and token cost needs no turn IDs."""
    mask = torch.tensor([[0, 1, 0, 1, 1, 0], [0, 0, 1, 1, 0, 0]])
    turns = torch.tensor([[-1, 0, -1, 0, 2, -1], [-1, -1, 3, 3, -1, -1]])
    torch.testing.assert_close(
        collect_efficiency_costs(mask, turns, "turns"),
        torch.tensor([2, 1]),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        collect_efficiency_costs(mask, None, "response_tokens"),
        torch.tensor([3, 2]),
        rtol=0,
        atol=0,
    )
    with pytest.raises(ValueError, match="turn_ids"):
        collect_efficiency_costs(mask, None, "turns")


def _config(**kwargs):
    return PPOActorConfig(
        kl_ctl=0,
        reward_norm=NormConfig(mean_level="group", std_level=None, group_size=2),
        advantage=AdvantageConfig(
            outcome_reward_shaping=AdvantageFunctionConfig(
                implementation=EFFICIENCY_OUTCOME, kwargs=kwargs
            )
        ),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_efficiency_normalizes_split_rollout_once(device):
    """One logical score uses the total retained cost of both compacted rows."""
    data = {
        "input_ids": torch.ones(3, 5, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(
            [[1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], device=device
        ),
        "loss_mask": torch.tensor(
            [[0, 1, 0, 0, 0], [0, 1, 1, 0, 0], [0, 1, 0, 0, 0]], device=device
        ),
        "logprobs": torch.zeros(3, 5, device=device),
        "rewards": torch.tensor([0.5, 1.0, 1.0], device=device),
        "is_truncated": torch.zeros(3, dtype=torch.bool, device=device),
    }
    meta = TrajBatchMeta(1, [3], [5], [RolloutGroup((2, 1), (1.0, 1.0))])
    config = _config(
        metric="response_tokens",
        reward_composition="reward_weighted",
        difficulty_aware=False,
        dead_zone_enabled=False,
    )

    result = resolve_advantage_fn(config)(AdvantageInputs(data, config, meta))

    shaped = torch.tensor([0.4, 0.8, 4 / 3], device=device)
    logical_mean = (0.8 + 4 / 3) / 2
    torch.testing.assert_close(result.rewards, shaped, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        result.total_rewards[torch.arange(3, device=device), [0, 1, 0]],
        shaped - logical_mean,
        rtol=1e-6,
        atol=1e-7,
    )


@pytest.mark.parametrize(
    "composition,early_reward", [("binary", 1.0), ("reward_weighted", 0.9)]
)
def test_efficiency_shapes_discounted_rows_by_logical_success(
    composition, early_reward
):
    """A successful rollout's discounted first row stays above the group mean."""
    data = {
        "input_ids": torch.ones(3, 2, dtype=torch.long),
        "attention_mask": torch.ones(3, 2, dtype=torch.bool),
        "loss_mask": torch.tensor([[0, 1], [0, 1], [0, 1]]),
        "turn_ids": torch.tensor([[-1, 0], [-1, 0], [-1, 0]]),
        "logprobs": torch.zeros(3, 2),
        "rewards": torch.tensor([0.9, 1.0, 0.0]),
        "is_truncated": torch.zeros(3, dtype=torch.bool),
    }
    meta = TrajBatchMeta(1, [3], [2], [RolloutGroup((2, 1), (1.0, 0.0))])
    config = _config(metric="turns", reward_composition=composition)
    config.gae_timestep_unit = "turn"

    result = resolve_advantage_fn(config)(AdvantageInputs(data, config, meta))

    shaped = torch.tensor([early_reward, 1.0, 0.0])
    torch.testing.assert_close(result.rewards, shaped, rtol=0, atol=0)
    torch.testing.assert_close(
        result.total_rewards[:, 0], shaped - 0.5, rtol=0, atol=1e-7
    )


@pytest.mark.parametrize("metric", ["turns", "response_tokens"])
def test_efficiency_keeps_prompt_only_failures_in_group(metric):
    """An empty failed generation keeps its place in the reward baseline."""
    data = {
        "input_ids": torch.ones(2, 2, dtype=torch.long),
        "attention_mask": torch.tensor([[1, 1], [1, 0]], dtype=torch.bool),
        "loss_mask": torch.tensor([[0, 1], [0, 0]]),
        "turn_ids": torch.tensor([[-1, 0], [-1, -1]]),
        "logprobs": torch.zeros(2, 2),
        "rewards": torch.tensor([1.0, 0.0]),
        "is_truncated": torch.zeros(2, dtype=torch.bool),
    }
    config = _config(metric=metric)
    meta = TrajBatchMeta(1, [2], [2])

    result = resolve_advantage_fn(config)(AdvantageInputs(data, config, meta))

    torch.testing.assert_close(result.rewards, torch.tensor([1.0, 0.0]), rtol=0, atol=0)
    torch.testing.assert_close(
        result.total_rewards[0, 0], torch.tensor(0.5), rtol=0, atol=0
    )


def test_efficiency_rejects_success_without_retained_actions():
    """A zero-cost success cannot define a cost ratio."""
    with pytest.raises(RuntimeError, match="successful rollouts.*positive retained"):
        compute_efficiency_factors(
            torch.tensor([1.0]), torch.tensor([0]), [1], EfficiencyOptions()
        )


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"metric": "prompts"}, "metric"),
        ({"strength": 1.0}, "strength"),
        ({"strength": float("nan")}, "finite"),
        ({"unknown_option": True}, "unknown_option"),
    ],
)
def test_efficiency_rejects_invalid_plugin_options(kwargs, error):
    """Unknown keys and invalid numeric settings fail before the first batch."""
    with pytest.raises((ValueError, TypeError), match=error):
        validate_efficiency_options(_config(), **kwargs)


@pytest.mark.parametrize("early_reward", [0.0, 0.9])
def test_binary_efficiency_distinguishes_rejected_and_discounted_rows(early_reward):
    """The plugin's row tensor survives proxy serialization and actor batching."""
    success = SessionData(session_id="success")
    cache = success.completions
    for name in ("invalid", "early", "terminal"):
        cache[name] = _interaction(
            name,
            messages=[{"role": "user", "content": name}],
            error="invalid_tool_call" if name == "invalid" else None,
        )
    cache.set_reward("invalid", 0.8)
    cache.set_reward("early", early_reward)
    cache.set_last_reward(1.0)
    successful_rows = success.export_interactions(
        discount=0.9, style="concat", episode_reward=1.0
    )
    failure = SessionData(session_id="failure")
    failure.completions["failed"] = _interaction("failed")
    failure.completions.set_last_reward(0.0)
    failed_rows = failure.export_interactions(discount=0.9, style="concat")
    for row in failed_rows.values():
        row.rollout_index = 1

    exported = deserialize_interactions(
        serialize_interactions({**successful_rows, **failed_rows})
    )
    add_reward_validation_mask(exported)
    batch = deserialize_value(serialize_value(concat_tensor_interactions(exported)))
    torch.testing.assert_close(
        batch["rewards"], torch.tensor([0.0, early_reward, 1.0, 0.0]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        batch[REWARD_VALIDATION_FAILED],
        torch.tensor([True, False, False, False]),
        rtol=0,
        atol=0,
    )
    config = _config(metric="response_tokens", reward_composition="binary")
    config.gae_timestep_unit = "turn"
    config.adv_norm = None
    (shaped,) = PPOActor(config, engine=None).compute_advantages([batch])
    torch.testing.assert_close(
        shaped["rewards"], torch.tensor([0.0, 1.0, 1.0, 0.0]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        shaped["advantages"][shaped["loss_mask"].bool()],
        torch.tensor([-0.5, 0.5, 0.5, -0.5]).repeat_interleave(2),
        rtol=0,
        atol=1e-7,
    )
