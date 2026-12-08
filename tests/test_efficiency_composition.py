# SPDX-License-Identifier: Apache-2.0

"""Checks for composing independently weighted efficiency cost factors."""

import math

import pytest
import torch

from examples.swe.efficiency import (
    EfficiencyOptions,
    combine_efficiency_log_factors,
    shape_efficiency_outcome,
)
from tests.test_efficiency_shaping import DEVICES, _config

from areal.trainer.ppo.advantage import (
    AdvantageInputs,
    OutcomeRewardInputs,
    resolve_advantage_fn,
)
from areal.utils import stats_tracker
from areal.utils.data import TrajBatchMeta


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("combine", [None, "min", "product"])
def test_efficiency_composes_turn_and_token_costs(device, combine):
    """Weights are exponents and omitted combine chooses the weighted minimum."""
    cfg = _config(
        strength=0.5,
        difficulty_aware=False,
        dead_zone_enabled=False,
        success_threshold=0.8,
        reward_composition="reward_weighted",
        components={"turns": {"weight": 0.5}, "response_tokens": {"weight": 0.25}},
        **({} if combine is None else {"combine": combine}),
    )
    data = {
        "input_ids": torch.ones(3, 5, dtype=torch.long, device=device),
        "attention_mask": torch.ones(3, 5, dtype=torch.bool, device=device),
        "loss_mask": torch.tensor(
            [[0, 1, 1, 1, 0], [0, 0, 1, 1, 0], [0, 1, 1, 1, 1]], device=device
        ),
        "turn_ids": torch.tensor(
            [[-1, 0, 0, 0, -1], [-1, -1, 0, 1, -1], [-1, 0, 1, 2, 3]], device=device
        ),
        "logprobs": torch.zeros(3, 5, device=device),
        "rewards": torch.tensor([1.0, 0.9, -0.3], device=device),
        "is_truncated": torch.zeros(3, dtype=torch.bool, device=device),
    }

    result = resolve_advantage_fn(cfg)(
        AdvantageInputs(data, cfg, TrajBatchMeta(1, [3], [5]))
    )

    turn = torch.tensor([6 / 5, 6 / 7, 1.0], device=device).sqrt()
    token = torch.tensor([10 / 11, 10 / 9, 1.0], device=device).pow(0.25)
    factors = turn * token if combine == "product" else torch.minimum(turn, token)
    torch.testing.assert_close(
        result.rewards, data["rewards"] * factors, rtol=1e-6, atol=1e-7
    )


def test_efficiency_skips_disabled_and_zero_weight_costs():
    """Skipped components do not resolve their algorithm or require turn IDs."""
    opts = EfficiencyOptions(
        components={
            "turns": {"weight": 0},
            "response_tokens": {"formula": "power", "strength": 2.0},
        }
    )
    ((weight, component),) = opts.resolved_components
    assert weight == 1.0 and component.metric == "response_tokens"
    assert component.formula == "power" and component.strength == 2.0


@pytest.mark.parametrize(
    "components,error",
    [
        (
            {"turns": {"enabled": False}, "response_tokens": {"weight": 0}},
            "positive-weight",
        ),
        ({"prompt_tokens": {}}, "component names"),
        ({"turns": {"weight": -0.1}}, "weight"),
        ({"turns": {"success_threshold": 0.3}}, "success_threshold"),
    ],
)
def test_efficiency_rejects_invalid_component_configuration(components, error):
    """Missing cost support and conflicting component overrides fail on startup."""
    with pytest.raises(ValueError, match=error):
        EfficiencyOptions(components=components)


@pytest.mark.parametrize("device", DEVICES)
def test_combined_factor_handles_large_weights_with_outer_clipping(device):
    """Large finite weights preserve neutral factors and saturate at clip limits."""
    options = EfficiencyOptions(combine="product")
    log_component = torch.tensor([0.9, 1.0, 1.1], device=device).log()
    actual = combine_efficiency_log_factors([(1e100, 1.0, log_component)], options)
    torch.testing.assert_close(
        actual, actual.new_tensor([0.5, 1.0, 1.5]), rtol=0, atol=0
    )


def test_rational_component_is_exactly_neutral_at_reference_cost():
    """A single success has factor one even with a very large component weight."""
    options = EfficiencyOptions(
        strength=0.1,
        difficulty_aware=False,
        components={"response_tokens": {"weight": 1e100}},
    )
    data = {"loss_mask": torch.ones(1, 2, dtype=torch.bool), "rewards": torch.ones(1)}
    inputs = OutcomeRewardInputs(data, _config(), TrajBatchMeta(1, [1], [2]))

    result = shape_efficiency_outcome(inputs, options=options)

    torch.testing.assert_close(result.rewards, torch.ones(1), rtol=0, atol=0)


def test_product_cancels_overflowing_weighted_log_factors():
    """Reciprocal components cancel before large weights can overflow."""
    options = EfficiencyOptions(combine="product")
    left = torch.tensor([4.0, 4.0, 0.25], dtype=torch.float64).log()
    right = torch.tensor([0.25, 1.0, 1.0], dtype=torch.float64).log()

    actual = combine_efficiency_log_factors(
        [(1.5e308, 1.0, left), (1.5e308, 1.0, right)], options
    )

    torch.testing.assert_close(
        actual, actual.new_tensor([1.0, 1.5, 0.5]), rtol=0, atol=0
    )


@pytest.mark.parametrize("scale", [1.0, 1.5e308])
def test_product_keeps_small_weight_when_large_component_is_neutral(scale):
    """Overflow recovery keeps finite terms that weight rescaling could underflow."""
    options = EfficiencyOptions(combine="product", factor_clip_enabled=False)
    left = torch.zeros(1, dtype=torch.float64)
    right = torch.tensor([2.0], dtype=torch.float64).log() * 1e100

    actual = combine_efficiency_log_factors(
        [(1.5e308, scale, left), (1e-100, 1.0, right)], options
    )

    torch.testing.assert_close(actual, actual.new_tensor([2.0]), rtol=0, atol=0)


@pytest.mark.parametrize(
    "costs,ratio", [([1, 1000, 1000], 1000.0), ([1000, 1, 1], 1 / 1000)]
)
def test_composite_weights_power_component_before_materializing_factors(costs, ratio):
    """A small weight keeps an overflowing or underflowing component usable."""
    options = EfficiencyOptions(
        formula="power",
        strength=16,
        difficulty_aware=False,
        factor_clip_enabled=False,
        dead_zone_enabled=False,
        components={"response_tokens": {"weight": 0.001}},
    )
    data = {
        "loss_mask": torch.arange(1000) < torch.tensor(costs)[:, None],
        "rewards": torch.ones(3),
    }
    inputs = OutcomeRewardInputs(data, _config(), TrajBatchMeta(1, [3], [1000]))

    result = shape_efficiency_outcome(inputs, options=options)

    torch.testing.assert_close(
        result.rewards,
        torch.tensor([ratio ** (16 * 0.001), 1.0, 1.0]),
        rtol=1e-6,
        atol=0,
    )


@pytest.mark.parametrize(
    "component_clip,outer_clip,expected",
    [(False, False, 1.0715193), (False, True, 1.0715193), (True, True, 1.0)],
)
def test_composite_small_power_weight_prevents_log_factor_overflow(
    component_clip, outer_clip, expected, monkeypatch
):
    """Apply a tiny weight to unbounded power factors before the log can overflow."""
    options = EfficiencyOptions(
        formula="power",
        strength=1e308,
        difficulty_aware=False,
        dead_zone_enabled=False,
        factor_clip_enabled=outer_clip,
        components={
            "response_tokens": {
                "weight": 1e-310,
                "factor_clip_enabled": component_clip,
            }
        },
    )
    data = {
        "loss_mask": torch.arange(1000) < torch.tensor([1, 1000, 1000])[:, None],
        "rewards": torch.ones(3),
    }
    inputs = OutcomeRewardInputs(data, _config(), TrajBatchMeta(1, [3], [1000]))
    tracker = stats_tracker.DistributedStatsTracker()
    monkeypatch.setattr(stats_tracker, "scope", tracker.scope)
    monkeypatch.setattr(stats_tracker, "stat_compact", tracker.stat_compact)

    result = shape_efficiency_outcome(inputs, options=options)

    torch.testing.assert_close(
        result.rewards, torch.tensor([expected, 1.0, 1.0]), rtol=1e-6, atol=0
    )
    metrics = tracker.export()
    assert math.isfinite(
        metrics["ppo_actor/efficiency_response_tokens_effective_strength/avg"]
    )


@pytest.mark.parametrize("weight", [0.99, 1.0, 2.0, 1.5e308])
def test_composite_power_components_cancel_before_applying_large_strength(weight):
    """Reciprocal power factors remain able to cancel after weighting."""
    options = EfficiencyOptions(
        formula="power",
        strength=1.5e308,
        difficulty_aware=False,
        dead_zone_enabled=False,
        factor_clip_enabled=False,
        combine="product",
        components={"turns": {"weight": weight}, "response_tokens": {"weight": weight}},
    )
    positions = torch.arange(16)
    data = {
        "loss_mask": positions < torch.tensor([4, 16, 16])[:, None],
        "turn_ids": torch.stack(
            [positions, torch.zeros_like(positions), torch.zeros_like(positions)]
        ),
        "rewards": torch.ones(3),
    }
    inputs = OutcomeRewardInputs(data, _config(), TrajBatchMeta(1, [3], [16]))

    result = shape_efficiency_outcome(inputs, options=options)

    torch.testing.assert_close(result.rewards, torch.ones(3), rtol=0, atol=0)


def test_composite_checks_final_unclipped_factor_range():
    """A genuinely unrepresentable final factor still reports an error."""
    options = EfficiencyOptions(factor_clip_enabled=False)

    with pytest.raises(RuntimeError, match="factors exceed float32 range"):
        combine_efficiency_log_factors([(1.0, 1.0, torch.tensor([100.0]))], options)
