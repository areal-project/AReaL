# SPDX-License-Identifier: Apache-2.0

"""Checks for composing independently weighted efficiency cost factors."""

import math
from dataclasses import replace

import pytest
import torch

from examples.swe.efficiency import (
    _combine_efficiency_log_factors,
    _compute_efficiency_factors,
    _shape_efficiency_outcome,
    parse_efficiency_options,
)
from tests.test_efficiency_shaping import DEVICES, _config
from tests.test_efficiency_shaping import _efficiency_stats as _efficiency_stats

from areal.trainer.ppo.advantage import (
    AdvantageInputs,
    OutcomeRewardInputs,
    resolve_advantage_fn,
)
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
    opts = parse_efficiency_options(
        components={
            "turns": {"weight": 0},
            "response_tokens": {"formula": "power", "strength": 2.0},
        }
    )
    (component,) = opts.components
    assert component.weight == 1.0 and component.metric == "response_tokens"
    assert component.factor.formula == "power" and component.factor.strength == 2.0


def test_efficiency_replacing_combine_keeps_resolved_components():
    options = parse_efficiency_options(
        strength=2.0,
        components={
            "turns": {"formula": "power", "strength": None, "weight": 0.5},
            "response_tokens": {"formula": "power", "strength": 1.0, "weight": 0.5},
        },
    )
    updated = replace(options, combine="product")
    assert updated.combine == "product"
    assert updated.components == options.components
    assert [(c.metric, c.factor.strength) for c in updated.components] == [
        ("response_tokens", 1.0),
        ("turns", 2.0),
    ]


@pytest.mark.parametrize("device", DEVICES)
def test_efficiency_batches_ragged_group_medians_and_strengths(device):
    """Even medians average both costs, and padding stays out of difficulty."""
    options = parse_efficiency_options(
        success_threshold=0.8,
        components={
            "turns": {},
            "response_tokens": {
                "formula": "power",
                "strength": 0.8,
                "difficulty_prior_success": 2.0,
            },
        },
    )
    rewards = torch.tensor([1, 0, 1, 0.9, 0, 0, 0, 1, 1], device=device)
    costs = torch.tensor(
        [[30, 0, 50, 10, 0, 0, 0, 15, 45], [3, 0, 1, 8, 0, 0, 0, 2, 8]],
        device=device,
    )
    expected_references = costs.new_tensor(
        [[30] * 4 + [0] * 2 + [30] * 3, [3] * 4 + [0] * 2 + [5] * 3],
        dtype=torch.float32,
    )
    expected_strengths = torch.tensor(
        [
            [0.8 * 5 / 7] * 4 + [0] * 2 + [0.8 * 4 / 6] * 3,
            [1 / 3] * 4 + [0] * 2 + [0.3] * 3,
        ],
        device=device,
        dtype=torch.float64,
    )

    result = _compute_efficiency_factors(rewards, costs, [4, 2, 3], options)

    torch.testing.assert_close(
        result.reference_costs, expected_references, rtol=0, atol=0
    )
    torch.testing.assert_close(
        result.effective_strengths, expected_strengths, rtol=1e-12, atol=0
    )
    torch.testing.assert_close(
        result.log_factors[:, ~result.success],
        torch.zeros((2, 4), device=device, dtype=torch.float64),
        rtol=0,
        atol=0,
    )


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
        parse_efficiency_options(components=components)


@pytest.mark.parametrize("device", DEVICES)
def test_combined_factor_handles_large_weights_with_outer_clipping(device):
    """Large finite weights preserve neutral factors and saturate at clip limits."""
    options = parse_efficiency_options(
        combine="product", components={"turns": {"weight": 10**30}}
    )
    log_component = torch.tensor([[0.9, 1.0, 1.1]], device=device).log()
    actual = _combine_efficiency_log_factors(log_component, options)
    torch.testing.assert_close(
        actual, actual.new_tensor([0.5, 1.0, 1.5]), rtol=0, atol=0
    )


def test_rational_component_is_exactly_neutral_at_reference_cost():
    """A single success has factor one even with a very large component weight."""
    options = parse_efficiency_options(
        strength=0.1,
        difficulty_aware=False,
        components={"response_tokens": {"weight": 1e20}},
    )
    data = {"loss_mask": torch.ones(1, 2, dtype=torch.bool), "rewards": torch.ones(1)}
    inputs = OutcomeRewardInputs(data, _config(), TrajBatchMeta(1, [1], [2]))

    result = _shape_efficiency_outcome(inputs, options=options)

    torch.testing.assert_close(result.rewards, torch.ones(1), rtol=0, atol=0)


def test_product_cancels_reciprocal_factors_before_exponentiation():
    options = parse_efficiency_options(
        combine="product",
        components={"response_tokens": {"weight": 1e20}, "turns": {"weight": 1e20}},
    )
    log_factors = torch.tensor(
        [[4.0, 4.0, 0.25], [0.25, 1.0, 1.0]], dtype=torch.float64
    ).log()

    actual = _combine_efficiency_log_factors(log_factors, options)

    torch.testing.assert_close(
        actual, actual.new_tensor([1.0, 1.5, 0.5]), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"components": {"turns": {"weight": 1.5e308}}}, "weight.*float32 maximum"),
        ({"formula": "power", "strength": 1e308}, "strength.*float32 maximum"),
        (
            {
                "components": {
                    "response_tokens": {
                        "formula": "power",
                        "strength": 1e308,
                        "weight": 1e-310,
                    }
                }
            },
            "strength.*float32 maximum",
        ),
    ],
)
def test_efficiency_rejects_unbounded_factor_parameters(kwargs, error):
    with pytest.raises(ValueError, match=error):
        parse_efficiency_options(**kwargs)


@pytest.mark.parametrize(
    "costs,ratio", [([1, 1000, 1000], 1000.0), ([1000, 1, 1], 1 / 1000)]
)
def test_composite_weights_power_component_before_materializing_factors(costs, ratio):
    """A small weight keeps an overflowing or underflowing component usable."""
    options = parse_efficiency_options(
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

    result = _shape_efficiency_outcome(inputs, options=options)

    torch.testing.assert_close(
        result.rewards,
        torch.tensor([ratio ** (16 * 0.001), 1.0, 1.0]),
        rtol=1e-6,
        atol=0,
    )


@pytest.mark.parametrize(
    "component_clip,outer_clip,expected",
    [(False, False, 1000**0.016), (False, True, 1000**0.016), (True, True, 1.5**0.001)],
)
def test_composite_clipping_order_keeps_power_diagnostics_finite(
    component_clip, outer_clip, expected, efficiency_stats
):
    """Component clipping precedes weighting, and diagnostics stay representable."""
    options = parse_efficiency_options(
        formula="power",
        strength=16.0,
        difficulty_aware=False,
        dead_zone_enabled=False,
        factor_clip_enabled=outer_clip,
        components={
            "response_tokens": {
                "weight": 0.001,
                "factor_clip_enabled": component_clip,
            }
        },
    )
    data = {
        "loss_mask": torch.arange(1000) < torch.tensor([1, 1000, 1000])[:, None],
        "rewards": torch.ones(3),
    }
    inputs = OutcomeRewardInputs(data, _config(), TrajBatchMeta(1, [3], [1000]))

    result = _shape_efficiency_outcome(inputs, options=options)

    torch.testing.assert_close(
        result.rewards, torch.tensor([expected, 1.0, 1.0]), rtol=1e-6, atol=0
    )
    metrics = efficiency_stats.export()
    assert math.isfinite(metrics["ppo_actor/efficiency_response_tokens_factor/max"])


@pytest.mark.parametrize("weight", [0.99, 1.0, 2.0, 1e6])
def test_composite_power_components_cancel_before_applying_large_strength(weight):
    """Reciprocal power factors remain able to cancel after weighting."""
    options = parse_efficiency_options(
        formula="power",
        strength=16.0,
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

    result = _shape_efficiency_outcome(inputs, options=options)

    torch.testing.assert_close(result.rewards, torch.ones(3), rtol=0, atol=0)


def test_composite_checks_final_unclipped_factor_range():
    """A genuinely unrepresentable final factor still reports an error."""
    options = parse_efficiency_options(
        factor_clip_enabled=False, components={"turns": {}}
    )

    with pytest.raises(RuntimeError, match="factors exceed float32 range"):
        _combine_efficiency_log_factors(torch.tensor([[100.0]]), options)
