# SPDX-License-Identifier: Apache-2.0

"""Apply the Qwen4 recipe's weighted minimum of turn and response-token factors."""

import math

import torch

from areal.trainer.ppo.advantage import OutcomeResult, OutcomeRewardInputs
from areal.trainer.ppo.turn_utils import turn_start_mask
from areal.utils import stats_tracker
from areal.utils.data import rollout_row_membership
from areal.utils.stats_tracker import ReduceType


def reward_weighted_efficiency(
    inputs: OutcomeRewardInputs,
    *,
    success_threshold: float,
    strength: float,
    factor_min: float,
    factor_max: float,
    relative_dead_zone: float,
    turn_weight: float,
    response_token_weight: float,
) -> OutcomeResult:
    """Shape raw row scores and emit one normalization reference per rollout."""
    data, config, meta = inputs.data, inputs.config, inputs.meta
    if meta is None:
        raise ValueError("Efficiency requires prompt groups from concat_batch")
    norm = config.reward_norm
    if (
        config.overlong_reward_penalty
        or norm is None
        or (norm.mean_level != "group" or norm.std_level is not None)
    ):
        raise ValueError(
            "Efficiency requires group mean-only normalization without length penalties"
        )
    if not (
        0 <= success_threshold <= 1
        and 0 <= strength < 1
        and 0 < factor_min <= 1 <= factor_max < math.inf
        and 0 <= relative_dead_zone < math.inf
        and 0 < turn_weight < math.inf
        and 0 < response_token_weight < math.inf
    ):
        raise ValueError("Invalid Qwen4 efficiency factor configuration")

    rows = data["rewards"].float()
    if rows.ndim != 1:
        raise ValueError("Efficiency requires one scalar reward per row")
    member, first_rows, explicit = rollout_row_membership(meta, rows)
    supplied = torch.tensor(
        [value is not None for value in explicit], device=rows.device
    )
    rewards = torch.where(
        supplied,
        rows.new_tensor([value or 0.0 for value in explicit]),
        rows[first_rows],
    )
    torch._assert_async(
        torch.all(supplied[member] | (rows == rewards[member])),
        "Split rollouts with differing row rewards require rollout_reward for efficiency",
    )
    loss_mask = data["loss_mask"]
    torch._assert_async(
        torch.all((loss_mask == 0) | (loss_mask == 1)),
        "Efficiency requires a binary loss mask",
    )
    row_costs = torch.stack(
        (
            turn_start_mask(loss_mask, data["turn_ids"]).sum(-1),
            loss_mask.count_nonzero(dim=-1),
        )
    )
    costs = (
        row_costs.new_zeros((2, rewards.numel()))
        .scatter_add_(1, member.expand_as(row_costs), row_costs)
        .float()
    )
    success = rewards >= success_threshold
    torch._assert_async(
        torch.all(~success | (costs > 0)),
        "Successful rollouts must have a positive retained efficiency cost",
    )

    log_factors = costs.new_zeros(costs.shape, dtype=torch.float64)
    reference_costs = torch.zeros_like(costs)
    strength_tensor = log_factors.new_tensor(strength)
    bounds = (math.log(factor_min), math.log(factor_max))
    offset = 0
    for size in meta.logical_group_sizes:
        group = slice(offset, offset + size)
        offset += size
        passed = success[group]
        count = passed.sum()
        group_costs = costs[:, group].double()
        ordered = group_costs.masked_fill(~passed, torch.inf).sort(dim=1).values
        middle = torch.stack(((count - 1).clamp_min(0), count)) // 2
        reference = ordered.gather(1, middle.expand(2, -1)).mean(dim=1, keepdim=True)
        reference = torch.where(count > 0, reference, 1.0)
        log_ratio = (torch.where(passed, group_costs, reference) / reference).log()
        log_ratio = log_ratio.sign() * (log_ratio.abs() - relative_dead_zone).relu()
        log_factor = -torch.logaddexp(
            torch.log1p(-strength_tensor), strength_tensor.log() + log_ratio
        )
        log_factors[:, group] = log_factor.clamp(*bounds).masked_fill(
            log_ratio == 0, 0.0
        )
        reference_costs[:, group] = torch.where(count > 0, reference, 0.0)

    weights = log_factors.new_tensor([[turn_weight], [response_token_weight]])
    factors = (log_factors * weights).amin(dim=0).clamp(*bounds).exp().float()
    shaped_rows = rows * factors[member]
    shaped_references = rewards * factors
    torch._assert_async(
        torch.all(torch.isfinite(factors) & (factors > 0))
        & torch.isfinite(shaped_rows).all()
        & torch.isfinite(shaped_references).all(),
        "Efficiency rewards must be finite and factors must be positive",
    )
    with stats_tracker.scope("ppo_actor"):
        effective_strengths = (reference_costs > 0).double() * strength
        stats_tracker.stat_compact(
            torch.ones_like(success),
            ReduceType.AVG_MIN_MAX,
            efficiency_factor=factors,
            efficiency_success=success.float(),
            efficiency_turns_cost=costs[0],
            efficiency_turns_reference_cost=reference_costs[0],
            efficiency_turns_effective_strength=effective_strengths[0],
            efficiency_turns_factor=log_factors[0].exp(),
            efficiency_response_tokens_cost=costs[1],
            efficiency_response_tokens_reference_cost=reference_costs[1],
            efficiency_response_tokens_effective_strength=effective_strengths[1],
            efficiency_response_tokens_factor=log_factors[1].exp(),
        )
    has_rollout_groups = meta.rollout_groups is not None and any(
        group is not None for group in meta.rollout_groups
    )
    return OutcomeResult(shaped_rows, shaped_references if has_rollout_groups else None)
