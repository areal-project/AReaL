# SPDX-License-Identifier: Apache-2.0

"""Success-gated reward shaping using retained rollout costs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field, fields, replace
from typing import Literal

import torch

from areal.trainer.ppo.turn_utils import turn_start_mask
from areal.utils import stats_tracker
from areal.utils.data import TrajBatchMeta
from areal.utils.stats_tracker import ReduceType

CostMetric = Literal["turns", "response_tokens"]
FactorFormula = Literal["rational", "power"]
RewardComposition = Literal["binary", "reward_weighted"]


@dataclass(frozen=True)
class EfficiencyOptions:
    """Options for the efficiency outcome stage, validated on worker startup."""

    metric: CostMetric = "turns"
    formula: FactorFormula = "rational"
    reward_composition: RewardComposition = "binary"
    success_threshold: float = 0.98
    strength: float = 0.5
    difficulty_aware: bool = True
    difficulty_prior_success: float = 1.0
    difficulty_prior_failure: float = 1.0
    difficulty_exponent: float = 1.0
    factor_clip_enabled: bool = True
    factor_min: float = 0.5
    factor_max: float = 1.5
    dead_zone_enabled: bool = True
    relative_dead_zone: float = math.log(1.1)
    combine: Literal["min", "product"] = "min"
    components: InitVar[Mapping[str, Mapping[str, object]] | None] = None
    resolved_components: tuple[tuple[float, EfficiencyOptions], ...] = field(
        init=False, default=(), repr=False
    )

    def __post_init__(
        self, components: Mapping[str, Mapping[str, object]] | None
    ) -> None:
        if components is not None and not isinstance(components, Mapping):
            raise ValueError("efficiency.components must be a mapping")
        if self.combine not in ("min", "product"):
            raise ValueError("efficiency.combine must be min or product")
        if self.metric not in ("turns", "response_tokens"):
            raise ValueError("efficiency.metric must be turns or response_tokens")
        if self.formula not in ("rational", "power"):
            raise ValueError("efficiency.formula must be rational or power")
        if self.reward_composition not in ("binary", "reward_weighted"):
            raise ValueError(
                "efficiency.reward_composition must be binary or reward_weighted"
            )
        numeric_options = {
            "success_threshold": self.success_threshold,
            "strength": self.strength,
            "difficulty_prior_success": self.difficulty_prior_success,
            "difficulty_prior_failure": self.difficulty_prior_failure,
            "difficulty_exponent": self.difficulty_exponent,
            "factor_min": self.factor_min,
            "factor_max": self.factor_max,
            "relative_dead_zone": self.relative_dead_zone,
        }
        for name, value in numeric_options.items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"efficiency.{name} must be a finite number")
        for name in ("difficulty_aware", "factor_clip_enabled", "dead_zone_enabled"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"efficiency.{name} must be boolean")
        if not 0.0 <= self.success_threshold <= 1.0:
            raise ValueError("efficiency.success_threshold must be within [0, 1]")
        if self.strength < 0.0:
            raise ValueError("efficiency.strength must be non-negative")
        if not components and self.formula == "rational" and self.strength >= 1.0:
            raise ValueError("rational efficiency requires strength < 1")
        if self.difficulty_prior_success <= 0.0 or self.difficulty_prior_failure <= 0.0:
            raise ValueError("efficiency difficulty priors must be positive")
        if self.difficulty_exponent < 0.0 or self.relative_dead_zone < 0.0:
            raise ValueError(
                "efficiency difficulty exponent and dead zone must be non-negative"
            )
        if not 0.0 < self.factor_min <= 1.0 <= self.factor_max:
            raise ValueError(
                "efficiency factor bounds must satisfy 0 < min <= 1 <= max"
            )
        if components:
            object.__setattr__(
                self, "resolved_components", self._resolve_components(components)
            )

    def _resolve_components(
        self, components: Mapping[str, Mapping[str, object]]
    ) -> tuple[tuple[float, EfficiencyOptions], ...]:
        if components.keys() - {"turns", "response_tokens"}:
            raise ValueError(
                "efficiency component names must be turns or response_tokens"
            )
        overrides = {item.name for item in fields(self) if item.init} - {
            "metric",
            "combine",
            "success_threshold",
            "reward_composition",
        }
        resolved = []
        for metric in sorted(components):
            component = components[metric]
            if not isinstance(component, Mapping):
                raise ValueError(f"efficiency component {metric} must be a mapping")
            unknown = component.keys() - overrides - {"weight", "enabled"}
            if unknown:
                raise ValueError(
                    f"unknown efficiency component options for {metric}: {sorted(unknown)}"
                )
            weight = component.get("weight", 1.0)
            enabled = component.get("enabled", True)
            if type(enabled) is not bool:
                raise ValueError("efficiency component enabled must be boolean")
            if (
                type(weight) not in (int, float)
                or not math.isfinite(weight)
                or weight < 0
            ):
                raise ValueError(
                    "efficiency component weight must be finite and non-negative"
                )
            if enabled and weight > 0:
                selected = {
                    key: component[key]
                    for key in overrides & component.keys()
                    if component[key] is not None
                }
                resolved.append(
                    (weight, replace(self, metric=metric, components=None, **selected))
                )
        if not resolved:
            raise ValueError(
                "efficiency requires at least one enabled, positive-weight component"
            )
        return tuple(resolved)


@dataclass(frozen=True)
class EfficiencyFactors:
    """Per-rollout factors and their group-relative inputs."""

    factors: torch.Tensor
    success: torch.Tensor
    costs: torch.Tensor
    reference_costs: torch.Tensor
    effective_strengths: torch.Tensor


def record_efficiency_stats(
    factors: torch.Tensor, success: torch.Tensor, **metrics: torch.Tensor
) -> None:
    """Record diagnostics with one observation per retained logical rollout."""
    with stats_tracker.scope("ppo_actor"):
        stats_tracker.stat_compact(
            torch.ones_like(success),
            ReduceType.AVG_MIN_MAX,
            efficiency_factor=factors,
            efficiency_success=success.float(),
            **metrics,
        )


def collect_efficiency_costs(
    loss_mask: torch.Tensor, turn_ids: torch.Tensor | None, metric: CostMetric
) -> torch.Tensor:
    """Count retained actions using the original token-aligned rollout mask."""
    if loss_mask.ndim != 2:
        raise ValueError("efficiency requires a padded 2-D rollout loss_mask")
    torch._assert_async(
        torch.all((loss_mask == 0) | (loss_mask == 1)),
        "efficiency rollout loss_mask must be binary",
    )
    if metric == "turns":
        if turn_ids is None:
            raise ValueError("turn efficiency requires turn_ids")
        return turn_start_mask(loss_mask, turn_ids).sum(dim=-1)
    if metric == "response_tokens":
        return loss_mask.count_nonzero(dim=-1)
    raise ValueError(f"Unknown efficiency metric {metric!r}")


def compose_efficiency_rewards(
    rewards: torch.Tensor,
    factors: torch.Tensor,
    options: EfficiencyOptions,
) -> torch.Tensor:
    base = (
        rewards
        if options.reward_composition == "reward_weighted"
        else (rewards >= options.success_threshold).float()
    )
    shaped = base * factors
    torch._assert_async(
        torch.all(torch.isfinite(shaped)), "efficiency rewards must be finite"
    )
    return shaped


def combine_efficiency_factors(
    factors: Sequence[tuple[float, torch.Tensor]], options: EfficiencyOptions
) -> torch.Tensor:
    """Combine weighted factors in log space, then apply outer clipping."""
    if len(factors) == 1 and factors[0][0] == 1.0:
        factor = factors[0][1]
        if options.factor_clip_enabled:
            return factor.clamp(min=options.factor_min, max=options.factor_max)
        return factor

    # Weights are Python floats. Use FP64 intermediates so finite weights larger
    # than float32's range can still act on the finite per-rollout log factors.
    log_factor = torch.full_like(
        factors[0][1],
        0.0 if options.combine == "product" else math.inf,
        dtype=torch.float64,
    )
    for weight, factor in factors:
        weighted_log_factor = weight * factor.double().log()
        if options.combine == "product":
            log_factor = log_factor + weighted_log_factor
        else:
            log_factor = torch.minimum(log_factor, weighted_log_factor)
    torch._assert_async(
        torch.all(~torch.isnan(log_factor)),
        "combined efficiency factor is indeterminate; reduce component weights",
    )
    if options.factor_clip_enabled:
        log_factor = log_factor.clamp(
            math.log(options.factor_min), math.log(options.factor_max)
        )
    else:
        limits = torch.finfo(torch.float32)
        torch._assert_async(
            torch.all(
                (log_factor >= math.log(limits.tiny))
                & (log_factor <= math.log(limits.max))
            ),
            "combined efficiency factor exceeds float32 range; enable clipping or reduce weights",
        )
    combined = log_factor.exp().float()
    torch._assert_async(
        torch.all(torch.isfinite(combined) & (combined > 0)),
        "combined efficiency factors must be finite and positive",
    )
    return combined


def _success_factors(
    log_ratio: torch.Tensor, strength: torch.Tensor, options: EfficiencyOptions
) -> torch.Tensor:
    if options.formula == "rational":
        factors = 1.0 / (1.0 + strength * (log_ratio.exp() - 1.0))
        if options.factor_clip_enabled:
            factors = factors.clamp(min=options.factor_min, max=options.factor_max)
        return factors
    log_factor = -strength * log_ratio
    if options.factor_clip_enabled:
        log_factor = log_factor.clamp(
            min=math.log(options.factor_min), max=math.log(options.factor_max)
        )
    else:
        limits = torch.finfo(log_ratio.dtype)
        torch._assert_async(
            torch.all(
                (log_factor <= math.log(limits.max))
                & (log_factor >= math.log(limits.tiny))
            ),
            "power efficiency factor exceeds float32 range; enable clipping or reduce strength",
        )
    return log_factor.exp()


def compute_efficiency_factors(
    rewards: torch.Tensor,
    costs: torch.Tensor,
    group_sizes: Sequence[int],
    options: EfficiencyOptions,
) -> EfficiencyFactors:
    """Compare successes to the median successful cost within their prompt group."""
    if rewards.ndim != 1 or costs.shape != rewards.shape:
        raise ValueError("efficiency costs must be one value per rollout reward")
    if (
        not group_sizes
        or any(size <= 0 for size in group_sizes)
        or sum(group_sizes) != rewards.numel()
    ):
        raise ValueError(
            "efficiency group sizes must be positive and sum to the rollout count"
        )
    rewards = rewards.float()
    costs = costs.float()
    torch._assert_async(
        torch.all(torch.isfinite(rewards)), "efficiency rewards must be finite"
    )
    torch._assert_async(
        torch.all(torch.isfinite(costs) & (costs >= 0)),
        "efficiency costs must be finite and non-negative",
    )
    success = rewards >= options.success_threshold
    torch._assert_async(
        torch.all(~success | (costs > 0)),
        "successful rollouts must have a positive retained efficiency cost",
    )
    factors = torch.ones_like(rewards)
    reference_costs = torch.zeros_like(rewards)
    strengths = torch.zeros_like(rewards)

    offset = 0
    for size in group_sizes:
        group = slice(offset, offset + size)
        offset += size
        group_success = success[group]
        group_costs = costs[group]
        success_count = group_success.sum()
        has_success = success_count > 0
        sorted_costs = torch.sort(
            group_costs.masked_fill(~group_success, torch.inf)
        ).values
        # Gather device-side indices without converting a CUDA scalar to Python.
        median_indices = (
            torch.stack(((success_count - 1).clamp_min(0), success_count)) // 2
        )
        reference = sorted_costs.gather(0, median_indices).mean()
        reference = torch.where(has_success, reference, 1.0)

        strength = rewards.new_tensor(options.strength)
        if options.difficulty_aware:
            rate = (success_count + options.difficulty_prior_success) / (
                size
                + options.difficulty_prior_success
                + options.difficulty_prior_failure
            )
            strength = strength * rate.pow(options.difficulty_exponent)
        strength = torch.where(has_success, strength, 0.0)
        compared_costs = torch.where(group_success, group_costs, reference)
        log_ratio = (compared_costs / reference).log()
        if options.dead_zone_enabled:
            log_ratio = (
                log_ratio.sign() * (log_ratio.abs() - options.relative_dead_zone).relu()
            )

        factors[group] = torch.where(
            group_success, _success_factors(log_ratio, strength, options), 1.0
        )
        reference_costs[group] = torch.where(has_success, reference, 0.0)
        strengths[group] = strength

    torch._assert_async(
        torch.all(torch.isfinite(factors) & (factors > 0)),
        "efficiency factors must be finite and positive",
    )
    return EfficiencyFactors(factors, success, costs, reference_costs, strengths)


@dataclass(frozen=True)
class EfficiencyBatch:
    """Logical rollout scores and the mapping from retained rows to rollouts."""

    row_rewards: torch.Tensor
    rewards: torch.Tensor
    group_sizes: list[int]
    row_to_rollout: torch.Tensor | None

    @classmethod
    def from_rows(
        cls, rewards: torch.Tensor, meta: TrajBatchMeta | None
    ) -> EfficiencyBatch:
        if meta is None:
            raise ValueError(
                "efficiency requires rollout group sizes from concat_batch"
            )
        if rewards.ndim != 1:
            raise ValueError("efficiency requires one scalar reward per retained row")
        rewards = rewards.float()
        if meta.rollout_groups is None or all(
            group is None for group in meta.rollout_groups
        ):
            return cls(rewards, rewards, meta.traj_group_sizes, None)

        counts: list[int] = []
        references: list[float | None] = []
        for group, rows in zip(meta.rollout_groups, meta.traj_group_sizes, strict=True):
            counts.extend([1] * rows if group is None else group.row_counts)
            references.extend([None] * rows if group is None else group.rewards)
        repeats = torch.tensor(counts, device=rewards.device, dtype=torch.long)
        starts = repeats.cumsum(0) - repeats
        supplied = torch.tensor(
            [reward is not None for reward in references], device=rewards.device
        )
        rollout_rewards = torch.where(
            supplied,
            rewards.new_tensor(
                [reward if reward is not None else 0.0 for reward in references]
            ),
            rewards[starts],
        )
        row_to_rollout = torch.repeat_interleave(
            torch.arange(len(counts), device=rewards.device),
            repeats,
            output_size=rewards.numel(),
        )
        torch._assert_async(
            torch.all(
                supplied[row_to_rollout] | (rewards == rollout_rewards[row_to_rollout])
            ),
            "split rollouts with differing row rewards require rollout_reward for efficiency",
        )
        return cls(rewards, rollout_rewards, meta.logical_group_sizes, row_to_rollout)

    def rollout_costs(self, row_costs: torch.Tensor) -> torch.Tensor:
        if self.row_to_rollout is None:
            return row_costs
        return row_costs.new_zeros(self.rewards.shape).scatter_add_(
            0, self.row_to_rollout, row_costs
        )

    def shape_rewards(
        self, factors: torch.Tensor, options: EfficiencyOptions
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rollout_rewards = compose_efficiency_rewards(self.rewards, factors, options)
        if self.row_to_rollout is None:
            return rollout_rewards, None
        if options.reward_composition == "binary":
            return rollout_rewards[self.row_to_rollout], rollout_rewards
        row_rewards = compose_efficiency_rewards(
            self.row_rewards, factors[self.row_to_rollout], options
        )
        return row_rewards, rollout_rewards
