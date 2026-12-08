# SPDX-License-Identifier: Apache-2.0

"""Success-gated reward shaping using retained rollout costs."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field, fields, replace
from typing import TYPE_CHECKING, Literal

import torch

from areal.api.cli_args import PPOActorConfig
from areal.trainer.ppo.advantage import OutcomeResult, OutcomeRewardInputs
from areal.trainer.ppo.turn_utils import turn_start_mask
from areal.utils import stats_tracker
from areal.utils.data import TrajBatchMeta, resolve_logical_rollout_rewards
from areal.utils.stats_tracker import ReduceType

if TYPE_CHECKING:
    from areal.experimental.openai.types import InteractionWithTokenLogpReward

CostMetric = Literal["turns", "response_tokens"]
FactorFormula = Literal["rational", "power"]
RewardComposition = Literal["binary", "reward_weighted"]
EFFICIENCY_OUTCOME = "examples.swe.efficiency.efficiency_outcome"
REWARD_VALIDATION_FAILED = "reward_validation_failed"


def add_reward_validation_mask(
    interactions: Mapping[str, InteractionWithTokenLogpReward],
) -> None:
    """Keep rejected outcomes distinct from valid discounted rows in binary mode."""
    for interaction in interactions.values():
        if not interaction.has_tensor_data:
            continue
        tensors = interaction.to_tensor_dict()
        tensors[REWARD_VALIDATION_FAILED] = torch.full_like(
            tensors["rewards"],
            "reward_validation_error" in (interaction.metadata or {}),
            dtype=torch.bool,
        )


@dataclass(frozen=True)
class EfficiencyOptions:
    """Options for weighting a rollout's task result by its generation cost."""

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
    """Per-rollout log factors divided by a common scale, with their inputs."""

    log_factors: torch.Tensor
    success: torch.Tensor
    costs: torch.Tensor
    reference_costs: torch.Tensor
    effective_strengths: torch.Tensor
    log_factor_scale: float = 1.0

    @property
    def factors(self) -> torch.Tensor:
        """Convert factors for a standalone metric."""
        return _materialize_factors(self.log_factors * self.log_factor_scale)

    @property
    def diagnostic_factors(self) -> torch.Tensor:
        """Keep raw component diagnostics within the positive FP32 range."""
        limits = torch.finfo(torch.float32)
        return (
            (self.log_factors * self.log_factor_scale)
            .clamp(min=math.log(limits.tiny * limits.eps), max=math.log(limits.max))
            .exp()
        )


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


def _materialize_factors(log_factors: torch.Tensor) -> torch.Tensor:
    factors = log_factors.exp().float()
    torch._assert_async(
        torch.all(torch.isfinite(factors) & (factors > 0)),
        "efficiency factors exceed float32 range; enable clipping or reduce strength or weights",
    )
    return factors


def combine_efficiency_log_factors(
    log_factors: Sequence[tuple[float, float, torch.Tensor]], options: EfficiencyOptions
) -> torch.Tensor:
    """Combine (weight, log scale, scaled log factor) terms, then apply clipping."""
    weighted_terms = []
    for weight, scale, log_factor in log_factors:
        coefficient = weight * scale
        log_factor = log_factor.double()
        if math.isfinite(coefficient):
            weighted_terms.append(coefficient * log_factor)
        else:
            # The two finite multipliers keep neutral factors at zero even
            # when their coefficient is larger than float64 can represent.
            weighted_terms.append((log_factor * weight) * scale)
    weighted_logs = torch.stack(weighted_terms)
    if options.combine == "min":
        log_factor = weighted_logs.amin(dim=0)
    else:
        log_factor = weighted_logs.sum(dim=0)
        if len(log_factors) > 1:
            coefficients = []
            for weight, scale, _ in log_factors:
                weight_mantissa, weight_exponent = math.frexp(weight)
                scale_mantissa, scale_exponent = math.frexp(scale)
                coefficients.append(
                    (weight_mantissa * scale_mantissa, weight_exponent + scale_exponent)
                )
            # Split the common power so both multipliers stay finite.
            max_scale_power = sys.float_info.max_exp - 1
            exponent = min(max(power for _, power in coefficients), 2 * max_scale_power)
            first_power = min(exponent, max_scale_power)
            scaled_sum = sum(
                math.ldexp(mantissa, power - exponent) * component.double()
                for (mantissa, power), (_, _, component) in zip(
                    coefficients, log_factors, strict=True
                )
            )
            restored = (scaled_sum * math.ldexp(1.0, first_power)) * math.ldexp(
                1.0, exponent - first_power
            )
            # Preserve finite sums when a much larger coefficient on a neutral
            # component would underflow a smaller contribution during rescaling.
            log_factor = torch.where(torch.isfinite(log_factor), log_factor, restored)
    torch._assert_async(
        torch.all(~torch.isnan(log_factor)),
        "combined efficiency factor is indeterminate; reduce component weights",
    )
    if options.factor_clip_enabled:
        log_factor = log_factor.clamp(
            math.log(options.factor_min), math.log(options.factor_max)
        )
    return _materialize_factors(log_factor)


def _success_log_factors(
    log_ratio: torch.Tensor, strength: torch.Tensor, options: EfficiencyOptions
) -> torch.Tensor:
    if options.formula == "rational":
        # The denominator is (1 - strength) + strength * exp(log_ratio).
        log_factor = -torch.logaddexp(
            torch.log1p(-strength), strength.log() + log_ratio
        )
    else:
        log_factor = -strength * log_ratio
    if options.factor_clip_enabled:
        log_factor = log_factor.clamp(
            min=math.log(options.factor_min), max=math.log(options.factor_max)
        )
    return log_factor.masked_fill(log_ratio == 0, 0.0)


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
    log_factors = torch.zeros_like(rewards, dtype=torch.float64)
    reference_costs = torch.zeros_like(rewards)
    strengths = torch.zeros_like(log_factors)
    # Keep the strength separate through combination so large logs can cancel.
    # Component-level clipping still needs the unscaled log.
    log_factor_scale = (
        options.strength
        if options.formula == "power"
        and not options.factor_clip_enabled
        and options.strength > 1.0
        else 1.0
    )

    offset = 0
    for size in group_sizes:
        group = slice(offset, offset + size)
        offset += size
        group_success = success[group]
        group_costs = costs[group].double()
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

        strength = log_factors.new_tensor(options.strength)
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

        log_strength = (
            strength if log_factor_scale == 1.0 else strength / log_factor_scale
        )
        log_factors[group] = torch.where(
            group_success, _success_log_factors(log_ratio, log_strength, options), 0.0
        )
        reference_costs[group] = torch.where(has_success, reference, 0.0)
        strengths[group] = strength

    return EfficiencyFactors(
        log_factors, success, costs, reference_costs, strengths, log_factor_scale
    )


@dataclass(frozen=True)
class EfficiencyBatch:
    """Logical rollout scores and the mapping from retained rows to rollouts."""

    row_rewards: torch.Tensor
    rewards: torch.Tensor
    group_sizes: list[int]
    row_to_rollout: torch.Tensor | None
    reward_validation_failed: torch.Tensor | None = None

    @classmethod
    def from_rows(
        cls,
        rewards: torch.Tensor,
        meta: TrajBatchMeta | None,
        *,
        validation_failed: torch.Tensor | None = None,
    ) -> EfficiencyBatch:
        if meta is None:
            raise ValueError(
                "efficiency requires rollout group sizes from concat_batch"
            )
        if rewards.ndim != 1:
            raise ValueError("efficiency requires one scalar reward per retained row")
        if validation_failed is not None and (
            not isinstance(validation_failed, torch.Tensor)
            or validation_failed.dtype != torch.bool
            or validation_failed.shape != rewards.shape
            or validation_failed.device != rewards.device
        ):
            raise ValueError(
                "reward_validation_failed must be a bool tensor aligned with rewards"
            )
        rewards = rewards.float()
        if meta.rollout_groups is None or all(
            group is None for group in meta.rollout_groups
        ):
            return cls(rewards, rewards, meta.traj_group_sizes, None, validation_failed)

        layout = resolve_logical_rollout_rewards(rewards, meta)
        row_to_rollout = layout.row_to_rollout
        torch._assert_async(
            torch.all(
                layout.explicit[row_to_rollout]
                | (rewards == layout.references[row_to_rollout])
            ),
            "split rollouts with differing row rewards require rollout_reward for efficiency",
        )
        return cls(
            rewards,
            layout.references,
            meta.logical_group_sizes,
            row_to_rollout,
            validation_failed,
        )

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
        if options.reward_composition == "binary":
            row_rewards = (
                rollout_rewards
                if self.row_to_rollout is None
                else rollout_rewards[self.row_to_rollout]
            )
            if self.reward_validation_failed is not None:
                row_rewards = row_rewards.masked_fill(
                    self.reward_validation_failed, 0.0
                )
            return row_rewards, (
                None if self.row_to_rollout is None else rollout_rewards
            )
        if self.row_to_rollout is None:
            return rollout_rewards, None
        row_rewards = compose_efficiency_rewards(
            self.row_rewards, factors[self.row_to_rollout], options
        )
        return row_rewards, rollout_rewards


def validate_efficiency_options(
    config: PPOActorConfig, **kwargs: object
) -> EfficiencyOptions:
    """Check that the selected actor normalization matches the efficiency objective."""
    if config.overlong_reward_penalty:
        raise ValueError("efficiency is incompatible with overlong_reward_penalty")
    if (
        config.reward_norm is None
        or config.reward_norm.mean_level != "group"
        or config.reward_norm.std_level is not None
    ):
        raise ValueError("efficiency requires group mean-only reward normalization")
    return EfficiencyOptions(**kwargs)


def efficiency_agent_kwargs(config: PPOActorConfig) -> dict[str, bool]:
    """Validate the selected efficiency plugin and opt into its binary mask."""
    shaping = config.advantage.outcome_reward_shaping
    if shaping is None or shaping.implementation != EFFICIENCY_OUTCOME:
        return {}
    options = validate_efficiency_options(config, **shaping.kwargs)
    if options.reward_composition == "binary":
        return {"export_reward_validation_mask": True}
    return {}


def efficiency_outcome(inputs: OutcomeRewardInputs, **kwargs: object) -> OutcomeResult:
    """Dotted callable entry point for outcome reward shaping."""
    options = validate_efficiency_options(inputs.config, **kwargs)
    return shape_efficiency_outcome(inputs, options=options)


def shape_efficiency_outcome(
    inputs: OutcomeRewardInputs, *, options: EfficiencyOptions
) -> OutcomeResult:
    """Shape raw task rewards using the response cost of each logical rollout."""
    data = inputs.data
    batch = EfficiencyBatch.from_rows(
        data["rewards"],
        inputs.meta,
        validation_failed=(
            data.get(REWARD_VALIDATION_FAILED)
            if options.reward_composition == "binary"
            else None
        ),
    )
    components = options.resolved_components
    log_factors = []
    metrics = {}
    for weight, component in components or ((1.0, options),):
        costs = collect_efficiency_costs(
            data["loss_mask"], data.get("turn_ids"), component.metric
        )
        result = compute_efficiency_factors(
            batch.rewards,
            batch.rollout_costs(costs),
            batch.group_sizes,
            component,
        )
        log_factors.append((weight, result.log_factor_scale, result.log_factors))
        prefix = f"efficiency_{component.metric}" if components else "efficiency"
        metrics.update(
            {
                f"{prefix}_cost": result.costs,
                f"{prefix}_reference_cost": result.reference_costs,
                f"{prefix}_effective_strength": result.effective_strengths.clamp_max(
                    torch.finfo(torch.float32).max
                ),
            }
        )
        if components:
            metrics[f"{prefix}_factor"] = result.diagnostic_factors
    factors = (
        combine_efficiency_log_factors(log_factors, options)
        if components
        else result.factors
    )
    record_efficiency_stats(factors, result.success, **metrics)
    rewards, references = batch.shape_rewards(factors, options)
    return OutcomeResult(rewards, references)
