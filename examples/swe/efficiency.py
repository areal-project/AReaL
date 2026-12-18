# SPDX-License-Identifier: Apache-2.0

"""Success-gated reward shaping using retained rollout costs."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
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
_MAX_FACTOR_PARAMETER = torch.finfo(torch.float32).max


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
class FactorOptions:
    """Settings shared by the single-cost formula and component overrides."""

    formula: FactorFormula = "rational"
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


@dataclass(frozen=True)
class EfficiencyComponent:
    metric: CostMetric
    weight: float
    factor: FactorOptions


@dataclass(frozen=True)
class EfficiencyOptions:
    """Parsed options for one outcome stage."""

    success_threshold: float
    reward_composition: RewardComposition
    combine: Literal["min", "product"]
    components: tuple[EfficiencyComponent, ...]
    has_explicit_components: bool
    factor_clip_enabled: bool
    factor_min: float
    factor_max: float


def _validate_finite_number(name: str, value: object) -> None:
    if type(value) in (int, float):
        try:
            if math.isfinite(value):
                return
        except OverflowError:
            pass
    raise ValueError(f"efficiency.{name} must be a finite number")


def _validate_factor_options(options: FactorOptions, *, active: bool) -> None:
    numeric_options = {
        "strength": options.strength,
        "difficulty_prior_success": options.difficulty_prior_success,
        "difficulty_prior_failure": options.difficulty_prior_failure,
        "difficulty_exponent": options.difficulty_exponent,
        "factor_min": options.factor_min,
        "factor_max": options.factor_max,
        "relative_dead_zone": options.relative_dead_zone,
    }
    for name, value in numeric_options.items():
        _validate_finite_number(name, value)
    for name in ("difficulty_aware", "factor_clip_enabled", "dead_zone_enabled"):
        if type(getattr(options, name)) is not bool:
            raise ValueError(f"efficiency.{name} must be boolean")
    if options.formula not in ("rational", "power"):
        raise ValueError("efficiency.formula must be rational or power")
    if options.strength < 0.0:
        raise ValueError("efficiency.strength must be non-negative")
    if active and options.strength > _MAX_FACTOR_PARAMETER:
        raise ValueError("efficiency strength must be at most the float32 maximum")
    if active and options.formula == "rational" and options.strength >= 1.0:
        raise ValueError("rational efficiency requires strength < 1")
    if (
        options.difficulty_prior_success <= 0.0
        or options.difficulty_prior_failure <= 0.0
    ):
        raise ValueError("efficiency difficulty priors must be positive")
    if options.difficulty_exponent < 0.0 or options.relative_dead_zone < 0.0:
        raise ValueError(
            "efficiency difficulty exponent and dead zone must be non-negative"
        )
    if not 0.0 < options.factor_min <= 1.0 <= options.factor_max:
        raise ValueError("efficiency factor bounds must satisfy 0 < min <= 1 <= max")


def _parse_components(
    components: Mapping[str, Mapping[str, object]], defaults: FactorOptions
) -> tuple[EfficiencyComponent, ...]:
    if components.keys() - {"turns", "response_tokens"}:
        raise ValueError("efficiency component names must be turns or response_tokens")
    resolved = []
    for metric in sorted(components):
        component = components[metric]
        if not isinstance(component, Mapping):
            raise ValueError(f"efficiency component {metric} must be a mapping")
        weight = component.get("weight", 1.0)
        enabled = component.get("enabled", True)
        if type(enabled) is not bool:
            raise ValueError("efficiency component enabled must be boolean")
        _validate_finite_number("component weight", weight)
        if weight < 0.0:
            raise ValueError("efficiency component weight must be non-negative")

        # An explicit null inherits the outer value. FactorOptions itself
        # defines which keys a component may override.
        overrides = {
            name: getattr(defaults, name, None) if value is None else value
            for name, value in component.items()
            if name not in ("enabled", "weight")
        }
        try:
            factor = replace(defaults, **overrides)
        except TypeError as exc:
            raise ValueError(
                f"unknown efficiency component options for {metric}: {exc}"
            ) from exc
        if enabled and weight > 0.0:
            if weight > _MAX_FACTOR_PARAMETER:
                raise ValueError(
                    "efficiency component weight must be at most the float32 maximum"
                )
            _validate_factor_options(factor, active=True)
            resolved.append(EfficiencyComponent(metric, float(weight), factor))
    if not resolved:
        raise ValueError(
            "efficiency requires at least one enabled, positive-weight component"
        )
    return tuple(resolved)


def parse_efficiency_options(
    *,
    metric: CostMetric = "turns",
    reward_composition: RewardComposition = "binary",
    success_threshold: float = 0.98,
    combine: Literal["min", "product"] = "min",
    components: Mapping[str, Mapping[str, object]] | None = None,
    **factor_kwargs: object,
) -> EfficiencyOptions:
    """Parse the flat plugin YAML and resolve inheritance once per stage invocation."""
    if components is not None and not isinstance(components, Mapping):
        raise ValueError("efficiency.components must be a mapping")
    if combine not in ("min", "product"):
        raise ValueError("efficiency.combine must be min or product")
    if metric not in ("turns", "response_tokens"):
        raise ValueError("efficiency.metric must be turns or response_tokens")
    if reward_composition not in ("binary", "reward_weighted"):
        raise ValueError(
            "efficiency.reward_composition must be binary or reward_weighted"
        )
    _validate_finite_number("success_threshold", success_threshold)
    if not 0.0 <= success_threshold <= 1.0:
        raise ValueError("efficiency.success_threshold must be within [0, 1]")
    if (
        reward_composition == "binary"
        and success_threshold < torch.finfo(torch.float32).tiny
    ):
        raise ValueError(
            "binary efficiency requires a positive normal float32 success_threshold"
        )
    defaults = FactorOptions(**factor_kwargs)
    _validate_factor_options(defaults, active=not components)
    parsed = (
        _parse_components(components, defaults)
        if components
        else (EfficiencyComponent(metric, 1.0, defaults),)
    )
    return EfficiencyOptions(
        success_threshold=success_threshold,
        reward_composition=reward_composition,
        combine=combine,
        components=parsed,
        has_explicit_components=bool(components),
        factor_clip_enabled=defaults.factor_clip_enabled,
        factor_min=defaults.factor_min,
        factor_max=defaults.factor_max,
    )


@dataclass(frozen=True)
class EfficiencyFactors:
    """Per-component results aligned with the logical rollout order."""

    log_factors: torch.Tensor
    success: torch.Tensor
    costs: torch.Tensor
    reference_costs: torch.Tensor
    effective_strengths: torch.Tensor

    @property
    def factors(self) -> torch.Tensor:
        """Convert factors for a standalone metric."""
        return _materialize_factors(self.log_factors)

    @property
    def diagnostic_factors(self) -> torch.Tensor:
        """Keep raw component diagnostics within the positive FP32 range."""
        limits = torch.finfo(torch.float32)
        return self.log_factors.clamp(
            min=math.log(limits.tiny * limits.eps), max=math.log(limits.max)
        ).exp()


def _validate_loss_mask(loss_mask: torch.Tensor) -> None:
    if loss_mask.ndim != 2:
        raise ValueError("efficiency requires a padded 2-D rollout loss_mask")
    if loss_mask.dtype != torch.bool:
        torch._assert_async(
            torch.all((loss_mask == 0) | (loss_mask == 1)),
            "efficiency rollout loss_mask must be binary",
        )


def _count_efficiency_costs(
    loss_mask: torch.Tensor, turn_ids: torch.Tensor | None, metric: CostMetric
) -> torch.Tensor:
    if metric == "turns":
        if turn_ids is None:
            raise ValueError("turn efficiency requires turn_ids")
        return turn_start_mask(loss_mask, turn_ids).sum(dim=-1)
    if metric == "response_tokens":
        return loss_mask.count_nonzero(dim=-1)
    raise ValueError(f"Unknown efficiency metric {metric!r}")


def _compose_efficiency_rewards(
    rewards: torch.Tensor,
    factors: torch.Tensor,
    options: EfficiencyOptions,
    *,
    success: torch.Tensor | None = None,
) -> torch.Tensor:
    if options.reward_composition == "binary":
        if success is None:
            success = rewards >= options.success_threshold
        rewards = success.float()
    shaped = rewards * factors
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


def _combine_efficiency_log_factors(
    log_factors: torch.Tensor, options: EfficiencyOptions
) -> torch.Tensor:
    # The magnitude of a positive FP32 cost log-ratio stays below 193.
    # FP32-bounded strengths and weights leave headroom for both FP64 terms.
    weights = log_factors.new_tensor(
        [component.weight for component in options.components], dtype=torch.float64
    )
    weighted = weights[:, None] * log_factors
    combined = weighted.amin(dim=0) if options.combine == "min" else weighted.sum(dim=0)
    if options.factor_clip_enabled:
        combined = combined.clamp(
            math.log(options.factor_min), math.log(options.factor_max)
        )
    return _materialize_factors(combined)


def _success_log_factors(
    log_ratio: torch.Tensor, strength: torch.Tensor, options: FactorOptions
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


def _successful_cost_medians(
    costs: torch.Tensor,
    success: torch.Tensor,
    sizes: torch.Tensor,
    max_group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-component group medians and the shared success counts."""
    positions = torch.arange(max_group_size, device=sizes.device)
    valid = positions < sizes[:, None]
    offsets = sizes.cumsum(0) - sizes
    indices = (offsets[:, None] + positions).masked_fill(~valid, 0)
    successful = success[indices] & valid
    counts = successful.sum(dim=-1)

    # Sort all components and groups together, with failures and padding last.
    padded = costs[:, indices].masked_fill(~successful, torch.inf)
    sorted_costs = torch.sort(padded, dim=-1).values
    middle = torch.stack(((counts - 1).clamp_min(0), counts), dim=-1) // 2
    medians = sorted_costs.gather(
        -1, middle.unsqueeze(0).expand(costs.shape[0], -1, -1)
    ).mean(dim=-1)
    return medians.masked_fill(counts == 0, 0.0), counts


def _compute_efficiency_factors(
    rewards: torch.Tensor,
    costs: torch.Tensor,
    group_sizes: Sequence[int],
    options: EfficiencyOptions,
) -> EfficiencyFactors:
    """Compute each component on the same padded groups of logical rollouts."""
    if rewards.ndim != 1 or costs.shape != (len(options.components), rewards.numel()):
        raise ValueError("efficiency costs must be one value per component and rollout")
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

    sizes = torch.tensor(group_sizes, dtype=torch.long, device=rewards.device)
    costs_fp64 = costs.double()
    medians, success_counts = _successful_cost_medians(
        costs_fp64, success, sizes, max(group_sizes)
    )
    has_success = success_counts > 0
    rollout_to_group = torch.repeat_interleave(
        torch.arange(len(group_sizes), device=rewards.device),
        sizes,
        output_size=rewards.numel(),
    )
    reference_costs = medians[:, rollout_to_group]
    safe_references = torch.where(has_success[rollout_to_group], reference_costs, 1.0)
    compared_costs = torch.where(success, costs_fp64, safe_references)
    log_ratios = (compared_costs / safe_references).log()

    sizes_fp64 = sizes.double()
    success_counts_fp64 = success_counts.double()
    strengths = []
    log_factors = []
    for component, log_ratio in zip(options.components, log_ratios, strict=True):
        factor = component.factor
        strength = sizes_fp64.new_full(sizes.shape, float(factor.strength))
        if factor.difficulty_aware:
            # Scaling before addition also handles priors near float64 max.
            prior_scale = max(
                1.0,
                float(factor.difficulty_prior_success),
                float(factor.difficulty_prior_failure),
            )
            prior_success = factor.difficulty_prior_success / prior_scale
            prior_failure = factor.difficulty_prior_failure / prior_scale
            rate = (success_counts_fp64 / prior_scale + prior_success) / (
                sizes_fp64 / prior_scale + prior_success + prior_failure
            )
            strength = strength * rate.pow(float(factor.difficulty_exponent))
        strength = torch.where(has_success, strength, 0.0)[rollout_to_group]
        if factor.dead_zone_enabled:
            log_ratio = (
                log_ratio.sign()
                * (log_ratio.abs() - float(factor.relative_dead_zone)).relu()
            )
        log_factors.append(
            torch.where(success, _success_log_factors(log_ratio, strength, factor), 0.0)
        )
        strengths.append(strength)

    return EfficiencyFactors(
        log_factors=torch.stack(log_factors),
        success=success,
        costs=costs,
        reference_costs=reference_costs.float(),
        effective_strengths=torch.stack(strengths),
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
    ) -> OutcomeResult:
        return self._shape_rewards(factors, options, success=None)

    def _shape_rewards(
        self,
        factors: torch.Tensor,
        options: EfficiencyOptions,
        *,
        success: torch.Tensor | None,
    ) -> OutcomeResult:
        rollout_rewards = _compose_efficiency_rewards(
            self.rewards, factors, options, success=success
        )
        references = None
        row_rewards = rollout_rewards
        if self.row_to_rollout is not None:
            references = rollout_rewards
            if options.reward_composition == "binary":
                row_rewards = rollout_rewards[self.row_to_rollout]
            else:
                row_rewards = _compose_efficiency_rewards(
                    self.row_rewards, factors[self.row_to_rollout], options
                )
        if (
            options.reward_composition == "binary"
            and self.reward_validation_failed is not None
        ):
            row_rewards = row_rewards.masked_fill(self.reward_validation_failed, 0.0)
        return OutcomeResult(rewards=row_rewards, normalization_rewards=references)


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
    return parse_efficiency_options(**kwargs)


def efficiency_agent_kwargs(
    config: PPOActorConfig, *, include_episode_reward: bool = False
) -> dict[str, bool]:
    """Validate the configured plugin and enable the export fields it consumes."""
    shaping = config.advantage.outcome_reward_shaping
    if shaping is None or shaping.implementation != EFFICIENCY_OUTCOME:
        return {}
    options = validate_efficiency_options(config, **shaping.kwargs)
    kwargs = {"export_episode_reward": True} if include_episode_reward else {}
    if options.reward_composition == "binary":
        kwargs["export_reward_validation_mask"] = True
    return kwargs


def efficiency_outcome(inputs: OutcomeRewardInputs, **kwargs: object) -> OutcomeResult:
    """Dotted callable entry point for outcome reward shaping."""
    options = validate_efficiency_options(inputs.config, **kwargs)
    return _shape_efficiency_outcome(inputs, options=options)


def _shape_efficiency_outcome(
    inputs: OutcomeRewardInputs, *, options: EfficiencyOptions
) -> OutcomeResult:
    """Shape raw task rewards using the response cost of each logical rollout."""
    data = inputs.data
    loss_mask = data["loss_mask"]
    turn_ids = data.get("turn_ids")
    _validate_loss_mask(loss_mask)
    batch = EfficiencyBatch.from_rows(
        data["rewards"],
        inputs.meta,
        validation_failed=(
            data.get(REWARD_VALIDATION_FAILED)
            if options.reward_composition == "binary"
            else None
        ),
    )
    costs = torch.stack(
        [
            batch.rollout_costs(
                _count_efficiency_costs(loss_mask, turn_ids, component.metric)
            )
            for component in options.components
        ]
    )
    result = _compute_efficiency_factors(
        batch.rewards, costs, batch.group_sizes, options
    )
    if options.has_explicit_components:
        factors = _combine_efficiency_log_factors(result.log_factors, options)
        diagnostic_factors = result.diagnostic_factors
    else:
        factors = result.factors[0]
        diagnostic_factors = None

    metrics = {}
    for index, component in enumerate(options.components):
        prefix = (
            f"efficiency_{component.metric}"
            if diagnostic_factors is not None
            else "efficiency"
        )
        metrics[f"{prefix}_cost"] = result.costs[index]
        metrics[f"{prefix}_reference_cost"] = result.reference_costs[index]
        metrics[f"{prefix}_effective_strength"] = result.effective_strengths[index]
        if diagnostic_factors is not None:
            metrics[f"{prefix}_factor"] = diagnostic_factors[index]

    with stats_tracker.scope("ppo_actor"):
        stats_tracker.stat_compact(
            torch.ones_like(result.success),
            ReduceType.AVG_MIN_MAX,
            efficiency_factor=factors,
            efficiency_success=result.success.float(),
            **metrics,
        )
    return batch._shape_rewards(factors, options, success=result.success)
