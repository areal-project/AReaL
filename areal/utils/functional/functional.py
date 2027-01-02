# SPDX-License-Identifier: Apache-2.0

import functools
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from areal.api.cli_args import RejectionSamplingConfig
from areal.utils.data import KLEstimator
from areal.utils.functional.loss_aggregation import (
    PolicyGradientReduction,
    TokenMean,
)


@torch.no_grad()
def masked_normalization(
    x: torch.Tensor,
    mask: torch.Tensor | None = None,
    dim=None,
    unbiased=False,
    eps=1e-5,
    high_precision=True,
    all_reduce=True,
    reduce_group=None,
):
    dtype = torch.float64 if high_precision else torch.float32
    x = x.to(dtype)
    if dim is None:
        dim = tuple(range(len(x.shape)))
    if mask is None:
        factor = torch.tensor(
            np.prod([x.shape[d] for d in dim]), dtype=dtype, device=x.device
        )
    else:
        mask = mask.to(dtype)
        x = x * mask
        factor = mask.sum(dim, keepdim=True)
    x_sum = x.sum(dim=dim, keepdim=True)
    x_sum_sq = x.square().sum(dim=dim, keepdim=True)
    if dist.is_initialized() and all_reduce:
        dist.all_reduce(factor, op=dist.ReduceOp.SUM, group=reduce_group)
        dist.all_reduce(x_sum, op=dist.ReduceOp.SUM, group=reduce_group)
        dist.all_reduce(
            x_sum_sq,
            op=dist.ReduceOp.SUM,
            group=reduce_group,
        )
    mean = x_sum / factor
    meansq = x_sum_sq / factor
    var = meansq - mean**2
    if unbiased:
        var *= factor / (factor - 1)
    return ((x - mean) / (var.sqrt() + eps)).float()


def _compute_sequence_level_ratio_and_advantages(
    log_ratio: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute sequence-level geometric mean ratios and average advantages per sequence (GSPO).

    Args:
        log_ratio: Log of probability ratios (logprobs - proximal_logprobs)
        advantages: Per-token advantages
        loss_mask: Boolean mask indicating valid tokens
        cu_seqlens: Cumulative sequence lengths. Required for 1D tensors (packed format).
            Shape: [batch_size + 1], where cu_seqlens[i] marks the start of sequence i.
            For a single sequence, use cu_seqlens=torch.tensor([0, seq_len]).

    Returns:
        ratio: Sequence-level importance sampling ratios (broadcast to all tokens)
        advantages: Sequence-averaged advantages (broadcast to all tokens)
            Note: We use mean instead of sum to keep gradient magnitude independent
            of sequence length. When multiplied by ratio and summed over tokens,
            this gives the correct total gradient contribution per sequence.
    """
    # Handle both 1D (packed) and 2D (padded) tensor shapes
    if log_ratio.ndim == 1:
        # For 1D tensors (packed format), cu_seqlens is required
        if cu_seqlens is None:
            raise ValueError(
                "cu_seqlens is required for 1D tensors (packed format). "
                "In AReaL, 1D tensors are produced by pack_tensor_dict() and always have cu_seqlens. "
                "For a single sequence, use cu_seqlens=torch.tensor([0, seq_len], dtype=torch.int32)."
            )

        # Packed sequences: use cu_seqlens boundaries
        batch_size = cu_seqlens.shape[0] - 1
        seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        # Create sequence index for each token: [0,0,0,1,1,2,2,2,2,...]
        sequence_idx = torch.arange(
            batch_size, device=log_ratio.device
        ).repeat_interleave(seq_lengths)

        # Use scatter_add for vectorized summation per sequence (faster than Python loop)
        masked_log_ratio = torch.where(loss_mask, log_ratio, 0.0)
        log_ratio_sum_per_seq = torch.zeros(
            batch_size, device=log_ratio.device, dtype=log_ratio.dtype
        ).scatter_add_(0, sequence_idx, masked_log_ratio)

        masked_advantages = torch.where(loss_mask, advantages, 0.0)
        advantages_sum_per_seq = torch.zeros(
            batch_size, device=advantages.device, dtype=advantages.dtype
        ).scatter_add_(0, sequence_idx, masked_advantages)

        valid_count_per_seq = (
            torch.zeros(batch_size, device=loss_mask.device, dtype=torch.int32)
            .scatter_add_(0, sequence_idx, loss_mask.int())
            .clamp(min=1)
        )

        # Compute sequence-level means
        log_ratio_mean_per_seq = log_ratio_sum_per_seq / valid_count_per_seq.to(
            log_ratio.dtype
        )
        adv_mean_per_seq = advantages_sum_per_seq / valid_count_per_seq.to(
            advantages.dtype
        )

        # Broadcast sequence-level values back to token-level
        ratio = torch.exp(log_ratio_mean_per_seq)[sequence_idx]
        ratio = torch.where(loss_mask, ratio, 0.0)

        advantages = adv_mean_per_seq[sequence_idx]
        advantages = torch.where(loss_mask, advantages, 0.0)
    else:
        # For 2D tensors (padded sequences)
        # Input shape: [batch_size, seq_len]
        # Compute mean log ratio over sequence length for each sample
        seq_log_ratio_mean = torch.where(loss_mask, log_ratio, 0.0).sum(dim=1) / (
            loss_mask.sum(dim=1).clamp(min=1)
        )
        # Broadcast back to original shape: each sequence gets its own geometric mean ratio
        ratio = torch.exp(seq_log_ratio_mean.unsqueeze(1).expand_as(log_ratio))
        # Apply mask
        ratio = torch.where(loss_mask, ratio, 0.0)

        # Average token advantages per sequence
        # This ensures gradient magnitude is independent of sequence length
        seq_lengths = loss_mask.sum(dim=-1, keepdim=True).clamp(min=1)
        masked_advantages = torch.where(loss_mask, advantages, 0.0)
        advantages = (
            masked_advantages.sum(dim=-1, keepdim=True) / seq_lengths
        ).expand_as(log_ratio)
        advantages = torch.where(loss_mask, advantages, 0.0)

    return ratio, advantages


@dataclass
class RejectionSamplingResult:
    """Result of rejection sampling, used by ppo_actor_loss_fn.

    Attributes:
        loss_mask: Updated loss mask (mask mode) or original loss mask (clamp mode).
        behave_imp_weight: Importance weight (clamped in clamp mode, raw in mask mode).
        filtered_fraction: Fraction of valid tokens that were filtered/clamped (for logging).
    """

    loss_mask: torch.Tensor
    behave_imp_weight: torch.Tensor
    filtered_fraction: float


def _check_bounds(
    metric: torch.Tensor, config: RejectionSamplingConfig
) -> torch.Tensor:
    """Check if metric values are within configured bounds.

    Args:
        metric: Per-token or per-sequence metric values.
        config: Rejection sampling configuration with upper and optional lower bounds.

    Returns:
        Boolean tensor, True where metric is within bounds.
    """
    if config.lower is not None:
        return (metric >= config.lower) & (metric <= config.upper)
    else:
        return metric <= config.upper


def _rejection_log_ratio(proximal: torch.Tensor, old: torch.Tensor) -> torch.Tensor:
    # Upcast before subtraction and neutralize e.g. -inf - (-inf).
    log_ratio = proximal.float() - old.float()
    return torch.where(torch.isfinite(log_ratio), log_ratio, 0.0)


def _sequence_rejection_bounds(
    values: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    config: RejectionSamplingConfig,
    *,
    compute_weight: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compare sequence metrics to bounds and optionally return geometric weights."""
    valid = loss_mask.bool()
    sequence_idx = None
    batch_size = loss_mask.shape[0]
    if loss_mask.ndim == 1:
        if cu_seqlens is None:
            raise ValueError(
                "cu_seqlens is required for 1D packed tensors "
                "in sequence-level filtering."
            )
        batch_size = cu_seqlens.shape[0] - 1
        seq_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        sequence_idx = torch.arange(batch_size, device=values.device).repeat_interleave(
            seq_lengths, output_size=loss_mask.numel()
        )

    def broadcast(per_seq: torch.Tensor) -> torch.Tensor:
        if sequence_idx is None:
            return per_seq.expand_as(loss_mask)
        return per_seq[sequence_idx]

    def masked_sum() -> torch.Tensor:
        masked = torch.where(valid, values, 0.0)
        if sequence_idx is None:
            return masked.sum(dim=-1, keepdim=True)
        return values.new_zeros(batch_size).scatter_add_(0, sequence_idx, masked)

    if config.agg == "max":
        masked = values.masked_fill(~valid, float("-inf"))
        if sequence_idx is None:
            aggregate = masked.max(dim=-1, keepdim=True).values
        else:
            aggregate = values.new_full((batch_size,), float("-inf")).scatter_reduce_(
                0, sequence_idx, masked, reduce="amax"
            )
    elif config.agg in ("sum", "mean"):
        aggregate = masked_sum()
    else:
        raise ValueError(f"Unknown agg method: {config.agg}")

    # Ratio thresholds use the configured aggregation in log space. PG always
    # weights by the geometric mean, even for sum and max thresholds.
    weight = None
    need_mean = config.agg == "mean" or compute_weight
    if need_mean or config.agg == "max":
        if sequence_idx is None:
            count = loss_mask.sum(dim=-1, keepdim=True)
        else:
            count = loss_mask.new_zeros(batch_size, dtype=torch.int32).scatter_add_(
                0, sequence_idx, loss_mask.int()
            )
        if config.agg == "max":
            # All-masked sequences have no valid maximum.
            aggregate = torch.where(count == 0, 0.0, aggregate)
        if need_mean:
            total = masked_sum() if config.agg == "max" else aggregate
            mean = total / count.clamp(min=1)
            if config.agg == "mean":
                aggregate = mean
            if compute_weight:
                weight = torch.exp(mean)

    if config.metric == "ratio":
        metric = (
            weight
            if config.agg == "mean" and weight is not None
            else torch.exp(aggregate)
        )
    else:
        metric = aggregate
    in_bounds = broadcast(_check_bounds(metric, config))
    return in_bounds, broadcast(weight) if weight is not None else None


def _rejection_bounds(
    proximal_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    config: RejectionSamplingConfig,
    *,
    compute_weight: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Return the bounds decision and optional PG weights. Token clamping needs no decision."""
    if proximal_logprobs.shape != old_logprobs.shape:
        raise ValueError(
            f"proximal_logprobs shape {proximal_logprobs.shape} != "
            f"old_logprobs shape {old_logprobs.shape}"
        )
    if proximal_logprobs.shape != loss_mask.shape:
        raise ValueError(
            f"proximal_logprobs shape {proximal_logprobs.shape} != "
            f"loss_mask shape {loss_mask.shape}"
        )
    if proximal_logprobs.ndim not in (1, 2):
        raise ValueError(
            f"Expected 1D (packed) or 2D (padded) tensors, "
            f"got ndim={proximal_logprobs.ndim}"
        )

    proximal = proximal_logprobs.detach()
    old = old_logprobs.detach()
    if config.metric == "ratio":
        values = _rejection_log_ratio(proximal, old)
        if config.level == "token":
            ratio = torch.exp(values)
            if config.action == "clamp":
                return None, ratio
            return _check_bounds(ratio, config), ratio if compute_weight else None
    elif config.metric in ("kl_k1", "kl_k2", "kl_k3"):
        values = KLEstimator._compute_approx_kl(
            log_probs=proximal,
            log_probs_base=old,
            kl_estimator=config.metric.removeprefix("kl_"),
            apply_clamp=False,
        )
    elif config.metric == "binary_kl":
        # KPop rejects a token when either direction exceeds the threshold.
        values = torch.maximum(
            compute_binary_kl_divergence(proximal, old),
            compute_binary_kl_divergence(old, proximal),
        )
    else:
        raise ValueError(f"Unknown metric: {config.metric}")

    if config.level == "sequence":
        in_bounds, weight = _sequence_rejection_bounds(
            values,
            loss_mask,
            cu_seqlens,
            config,
            compute_weight=compute_weight and config.metric == "ratio",
        )
    else:
        in_bounds = _check_bounds(values, config)
        weight = None
    # KL thresholds never change the granularity of PG weights.
    if compute_weight and config.metric != "ratio":
        weight = torch.exp(_rejection_log_ratio(proximal, old))
    return in_bounds, weight


def compute_rejection_mask(
    proximal_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    config: RejectionSamplingConfig,
) -> torch.Tensor:
    """Filter a loss mask without computing PG weights or reading host scalars."""
    if config.action != "mask":
        return loss_mask
    in_bounds, _ = _rejection_bounds(
        proximal_logprobs,
        old_logprobs,
        loss_mask,
        cu_seqlens,
        config,
        compute_weight=False,
    )
    assert in_bounds is not None
    return (loss_mask.bool() & in_bounds).to(loss_mask.dtype)


def apply_rejection_sampling(
    proximal_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    loss_mask: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    config: RejectionSamplingConfig,
) -> RejectionSamplingResult:
    """Apply rejection sampling based on divergence between proximal and behavior policy.

    Supports two action modes:
    - 'mask': zero out loss_mask for tokens/sequences exceeding threshold (rejection)
    - 'clamp': clamp importance weight to bounds for tokens/sequences exceeding
      threshold (truncation, tokens still participate in gradient)

    Args:
        proximal_logprobs: Proximal policy log-probabilities,
            shape [batch, seq_len] (2D padded) or [total_tokens] (1D packed).
        old_logprobs: Behavior policy log-probabilities from inference engine,
            same shape as proximal_logprobs.
        loss_mask: Original loss mask (1 for valid tokens), same shape as proximal_logprobs.
        cu_seqlens: Cumulative sequence lengths for 1D packed format. Shape: [batch_size + 1].
            Required when inputs are 1D. None for 2D padded inputs.
        config: Configuration for rejection sampling.

    Returns:
        RejectionSamplingResult with updated loss_mask, behave_imp_weight, and filtered_fraction.
    """
    in_bounds, original_weight = _rejection_bounds(
        proximal_logprobs,
        old_logprobs,
        loss_mask,
        cu_seqlens,
        config,
        compute_weight=True,
    )
    assert original_weight is not None
    candidates = loss_mask.bool()
    if config.action == "mask":
        assert in_bounds is not None
        updated_mask = (candidates & in_bounds).to(loss_mask.dtype)
        behave_imp_weight = original_weight
        filtered = candidates & ~in_bounds
    else:
        updated_mask = loss_mask
        clamped = original_weight.clamp(
            min=config.lower if config.lower is not None else 0.0, max=config.upper
        )
        behave_imp_weight = (
            clamped
            if in_bounds is None
            else torch.where(in_bounds, original_weight, clamped)
        )
        # Count only weights that actually changed, even for sequence thresholds.
        filtered = candidates & (original_weight != behave_imp_weight)

    filtered_fraction = filtered.sum().item() / max(candidates.sum().item(), 1)
    return RejectionSamplingResult(
        loss_mask=updated_mask,
        behave_imp_weight=torch.where(updated_mask.bool(), behave_imp_weight, 0.0),
        filtered_fraction=filtered_fraction,
    )


def compute_binary_kl_divergence(
    log_p: torch.Tensor, log_q: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """KL(P||Q) for Bernoulli distributions parameterized by log-probabilities.
    Treats each element as a Bernoulli: P = [p, 1-p], Q = [q, 1-q].
    KL(P||Q) = p*log(p/q) + (1-p)*log((1-p)/(1-q))
    """
    p = torch.clamp(torch.exp(log_p), eps, 1.0 - eps)
    q = torch.clamp(torch.exp(log_q), eps, 1.0 - eps)
    # The upper clamp can round to one; use the zero-mass convention 0*log(0)=0.
    return (
        torch.special.xlogy(p, p)
        - torch.special.xlogy(p, q)
        + torch.special.xlog1py(1 - p, -p)
        - torch.special.xlog1py(1 - p, -q)
    )


def ppo_actor_loss_fn(
    logprobs: torch.Tensor,
    proximal_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float,
    loss_mask: torch.Tensor,
    eps_clip_higher: float | None = None,
    c_clip: float | None = None,
    rejection_sampling: RejectionSamplingConfig | None = None,
    importance_sampling_level: str = "token",
    cu_seqlens: torch.Tensor | None = None,
    pg_reduction: PolicyGradientReduction | None = None,
) -> tuple[torch.Tensor, dict]:
    """PPO actor loss function with optional rejection sampling.

    The ``rejection_sampling`` parameter replaces the removed
    ``behave_imp_weight_cap`` / ``behave_imp_weight_mode``.

    - ``action='mask'``: modifies loss_mask before loss computation (rejection)
    - ``action='clamp'``: clamps importance weight to bounds (truncation)

    When decoupled loss is disabled:
    1. if recompute logp, both old_logprobs and proximal_logprobs are recomputed logp;
    2. if no recomputation, both old_logp and proximal_logprobs are produced by the inference backend.

    When decoupled loss is enabled, proximal_logprobs is the recomputed logp,
    old_logprobs is produced by the inference engine.

    Note: ``importance_sampling_level`` controls PPO ratio (π_θ/π_proximal)
    aggregation (GSPO), which is orthogonal to ``rejection_sampling.level``
    that controls staleness filtering (π_proximal/π_behave) granularity.

    Args:
        logprobs: Current policy log-probabilities (π_θ).
        proximal_logprobs: Proximal policy log-probabilities (π_proximal).
        old_logprobs: Behavior policy log-probabilities from inference (π_behave).
        advantages: Per-token advantage estimates.
        eps_clip: PPO clipping factor for policy ratio.
        loss_mask: Mask for valid tokens (1 = valid).
        eps_clip_higher: Upper clipping factor (decoupled clipping). None = use eps_clip.
        c_clip: Dual-Clip PPO factor (Ye et al., AAAI 2020, https://arxiv.org/abs/1912.09729),
            must be > 1.0. None disables dual clipping.
        rejection_sampling: Rejection sampling configuration. None disables filtering.
        importance_sampling_level: Level at which to compute importance sampling ratios.
            - 'token': Per-token ratios (standard PPO)
            - 'sequence': Sequence-level geometric mean of per-token ratios (GSPO)
        cu_seqlens: Cumulative sequence lengths for packed sequences (1D tensors).
            Required when inputs are 1D and importance_sampling_level='sequence'.
            Shape: [batch_size + 1], where cu_seqlens[i] marks the start of sequence i.
            Not needed for 2D padded inputs (sequences identified by batch dimension).
        pg_reduction: PolicyGradientReduction pairing loss aggregation with its
            engine weight. None uses the default token-mean reduction.
    """
    rs_result = None
    if rejection_sampling is not None:
        rs_result = apply_rejection_sampling(
            proximal_logprobs=proximal_logprobs,
            old_logprobs=old_logprobs,
            loss_mask=loss_mask,
            cu_seqlens=cu_seqlens,
            config=rejection_sampling,
        )
    return _ppo_loss_after_rejection(
        logprobs=logprobs,
        proximal_logprobs=proximal_logprobs,
        old_logprobs=old_logprobs,
        advantages=advantages,
        eps_clip=eps_clip,
        eps_clip_higher=eps_clip_higher,
        c_clip=c_clip,
        orig_loss_mask=loss_mask,
        rs_result=rs_result,
        importance_sampling_level=importance_sampling_level,
        cu_seqlens=cu_seqlens,
        pg_reduction=pg_reduction,
    )


def _ppo_loss_after_rejection(
    *,
    logprobs: torch.Tensor,
    proximal_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float,
    eps_clip_higher: float | None,
    c_clip: float | None,
    orig_loss_mask: torch.Tensor,
    rs_result: RejectionSamplingResult | None,
    importance_sampling_level: str,
    cu_seqlens: torch.Tensor | None,
    pg_reduction: PolicyGradientReduction | None,
    max_log_ratio: float | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply PPO clipping and reduction to ordinary or FIPO-weighted advantages."""
    # Rejection only narrows the numerator. Ratio statistics and the denominator
    # retain the original support so proximal reuse still reports mean weight 1.
    stat_loss_mask = orig_loss_mask
    loss_mask = orig_loss_mask
    if rs_result is not None:
        loss_mask = rs_result.loss_mask
        behave_imp_weight = rs_result.behave_imp_weight

    if importance_sampling_level == "sequence":
        # GSPO: Compute sequence-level geometric mean of probability ratios
        log_ratio = logprobs - proximal_logprobs
        ratio, advantages = _compute_sequence_level_ratio_and_advantages(
            log_ratio, advantages, loss_mask, cu_seqlens
        )
    elif importance_sampling_level == "token":
        # Standard PPO: per-token ratio
        log_ratio = torch.where(stat_loss_mask, logprobs - proximal_logprobs, 0.0)
        if max_log_ratio is not None:
            # Even a clipped token backpropagates 0 * inf through an overflowing exp.
            log_ratio = log_ratio.clamp_max(max_log_ratio)
        ratio = torch.where(stat_loss_mask, log_ratio.exp(), 0.0)
    else:
        raise ValueError(
            f"Invalid importance_sampling_level: {importance_sampling_level}. "
            "Must be 'token' or 'sequence'."
        )

    clipped_ratio = torch.clamp(
        ratio,
        1.0 - eps_clip,
        1.0 + (eps_clip if eps_clip_higher is None else eps_clip_higher),
    )

    pg_loss1 = -advantages * ratio
    pg_loss2 = -advantages * clipped_ratio
    clip_mask = pg_loss1.detach() < pg_loss2.detach()
    pg_loss = torch.max(pg_loss1, pg_loss2)
    if c_clip is not None:
        assert c_clip > 1.0, c_clip
        pg_loss3 = torch.sign(advantages) * c_clip * advantages
        dual_clip_mask = pg_loss3.detach() < pg_loss.detach()
        pg_loss = torch.min(pg_loss, pg_loss3)
    else:
        dual_clip_mask = torch.zeros_like(clip_mask)

    # Apply behavioural importance weight from rejection sampling
    if rs_result is not None:
        behave_approx_kl = proximal_logprobs.detach() - old_logprobs.detach()
        behave_mask = (behave_imp_weight > 0).logical_and(loss_mask.bool())
        behave_approx_kl = torch.where(behave_mask, behave_approx_kl, 0.0)
        pg_loss = pg_loss * behave_imp_weight

    logging_loss = pg_loss.detach()
    reduction = TokenMean(orig_loss_mask) if pg_reduction is None else pg_reduction
    pg_loss = reduction.aggregate(pg_loss, loss_mask)
    clip_mask.logical_and_(stat_loss_mask)
    dual_clip_mask.logical_and_(stat_loss_mask)
    # One host sync per microbatch: the count feeds three derived stats.
    n_stat_total = stat_loss_mask.numel()
    n_stat_valid = stat_loss_mask.count_nonzero().item()
    stat = dict(
        loss=logging_loss,
        importance_weight=ratio.detach(),
        approx_kl=(logprobs - proximal_logprobs).detach(),
        clip_mask=clip_mask,
        dual_clip_mask=dual_clip_mask,
        n_total_tokens=float(n_stat_total),
        n_valid_tokens=float(n_stat_valid),
        n_masked_tokens=float(n_stat_total - n_stat_valid),
        masked_token_ratio=1.0 - n_stat_valid / max(n_stat_total, 1),
    )

    if rs_result is not None:
        stat.update(
            behave_approx_kl=behave_approx_kl.detach(),
            behave_imp_weight=behave_imp_weight.detach(),
            behave_mask=behave_mask,
            rejection_loss_mask=loss_mask,
            filtered_fraction=rs_result.filtered_fraction,
        )
    return pg_loss, stat


def sapo_loss_fn(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    tau_pos: float,
    tau_neg: float,
    loss_mask: torch.Tensor,
    importance_sampling_level: str = "token",
    cu_seqlens: torch.Tensor | None = None,
    pg_reduction: PolicyGradientReduction | None = None,
) -> tuple[torch.Tensor, dict]:
    """SAPO (Soft Adaptive Policy Optimization) loss with asymmetric sigmoid gates.

    SAPO replaces PPO clipping with soft sigmoid gates, providing smooth gradients.
    Note: SAPO requires use_decoupled_loss=False.

    Args:
        logprobs: Current policy log probabilities
        old_logprobs: Old policy log probabilities
        advantages: Advantage values
        tau_pos: Temperature for positive advantages (higher = sharper gate)
        tau_neg: Temperature for negative advantages (higher = sharper gate)
        loss_mask: Mask for valid tokens
        importance_sampling_level: "token" or "sequence" level importance sampling
        cu_seqlens: Cumulative sequence lengths for sequence-level IS
        pg_reduction: PolicyGradientReduction pairing loss aggregation with its
            engine weight

    Returns:
        Tuple of (loss, statistics dict compatible with PPO)
    """
    if tau_pos <= 0 or tau_neg <= 0:
        raise ValueError("SAPO temperatures (tau_pos, tau_neg) must be positive.")
    advantages = advantages.detach()
    log_ratio = logprobs - old_logprobs

    if importance_sampling_level == "sequence":
        ratio, advantages = _compute_sequence_level_ratio_and_advantages(
            log_ratio, advantages, loss_mask, cu_seqlens
        )
    elif importance_sampling_level == "token":
        ratio = torch.exp(log_ratio)
    else:
        raise ValueError(
            f"Invalid importance_sampling_level: {importance_sampling_level}. "
            "Must be 'token' or 'sequence'."
        )

    # SAPO: Asymmetric sigmoid gates with 4/τ gradient normalization
    gate_pos = torch.sigmoid(tau_pos * (ratio - 1.0))
    gate_neg = torch.sigmoid(tau_neg * (ratio - 1.0))
    scale_pos = 4.0 / tau_pos
    scale_neg = 4.0 / tau_neg
    scaled_gate_pos = gate_pos * scale_pos
    scaled_gate_neg = gate_neg * scale_neg

    # Select gate based on advantage sign
    is_positive = advantages > 0
    soft_gate = torch.where(is_positive, scaled_gate_pos, scaled_gate_neg)

    # Compute loss
    pg_loss = -soft_gate * advantages
    logging_loss = pg_loss.detach()
    reduction = TokenMean(loss_mask) if pg_reduction is None else pg_reduction
    pg_loss = reduction.aggregate(pg_loss, loss_mask)

    # Return stat dict compatible with PPO (fake clip_mask for logging compatibility)
    stat = dict(
        loss=logging_loss,
        importance_weight=ratio.detach(),
        approx_kl=log_ratio.detach(),
        clip_mask=torch.zeros_like(loss_mask, dtype=torch.bool),  # SAPO doesn't clip
        dual_clip_mask=torch.zeros_like(loss_mask, dtype=torch.bool),
        # SAPO-specific stats (scaled gates for consistency)
        sapo_soft_gate=soft_gate.detach(),
        sapo_scaled_gate_pos=scaled_gate_pos.detach(),
        sapo_scaled_gate_neg=scaled_gate_neg.detach(),
    )

    return pg_loss, stat


def cispo_loss_fn(
    logprobs: torch.Tensor,
    proximal_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    eps_clip: float,
    loss_mask: torch.Tensor,
    eps_clip_higher: float | None = None,
    old_logprobs: torch.Tensor | None = None,
    rejection_sampling: RejectionSamplingConfig | None = None,
    cu_seqlens: torch.Tensor | None = None,
    pg_reduction: PolicyGradientReduction | None = None,
) -> tuple[torch.Tensor, dict]:
    """CISPO (Clipped IS-weight Policy Optimization) loss from MiniMax-M1.

    PPO/GRPO-style clipping zeroes the gradient of any token whose
    importance-sampling ratio leaves the clip band: ``min(r*A, clip(r)*A)`` is
    constant in theta there. MiniMax-M1 (https://arxiv.org/abs/2506.13585,
    Eq. 4-5) observes those are disproportionately low-probability "fork" tokens
    (``However``, ``Wait``, ...) that steer reasoning, and instead clips the IS
    *weight* under stop-gradient while keeping the gradient on every token's
    ``log pi_theta`` (the choice ScaleRL, https://arxiv.org/abs/2510.13786 Eq. 4,
    also adopts). Per token::

        ratio         = exp(logprobs - proximal_logprobs)
        ratio_clipped = clip(ratio, 1 - eps_clip, 1 + eps_clip_higher)   # stop-grad
        pg_loss       = -sg(ratio_clipped) * advantages * logprobs

    Advantages are never clipped. The clip bounds reuse the same delta-from-1
    convention as :func:`ppo_actor_loss_fn`. CISPO is canonically single-sided:
    pass ``eps_clip=1.0`` (lower bound 0) with ``eps_clip_higher=4.0`` for the
    wide MiniMax-M1 range. CISPO uses token-level importance weights; the
    policy-gradient loss can still be reduced with any supported aggregation.

    Decoupled loss: when ``rejection_sampling`` is set, the detached
    ``pi_proximal/pi_behave`` weight (from ``old_logprobs``) rescales each token's
    surrogate, mirroring :func:`ppo_actor_loss_fn`.

    Args:
        logprobs: Current policy log-probabilities (pi_theta), with autograd.
        proximal_logprobs: Proximal policy log-probabilities; enters only through
            the detached ratio path, so it carries no gradient.
        advantages: Per-token advantage estimates; detached on entry.
        eps_clip: Lower clipping delta from 1 (ratio lower bound ``1 - eps_clip``).
        loss_mask: Mask for valid tokens (1 = valid).
        eps_clip_higher: Upper clipping delta from 1 (ratio upper bound
            ``1 + eps_clip_higher``); must be positive -- the asymmetric upper
            clip is the defining knob of CISPO, so ``None`` is rejected.
        old_logprobs: Behavior policy log-probabilities (pi_behave) from inference.
            Required only when ``rejection_sampling`` is set (decoupled loss).
        rejection_sampling: Staleness filtering / off-policy correction config.
            None disables it (pure on-policy CISPO).
        cu_seqlens: Cumulative sequence lengths for 1D packed inputs; required when
            ``rejection_sampling.level == "sequence"``.
        pg_reduction: :class:`PolicyGradientReduction` implementing the aggregation;
            ``None`` uses the default token-mean reduction.

    Returns:
        ``(loss, stat)`` matching the PPO loss signature. ``stat['clip_mask']``
        flags tokens whose raw ratio left the band (CISPO never zeroes their
        loss, so band-exit -- not loss-affecting clip -- is the meaningful
        metric); ``stat['importance_weight']`` reports the unclipped ratio. When
        rejection sampling is active the ``behave_*`` keys are reported too.
    """
    if eps_clip_higher is None or eps_clip_higher <= 0:
        raise ValueError(
            "CISPO requires a positive eps_clip_higher; the asymmetric upper "
            f"clip is the defining knob (MiniMax-M1 Eq. 4-5). Got {eps_clip_higher!r}."
        )
    orig_loss_mask = loss_mask

    # Decoupled off-policy correction: the pi_proximal/pi_behave weight.
    if rejection_sampling is not None:
        rs_result = apply_rejection_sampling(
            proximal_logprobs=proximal_logprobs,
            old_logprobs=old_logprobs,
            loss_mask=loss_mask,
            cu_seqlens=cu_seqlens,
            config=rejection_sampling,
        )
        loss_mask = rs_result.loss_mask
        behave_imp_weight = rs_result.behave_imp_weight
        filtered_fraction = rs_result.filtered_fraction

    advantages = advantages.detach()

    # Stop-gradient on the clipped IS weight; gradient flows through logprobs only.
    log_ratio = (logprobs - proximal_logprobs).detach()
    ratio = torch.exp(log_ratio)
    ratio_clipped = torch.clamp(ratio, 1.0 - eps_clip, 1.0 + eps_clip_higher).detach()
    pg_loss = -ratio_clipped * advantages * logprobs

    if rejection_sampling is not None:
        # behave_imp_weight is detached at source -> still a valid policy gradient.
        behave_approx_kl = proximal_logprobs.detach() - old_logprobs.detach()
        behave_mask = (behave_imp_weight > 0).logical_and(loss_mask.bool())
        behave_approx_kl = torch.where(behave_mask, behave_approx_kl, 0.0)
        pg_loss = pg_loss * behave_imp_weight

    logging_loss = pg_loss.detach()
    reduction = TokenMean(orig_loss_mask) if pg_reduction is None else pg_reduction
    pg_loss = reduction.aggregate(pg_loss, loss_mask)

    clip_mask = (ratio_clipped != ratio).logical_and(loss_mask)
    stat = dict(
        loss=logging_loss,
        importance_weight=ratio.detach(),
        approx_kl=log_ratio,
        clip_mask=clip_mask,
        # CISPO has no dual clip; zeros keep the stat schema stable.
        dual_clip_mask=torch.zeros_like(loss_mask, dtype=torch.bool),
    )
    if rejection_sampling is not None:
        stat.update(
            behave_approx_kl=behave_approx_kl.detach(),
            behave_imp_weight=behave_imp_weight.detach(),
            behave_mask=behave_mask,
            rejection_loss_mask=loss_mask,
            filtered_fraction=filtered_fraction,
        )
    return pg_loss, stat


def dpo_pair_logratios(
    logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    cu_seqlens: torch.Tensor,
    loss_mask: torch.Tensor,
    valid_pairs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate per-sequence masked logprobs over a packed batch and pair them up.

    Sequences are packed and interleaved as ``[chosen_0, rejected_0, chosen_1,
    rejected_1, ...]``. ``loss_mask`` is shifted by one to align with
    next-token logprobs, and each sequence's final position is zeroed (no next
    token exists for it). Aggregation uses ``fp64`` scatter-add to avoid
    precision loss on long (~2k+ tok) pairs where ``fp32`` accumulation can
    flip the log-ratio sign.

    Returns:
        ``(policy_logps, ref_logps, completion_lens)`` each of shape ``(K, 2)``
        where ``K = valid_pairs.sum()``, column 0 is chosen, column 1 is
        rejected. ``completion_lens`` counts the shifted-mask response tokens
        per sequence (needed by IPO for per-token normalization).
    """
    device = logprobs.device

    shifted_mask = torch.zeros_like(loss_mask)
    if loss_mask.shape[0] > 1:
        shifted_mask[:-1] = loss_mask[1:]
    seqlens = cu_seqlens[1:] - cu_seqlens[:-1]
    shifted_mask.index_fill_(0, (cu_seqlens[1:] - 1)[seqlens > 0], False)

    n_seqs = seqlens.shape[0]
    seq_ids = torch.repeat_interleave(torch.arange(n_seqs, device=device), seqlens)
    masked = shifted_mask.to(dtype=logprobs.dtype)
    policy_logps = torch.zeros(n_seqs, dtype=torch.float64, device=device)
    ref_logps = torch.zeros(n_seqs, dtype=torch.float64, device=device)
    policy_logps.index_add_(0, seq_ids, (logprobs * masked).double())
    ref_logps.index_add_(0, seq_ids, (ref_logprobs * masked).double())

    completion_lens = torch.zeros(n_seqs, dtype=torch.float64, device=device)
    completion_lens.index_add_(0, seq_ids, shifted_mask.double())

    return (
        policy_logps.view(-1, 2)[valid_pairs],
        ref_logps.view(-1, 2)[valid_pairs],
        completion_lens.view(-1, 2)[valid_pairs],
    )


def dpo_preference_loss(
    logits: torch.Tensor, *, beta: float, loss_type: str = "sigmoid"
) -> torch.Tensor:
    """Per-pair preference loss from DPO log-ratio logits.

    For ``"sigmoid"``, ``logits`` is the un-normalized pair delta.
    For ``"ipo"``, ``logits`` must be **per-token averaged** (length-normalized)
    before being passed here, matching trl's confirmed-with-authors convention.
    """
    if loss_type == "sigmoid":
        return -torch.nn.functional.logsigmoid(beta * logits.float())
    if loss_type == "ipo":
        return (logits.float() - 1.0 / (2.0 * beta)) ** 2
    raise ValueError(f"Unsupported DPO loss_type: {loss_type!r}")


def _huber_loss(x: torch.Tensor, y: torch.Tensor, delta: float):
    diff = torch.abs(x - y)
    return torch.where(diff < delta, 0.5 * diff**2, delta * (diff - 0.5 * delta))


def _mse_loss(x: torch.Tensor, y: torch.Tensor):
    return 0.5 * (x - y) ** 2


def ppo_critic_loss_fn(
    value: torch.FloatTensor,
    old_value: torch.FloatTensor,
    target_value: torch.FloatTensor,
    value_eps_clip: float,
    loss_mask: torch.Tensor | None = None,
    loss_fn_type: str = "mse",
) -> tuple[torch.Tensor, dict]:
    """Compute PPO critic loss function given padded batch inputs.

    There is no shape requirements for the inputs, but they must have the same shape.
    Either [bs, max_seqlen] for batch padded inputs or [tot_seqlen] for padded inputs.

    Args:
        value (torch.FloatTensor): Values. The position of the final token is not included.
            (The whole generated sequence is not a state.)
        old_value (torch.FloatTensor): Old values.
        target_value (torch.FloatTensor): Returns computed by GAE.
        value_eps_clip (float): Clip ratio.
        loss_mask (Optional[torch.Tensor], optional): Mask for loss computation.
            1 if valid else 0. Defaults to None.
        loss_fn_type (str, optional): Type of loss function. Defaults to 'mse'.

    Returns:
        Tuple[torch.Tensor, Dict]: Scalar loss and statistics.
    """
    assert value.dtype == torch.float32
    assert old_value.dtype == torch.float32
    assert target_value.dtype == torch.float32

    if loss_fn_type == "huber":
        loss_fn = functools.partial(_huber_loss, delta=10.0)
    elif loss_fn_type == "mse":
        loss_fn = _mse_loss
    else:
        raise NotImplementedError(f"Unknown loss fn type: {loss_fn_type}")

    if target_value.is_inference():
        target_value = target_value.clone()  # clone a inference tensor

    value_loss_original = loss_fn(value, target_value)

    value_clipped = old_value + (value - old_value).clamp(
        -value_eps_clip, value_eps_clip
    )

    value_loss_clipped = loss_fn(value_clipped, target_value)

    value_loss = torch.max(value_loss_original, value_loss_clipped)

    with torch.no_grad():
        clip_mask = value_loss_clipped.detach() > value_loss_original.detach()
        if loss_mask is not None:
            clip_mask.logical_and_(loss_mask)

        stat = dict(clip_mask=clip_mask, loss=value_loss.detach())

    if loss_mask is not None:
        value_loss = (
            torch.where(loss_mask, value_loss, 0).sum() / loss_mask.count_nonzero()
        )
    else:
        value_loss = value_loss.mean()

    return value_loss, stat


# code modified from VERL: https://github.com/volcengine/verl/blob/main/verl/workers/reward_manager/dapo.py
def reward_overlong_penalty(
    data: dict[str, Any],
    overlong_tokens: int,
    overlong_penalty_factor: float,
    max_response_length: int,
) -> dict[str, Any]:
    reward_score = data["rewards"]
    input_ids = data["input_ids"]
    response_lengths = (data["loss_mask"].sum(dim=-1)).long()
    batch_size = input_ids.shape[0]
    for sample_idx in range(batch_size):
        reward_score_cur = reward_score[sample_idx]
        response_length_cur = response_lengths[sample_idx]
        expected_len = max_response_length - overlong_tokens
        exceed_len = response_length_cur - expected_len
        overlong_reward = min(
            -exceed_len / overlong_tokens * overlong_penalty_factor, 0
        )
        reward_score_cur += overlong_reward
        reward_score[sample_idx] = reward_score_cur

    data["rewards"] = reward_score
    return data
