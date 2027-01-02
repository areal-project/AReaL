# SPDX-License-Identifier: Apache-2.0

"""Future-KL Influenced Policy Optimization (https://arxiv.org/abs/2603.19835)."""

import math
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from areal.api.cli_args import (
    FipoConfig,
    RejectionSamplingConfig,
    validate_fipo_options,
)
from areal.utils.functional.functional import (
    _ppo_loss_after_rejection,
    apply_rejection_sampling,
)
from areal.utils.functional.loss_aggregation import PolicyGradientReduction

__all__ = [
    "FipoConfig",
    "FipoInfluenceResult",
    "compute_discounted_future_kl",
    "compute_fipo_influence",
    "fipo_loss_fn",
]


@dataclass(frozen=True)
class FipoInfluenceResult:
    """Detached token diagnostics and averages over active response tokens."""

    influence_weight: torch.Tensor
    future_kl: torch.Tensor
    clip_mask: torch.Tensor
    safety_mask: torch.Tensor
    participation_mask: torch.Tensor
    fipo_future_kl_mean: float
    fipo_influence_weight_mean: float
    fipo_safety_keep_ratio: float
    fipo_clipfrac: float


def _disable_autocast(device: torch.device) -> AbstractContextManager:
    if torch.amp.autocast_mode.is_autocast_available(device.type):
        return torch.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _max_exp_input(dtype: torch.dtype) -> float:
    # Rounding log(finfo.max) to float32 can itself make exp overflow.
    info = torch.finfo(dtype)
    return math.log(info.max) * (1 - info.eps)


def _packed_offsets(x: torch.Tensor, cu_seqlens: torch.Tensor | None) -> torch.Tensor:
    if (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 1
        or cu_seqlens.dtype == torch.bool
        or cu_seqlens.is_floating_point()
        or cu_seqlens.is_complex()
    ):
        raise ValueError("Packed FIPO requires a nonempty 1D integer cu_seqlens tensor")
    offsets = cu_seqlens.to(dtype=torch.long)
    valid = (
        (offsets[0] == 0)
        & (offsets[-1] == x.numel())
        & (offsets[1:] >= offsets[:-1]).all()
    )
    message = "cu_seqlens must start at 0, be non-decreasing and end at the token count"
    if offsets.is_cuda:
        torch._assert_async(valid, message)
    elif not valid:
        raise ValueError(message)
    return offsets.to(x.device)


def _packed_local_sums(
    chunks: torch.Tensor, ids: torch.Tensor, kernel: torch.Tensor
) -> torch.Tensor:
    """Only chunks crossing a sequence boundary need a separate masked kernel."""
    homogeneous = (ids[:, 0] == ids[:, -1]) & (ids[:, 0] >= 0)
    # Reuse indices across gathers and writes instead of expanding boolean
    # indices (and synchronizing on the number of selected chunks) each time.
    interior = homogeneous.nonzero(as_tuple=True)[0]
    boundary = (~homogeneous).nonzero(as_tuple=True)[0]
    local = torch.empty_like(chunks)
    if interior.numel():
        local[interior] = chunks[interior] @ kernel.T
    if boundary.numel():
        sid = ids[boundary]
        same = (sid[:, :, None] == sid[:, None, :]) & (sid[:, :, None] >= 0)
        local[boundary] = torch.bmm(
            kernel.unsqueeze(0) * same, chunks[boundary].unsqueeze(-1)
        ).squeeze(-1)
    return local


def compute_discounted_future_kl(
    token_kl: torch.Tensor,
    loss_mask: torch.Tensor,
    decay_rate: float,
    *,
    cu_seqlens: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Inclusive discounted suffix sums for padded rows or packed sequences.

    Masked positions consume a discount step but neither contribute nor receive
    a value. Only the first sum of each block must cross the block boundary.
    """
    FipoConfig.validate_scan(decay_rate, chunk_size)
    if token_kl.shape != loss_mask.shape or token_kl.ndim not in (1, 2):
        raise ValueError("token_kl and loss_mask must have matching 1D or 2D shapes")
    device = token_kl.device
    ids = None
    if token_kl.ndim == 1:
        lengths = _packed_offsets(token_kl, cu_seqlens).diff()
        ids = torch.arange(lengths.numel(), device=device).repeat_interleave(
            lengths, output_size=token_kl.numel()
        )
    dtype = torch.float64 if token_kl.dtype == torch.float64 else torch.float32
    with _disable_autocast(device):
        valid = loss_mask.bool()
        x = torch.where(valid, token_kl.to(dtype), 0.0)
        if not x.numel():
            return x

        length = x.size(-1)
        width = min(chunk_size, length)
        pad = (-length) % width
        pos = torch.arange(width, dtype=dtype, device=device)
        dist = pos[None, :] - pos[:, None]
        log_gamma = -math.log(2.0) / decay_rate
        # The diagonal is exactly one even if log_gamma is -inf.
        kernel = torch.where(
            dist == 0, 1.0, torch.exp(log_gamma * dist.clamp_min(1))
        ).triu()
        tail = torch.exp(log_gamma * (width - pos))
        chunks = F.pad(x, (0, pad)).reshape(-1, (length + pad) // width, width)
        if ids is None:
            local = chunks @ kernel.T
        else:
            ids = F.pad(ids, (0, pad), value=-1).reshape(-1, width)
            local = _packed_local_sums(chunks[0], ids, kernel).unsqueeze(0)

        out = torch.empty_like(local)
        out[:, -1] = local[:, -1]
        for m in range(local.size(1) - 2, -1, -1):
            carry = out[:, m + 1, :1] * tail
            if ids is not None:
                carry_sid = ids[m + 1, 0]
                same_as_next = (ids[m] == carry_sid) & (carry_sid >= 0)
                carry = torch.where(same_as_next, carry, 0.0)
            out[:, m] = local[:, m] + carry
        sums = out.flatten(1)[:, :length].reshape_as(x)
        return torch.where(valid, sums, 0.0)


@torch.no_grad()
def compute_fipo_influence(
    logprobs: torch.Tensor,
    proximal_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    config: FipoConfig | None = None,
    *,
    c_clip: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> FipoInfluenceResult:
    """Compute stop-gradient influence before applying the PPO surrogate."""
    if logprobs.ndim not in (1, 2) or not (
        logprobs.shape == proximal_logprobs.shape == advantages.shape == loss_mask.shape
    ):
        raise ValueError("FIPO inputs must have matching 1D or 2D shapes")
    validate_fipo_options(c_clip=c_clip)
    config = FipoConfig() if config is None else FipoConfig.from_config(config)
    dtype = torch.float64 if logprobs.dtype == torch.float64 else torch.float32
    with _disable_autocast(logprobs.device):
        valid = loss_mask.bool()
        current = torch.where(valid, logprobs.to(dtype), 0.0)
        proximal = torch.where(valid, proximal_logprobs.to(dtype), 0.0)
        adv = torch.where(valid, advantages.to(dtype), 0.0)
        bound = config.max_future_kl
        raw_log_ratio = current - proximal
        participation = valid
        if config.dual_clip_participation_mask and c_clip is not None:
            participation = valid & (raw_log_ratio <= math.log(c_clip))

        # A Dual-Clip outlier can still receive influence from later tokens.
        log_ratio = raw_log_ratio.clamp(-bound, bound)
        future_kl = compute_discounted_future_kl(
            torch.where(participation, log_ratio, 0.0),
            valid,
            config.decay_rate,
            cu_seqlens=cu_seqlens,
            chunk_size=config.chunk_size,
        )
        exp_bound = min(bound, _max_exp_input(dtype))
        weight = torch.where(valid, future_kl.clamp(-bound, exp_bound).exp(), 0.0)
        clip_mask = torch.zeros_like(valid)
        if config.clip_range is not None:
            lower = 1.0 if config.clip_high_only else max(0.0, 1.0 - config.clip_range)
            upper = 1.0 + config.clip_range
            clip_mask = valid & ((weight < lower) | (weight > upper))
            weight = torch.where(valid, weight.clamp(lower, upper), 0.0)
        safety_mask = torch.zeros_like(valid)
        if config.safety_threshold is not None:
            safety_mask = (
                valid & (adv < 0) & (raw_log_ratio > math.log(config.safety_threshold))
            )
            weight = torch.where(
                safety_mask, weight.clamp(config.safety_min_weight, 1.0), weight
            )

        # Normalize before summing: several finite, unclipped weights can overflow.
        count = valid.sum().clamp_min(1)
        total, influence_mean, protected, clipped, denom = torch.stack(
            (
                future_kl.sum(),
                (weight / count).sum(),
                safety_mask.sum(),
                clip_mask.sum(),
                count,
            )
        ).tolist()
        return FipoInfluenceResult(
            influence_weight=weight,
            future_kl=future_kl,
            clip_mask=clip_mask,
            safety_mask=safety_mask,
            participation_mask=participation,
            fipo_future_kl_mean=total / denom,
            fipo_influence_weight_mean=influence_mean,
            fipo_safety_keep_ratio=1.0 - protected / denom,
            fipo_clipfrac=clipped / denom,
        )


def fipo_loss_fn(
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
    fipo_config: FipoConfig | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply detached future-KL weights after rejection and before PPO clipping."""
    validate_fipo_options(
        c_clip=c_clip, importance_sampling_level=importance_sampling_level
    )
    stat_mask = loss_mask.bool()
    safe_prox = torch.where(stat_mask, proximal_logprobs.detach(), 0.0)
    safe_old = torch.where(stat_mask, old_logprobs.detach(), 0.0)
    rs_result = None
    if rejection_sampling is not None:
        if logprobs.ndim == 1 and rejection_sampling.level == "sequence":
            cu_seqlens = _packed_offsets(logprobs, cu_seqlens)
        rs_result = apply_rejection_sampling(
            safe_prox, safe_old, loss_mask, cu_seqlens, rejection_sampling
        )
    active = stat_mask if rs_result is None else rs_result.loss_mask.bool()
    result = compute_fipo_influence(
        logprobs,
        proximal_logprobs,
        advantages,
        active,
        fipo_config,
        c_clip=c_clip,
        cu_seqlens=cu_seqlens,
    )
    safe_adv = torch.where(active, advantages.detach(), 0.0)
    weighted = safe_adv * result.influence_weight
    dtype = result.influence_weight.dtype
    loss, stat = _ppo_loss_after_rejection(
        logprobs=torch.where(stat_mask, logprobs.to(dtype), 0.0),
        proximal_logprobs=safe_prox,
        old_logprobs=safe_old,
        advantages=weighted,
        eps_clip=eps_clip,
        eps_clip_higher=eps_clip_higher,
        c_clip=c_clip,
        orig_loss_mask=stat_mask,
        rs_result=rs_result,
        importance_sampling_level=importance_sampling_level,
        cu_seqlens=cu_seqlens,
        pg_reduction=pg_reduction,
        max_log_ratio=_max_exp_input(dtype),
    )
    stat.update(
        fipo_future_kl=result.future_kl,
        fipo_influence_weight=result.influence_weight,
        fipo_clip_mask=result.clip_mask,
        fipo_safety_mask=result.safety_mask,
        fipo_participation_mask=result.participation_mask,
        fipo_future_kl_mean=result.fipo_future_kl_mean,
        fipo_influence_weight_mean=result.fipo_influence_weight_mean,
        fipo_safety_keep_ratio=result.fipo_safety_keep_ratio,
        fipo_clipfrac=result.fipo_clipfrac,
    )
    return loss, stat
