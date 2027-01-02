# SPDX-License-Identifier: Apache-2.0

"""Built-in token-loss functions, independent of configuration and reduction."""

from collections.abc import Mapping
from typing import Any

import torch

from areal.api.cli_args import (
    FipoConfig,
    RejectionSamplingConfig,
    validate_kl_loss_options,
)
from areal.trainer.mopd.loss import mopd_loss_fn
from areal.trainer.ppo.policy_loss import (
    _resolve_proximal_logp,
    compute_policy_surrogate,
)
from areal.trainer.ppo.stats import log_fipo_stats
from areal.utils import stats_tracker
from areal.utils.constants import PROX_LOGP_METHOD_RECOMPUTE, ProxLogpMethod
from areal.utils.functional.functional import compute_rejection_mask
from areal.utils.stats_tracker import ReduceType


def policy_loss(
    *,
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, Any],
    mask: torch.Tensor,
    eps_clip: float = 0.2,
    eps_clip_higher: float | None = None,
    c_clip: float | None = None,
    rejection_sampling: RejectionSamplingConfig | None = None,
    importance_sampling_level: str = "token",
    prox_logp_method: str = PROX_LOGP_METHOD_RECOMPUTE,
    use_sapo_loss: bool = False,
    sapo_tau_pos: float = 1.0,
    sapo_tau_neg: float = 1.05,
    use_cispo_loss: bool = False,
    use_fipo_loss: bool = False,
    fipo: FipoConfig | None = None,
    use_decoupled_loss: bool = False,
    use_score_centering: bool = False,
    advantages_key: str = "advantages",
    advantages: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute the configured policy surrogate without reduction or teacher terms."""
    # Teacher objectives are peers in the named interface, never implicit here.
    data = {
        key: value
        for key, value in batch.items()
        if key
        not in {
            "teacher_logp",
            "mopd_teacher_logp_sum",
        }
    }
    data["loss_mask"] = mask
    for key in ("logprobs", "prox_logp"):
        if data.get(key) is not None:
            data[key] = torch.where(mask, data[key].detach(), 0.0)
    if advantages is None:
        advantages = data[advantages_key]
    data["advantages"] = torch.where(mask, advantages.detach(), 0.0)
    correction = outputs.get("sc_correction") if use_score_centering else None
    if correction is not None:
        correction = torch.where(mask, correction, 0.0)
    loss, stat, effective_mask, _ = compute_policy_surrogate(
        torch.where(mask, outputs["logprobs"], 0.0),
        data,
        mask,
        _Unreduced(),
        eps_clip=eps_clip,
        eps_clip_higher=eps_clip_higher,
        c_clip=c_clip,
        rejection_sampling=rejection_sampling,
        importance_sampling_level=importance_sampling_level,
        current_version=batch.get("current_version"),
        prox_logp_method=prox_logp_method,
        use_sapo_loss=use_sapo_loss,
        sapo_tau_pos=sapo_tau_pos,
        sapo_tau_neg=sapo_tau_neg,
        use_cispo_loss=use_cispo_loss,
        use_fipo_loss=use_fipo_loss,
        fipo=fipo,
        use_decoupled_loss=use_decoupled_loss,
        use_score_centering=use_score_centering,
        sc_correction=correction,
    )
    stats_tracker.denominator(n_valid_tokens=effective_mask.bool())
    stats_tracker.stat(
        importance_weight=stat["importance_weight"].float(),
        approx_kl=stat["approx_kl"].float(),
        clip_ratio=stat["clip_mask"].float(),
        dual_clip_ratio=stat["dual_clip_mask"].float(),
        denominator="n_valid_tokens",
    )
    if use_fipo_loss:
        log_fipo_stats(stat, effective_mask)
    if correction is not None:
        stats_tracker.stat(
            sc_correction=correction.detach().float(), denominator="n_valid_tokens"
        )
    if "behave_mask" in stat:
        stats_tracker.denominator(n_retained_tokens=stat["behave_mask"])
        stats_tracker.stat(
            behave_imp_weight=stat["behave_imp_weight"].float(),
            denominator="n_retained_tokens",
        )
        stats_tracker.scalar(rs_filtered_fraction=stat["filtered_fraction"])
    return loss


class _Unreduced:
    def normalizer(self) -> torch.Tensor:
        raise RuntimeError("Token loss computation does not request a normalizer")

    def aggregate(
        self, loss: torch.Tensor, numerator_mask: torch.Tensor
    ) -> torch.Tensor:
        return torch.where(numerator_mask.bool(), loss, 0.0)


def entropy_loss(
    *,
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, Any],
    mask: torch.Tensor,
) -> torch.Tensor:
    """Negative entropy: a positive coefficient encourages exploration."""
    if (
        torch.is_grad_enabled()
        and outputs["logprobs"].requires_grad
        and not outputs["entropy"].requires_grad
    ):
        raise ValueError(
            "Entropy loss requires differentiable entropy; enable megatron.entropy_requires_grad for Megatron"
        )
    return -torch.where(mask, outputs["entropy"], 0.0)


def _rejection_mask(
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, Any],
    mask: torch.Tensor,
    rejection_sampling: RejectionSamplingConfig | None,
    prox_logp_method: str,
) -> torch.Tensor:
    """Filter a term's numerator without changing its prepared denominator."""
    if rejection_sampling is None or rejection_sampling.action != "mask":
        return mask
    logprobs = torch.where(mask, outputs["logprobs"].detach(), 0.0)
    old_logp = torch.where(mask, batch["logprobs"].detach(), 0.0)
    prox = batch.get("prox_logp")
    if ProxLogpMethod(prox_logp_method) == ProxLogpMethod.REUSE_TRAIN_LOGP:
        prox = logprobs
    elif prox is not None:
        prox = torch.where(mask, prox.detach(), 0.0)
    prox = _resolve_proximal_logp(
        prox_logp_gt=prox,
        prox_logp_method=prox_logp_method,
        old_logp=old_logp,
        logprobs=logprobs,
        versions=batch.get("versions"),
        current_version=batch.get("current_version"),
    )
    return compute_rejection_mask(
        proximal_logprobs=prox,
        old_logprobs=old_logp,
        loss_mask=mask,
        cu_seqlens=batch.get("cu_seqlens"),
        config=rejection_sampling,
    )


def reference_kl_loss(
    *,
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, Any],
    mask: torch.Tensor,
    kl_loss_type: str = "low_var_kl",
    kl_loss_clip: float | None = 10.0,
    rejection_sampling: RejectionSamplingConfig | None = None,
    prox_logp_method: str = PROX_LOGP_METHOD_RECOMPUTE,
) -> torch.Tensor:
    """Unweighted reference KL per token, shared with the standalone actor loss."""
    logprobs = outputs["logprobs"]
    ref_logp = batch.get("ref_logp")
    if ref_logp is None:
        raise ValueError(
            "Explicit reference KL requires 'ref_logp' in the training batch"
        )
    if ref_logp.shape != logprobs.shape:
        raise ValueError(
            f"ref_logp shape {tuple(ref_logp.shape)} must match "
            f"logprobs shape {tuple(logprobs.shape)}"
        )
    validate_kl_loss_options(kl_loss_type, kl_loss_clip)
    mask = _rejection_mask(
        outputs, batch, mask.bool(), rejection_sampling, prox_logp_method
    )
    calc_dtype = torch.float64 if logprobs.dtype == torch.float64 else torch.float32
    zeros = torch.zeros_like(logprobs, dtype=calc_dtype)
    # Detach ref_logp and sanitize masked entries before nonlinear ops so
    # non-finite values at inactive positions cannot produce 0 * inf = NaN grads.
    safe_logprobs = torch.where(mask, logprobs.to(calc_dtype), zeros)
    safe_ref_logp = torch.where(mask, ref_logp.detach().to(calc_dtype), zeros)
    # A pre-exp clamp would otherwise hide infinite scores on active tokens.
    torch._assert_async(
        (torch.isfinite(safe_logprobs) & torch.isfinite(safe_ref_logp)).all(),
        "Reference KL inputs must be finite at active tokens",
    )
    if kl_loss_type in ("low_var_kl", "k3"):
        log_ratio = torch.clamp(safe_ref_logp - safe_logprobs, min=-20.0, max=20.0)
        raw_token_kl = torch.expm1(log_ratio) - log_ratio
        if kl_loss_clip is not None:
            clipped_mask = (raw_token_kl.detach() > kl_loss_clip) & mask
            token_kl = torch.clamp(raw_token_kl, max=kl_loss_clip)
        else:
            clipped_mask = torch.zeros_like(mask)
            token_kl = raw_token_kl
    else:
        token_kl = 0.5 * (safe_logprobs - safe_ref_logp).square()
        clipped_mask = torch.zeros_like(mask)
    stats_tracker.stat_compact(mask, ReduceType.SUM, n_kl_tokens=mask.float())
    stats_tracker.stat_compact(
        mask,
        ReduceType.AVG_MIN_MAX,
        explicit_kl_loss=token_kl.detach().float(),
        explicit_kl_clip_ratio=clipped_mask.float(),
    )
    return token_kl


def mopd_loss(
    *,
    outputs: Mapping[str, torch.Tensor],
    batch: Mapping[str, Any],
    mask: torch.Tensor,
    importance_ratio_cap: float = 5.0,
    rejection_sampling: RejectionSamplingConfig | None = None,
    prox_logp_method: str = PROX_LOGP_METHOD_RECOMPUTE,
) -> torch.Tensor:
    """Multi-teacher distillation with independent reduction and coefficient."""
    behavior_logp = batch.get("mopd_behavior_logprobs")
    if behavior_logp is None:
        raise ValueError("Named MOPD requires immutable mopd_behavior_logprobs")
    normalization_mask = mask
    mask = _rejection_mask(outputs, batch, mask, rejection_sampling, prox_logp_method)
    loss, _ = mopd_loss_fn(
        logprobs=outputs["logprobs"],
        old_logprobs=behavior_logp,
        teacher_logp_sum=batch["mopd_teacher_logp_sum"],
        teacher_weight_sum=batch["mopd_teacher_weight_sum"],
        loss_mask=mask,
        normalization_mask=normalization_mask,
        importance_ratio_cap=importance_ratio_cap,
        reduction="none",
    )
    return loss


LOSS_FUNCTIONS = {
    "policy": policy_loss,
    "reference_kl": reference_kl_loss,
    "entropy": entropy_loss,
    "mopd": mopd_loss,
}
