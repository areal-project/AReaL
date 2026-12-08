# SPDX-License-Identifier: Apache-2.0

"""Grouped policy/MTP gradient clipping and MTP displacement LR rescaling.

Motivation (Section 3.5 & 9.5):
- The MTP draft head's gradient norm (~21.6) is typically ~27x larger than the
  policy backbone's gradient norm (~0.81). Global clipping lets the draft head
  dictate the clip scale and crushes policy updates by ~22x.
- Grouped clipping (``AREAL_MTP_GRAD_CLIP=grouped``) clips policy parameters and
  MTP parameters independently using ``sub.config.clip_grad``, and checks
  skip-update / overflow solely on the policy norm.
- Under AdamW, scaling gradients by a constant is largely absorbed by
  ``m / sqrt(v)``. Displacement rescaling (``T41_MTP_LR_MULT=k``) therefore
  amplifies the post-step parameter displacement directly:
      theta <- theta_snap + k * (theta - theta_snap)
  without modifying Adam's first/second moments (``m``, ``v``).
- When MindSpeed ``swap_optimizer=True`` is active, the authoritative fp32
  master weights live on CPU (device storage may be resized to 0 between swaps).
  We synchronize swap events, update the CPU fp32 authority copy first, and copy
  back once to the device bf16 model parameter.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import wraps
from typing import Any

import torch

from areal.engine.megatron_utils.frozen_mtp import is_mtp_key
from areal.infra.platforms import current_platform
from areal.utils import logging

logger = logging.getLogger("MTPGradClip")


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower()


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw.strip())


@dataclass(frozen=True)
class MtpOptPatchConfig:
    grad_clip_mode: str = "global"
    lr_mult: float = 1.0

    @classmethod
    def from_env(cls) -> MtpOptPatchConfig:
        mode = _env_str("AREAL_MTP_GRAD_CLIP", "global")
        if mode not in ("global", "grouped"):
            raise ValueError(
                f"Unsupported AREAL_MTP_GRAD_CLIP={mode!r}; expected 'global' or 'grouped'."
            )
        lr_mult = _env_float("T41_MTP_LR_MULT", 1.0)
        if not math.isfinite(lr_mult) or lr_mult <= 0.0:
            raise ValueError(f"T41_MTP_LR_MULT must be finite and > 0, got {lr_mult}.")
        return cls(grad_clip_mode=mode, lr_mult=lr_mult)


def collect_mtp_param_ids(models: list[torch.nn.Module]) -> set[int]:
    """Return ``id(param)`` for every parameter whose name matches ``is_mtp_key``."""
    mtp_ids: set[int] = set()
    for model in models:
        for name, param in model.named_parameters():
            if is_mtp_key(name):
                mtp_ids.add(id(param))
    return mtp_ids


def _iter_sub_optimizers(optimizer: Any) -> list[Any]:
    chained = getattr(optimizer, "chained_optimizers", None)
    if chained is not None:
        return list(chained)
    return [optimizer]


def _extract_model_to_main_pairs(
    sub_opt: Any,
) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
    """Return ``(model_param, main_param_or_None)`` pairs managed by ``sub_opt``.

    Supports Megatron ``DistributedOptimizer`` / ``Float16OptimizerWithFloat16Params``
    as well as plain PyTorch optimizers (used in standalone unit tests).
    """
    pairs: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    # 1. Megatron DistributedOptimizer / Float16OptimizerWithFloat16Params float16 groups
    model_f16 = getattr(sub_opt, "model_float16_groups", None)
    main_f16 = getattr(sub_opt, "shard_fp32_from_float16_groups", None)
    if main_f16 is None:
        main_f16 = getattr(sub_opt, "fp32_from_float16_groups", None)
    if model_f16 is not None:
        for g_idx, m_group in enumerate(model_f16):
            fp32_group = main_f16[g_idx] if (main_f16 is not None and g_idx < len(main_f16)) else None
            for p_idx, m_p in enumerate(m_group):
                fp32_p = fp32_group[p_idx] if (fp32_group is not None and p_idx < len(fp32_group)) else None
                pairs.append((m_p, fp32_p))

    # 2. Megatron fp32 groups (if any)
    model_f32 = getattr(sub_opt, "model_fp32_groups", None)
    main_f32 = getattr(sub_opt, "shard_fp32_groups", None)
    if main_f32 is None:
        main_f32 = getattr(sub_opt, "fp32_from_fp32_groups", None)
    if model_f32 is not None:
        for g_idx, m_group in enumerate(model_f32):
            fp32_group = main_f32[g_idx] if (main_f32 is not None and g_idx < len(main_f32)) else None
            for p_idx, m_p in enumerate(m_group):
                fp32_p = fp32_group[p_idx] if (fp32_group is not None and p_idx < len(fp32_group)) else None
                pairs.append((m_p, fp32_p))

    if pairs:
        return pairs

    # 3. Fallback: plain PyTorch optimizer
    for group in getattr(sub_opt, "param_groups", []):
        for p in group.get("params", []):
            pairs.append((p, p))
    return pairs


def _split_main_params(
    sub_opt: Any,
    mtp_model_param_ids: set[int],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Split optimizer main parameters into ``(policy_params, mtp_params)``."""
    policy_params: list[torch.Tensor] = []
    mtp_params: list[torch.Tensor] = []
    seen: set[int] = set()

    for m_p, main_p in _extract_model_to_main_pairs(sub_opt):
        target = main_p if main_p is not None else m_p
        if id(target) in seen:
            continue
        seen.add(id(target))
        if id(m_p) in mtp_model_param_ids:
            mtp_params.append(target)
        else:
            policy_params.append(target)

    # Also include any remaining params returned by get_parameters() not yet classified.
    get_params = getattr(sub_opt, "get_parameters", None)
    if callable(get_params):
        for p in get_params():
            if id(p) in seen:
                continue
            seen.add(id(p))
            if id(p) in mtp_model_param_ids:
                mtp_params.append(p)
            else:
                policy_params.append(p)

    return policy_params, mtp_params


def _get_param_grad(p: torch.Tensor) -> torch.Tensor | None:
    grad = getattr(p, "main_grad", None)
    if grad is None:
        grad = p.grad
    return grad


def clip_param_group_fp32(
    params: list[torch.Tensor],
    max_norm: float,
    *,
    norm_type: float = 2.0,
    sub_opt: Any = None,
) -> float:
    """Clip a single parameter group's gradients in FP32 and return its pre-clip total norm.

    Uses Megatron-Core's distributed ``clip_grad_by_total_norm_fp32`` when
    available on ``sub_opt``; falls back to pure-PyTorch FP32 norm clipping for
    standalone unit tests or plain PyTorch optimizers.
    """
    if not params:
        return 0.0

    # Prefer Megatron-Core distributed clipping when running inside Megatron.
    if sub_opt is not None and hasattr(sub_opt, "get_grad_stats_parallel_group"):
        try:
            from megatron.core.optimizer.clip_grads import (
                clip_grad_by_total_norm_fp32,
                get_grad_norm_fp32,
            )

            grads_for_norm = [
                _get_param_grad(p) for p in params if _get_param_grad(p) is not None
            ]
            if not grads_for_norm:
                return 0.0
            grad_stats_group = sub_opt.get_grad_stats_parallel_group()
            total_norm = get_grad_norm_fp32(
                grads_for_norm,
                norm_type=norm_type,
                grad_stats_parallel_group=grad_stats_group,
            )
            if max_norm > 0.0:
                clip_grad_by_total_norm_fp32(
                    params,
                    max_norm=max_norm,
                    total_norm=total_norm,
                )
            return float(total_norm)
        except ImportError:
            pass

    # Pure PyTorch FP32 fallback (also used for unit testing).
    grads = [_get_param_grad(p) for p in params if _get_param_grad(p) is not None]
    if not grads:
        return 0.0
    if norm_type == float("inf"):
        total_norm = max(float(g.detach().float().abs().max().item()) for g in grads)
    else:
        sq_sum = sum(float(g.detach().float().norm(norm_type).item()) ** norm_type for g in grads)
        total_norm = sq_sum ** (1.0 / norm_type)

    if max_norm > 0.0 and total_norm > max_norm and math.isfinite(total_norm):
        clip_coef = max_norm / (total_norm + 1e-6)
        for g in grads:
            g.detach().mul_(clip_coef)
    return float(total_norm)


def clip_grads_grouped(
    policy_params: list[torch.Tensor],
    mtp_params: list[torch.Tensor],
    max_norm: float,
    *,
    norm_type: float = 2.0,
    sub_opt: Any = None,
) -> tuple[float, float]:
    """Clip policy and MTP gradient groups independently with ``max_norm``.

    Returns ``(policy_grad_norm, mtp_grad_norm)``.
    """
    policy_norm = clip_param_group_fp32(
        policy_params, max_norm, norm_type=norm_type, sub_opt=sub_opt
    )
    mtp_norm = clip_param_group_fp32(
        mtp_params, max_norm, norm_type=norm_type, sub_opt=sub_opt
    )
    return policy_norm, mtp_norm


def _synchronize_swap_optimizer(sub_opt: Any) -> None:
    """Wait for any pending MindSpeed swap-optimizer events before touching CPU master weights."""
    for attr in ("swap_event", "swap_out_event", "swap_in_event", "event"):
        ev = getattr(sub_opt, attr, None)
        if ev is not None and hasattr(ev, "synchronize"):
            ev.synchronize()
    swap_events = getattr(sub_opt, "swap_events", None)
    if isinstance(swap_events, (list, tuple)):
        for ev in swap_events:
            if ev is not None and hasattr(ev, "synchronize"):
                ev.synchronize()
    try:
        current_platform.synchronize()
    except Exception:
        pass


def _find_cpu_authority_tensor(
    sub_opt: Any,
    model_param: torch.Tensor,
    main_param: torch.Tensor | None,
) -> torch.Tensor | None:
    """Locate the CPU fp32 authority tensor when ``swap_optimizer=True``."""
    # Case 1: main_param itself lives on CPU (standard MindSpeed SwapOptimizer layout).
    if main_param is not None and main_param.device.type == "cpu" and main_param.numel() > 0:
        return main_param
    # Case 2: MindSpeed SwapOptimizer may store CPU backup on param or optimizer dict.
    for attr in ("cpu_data", "cpu_param", "_cpu_tensor"):
        t = getattr(main_param, attr, None) if main_param is not None else None
        if isinstance(t, torch.Tensor) and t.device.type == "cpu":
            return t
    swap_map = getattr(sub_opt, "param_to_cpu_param", None)
    if isinstance(swap_map, dict):
        if main_param is not None and main_param in swap_map:
            return swap_map[main_param]
        if model_param in swap_map:
            return swap_map[model_param]
    return None


@dataclass
class _MtpParamSnapshot:
    model_param: torch.Tensor
    main_param: torch.Tensor | None
    cpu_authority: torch.Tensor | None
    snap_fp32: torch.Tensor


class MtpDisplacementRescaler:
    """Snapshot MTP parameters pre-step and rescale displacement post-step.

    Applies ``theta <- theta_snap + k * (theta - theta_snap)`` ONLY when the
    optimizer step succeeded (skipped steps are untouched) and NEVER modifies
    Adam's ``exp_avg`` / ``exp_avg_sq`` moments.
    """

    def __init__(
        self,
        sub_opt: Any,
        mtp_model_param_ids: set[int],
        *,
        lr_mult: float = 1.0,
        swap_optimizer: bool = False,
    ) -> None:
        self.sub_opt = sub_opt
        self.mtp_model_param_ids = mtp_model_param_ids
        self.lr_mult = float(lr_mult)
        self.swap_optimizer = swap_optimizer
        self._snapshots: list[_MtpParamSnapshot] = []
        self.last_param_delta_norm: float = 0.0

    def _mtp_pairs(self) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        return [
            (m_p, main_p)
            for m_p, main_p in _extract_model_to_main_pairs(self.sub_opt)
            if id(m_p) in self.mtp_model_param_ids
        ]

    @torch.no_grad()
    def capture_snapshot(self) -> None:
        self._snapshots.clear()
        if self.swap_optimizer:
            _synchronize_swap_optimizer(self.sub_opt)
        for m_p, main_p in self._mtp_pairs():
            cpu_auth = (
                _find_cpu_authority_tensor(self.sub_opt, m_p, main_p)
                if self.swap_optimizer
                else None
            )
            if cpu_auth is not None:
                snap = cpu_auth.detach().float().clone()
            elif main_p is not None and main_p.numel() > 0:
                snap = main_p.detach().float().clone()
            else:
                snap = m_p.detach().float().clone()
            self._snapshots.append(
                _MtpParamSnapshot(
                    model_param=m_p,
                    main_param=main_p,
                    cpu_authority=cpu_auth,
                    snap_fp32=snap,
                )
            )

    @torch.no_grad()
    def apply_after_step(self, update_successful: bool) -> float:
        """Apply displacement rescaling after a successful step; return L2 param delta."""
        if not update_successful or not self._snapshots:
            self._snapshots.clear()
            self.last_param_delta_norm = 0.0
            return 0.0

        if self.swap_optimizer:
            _synchronize_swap_optimizer(self.sub_opt)

        k = self.lr_mult
        delta_sq_sum = 0.0

        for item in self._snapshots:
            m_p = item.model_param
            main_p = item.main_param
            snap = item.snap_fp32

            # Re-check CPU authority after swap-out in case tensor was re-bound.
            cpu_auth = (
                _find_cpu_authority_tensor(self.sub_opt, m_p, main_p)
                if self.swap_optimizer
                else item.cpu_authority
            )

            if cpu_auth is not None:
                # CPU/Swap mode (Section 9.5):
                # 1) update fp32 CPU authority copy in-place;
                # 2) single copy back to device bf16 model parameter.
                cur_fp32 = cpu_auth.detach().float()
                if k != 1.0:
                    new_fp32 = snap + k * (cur_fp32 - snap)
                    cpu_auth.copy_(new_fp32.to(dtype=cpu_auth.dtype))
                else:
                    new_fp32 = cur_fp32
                delta_sq_sum += float((new_fp32 - snap).pow(2).sum().item())

                if (
                    m_p is not cpu_auth
                    and m_p.numel() == cpu_auth.numel()
                    and m_p.untyped_storage().size() > 0
                ):
                    m_p.data.copy_(cpu_auth.to(device=m_p.device, dtype=m_p.dtype))
            else:
                target = (
                    main_p
                    if (main_p is not None and main_p.numel() > 0 and main_p.untyped_storage().size() > 0)
                    else m_p
                )
                if target.numel() == 0 or target.untyped_storage().size() == 0:
                    continue
                if k != 1.0:
                    if target.dtype == torch.float32:
                        target.data.sub_(snap).mul_(k).add_(snap)
                        new_fp32 = target.detach()
                    else:
                        new_fp32 = snap + k * (target.detach().float() - snap)
                        target.data.copy_(new_fp32.to(dtype=target.dtype))
                else:
                    new_fp32 = target.detach().float()
                delta_sq_sum += float((new_fp32 - snap).pow(2).sum().item())

                if (
                    m_p is not target
                    and m_p.numel() == target.numel()
                    and m_p.untyped_storage().size() > 0
                ):
                    m_p.data.copy_(target.detach().to(device=m_p.device, dtype=m_p.dtype))

        # Trigger distributed-optimizer param all-gather when main params are sharded
        # across DP ranks so every rank's bf16 model param reflects the rescaled fp32 shard.
        if k != 1.0:
            copy_fn = getattr(self.sub_opt, "_copy_main_params_to_model_params", None)
            if callable(copy_fn):
                has_sharded = any(
                    (
                        (it.cpu_authority is not None and it.cpu_authority.numel() != it.model_param.numel())
                        or (
                            it.main_param is not None
                            and it.main_param is not it.model_param
                            and it.main_param.numel() != it.model_param.numel()
                        )
                    )
                    for it in self._snapshots
                )
                if has_sharded:
                    copy_fn()

        self._snapshots.clear()
        self.last_param_delta_norm = math.sqrt(delta_sq_sum)
        return self.last_param_delta_norm


def install_mtp_optimizer_patches(
    optimizer: Any,
    models: list[torch.nn.Module],
    *,
    swap_optimizer: bool = False,
    cfg: MtpOptPatchConfig | None = None,
) -> bool:
    """Patch Megatron optimizer for grouped clipping and MTP displacement rescaling.

    No-op when ``AREAL_MTP_GRAD_CLIP=global`` and ``T41_MTP_LR_MULT=1.0``.
    """
    cfg = cfg or MtpOptPatchConfig.from_env()
    if cfg.grad_clip_mode != "grouped" and cfg.lr_mult == 1.0:
        return False

    if getattr(optimizer, "_areal_mtp_opt_patched", False):
        return True

    mtp_param_ids = collect_mtp_param_ids(models)
    if not mtp_param_ids:
        logger.warning(
            "MTP optimizer patch requested (clip=%s, lr_mult=%s) but no MTP "
            "parameters matched is_mtp_key(); skipping.",
            cfg.grad_clip_mode,
            cfg.lr_mult,
        )
        return False

    stats_store: dict[str, float] = {}
    optimizer._areal_mtp_opt_stats = stats_store

    for sub_opt in _iter_sub_optimizers(optimizer):
        sub_opt._areal_mtp_opt_stats = stats_store

        # 1. Grouped gradient clipping (replaces sub_opt.clip_grad_norm).
        if cfg.grad_clip_mode == "grouped" and hasattr(sub_opt, "clip_grad_norm"):
            orig_clip = sub_opt.clip_grad_norm

            @wraps(orig_clip)
            def _grouped_clip_grad_norm(clip_grad: float, _sub=sub_opt):
                policy_params, mtp_params = _split_main_params(_sub, mtp_param_ids)
                if not mtp_params:
                    return orig_clip(clip_grad)
                policy_norm, mtp_norm = clip_grads_grouped(
                    policy_params,
                    mtp_params,
                    max_norm=clip_grad,
                    sub_opt=_sub,
                )
                stats_store["policy_grad_norm"] = policy_norm
                stats_store["mtp_grad_norm"] = mtp_norm
                # Skip-update / Megatron return norm tracks ONLY policy_norm (Section 9.5).
                return policy_norm

            sub_opt.clip_grad_norm = _grouped_clip_grad_norm

        # 2. Post-step displacement rescaling (hooks step_with_ready_grads or step).
        if cfg.lr_mult != 1.0 or cfg.grad_clip_mode == "grouped":
            rescaler = MtpDisplacementRescaler(
                sub_opt,
                mtp_param_ids,
                lr_mult=cfg.lr_mult,
                swap_optimizer=swap_optimizer,
            )
            step_attr = (
                "step_with_ready_grads"
                if hasattr(sub_opt, "step_with_ready_grads")
                else "step"
            )
            orig_step = getattr(sub_opt, step_attr)

            @wraps(orig_step)
            def _wrapped_step(*args, _orig=orig_step, _rescaler=rescaler, **kwargs):
                _rescaler.capture_snapshot()
                result = _orig(*args, **kwargs)
                if isinstance(result, tuple):
                    update_ok = bool(result[0])
                elif isinstance(result, bool):
                    update_ok = result
                else:
                    update_ok = True
                delta = _rescaler.apply_after_step(update_ok)
                stats_store["mtp_param_delta"] = delta
                return result

            setattr(sub_opt, step_attr, _wrapped_step)

    optimizer._areal_mtp_opt_patched = True
    logger.info(
        "Installed MTP optimizer patches: grad_clip=%s, lr_mult=%s, "
        "swap_optimizer=%s, mtp_params=%d",
        cfg.grad_clip_mode,
        cfg.lr_mult,
        swap_optimizer,
        len(mtp_param_ids),
    )
    return True
