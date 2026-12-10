# SPDX-License-Identifier: Apache-2.0

"""Grouped policy/MTP gradient clipping and decoupled absolute MTP learning rate.

Provides two orthogonal optimizer extensions when ``enable_mtp_training=True``:

1. **Decoupled MTP learning rate (``megatron.mtp_lr``)**:
   Places MTP draft-head parameters into dedicated ``param_groups`` inside the
   existing Megatron optimizer (via ``scale_lr_cond`` or ``config_overrides``),
   and locks those groups to the configured absolute ``mtp_lr`` (and optional
   ``mtp_weight_decay``) independent of ``actor.optimizer.lr`` and its LR
   scheduler. Works cleanly with ``DistributedOptimizer`` and ``swap_optimizer``
   without touching optimizer-private CPU buffers.

2. **Grouped gradient clipping (``megatron.mtp_grad_clip_mode='grouped'``)**:
   Because MTP distillation gradients are typically an order of magnitude larger
   than RL policy gradients, global gradient clipping suppresses policy updates.
   Grouped clipping intercepts ``optimizer.step()`` (where Megatron-Core inlines
   ``get_grad_norm`` and ``clip_grad_by_total_norm_fp32``), clips policy and MTP
   parameter groups independently with ``clip_grad``, and bases skip-update
   decisions solely on the policy norm.
"""

from __future__ import annotations

import copy
import inspect
import math
from functools import wraps
from typing import Any

import torch

from areal.engine.megatron_utils.frozen_mtp import is_mtp_key
from areal.utils import logging

logger = logging.getLogger("MTPOptimizer")


def _has_live_storage(tensor: torch.Tensor | None) -> bool:
    """Return True iff ``tensor`` has non-zero elements and allocated storage."""
    if tensor is None or tensor.numel() == 0:
        return False
    try:
        return tensor.untyped_storage().size() > 0
    except Exception:
        return False


def collect_mtp_param_ids(models: list[torch.nn.Module]) -> set[int]:
    """Return ``id(param)`` for every parameter matching ``is_mtp_key``."""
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
    """Return ``(model_param, main_param_or_None)`` pairs managed by ``sub_opt``."""
    pairs: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    model_f16 = getattr(sub_opt, "model_float16_groups", None)
    main_f16 = getattr(sub_opt, "shard_fp32_from_float16_groups", None)
    if main_f16 is None:
        main_f16 = getattr(sub_opt, "fp32_from_float16_groups", None)
    if model_f16 is not None:
        for g_idx, m_group in enumerate(model_f16):
            fp32_group = (
                main_f16[g_idx]
                if (main_f16 is not None and g_idx < len(main_f16))
                else None
            )
            for p_idx, m_p in enumerate(m_group):
                fp32_p = (
                    fp32_group[p_idx]
                    if (fp32_group is not None and p_idx < len(fp32_group))
                    else None
                )
                pairs.append((m_p, fp32_p))

    model_f32 = getattr(sub_opt, "model_fp32_groups", None)
    main_f32 = getattr(sub_opt, "shard_fp32_groups", None)
    if main_f32 is None:
        main_f32 = getattr(sub_opt, "fp32_from_fp32_groups", None)
    if model_f32 is not None:
        for g_idx, m_group in enumerate(model_f32):
            fp32_group = (
                main_f32[g_idx]
                if (main_f32 is not None and g_idx < len(main_f32))
                else None
            )
            for p_idx, m_p in enumerate(m_group):
                fp32_p = (
                    fp32_group[p_idx]
                    if (fp32_group is not None and p_idx < len(fp32_group))
                    else None
                )
                pairs.append((m_p, fp32_p))

    if pairs:
        return pairs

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


def build_mtp_optimizer_kwargs(
    get_optimizer_fn: Any,
    mcore_opt_config: Any,
    models: list[torch.nn.Module],
    *,
    mtp_lr: float,
    mtp_weight_decay: float | None = None,
) -> dict[str, Any]:
    """Build ``get_megatron_optimizer`` kwargs to isolate MTP ``param_groups``.

    Supports both Megatron-Core's ``scale_lr_cond`` / ``lr_mult`` signature
    (single ``DistributedOptimizer`` with dedicated MTP param groups) and the
    newer ``config_overrides`` (``ParamKey``) signature.
    """
    sig_params = inspect.signature(get_optimizer_fn).parameters

    if "scale_lr_cond" in sig_params:
        policy_lr = float(getattr(mcore_opt_config, "lr", 0.0) or 0.0)
        if policy_lr > 0.0 and abs(mtp_lr - policy_lr) > 1e-12:
            init_mult = mtp_lr / policy_lr
        else:
            # Non-1.0 sentinel guarantees Megatron places MTP parameters in a
            # distinct param_group even when policy_lr == 0 or mtp_lr == policy_lr;
            # apply_mtp_absolute_lr immediately sets the exact absolute mtp_lr.
            init_mult = 1.0001

        def _mtp_scale_lr_cond(name: str, param: torch.Tensor) -> bool:
            del param
            return is_mtp_key(name)

        kwargs: dict[str, Any] = {"scale_lr_cond": _mtp_scale_lr_cond}
        if "lr_mult" in sig_params:
            kwargs["lr_mult"] = init_mult
        return kwargs

    if "config_overrides" in sig_params:
        for model in models:
            for name, param in model.named_parameters():
                if is_mtp_key(name):
                    setattr(param, "_areal_is_mtp_param", True)
        try:
            from megatron.core.optimizer.optimizer_config import ParamKey
        except ImportError:
            from megatron.core.optimizer import ParamKey  # type: ignore[attr-defined]

        mtp_opt_cfg = copy.deepcopy(mcore_opt_config)
        mtp_opt_cfg.lr = float(mtp_lr)
        if hasattr(mtp_opt_cfg, "min_lr"):
            mtp_opt_cfg.min_lr = float(mtp_lr)
        if mtp_weight_decay is not None and hasattr(mtp_opt_cfg, "weight_decay"):
            mtp_opt_cfg.weight_decay = float(mtp_weight_decay)
        return {"config_overrides": {ParamKey(attr="_areal_is_mtp_param"): mtp_opt_cfg}}

    raise RuntimeError(
        "[MTP-OPT] get_megatron_optimizer supports neither 'scale_lr_cond' nor "
        f"'config_overrides'; available params: {sorted(sig_params.keys())}"
    )


def mark_and_validate_mtp_param_groups(
    optimizer: Any,
    models: list[torch.nn.Module],
) -> tuple[int, int]:
    """Tag MTP vs policy ``param_groups`` and fail closed if any group mixes both."""
    mtp_model_ids = collect_mtp_param_ids(models)
    num_mtp_groups = 0
    num_policy_groups = 0
    seen_groups: set[int] = set()

    for sub_opt in _iter_sub_optimizers(optimizer):
        policy_main, mtp_main = _split_main_params(sub_opt, mtp_model_ids)
        policy_main_ids = {id(p) for p in policy_main}
        mtp_main_ids = {id(p) for p in mtp_main}

        group_lists: list[list[dict[str, Any]]] = []
        if hasattr(sub_opt, "param_groups"):
            group_lists.append(list(sub_opt.param_groups))
        inner_opt = getattr(sub_opt, "optimizer", None)
        if inner_opt is not None and hasattr(inner_opt, "param_groups"):
            group_lists.append(list(inner_opt.param_groups))

        for groups in group_lists:
            for group in groups:
                if id(group) in seen_groups:
                    continue
                seen_groups.add(id(group))
                g_params = group.get("params", [])
                n_mtp = sum(1 for p in g_params if id(p) in mtp_main_ids)
                n_pol = sum(1 for p in g_params if id(p) in policy_main_ids)
                if n_mtp > 0 and n_pol > 0:
                    raise RuntimeError(
                        "[MTP-OPT] MTP and policy parameters are mixed in the same "
                        f"optimizer param_group (n_mtp={n_mtp}, n_policy={n_pol})."
                    )
                is_mtp_group = n_mtp > 0 or (
                    len(g_params) == 0 and group.get("lr_mult", 1.0) != 1.0
                )
                group["is_mtp"] = is_mtp_group
                if is_mtp_group:
                    num_mtp_groups += 1
                else:
                    num_policy_groups += 1

    return num_mtp_groups, num_policy_groups


def apply_mtp_absolute_lr(
    optimizer: Any,
    mtp_lr: float,
    mtp_weight_decay: float | None = None,
) -> int:
    """Enforce exact absolute ``mtp_lr`` on MTP ``param_groups`` without touching policy."""
    updated = 0
    seen_groups: set[int] = set()

    group_sources: list[Any] = [optimizer, *_iter_sub_optimizers(optimizer)]
    for sub in list(group_sources):
        inner = getattr(sub, "optimizer", None)
        if inner is not None and inner is not sub:
            group_sources.append(inner)

    for src in group_sources:
        for group in getattr(src, "param_groups", []):
            if id(group) in seen_groups:
                continue
            seen_groups.add(id(group))
            if not group.get("is_mtp", False):
                continue
            group["lr"] = float(mtp_lr)
            if mtp_weight_decay is not None and group.get("wd_mult", 1.0) != 0.0:
                group["weight_decay"] = float(mtp_weight_decay)
            updated += 1
    return updated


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

    When running under Megatron-Core distributed clipping, every rank participates
    in ``get_grad_norm_fp32`` even if its local ``params`` list is empty (e.g. a
    DP rank owning zero MTP shards) to keep all-reduce collectives in lockstep.
    """
    if sub_opt is not None and hasattr(sub_opt, "get_grad_stats_parallel_group"):
        try:
            from megatron.core.optimizer.clip_grads import (
                clip_grad_by_total_norm_fp32,
                get_grad_norm_fp32,
            )

            params_with_grad: list[torch.Tensor] = []
            grads_for_norm: list[torch.Tensor] = []
            for p in params:
                g = _get_param_grad(p)
                if _has_live_storage(g):
                    params_with_grad.append(p)
                    assert g is not None
                    grads_for_norm.append(g)

            grad_stats_group = sub_opt.get_grad_stats_parallel_group()
            total_norm = get_grad_norm_fp32(
                grads_for_norm,
                norm_type=norm_type,
                grad_stats_parallel_group=grad_stats_group,
            )
            if max_norm > 0.0 and params_with_grad:
                clip_grad_by_total_norm_fp32(
                    params_with_grad,
                    max_norm=max_norm,
                    total_norm=total_norm,
                )
            return float(total_norm)
        except ImportError:
            pass

    if not params:
        return 0.0

    grads = [g for p in params for g in (_get_param_grad(p),) if _has_live_storage(g)]
    if not grads:
        return 0.0
    if norm_type == float("inf"):
        total_norm = max(float(g.detach().float().abs().max().item()) for g in grads)
    else:
        sq_sum = sum(
            float(g.detach().float().norm(norm_type).item()) ** norm_type for g in grads
        )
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
    """Clip policy and MTP gradient groups independently with ``max_norm``."""
    policy_norm = clip_param_group_fp32(
        policy_params, max_norm, norm_type=norm_type, sub_opt=sub_opt
    )
    mtp_norm = clip_param_group_fp32(
        mtp_params, max_norm, norm_type=norm_type, sub_opt=sub_opt
    )
    return policy_norm, mtp_norm


def install_mtp_optimizer_patches(
    optimizer: Any,
    models: list[torch.nn.Module],
    *,
    grad_clip_mode: str = "global",
    mtp_lr: float | None = None,
    mtp_weight_decay: float | None = None,
) -> bool:
    """Install grouped gradient clipping and/or decoupled absolute ``mtp_lr``.

    No-op when ``grad_clip_mode == 'global'`` and ``mtp_lr is None``.
    """
    if grad_clip_mode not in ("global", "grouped"):
        raise ValueError(
            f"grad_clip_mode must be 'global' or 'grouped', got {grad_clip_mode!r}"
        )
    if grad_clip_mode != "grouped" and mtp_lr is None:
        return False

    if getattr(optimizer, "_areal_mtp_opt_patched", False):
        return True

    mtp_param_ids = collect_mtp_param_ids(models)
    if not mtp_param_ids:
        logger.warning(
            "[MTP-OPT] MTP optimizer patch requested (grad_clip_mode=%s, mtp_lr=%s) "
            "but no MTP parameters matched is_mtp_key(); skipping.",
            grad_clip_mode,
            mtp_lr,
        )
        return False

    if mtp_lr is not None:
        n_mtp_groups, n_pol_groups = mark_and_validate_mtp_param_groups(
            optimizer, models
        )
        apply_mtp_absolute_lr(optimizer, mtp_lr, mtp_weight_decay)
        logger.info(
            "[MTP-OPT] Isolated MTP param_groups: mtp_lr=%.3e mtp_wd=%s "
            "mtp_groups=%d policy_groups=%d mtp_params=%d",
            mtp_lr,
            mtp_weight_decay,
            n_mtp_groups,
            n_pol_groups,
            len(mtp_param_ids),
        )

    stats_store: dict[str, float] = {}
    optimizer._areal_mtp_opt_stats = stats_store
    sub_opts = _iter_sub_optimizers(optimizer)
    for sub_opt in sub_opts:
        sub_opt._areal_mtp_opt_stats = stats_store

    if grad_clip_mode == "grouped":

        def _run_grouped_clip(clip_grad: float) -> tuple[float, float]:
            all_policy: list[torch.Tensor] = []
            all_mtp: list[torch.Tensor] = []
            seen_ids: set[int] = set()
            for _sub in sub_opts:
                p_list, m_list = _split_main_params(_sub, mtp_param_ids)
                for p in p_list:
                    if id(p) not in seen_ids:
                        seen_ids.add(id(p))
                        all_policy.append(p)
                for p in m_list:
                    if id(p) not in seen_ids:
                        seen_ids.add(id(p))
                        all_mtp.append(p)
            stats_sub = sub_opts[0] if sub_opts else optimizer
            policy_norm, mtp_norm = clip_grads_grouped(
                all_policy,
                all_mtp,
                max_norm=clip_grad,
                sub_opt=stats_sub,
            )
            if not math.isfinite(mtp_norm):
                logger.warning(
                    "[MTP-CLIP] Non-finite mtp_norm=%s; zeroing MTP grads for this step.",
                    mtp_norm,
                )
                for p in all_mtp:
                    g = _get_param_grad(p)
                    if _has_live_storage(g):
                        assert g is not None
                        g.detach().zero_()
            stats_store["policy_grad_norm"] = policy_norm
            stats_store["mtp_grad_norm"] = mtp_norm
            logger.info(
                "[MTP-CLIP] policy_norm=%.4f mtp_norm=%.4f max_norm=%.2f "
                "n_policy=%d n_mtp=%d",
                policy_norm,
                mtp_norm,
                clip_grad,
                len(all_policy),
                len(all_mtp),
            )
            return policy_norm, mtp_norm

        if hasattr(optimizer, "prepare_grads") and hasattr(
            optimizer, "step_with_ready_grads"
        ):
            orig_opt_step = optimizer.step

            @wraps(orig_opt_step)
            @torch.no_grad()
            def _grouped_optimizer_step(*args, **kwargs):
                del args, kwargs
                found_inf = optimizer.prepare_grads()
                if found_inf:
                    return False, None, None

                opt_cfg = getattr(optimizer, "config", None) or (
                    getattr(sub_opts[0], "config", None) if sub_opts else None
                )
                clip_grad = float(getattr(opt_cfg, "clip_grad", 0.0) or 0.0)
                policy_norm, _ = _run_grouped_clip(clip_grad)

                if not math.isfinite(policy_norm):
                    return False, policy_norm, None

                num_zeros = (
                    optimizer.count_zeros()
                    if getattr(opt_cfg, "log_num_zeros_in_grad", False)
                    and hasattr(optimizer, "count_zeros")
                    else None
                )
                update_successful = optimizer.step_with_ready_grads()
                return update_successful, policy_norm, num_zeros

            optimizer.step = _grouped_optimizer_step
        elif hasattr(optimizer, "clip_grad_norm"):
            orig_outer_clip = optimizer.clip_grad_norm

            @wraps(orig_outer_clip)
            def _fallback_grouped_clip(clip_grad: float, *args, **kwargs):
                del args, kwargs
                policy_norm, _ = _run_grouped_clip(clip_grad)
                return policy_norm

            optimizer.clip_grad_norm = _fallback_grouped_clip

    optimizer._areal_mtp_opt_patched = True
    logger.info(
        "[MTP-OPT] Installed MTP optimizer patches: grad_clip_mode=%s, mtp_lr=%s, mtp_params=%d",
        grad_clip_mode,
        mtp_lr,
        len(mtp_param_ids),
    )
    return True
