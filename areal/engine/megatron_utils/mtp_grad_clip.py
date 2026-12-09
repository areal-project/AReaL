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

import copy
import inspect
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


def resolve_mtp_absolute_lr(cfg_mtp_lr: float | None = None) -> float | None:
    """Resolve explicit decoupled absolute MTP learning rate from YAML or ``AREAL_MTP_LR``."""
    val = cfg_mtp_lr
    if val is None:
        raw = os.environ.get("AREAL_MTP_LR")
        if raw is not None and raw.strip() != "":
            val = float(raw.strip())
    if val is None:
        return None
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"mtp_lr must be finite and non-negative, got {val}.")
    return float(val)


def build_mtp_optimizer_kwargs(
    get_optimizer_fn: Any,
    mcore_opt_config: Any,
    models: list[torch.nn.Module],
    *,
    mtp_lr: float,
    mtp_weight_decay: float | None = None,
) -> dict[str, Any]:
    """Build native Megatron ``get_megatron_optimizer`` kwargs to isolate MTP ``param_groups``.

    Supports both Megatron-Core's classic ``scale_lr_cond`` / ``lr_mult`` API
    (keeps a single ``DistributedOptimizer`` + ``SwapOptimizer`` with dedicated
    MTP param groups) and newer ``config_overrides`` (``ParamKey``) API.
    """
    sig_params = inspect.signature(get_optimizer_fn).parameters

    # Priority 1: single-optimizer native param_group separation via scale_lr_cond.
    if "scale_lr_cond" in sig_params:
        policy_lr = float(getattr(mcore_opt_config, "lr", 0.0) or 0.0)
        if policy_lr > 0.0 and abs(mtp_lr - policy_lr) > 1e-12:
            init_mult = mtp_lr / policy_lr
        else:
            # Non-1.0 sentinel guarantees Megatron separates MTP into its own
            # param_group even when policy_lr == 0 or mtp_lr == policy_lr;
            # apply_mtp_absolute_lr overwrites group["lr"] immediately after init.
            init_mult = 1.0001

        def _mtp_scale_lr_cond(name: str, param: torch.Tensor) -> bool:
            del param
            return is_mtp_key(name)

        kwargs: dict[str, Any] = {"scale_lr_cond": _mtp_scale_lr_cond}
        if "lr_mult" in sig_params:
            kwargs["lr_mult"] = init_mult
        return kwargs

    # Priority 2: newer Megatron-Core config_overrides API using ParamKey(attr=...).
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
        "[T41-MTP-OPT-GROUP] get_megatron_optimizer supports neither "
        "'scale_lr_cond' nor 'config_overrides'; available params: "
        f"{sorted(sig_params.keys())}"
    )


def mark_and_validate_mtp_param_groups(
    optimizer: Any,
    models: list[torch.nn.Module],
) -> tuple[int, int]:
    """Tag MTP vs policy ``param_groups`` and fail closed if any group mixes both.

    Returns ``(num_mtp_groups, num_policy_groups)``.
    """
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
                        "[T41-MTP-OPT-GROUP] MTP and policy parameters are mixed "
                        f"in the same optimizer param_group (n_mtp={n_mtp}, n_policy={n_pol})."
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
    """Enforce exact absolute ``mtp_lr`` on MTP ``param_groups`` without touching policy groups."""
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

    IMPORTANT (multi-DP deadlock guard): when ``sub_opt`` exposes
    ``get_grad_stats_parallel_group()``, every rank MUST enter
    ``get_grad_norm_fp32`` even if its local ``params`` / ``grads_for_norm`` list
    is empty (e.g. a DP rank that owns 0 MTP shards), so collective all-reduces
    stay in lockstep across all DP/TP/PP ranks.
    """
    # Prefer Megatron-Core distributed clipping when running inside Megatron.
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

    # Pure PyTorch FP32 fallback (also used for unit testing).
    grads = [
        g
        for p in params
        for g in (_get_param_grad(p),)
        if _has_live_storage(g)
    ]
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


def _has_live_storage(tensor: torch.Tensor | None) -> bool:
    """Return True iff ``tensor`` has non-zero elements AND allocated storage."""
    if tensor is None or tensor.numel() == 0:
        return False
    try:
        return tensor.untyped_storage().size() > 0
    except Exception:
        return False


def _synchronize_swap_optimizer(sub_opt: Any) -> None:
    """Wait for any pending MindSpeed swap-optimizer events before touching CPU master weights."""
    targets = [sub_opt]
    inner_opt = getattr(sub_opt, "optimizer", None)
    if inner_opt is not None and inner_opt is not sub_opt:
        targets.append(inner_opt)
    for obj in targets:
        for attr in ("swap_event", "swap_out_event", "swap_in_event", "event"):
            ev = getattr(obj, attr, None)
            if ev is not None and hasattr(ev, "synchronize"):
                ev.synchronize()
        for attr in ("swap_events", "swap_out_events", "swap_in_events"):
            evs = getattr(obj, attr, None)
            if isinstance(evs, (list, tuple)):
                for ev in evs:
                    if ev is not None and hasattr(ev, "synchronize"):
                        ev.synchronize()
    try:
        current_platform.synchronize()
    except Exception:
        pass


def _extract_cpu_param_tensor(entry: Any) -> torch.Tensor | None:
    """Extract the CPU fp32 parameter tensor from a MindSpeed swap-map entry."""
    if isinstance(entry, torch.Tensor):
        return entry if (entry.device.type == "cpu" and _has_live_storage(entry)) else None
    if isinstance(entry, dict):
        for key in (
            "param",
            "cpu_param",
            "fp32_param",
            "main_param",
            "master_param",
            "fp32_from_fp16",
            "data",
            "weight",
            "tensor",
        ):
            val = entry.get(key)
            if isinstance(val, torch.Tensor) and val.device.type == "cpu" and _has_live_storage(val):
                return val
        return None
    if isinstance(entry, (list, tuple)) and entry:
        first = entry[0]
        if isinstance(first, torch.Tensor) and first.device.type == "cpu" and _has_live_storage(first):
            return first
        return None
    for attr in ("param", "cpu_param", "fp32_param", "data"):
        val = getattr(entry, attr, None)
        if isinstance(val, torch.Tensor) and val.device.type == "cpu" and _has_live_storage(val):
            return val
    return None


def _find_cpu_authority_tensor(
    sub_opt: Any,
    model_param: torch.Tensor,
    main_param: torch.Tensor | None,
) -> torch.Tensor | None:
    """Locate the CPU fp32 authority tensor when ``swap_optimizer=True``.

    Supports MindSpeed's ``param_to_cpu_states_map`` (both on ``sub_opt`` and on
    ``sub_opt.optimizer``), direct CPU master params, per-param attributes, and
    legacy ``param_to_cpu_param`` mappings.
    """
    # Case 1: main_param itself lives on CPU with live storage.
    if main_param is not None and main_param.device.type == "cpu" and _has_live_storage(main_param):
        return main_param

    # Case 2: CPU backup attached directly on main_param.
    for attr in ("cpu_data", "cpu_param", "_cpu_tensor"):
        t = getattr(main_param, attr, None) if main_param is not None else None
        if isinstance(t, torch.Tensor) and t.device.type == "cpu" and _has_live_storage(t):
            return t

    # Case 3: MindSpeed SwapOptimizer mapping (param_to_cpu_states_map on sub_opt or inner optimizer).
    owners = [sub_opt]
    inner_opt = getattr(sub_opt, "optimizer", None)
    if inner_opt is not None and inner_opt is not sub_opt:
        owners.append(inner_opt)

    for owner in owners:
        for map_attr in (
            "param_to_cpu_states_map",
            "param_to_cpu_param",
            "cpu_states_map",
        ):
            swap_map = getattr(owner, map_attr, None)
            if not isinstance(swap_map, dict):
                continue
            for key in (main_param, model_param):
                if key is not None and key in swap_map:
                    tensor = _extract_cpu_param_tensor(swap_map[key])
                    if tensor is not None:
                        return tensor
    return None


def _extract_model_main_shard_triples(
    sub_opt: Any,
) -> list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
    """Return ``(model_param, main_param, shard_float16_param)`` triples for ``sub_opt``."""
    triples: list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]] = []

    model_f16 = getattr(sub_opt, "model_float16_groups", None)
    main_f16 = getattr(sub_opt, "shard_fp32_from_float16_groups", None)
    if main_f16 is None:
        main_f16 = getattr(sub_opt, "fp32_from_float16_groups", None)
    shard_f16 = getattr(sub_opt, "shard_float16_groups", None)
    if model_f16 is not None:
        for g_idx, m_group in enumerate(model_f16):
            fp32_group = (
                main_f16[g_idx]
                if (main_f16 is not None and g_idx < len(main_f16))
                else None
            )
            sh_group = (
                shard_f16[g_idx]
                if (shard_f16 is not None and g_idx < len(shard_f16))
                else None
            )
            for p_idx, m_p in enumerate(m_group):
                fp32_p = (
                    fp32_group[p_idx]
                    if (fp32_group is not None and p_idx < len(fp32_group))
                    else None
                )
                sh_p = (
                    sh_group[p_idx]
                    if (sh_group is not None and p_idx < len(sh_group))
                    else None
                )
                triples.append((m_p, fp32_p, sh_p))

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
                triples.append((m_p, fp32_p, None))

    if triples:
        return triples

    for group in getattr(sub_opt, "param_groups", []):
        for p in group.get("params", []):
            triples.append((p, p, None))
    return triples


@dataclass
class _MtpParamSnapshot:
    model_param: torch.Tensor
    main_param: torch.Tensor | None
    shard_f16_param: torch.Tensor | None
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
        models: list[torch.nn.Module] | None = None,
        lr_mult: float = 1.0,
        swap_optimizer: bool = False,
    ) -> None:
        self.sub_opt = sub_opt
        self.mtp_model_param_ids = mtp_model_param_ids
        self.models = list(models) if models is not None else []
        self.lr_mult = float(lr_mult)
        self.swap_optimizer = swap_optimizer
        self._snapshots: list[_MtpParamSnapshot] = []
        self.last_param_delta_norm: float = 0.0

    def _mtp_triples(
        self,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]]:
        return [
            (m_p, main_p, sh_p)
            for m_p, main_p, sh_p in _extract_model_main_shard_triples(self.sub_opt)
            if id(m_p) in self.mtp_model_param_ids
        ]

    @torch.no_grad()
    def capture_snapshot(self) -> None:
        self._snapshots.clear()
        if self.swap_optimizer:
            _synchronize_swap_optimizer(self.sub_opt)
        for m_p, main_p, sh_p in self._mtp_triples():
            cpu_auth = (
                _find_cpu_authority_tensor(self.sub_opt, m_p, main_p)
                if self.swap_optimizer
                else None
            )
            if cpu_auth is not None and _has_live_storage(cpu_auth):
                snap = cpu_auth.detach().float().clone()
            elif _has_live_storage(main_p):
                assert main_p is not None
                snap = main_p.detach().float().clone()
            elif _has_live_storage(m_p):
                snap = m_p.detach().float().clone()
            else:
                continue
            self._snapshots.append(
                _MtpParamSnapshot(
                    model_param=m_p,
                    main_param=main_p,
                    shard_f16_param=sh_p,
                    cpu_authority=cpu_auth,
                    snap_fp32=snap,
                )
            )

    @torch.no_grad()
    def apply_after_step(self, update_successful: bool) -> float:
        """Apply displacement rescaling after a successful step; return L2 param delta."""
        if not update_successful:
            self._snapshots.clear()
            self.last_param_delta_norm = 0.0
            return 0.0

        if self.swap_optimizer:
            _synchronize_swap_optimizer(self.sub_opt)

        k = self.lr_mult
        delta_sq_sum = 0.0
        n_cpu = 0
        n_dev = 0
        need_ddp_param_sync = (
            k != 1.0
            and self.swap_optimizer
            and hasattr(self.sub_opt, "shard_fp32_from_float16_groups")
            and bool(self.models)
        )
        need_non_swap_copy = False

        for item in self._snapshots:
            m_p = item.model_param
            main_p = item.main_param
            sh_p = item.shard_f16_param
            snap = item.snap_fp32

            # Re-check CPU authority after swap-out in case tensor was re-bound.
            cpu_auth = (
                _find_cpu_authority_tensor(self.sub_opt, m_p, main_p)
                if self.swap_optimizer
                else item.cpu_authority
            )

            if cpu_auth is not None and _has_live_storage(cpu_auth) and cpu_auth.numel() == snap.numel():
                # CPU/Swap mode (Section 9.5):
                # 1) update fp32 CPU authority copy in-place;
                # 2) copy back once (reshaped to dst.shape!) to device bf16 model
                #    param or DP bf16 shard view.
                n_cpu += 1
                cur_fp32 = cpu_auth.detach().float()
                snap_v = snap.reshape(cur_fp32.shape)
                if k != 1.0:
                    new_fp32 = snap_v + k * (cur_fp32 - snap_v)
                    cpu_auth.copy_(new_fp32.to(dtype=cpu_auth.dtype))
                else:
                    new_fp32 = cur_fp32
                delta_sq_sum += float((new_fp32 - snap_v).pow(2).sum().item())

                if m_p is not cpu_auth and _has_live_storage(m_p) and m_p.numel() == cpu_auth.numel():
                    m_p.data.copy_(
                        cpu_auth.to(device=m_p.device, dtype=m_p.dtype).reshape(m_p.shape)
                    )
                elif (
                    k != 1.0
                    and sh_p is not None
                    and _has_live_storage(sh_p)
                    and sh_p.numel() == cpu_auth.numel()
                ):
                    # DistributedOptimizer + SwapOptimizer: write this DP rank's
                    # rescaled fp32 shard into its live bf16 DDP buffer view, then
                    # sync DDP buffers (never touch swapped-out main_p storage=0).
                    sh_p.data.copy_(
                        cpu_auth.to(device=sh_p.device, dtype=sh_p.dtype).reshape(sh_p.shape)
                    )
                    need_ddp_param_sync = True
            else:
                target = main_p if _has_live_storage(main_p) else m_p
                if not _has_live_storage(target) or target.numel() != snap.numel():
                    continue
                n_dev += 1
                snap_v = snap.reshape(target.shape)
                if k != 1.0:
                    if target.dtype == torch.float32:
                        target.data.sub_(snap_v).mul_(k).add_(snap_v)
                        new_fp32 = target.detach()
                    else:
                        new_fp32 = snap_v + k * (target.detach().float() - snap_v)
                        target.data.copy_(new_fp32.to(dtype=target.dtype))
                else:
                    new_fp32 = target.detach().float()
                delta_sq_sum += float((new_fp32 - snap_v).pow(2).sum().item())

                if m_p is not target and _has_live_storage(m_p) and m_p.numel() == target.numel():
                    m_p.data.copy_(
                        target.detach()
                        .to(device=m_p.device, dtype=m_p.dtype)
                        .reshape(m_p.shape)
                    )
                elif k != 1.0 and m_p is not target and not self.swap_optimizer:
                    need_non_swap_copy = True

        # Sync rescaled bf16 DP shards across all DP ranks uniformly (prevents
        # collective mismatch when an MTP tensor lives wholly on one DP rank).
        if need_ddp_param_sync:
            for model_chunk in self.models:
                sync_fn = getattr(model_chunk, "start_param_sync", None)
                if callable(sync_fn):
                    sync_fn(force_sync=True)
        elif need_non_swap_copy:
            copy_fn = getattr(self.sub_opt, "_copy_main_params_to_model_params", None)
            if callable(copy_fn):
                copy_fn()

        self._snapshots.clear()
        self.last_param_delta_norm = math.sqrt(delta_sq_sum)
        logger.info(
            "[T41-MTP-RESCALE] k=%.2f delta_l2=%.6e n_cpu=%d n_dev=%d ddp_sync=%s",
            k,
            self.last_param_delta_norm,
            n_cpu,
            n_dev,
            need_ddp_param_sync,
        )
        return self.last_param_delta_norm


def install_mtp_optimizer_patches(
    optimizer: Any,
    models: list[torch.nn.Module],
    *,
    swap_optimizer: bool = False,
    cfg: MtpOptPatchConfig | None = None,
    mtp_lr: float | None = None,
    mtp_weight_decay: float | None = None,
) -> bool:
    """Patch Megatron optimizer for grouped clipping and MTP LR decoupling.

    Two LR modes:
    1. **Decoupled absolute ``mtp_lr`` (recommended)**: when ``mtp_lr`` is set
       (via YAML ``megatron.mtp_lr`` or ``AREAL_MTP_LR``), MTP parameters live
       in dedicated ``param_groups`` with exact absolute ``lr = mtp_lr``; legacy
       post-step displacement rescaling is automatically disabled so we never
       double-scale or touch ``SwapOptimizer`` CPU authority internals.
    2. **Legacy relative multiplier**: when ``mtp_lr is None`` and
       ``T41_MTP_LR_MULT != 1.0``, uses ``MtpDisplacementRescaler``.
    """
    cfg = cfg or MtpOptPatchConfig.from_env()
    if cfg.grad_clip_mode != "grouped" and cfg.lr_mult == 1.0 and mtp_lr is None:
        return False

    if getattr(optimizer, "_areal_mtp_opt_patched", False):
        return True

    mtp_param_ids = collect_mtp_param_ids(models)
    if not mtp_param_ids:
        logger.warning(
            "MTP optimizer patch requested (clip=%s, mtp_lr=%s, lr_mult=%s) but no MTP "
            "parameters matched is_mtp_key(); skipping.",
            cfg.grad_clip_mode,
            mtp_lr,
            cfg.lr_mult,
        )
        return False

    if mtp_lr is not None:
        n_mtp_groups, n_pol_groups = mark_and_validate_mtp_param_groups(
            optimizer, models
        )
        apply_mtp_absolute_lr(optimizer, mtp_lr, mtp_weight_decay)
        if cfg.lr_mult != 1.0:
            logger.warning(
                "[T41-MTP-OPT-GROUP] Both mtp_lr=%.3e and T41_MTP_LR_MULT=%.2f are set; "
                "using decoupled param_group mtp_lr and disabling post-step displacement rescaler "
                "to prevent double-scaling.",
                mtp_lr,
                cfg.lr_mult,
            )
        logger.info(
            "[T41-MTP-OPT-GROUP] mode=param_group mtp_lr=%.3e mtp_wd=%s "
            "mtp_groups=%d policy_groups=%d mtp_params=%d",
            mtp_lr,
            mtp_weight_decay,
            n_mtp_groups,
            n_pol_groups,
            len(mtp_param_ids),
        )

    use_displacement_rescaler = mtp_lr is None and (
        cfg.lr_mult != 1.0 or cfg.grad_clip_mode == "grouped"
    )

    stats_store: dict[str, float] = {}
    optimizer._areal_mtp_opt_stats = stats_store
    sub_opts = _iter_sub_optimizers(optimizer)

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
        # If MTP grad is non-finite while policy is finite, zero MTP grads so
        # NaN/Inf cannot poison MTP weights while policy still updates cleanly.
        if not math.isfinite(mtp_norm):
            logger.warning(
                "[T41-MTP-CLIP] Non-finite mtp_norm=%s; zeroing MTP grads for this step.",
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
            "[T41-MTP-CLIP] policy_norm=%.4f mtp_norm=%.4f max_norm=%.2f "
            "n_policy=%d n_mtp=%d",
            policy_norm,
            mtp_norm,
            clip_grad,
            len(all_policy),
            len(all_mtp),
        )
        return policy_norm, mtp_norm

    for sub_opt in sub_opts:
        sub_opt._areal_mtp_opt_stats = stats_store

        # Legacy post-step displacement rescaling (disabled when mtp_lr param_group is active).
        if use_displacement_rescaler:
            rescaler = MtpDisplacementRescaler(
                sub_opt,
                mtp_param_ids,
                models=models,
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
            def _wrapped_sub_step(*args, _orig=orig_step, _rescaler=rescaler, **kwargs):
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

            setattr(sub_opt, step_attr, _wrapped_sub_step)

    # 1. Grouped gradient clipping: patch optimizer.step() directly!
    # In Megatron-Core (optimizer.py:ChainedOptimizer.step), clipping is inlined
    # via get_grad_norm() + clip_grad_by_total_norm_fp32() inside step() and
    # NEVER invokes clip_grad_norm(). Wrapping step() with prepare_grads() ->
    # grouped clip -> step_with_ready_grads() intercepts the real hot path.
    if cfg.grad_clip_mode == "grouped":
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

                # Skip-update checks ONLY policy_norm (Section 9.5).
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
        "Installed MTP optimizer patches: grad_clip=%s, mtp_lr=%s, lr_mult=%s, "
        "displacement_rescaler=%s, swap_optimizer=%s, mtp_params=%d",
        cfg.grad_clip_mode,
        mtp_lr,
        cfg.lr_mult,
        use_displacement_rescaler,
        swap_optimizer,
        len(mtp_param_ids),
    )
    return True
