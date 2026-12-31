# SPDX-License-Identifier: Apache-2.0

"""Native R3 (Router Replay) discovery, layout, and orchestration for Archon Engine.

Reuses shared R3 configuration, preprocessing, validation, and transport
primitives from :mod:`areal.engine.r3`, while implementing Archon-specific:
- Instance-local :class:`ArchonRouterReplay` discovery across PP stages,
  ``CheckpointWrapper``, FSDP2, and ``torch.compile`` wrappers.
- Megatron-free packed micro-batch routing layout with Ulysses Context Parallel
  (contiguous sequence chunk) slicing and full-sequence TP replication matching
  Archon's ``MoE`` ``PrepareModuleInputOutput(Shard(1) -> Replicate())`` layout.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from areal.engine.r3.asserts import r3_error
from areal.engine.r3.config import R3MoEConfig
from areal.experimental.models.archon.moe.moe import MoE
from areal.experimental.models.archon.moe.router import TokenChoiceTopKRouter
from areal.experimental.models.archon.moe.router_replay import (
    ArchonRouterReplay,
    ArchonRouterReplayAction,
)


@dataclass(frozen=True)
class ArchonRouterReplayRef:
    """Reference to a discovered Archon MoE router and its replay controller."""

    stage_idx: int
    global_layer_id: int
    moe_layer_idx: int
    name: str
    router: TokenChoiceTopKRouter
    router_replay: ArchonRouterReplay


@dataclass(frozen=True)
class ArchonReplaySlabs:
    """Prepared per-local-router replay index tensors for one micro-batch."""

    slabs: list[torch.Tensor]
    skip_replay: bool
    reason: str | None = None


def _unwrap_module(module: nn.Module) -> nn.Module:
    """Unwrap CheckpointWrapper / torch.compile OptimizedModule wrappers."""
    cur = module
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "_checkpoint_wrapped_module"):
            cur = cur._checkpoint_wrapped_module
        elif hasattr(cur, "_orig_mod"):
            cur = cur._orig_mod
        else:
            break
    return cur


def resolve_archon_num_moe_experts(model_config: Any) -> int:
    """Resolve total routed expert count from an HF model config."""
    get_text_config = getattr(model_config, "get_text_config", None)
    cfg = (
        get_text_config()
        if callable(get_text_config)
        else (getattr(model_config, "text_config", None) or model_config)
    )
    for attr in ("num_experts", "num_local_experts", "n_routed_experts"):
        value = getattr(cfg, attr, None)
        if value is not None:
            num_experts = int(value)
            if num_experts <= 0:
                raise r3_error(
                    "Archon MoE expert count must be positive",
                    field=attr,
                    value=num_experts,
                )
            return num_experts
    raise r3_error(
        "Unable to resolve Archon MoE expert count from model config",
        candidate_fields=("num_experts", "num_local_experts", "n_routed_experts"),
    )


def discover_archon_router_replays(
    model_parts: list[nn.Module],
    r3_moe_config: R3MoEConfig,
    num_moe_experts: int,
) -> tuple[dict[int, list[ArchonRouterReplayRef]], dict[int, list[int]]]:
    """Discover all local Archon MoE routers across PP stages and attach R3 controllers.

    Returns:
        Tuple of ``(router_groups, local_moe_indices)`` keyed by ``stage_idx``.
    """
    router_groups: dict[int, list[ArchonRouterReplayRef]] = {}
    local_moe_indices: dict[int, list[int]] = {}

    for stage_idx, part in enumerate(model_parts):
        stage_refs: list[ArchonRouterReplayRef] = []
        stage_indices: list[int] = []

        layers = getattr(part, "layers", None)
        if layers is None:
            router_groups[stage_idx] = stage_refs
            local_moe_indices[stage_idx] = stage_indices
            continue

        sorted_items = sorted(layers.items(), key=lambda kv: int(kv[0]))
        for layer_id_str, raw_block in sorted_items:
            global_layer_id = int(layer_id_str)
            block = _unwrap_module(raw_block)
            if not getattr(block, "moe_enabled", False):
                continue

            moe = getattr(block, "moe", None)
            if moe is None:
                continue
            moe = _unwrap_module(moe)
            if not isinstance(moe, MoE):
                continue

            router = _unwrap_module(moe.router)
            if not isinstance(router, TokenChoiceTopKRouter):
                raise r3_error(
                    "Archon MoE layer does not use TokenChoiceTopKRouter",
                    stage_idx=stage_idx,
                    global_layer_id=global_layer_id,
                    router_type=type(router).__name__,
                )

            if global_layer_id not in r3_moe_config.global_to_moe_index:
                raise r3_error(
                    "Archon MoE layer index is not mapped in R3MoEConfig",
                    stage_idx=stage_idx,
                    global_layer_id=global_layer_id,
                    moe_layer_indices=r3_moe_config.moe_layer_indices,
                )

            if router.top_k != r3_moe_config.topk:
                raise r3_error(
                    "Archon router top_k does not match R3MoEConfig",
                    stage_idx=stage_idx,
                    global_layer_id=global_layer_id,
                    router_top_k=router.top_k,
                    r3_topk=r3_moe_config.topk,
                )

            if router.num_experts != num_moe_experts:
                raise r3_error(
                    "Archon router num_experts does not match model config",
                    stage_idx=stage_idx,
                    global_layer_id=global_layer_id,
                    router_num_experts=router.num_experts,
                    config_num_experts=num_moe_experts,
                )

            moe_layer_idx = r3_moe_config.global_to_moe_index[global_layer_id]
            name = f"stage{stage_idx}.layers.{global_layer_id}.moe.router"
            controller = router.enable_router_replay(layer_name=name)
            stage_refs.append(
                ArchonRouterReplayRef(
                    stage_idx=stage_idx,
                    global_layer_id=global_layer_id,
                    moe_layer_idx=moe_layer_idx,
                    name=name,
                    router=router,
                    router_replay=controller,
                )
            )
            stage_indices.append(moe_layer_idx)

        router_groups[stage_idx] = stage_refs
        local_moe_indices[stage_idx] = stage_indices

    return router_groups, local_moe_indices


def _pack_archon_routing_to_padded_order(
    routed_experts: torch.Tensor,
    mb_item: Any,
) -> ArchonReplaySlabs:
    """Pack ``[B, S, L_local, K]`` routing into Archon's padded packed token order."""
    if routed_experts.ndim != 4:
        raise r3_error(
            "routed_experts must have shape [batch, seq_len, num_moe_layers, topk]",
            shape=tuple(routed_experts.shape),
        )

    orig_cu_seqlens = mb_item.orig_mb.get("cu_seqlens")
    padded_cu_seqlens = mb_item.padded_mb.get("cu_seqlens")
    if orig_cu_seqlens is None or padded_cu_seqlens is None:
        raise r3_error("Archon R3 layout requires packed cu_seqlens")

    old_cu_seqlens = (
        mb_item.old_cu_seqlens
        if getattr(mb_item, "old_cu_seqlens", None) is not None
        else orig_cu_seqlens
    )

    old_cu_list = old_cu_seqlens.view(-1).tolist()
    padded_cu_list = padded_cu_seqlens.view(-1).tolist()

    batch_size = len(old_cu_list) - 1
    if routed_experts.shape[0] != batch_size:
        raise r3_error(
            "R3 micro-batch routed_experts batch size mismatch",
            routed_batch_size=routed_experts.shape[0],
            micro_batch_size=batch_size,
        )
    if len(padded_cu_list) < batch_size + 1:
        raise r3_error(
            "padded cu_seqlens is shorter than R3 micro-batch",
            padded_cu_len=len(padded_cu_list),
            micro_batch_size=batch_size,
        )

    total_padded_tokens = int(padded_cu_list[-1])
    padded_input_ids = mb_item.padded_mb.get("input_ids")
    if (
        padded_input_ids is not None
        and int(padded_input_ids.shape[-1]) != total_padded_tokens
    ):
        raise r3_error(
            "Archon R3 padded cu_seqlens length does not match padded input_ids",
            total_padded_tokens=total_padded_tokens,
            padded_input_ids_len=int(padded_input_ids.shape[-1]),
        )

    packed = torch.empty(
        (total_padded_tokens, *routed_experts.shape[2:]),
        dtype=routed_experts.dtype,
        device=routed_experts.device,
    )

    fill_row: torch.Tensor | None = None
    for sample_idx in range(batch_size):
        real_start = int(old_cu_list[sample_idx])
        real_end = int(old_cu_list[sample_idx + 1])
        real_len = real_end - real_start
        padded_start = int(padded_cu_list[sample_idx])
        padded_end = int(padded_cu_list[sample_idx + 1])
        padded_len = padded_end - padded_start

        if real_len < 0 or padded_len < real_len:
            raise r3_error(
                "Invalid R3 cu_seqlens for Archon routing layout",
                sample_idx=sample_idx,
                real_len=real_len,
                padded_len=padded_len,
            )
        if real_len > routed_experts.shape[1]:
            raise r3_error(
                "R3 routed_experts sequence dimension is shorter than micro-batch sequence",
                sample_idx=sample_idx,
                real_len=real_len,
                routed_seq_len=routed_experts.shape[1],
            )
        if real_len == 0:
            return ArchonReplaySlabs(
                slabs=[],
                skip_replay=True,
                reason="empty_sequence",
            )

        rows = routed_experts[sample_idx, :real_len]
        fill_row = rows[-1]
        packed[padded_start : padded_start + real_len] = rows
        if padded_len > real_len:
            packed[padded_start + real_len : padded_end] = fill_row

    batch_padding_start = int(padded_cu_list[batch_size])
    if total_padded_tokens > batch_padding_start:
        if fill_row is None:
            return ArchonReplaySlabs(
                slabs=[],
                skip_replay=True,
                reason="batch_padding_without_valid_routing",
            )
        packed[batch_padding_start:total_padded_tokens] = fill_row

    return ArchonReplaySlabs(slabs=[packed], skip_replay=False)


def prepare_archon_replay_slabs(
    routed_experts: torch.Tensor,
    routing_valid: torch.Tensor,
    mb_item: Any,
    local_moe_indices: list[int] | tuple[int, ...],
    *,
    cp_rank: int = 0,
    cp_size: int = 1,
) -> ArchonReplaySlabs:
    """Build per-local-router replay slabs for one Archon micro-batch.

    Unlike Megatron Sequence Parallelism, Archon's ``MoE`` module all-gathers
    tokens across TP before calling ``TokenChoiceTopKRouter`` (``Shard(1) ->
    Replicate()``), so routing slabs are NOT scattered across TP ranks.
    When Ulysses Context Parallelism (``cp_size > 1``) is enabled, tokens are
    sliced contiguously along sequence dim 0 to match :func:`ulysses_slice_inputs`.
    """
    if not local_moe_indices:
        return ArchonReplaySlabs(slabs=[], skip_replay=False)

    num_moe_layers = routed_experts.shape[2] if routed_experts.ndim >= 3 else None
    invalid_indices = [
        idx
        for idx in local_moe_indices
        if num_moe_layers is None or idx < 0 or idx >= num_moe_layers
    ]
    if invalid_indices:
        raise r3_error(
            "R3 local MoE layer index is out of routed_experts range",
            local_moe_indices=list(local_moe_indices),
            num_moe_layers=num_moe_layers,
        )
    if routing_valid.ndim != 1:
        raise r3_error(
            "r3_routing_valid must have shape [batch]",
            shape=tuple(routing_valid.shape),
        )
    if routing_valid.shape[0] != routed_experts.shape[0]:
        raise r3_error(
            "r3_routing_valid batch size mismatch",
            valid_batch_size=routing_valid.shape[0],
            routed_batch_size=routed_experts.shape[0],
        )
    if not bool(torch.all(routing_valid).item()):
        return ArchonReplaySlabs(
            slabs=[],
            skip_replay=True,
            reason="invalid_sample",
        )

    # Slice PP-local MoE layers on CPU before packing
    local_routing = routed_experts[:, :, list(local_moe_indices), :]
    packed_result = _pack_archon_routing_to_padded_order(local_routing, mb_item)
    if packed_result.skip_replay:
        return packed_result

    packed_routing = packed_result.slabs[0]
    if cp_size > 1:
        total_len = int(packed_routing.shape[0])
        if total_len % cp_size != 0:
            raise r3_error(
                "Archon R3 packed token length is not divisible by Ulysses cp_size",
                total_len=total_len,
                cp_size=cp_size,
                cp_rank=cp_rank,
            )
        chunk_size = total_len // cp_size
        start = cp_rank * chunk_size
        end = start + chunk_size
        packed_routing = packed_routing[start:end]

    topk = int(routed_experts.shape[3])
    slabs = [
        packed_routing[:, local_idx, :].to(dtype=torch.long).contiguous()
        for local_idx in range(len(local_moe_indices))
    ]
    for slab in slabs:
        if slab.ndim != 2 or slab.shape[1] != topk:
            raise r3_error(
                "Archon R3 replay slab has invalid shape",
                slab_shape=tuple(slab.shape),
                topk=topk,
            )
        if slab.dtype != torch.long:
            raise r3_error(
                "Archon R3 replay slab must be torch.long",
                slab_dtype=str(slab.dtype),
            )
    return ArchonReplaySlabs(slabs=slabs, skip_replay=False)


def set_archon_router_replay_action(
    refs: Iterable[ArchonRouterReplayRef],
    action: ArchonRouterReplayAction,
) -> None:
    for ref in refs:
        ref.router_replay.set_router_replay_action(action)


def clear_archon_router_replay_action(
    refs: Iterable[ArchonRouterReplayRef],
) -> None:
    for ref in refs:
        ref.router_replay.clear_router_replay_action()


def set_archon_target_indices(
    refs: Iterable[ArchonRouterReplayRef],
    slabs: Iterable[torch.Tensor],
) -> None:
    for ref, slab in zip(refs, slabs, strict=True):
        ref.router_replay.set_target_indices(slab)


def enqueue_archon_recorded_indices(
    refs: Iterable[ArchonRouterReplayRef],
) -> None:
    for ref in refs:
        ref.router_replay.enqueue_recorded_indices()


def clear_archon_router_replay_state(
    refs: Iterable[ArchonRouterReplayRef],
) -> None:
    for ref in refs:
        ref.router_replay.reset()


__all__ = [
    "ArchonReplaySlabs",
    "ArchonRouterReplayRef",
    "clear_archon_router_replay_action",
    "clear_archon_router_replay_state",
    "discover_archon_router_replays",
    "enqueue_archon_recorded_indices",
    "prepare_archon_replay_slabs",
    "resolve_archon_num_moe_experts",
    "set_archon_router_replay_action",
    "set_archon_target_indices",
]
