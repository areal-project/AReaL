# SPDX-License-Identifier: Apache-2.0

"""Async Tensor Parallelism support for Archon Engine.

Enables PyTorch SymmetricMemory + TorchInductor micro-pipelined TP
(``_micro_pipeline_tp``) together with a packed-sequence canonicalization pass
so batch_size=1 packed sequence all-gathers fuse cleanly with downstream matmuls.
"""

from __future__ import annotations

import functools
import warnings
from typing import Any

import torch
import torch.distributed as dist
from torch._inductor.custom_graph_pass import CustomGraphPass
from torch.distributed.device_mesh import DeviceMesh

from areal.utils import logging

aten = torch.ops.aten
c10d = torch.ops._c10d_functional


@functools.cache
def _get_logger() -> logging.Logger:
    """Get rank-aware logger for this module."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    return logging.getLogger(f"[Archon AsyncTP Rank {rank}]")


def _has_downstream_mm_consumer(wait_node: torch.fx.Node, hidden: int) -> bool:
    """Check whether wait_tensor feeds a 2D reshape -> mm/_scaled_mm chain."""
    mm_targets = (aten.mm.default, aten._scaled_mm.default)
    reshape_targets = (aten.reshape.default, aten.view.default)

    def _feeds_mm(node: torch.fx.Node) -> bool:
        return any(
            u.target in mm_targets and len(u.args) >= 2 and u.args[0] is node
            for u in node.users
        )

    for user in wait_node.users:
        if user.target not in reshape_targets:
            continue
        uval = user.meta.get("val")
        if uval is None:
            continue
        if uval.ndim == 2 and uval.shape[1] == hidden and _feeds_mm(user):
            return True
        if uval.ndim == 3 and uval.shape[0] == 1 and uval.shape[2] == hidden:
            for u2 in user.users:
                if u2.target not in reshape_targets:
                    continue
                u2val = u2.meta.get("val")
                if (
                    u2val is not None
                    and u2val.ndim == 2
                    and u2val.shape[1] == hidden
                    and _feeds_mm(u2)
                ):
                    return True
    return False


class PackedAsyncTPCanonicalizePass(CustomGraphPass):
    """Canonicalize batch_size=1 packed sequence all-gathers for micro_pipeline_tp.

    Archon packs variable-length sequences as 3D tensors ``(1, S, D)`` with
    ``Shard(1)`` sequence parallelism. When ``batch_size == 1``, DTensor lowers
    ``Shard(1) -> Replicate()`` all-gather as:

        ag = all_gather_into_tensor(x[1, S_local, D], tp, group) -> [tp, S_local, D]
        wt = wait_tensor(ag)                                     -> [tp, S_local, D]
        v1 = reshape(wt, [1, S, D])
        v2 = reshape(v1, [S, D])
        mm = aten.mm(v2, W)

    TorchInductor's ``micro_pipeline_tp_pass`` skips this chain because there are
    two reshapes between ``wt`` and ``mm`` and ``wt`` has shape ``(tp, S_local, D)``
    while the post-mm reshape produces ``(1, S, N)``.

    For contiguous packed ``(1, S_local, D)`` shards, squeezing the singleton batch
    dimension to ``(S_local, D)`` before ``all_gather_into_tensor`` produces a 2D
    ``(S, D)`` ``wait_tensor`` with identical flat memory layout, allowing
    ``micro_pipeline_tp_pass`` to fuse ``fused_all_gather_matmul`` directly in both
    forward and backward graphs (including activation checkpointing recomputation).
    """

    def __call__(self, graph: torch.fx.Graph) -> None:
        if not torch._inductor.config._micro_pipeline_tp:
            return

        import torch.distributed._symmetric_memory as symm_mem

        reshape_targets = (aten.reshape.default, aten.view.default)

        for node in list(graph.nodes):
            if node.target is not c10d.wait_tensor.default:
                continue
            if not node.args or not isinstance(node.args[0], torch.fx.Node):
                continue
            ag_node = node.args[0]
            if ag_node.target is not c10d.all_gather_into_tensor.default:
                continue
            if len(ag_node.args) < 3:
                continue

            shard_node, group_size, group_name = (
                ag_node.args[0],
                ag_node.args[1],
                ag_node.args[2],
            )
            if (
                not isinstance(shard_node, torch.fx.Node)
                or not isinstance(group_size, int)
                or group_size <= 1
                or not isinstance(group_name, str)
                or not symm_mem.is_symm_mem_enabled_for_group(group_name)
            ):
                continue

            shard_val = shard_node.meta.get("val")
            wt_val = node.meta.get("val")
            if shard_val is None or wt_val is None:
                continue

            # Match packed bs=1 3D tensor: (1, S_local, D) -> (tp, S_local, D)
            if (
                shard_val.ndim != 3
                or shard_val.shape[0] != 1
                or wt_val.ndim != 3
                or wt_val.shape[0] != group_size
                or wt_val.shape[1] != shard_val.shape[1]
                or wt_val.shape[2] != shard_val.shape[2]
            ):
                continue

            hidden = shard_val.shape[2]
            if not isinstance(hidden, int):
                continue

            if not _has_downstream_mm_consumer(node, hidden):
                continue

            # Use -1 for the sequence dimension so dynamic shapes (SymInt) never
            # require embedding raw SymInt expressions into FX reshape args.
            with graph.inserting_before(ag_node):
                shard_2d = graph.call_function(
                    aten.reshape.default,
                    args=(shard_node, [-1, hidden]),
                )
                shard_2d.meta["val"] = shard_val.reshape(-1, hidden)

                ag_2d = graph.call_function(
                    c10d.all_gather_into_tensor.default,
                    args=(shard_2d, group_size, group_name),
                )
                ag_2d.meta["val"] = wt_val.reshape(-1, hidden)

                wt_2d = graph.call_function(
                    c10d.wait_tensor.default,
                    args=(ag_2d,),
                )
                wt_2d.meta["val"] = wt_val.reshape(-1, hidden)

            for user in list(node.users):
                uval = user.meta.get("val")
                if user.target in reshape_targets and uval is not None:
                    if uval.ndim == 2 and uval.shape[1] == hidden:
                        user.replace_all_uses_with(wt_2d)
                        graph.erase_node(user)
                        continue
                    if (
                        uval.ndim == 3
                        and uval.shape[0] == 1
                        and uval.shape[2] == hidden
                    ):
                        for u2 in list(user.users):
                            u2val = u2.meta.get("val")
                            if (
                                u2.target in reshape_targets
                                and u2val is not None
                                and u2val.ndim == 2
                                and u2val.shape[1] == hidden
                            ):
                                u2.replace_all_uses_with(wt_2d)
                                graph.erase_node(u2)
                        if len(user.users) > 0:
                            user.replace_input_with(node, wt_2d)
                        else:
                            graph.erase_node(user)
                        continue

                # Preserve original (tp, S_local, D) shape for any other consumer.
                with graph.inserting_after(wt_2d):
                    restored = graph.call_function(
                        aten.reshape.default,
                        args=(wt_2d, [group_size, -1, hidden]),
                    )
                    restored.meta["val"] = wt_val
                user.replace_input_with(node, restored)

            if len(node.users) == 0:
                graph.erase_node(node)
            if len(ag_node.users) == 0:
                graph.erase_node(ag_node)

    def uuid(self) -> Any:
        return "areal_archon_packed_async_tp_canonicalize_v1"


def _register_packed_async_tp_pass() -> None:
    """Register PackedAsyncTPCanonicalizePass idempotently on Inductor pre-passes."""
    existing = torch._inductor.config.post_grad_custom_pre_pass
    if existing is None:
        torch._inductor.config.post_grad_custom_pre_pass = (
            PackedAsyncTPCanonicalizePass()
        )
        return
    if isinstance(existing, PackedAsyncTPCanonicalizePass):
        return
    if isinstance(existing, (list, tuple)):
        if any(isinstance(p, PackedAsyncTPCanonicalizePass) for p in existing):
            return
        torch._inductor.config.post_grad_custom_pre_pass = [
            *existing,
            PackedAsyncTPCanonicalizePass(),
        ]
        return
    torch._inductor.config.post_grad_custom_pre_pass = [
        existing,
        PackedAsyncTPCanonicalizePass(),
    ]


def _unregister_packed_async_tp_pass() -> None:
    """Remove PackedAsyncTPCanonicalizePass from Inductor pre-passes."""
    existing = torch._inductor.config.post_grad_custom_pre_pass
    if existing is None:
        return
    if isinstance(existing, PackedAsyncTPCanonicalizePass):
        torch._inductor.config.post_grad_custom_pre_pass = None
        return
    if isinstance(existing, (list, tuple)):
        remaining = [
            p for p in existing if not isinstance(p, PackedAsyncTPCanonicalizePass)
        ]
        if not remaining:
            torch._inductor.config.post_grad_custom_pre_pass = None
        elif len(remaining) == 1:
            torch._inductor.config.post_grad_custom_pre_pass = remaining[0]
        else:
            torch._inductor.config.post_grad_custom_pre_pass = remaining


def apply_async_tp(tp_mesh: DeviceMesh) -> None:
    """Enable Async Tensor Parallelism for an Archon TP device mesh.

    Must be called when ``enable_compile=True`` and ``tp_mesh.size() > 1`` on CUDA.
    Idempotent across multiple pipeline stages sharing the same TP group.

    Args:
        tp_mesh: 1D DeviceMesh for Tensor Parallelism.
    """
    if tp_mesh.device_type != "cuda":
        raise ValueError(
            f"Async Tensor Parallelism requires CUDA devices, got '{tp_mesh.device_type}'."
        )
    if tp_mesh.size() <= 1:
        raise ValueError(
            f"Async Tensor Parallelism requires tp_size > 1, got {tp_mesh.size()}."
        )

    import torch.distributed._symmetric_memory as symm_mem
    from torch.distributed import distributed_c10d as c10d

    tp_group = tp_mesh.get_group()
    group_names = [tp_group.group_name]

    # When multiple DeviceMeshes share the same rank subset in one process,
    # DTensor/functional collectives may emit the canonical rank-resolved group name.
    try:
        tp_ranks = dist.get_process_group_ranks(tp_group)
        resolved = c10d._resolve_group_name_by_ranks_and_tag(tp_ranks, "")
        if isinstance(resolved, str) and resolved not in group_names:
            group_names.append(resolved)
    except Exception:
        pass

    # PyTorch 2.13 marks enable_symm_mem_for_group as deprecated, but
    # micro_pipeline_tp_pass still gates fusion on is_symm_mem_enabled_for_group.
    for gname in group_names:
        if not symm_mem.is_symm_mem_enabled_for_group(gname):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                symm_mem.enable_symm_mem_for_group(gname)

    torch._inductor.config._micro_pipeline_tp = True
    _register_packed_async_tp_pass()

    _get_logger().info(
        f"Enabled Async Tensor Parallelism (micro_pipeline_tp) for TP group(s) "
        f"{group_names} (tp_size={tp_mesh.size()})"
    )


def disable_async_tp() -> None:
    """Disable TorchInductor Async TP config and remove Archon's pre-pass."""
    torch._inductor.config._micro_pipeline_tp = False
    _unregister_packed_async_tp_pass()


__all__ = [
    "PackedAsyncTPCanonicalizePass",
    "apply_async_tp",
    "disable_async_tp",
]
