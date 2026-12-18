# SPDX-License-Identifier: Apache-2.0

"""DP-only Megatron resize within the standalone, single-node Actor benchmark.

The bootstrap process groups continue to own TP communication. The temporary
groups in this module own DP and optimizer collectives. Resize at an idle
boundary or after a complete local backward before the first DP reduction.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import pickle
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta
from time import monotonic
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from areal.engine.megatron_utils.optimizer_chain import iter_megatron_optimizer_leaves

if TYPE_CHECKING:
    from areal.engine.megatron_engine import MegatronEngine

TIMEOUT = timedelta(minutes=7)
_CHUNK_BYTES = 128 * 1024**2
_OPTIMIZER_KEYS = ("param", "exp_avg", "exp_avg_sq")
Bounds = Mapping[int, Mapping[str, tuple[int, int]]]
Region = tuple[str, int, int]
Shards = dict[str, tuple[int, int, tuple[torch.Tensor, ...]]]


def plan_optimizer_migration(
    sources: Bounds, targets: Bounds
) -> dict[tuple[int, int], list[Region]]:
    """Plan parameter-relative copies, validating exact coverage in both layouts."""
    plan = {}
    src_coverage = defaultdict(list)
    dst_coverage = defaultdict(list)
    for src, source in sources.items():
        for dst, target in targets.items():
            regions = []
            for name in sorted(source.keys() & target.keys()):
                first, last = source[name]
                dst_first, dst_last = target[name]
                start, stop = max(first, dst_first), min(last, dst_last)
                if start < stop:
                    src_coverage[src, name].append((start, stop))
                    dst_coverage[dst, name].append((start, stop))
                    regions.append((name, start, stop))
            if regions:
                plan[src, dst] = regions

    for layout, coverage in ((sources, src_coverage), (targets, dst_coverage)):
        for rank, params in layout.items():
            for name, (start, stop) in params.items():
                cursor = start
                for first, last in sorted(coverage[rank, name]):
                    if first != cursor:
                        raise ValueError(
                            f"Noncontiguous optimizer shard {name} on {rank}"
                        )
                    cursor = last
                if start < 0 or start >= stop or cursor != stop:
                    raise ValueError(
                        f"Invalid or uncovered optimizer shard {name} on {rank}"
                    )
    return plan


@contextmanager
def removable_ddp_hooks() -> Iterator[None]:
    """Record hook targets during DDP construction so a retained model can rebind."""
    from megatron.core.distributed import DistributedDataParallel

    original = DistributedDataParallel._make_backward_post_hook

    def make(wrapper, parameter):
        target = [original(wrapper, parameter)]
        wrapper.__dict__.setdefault("_retained_worker_hooks", []).append(target)

        def hook(*args):
            if target:
                return target[0](*args)

        return hook

    DistributedDataParallel._make_backward_post_hook = make
    try:
        yield
    finally:
        DistributedDataParallel._make_backward_post_hook = original


def initialize_adam_state(engine: MegatronEngine) -> None:
    """Allocate the native Adam moments without a temporary checkpoint copy."""
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer

    for leaf in iter_megatron_optimizer_leaves(engine.optimizer):
        optimizer = leaf.optimizer
        if (
            type(leaf) is not DistributedOptimizer
            or type(optimizer).__name__ != "FusedAdam"
            or leaf.config.use_precision_aware_optimizer
            or tuple(sorted(leaf.optimizer_state_keys)) != _OPTIMIZER_KEYS[1:]
        ):
            raise ValueError(
                "Actor resize requires ordinary DistributedOptimizer/FusedAdam"
            )
        for group in optimizer.param_groups:
            for param in group["params"]:
                for key in leaf.optimizer_state_keys:
                    if key not in optimizer.state[param]:
                        if int(group.get("step", 0)):
                            raise ValueError(
                                "Optimizer step present without Adam state"
                            )
                        optimizer._initialize_state(param, key, False, False)


@dataclass(frozen=True)
class ResizeGroups:
    ranks: tuple[int, ...]
    peers: tuple[int, ...]
    lane: dist.ProcessGroup
    all_ranks: dist.ProcessGroup
    cpu: dist.ProcessGroup

    def close(self) -> None:
        for group in (self.cpu, self.all_ranks, self.lane):
            dist.destroy_process_group(group)


def _build_groups(
    rank: int, ranks: tuple[int, ...], label: str, store: dist.TCPStore
) -> ResizeGroups:
    from areal.engine.awex.transport.nccl_group import init_custom_process_group

    lane_index = rank % 2
    peers = tuple(peer for peer in ranks if peer % 2 == lane_index)

    def group(name, members, backend):
        return init_custom_process_group(
            backend=backend,
            store=store,
            rank=members.index(rank),
            world_size=len(members),
            group_name=f"actor-resize-{label}-{name}",
            timeout=TIMEOUT,
        )

    lane = group(f"lane-{lane_index}", peers, "nccl")
    all_ranks = group("all", ranks, "nccl")
    cpu = group("cpu", ranks, "gloo")
    probe = torch.zeros(1, device="cuda")
    dist.all_reduce(probe, group=lane)
    dist.all_reduce(probe, group=all_ranks)
    dist.barrier(group=cpu)
    torch.cuda.synchronize()
    return ResizeGroups(ranks, peers, lane, all_ranks, cpu)


def _rebind(engine: MegatronEngine, groups: ResizeGroups) -> None:
    from megatron.core import parallel_state as mpu
    from megatron.core.distributed import DistributedDataParallel
    from megatron.core.optimizer import get_megatron_optimizer
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.utils import get_model_config

    from areal.engine.megatron_engine import _MegatronModelList

    (before,) = engine.model
    module = before.module
    ddp_config = copy.deepcopy(before.ddp_config)
    leaves = iter_megatron_optimizer_leaves(engine.optimizer)
    optimizer_config = copy.deepcopy(next(iter(leaves)).config)
    if (
        engine.dtype != torch.bfloat16
        or engine.enable_fp8
        or getattr(engine.tf_config, "num_moe_experts", None)
        or ddp_config.overlap_param_gather
        or ddp_config.overlap_grad_reduce
        or ddp_config.delay_wgrad_compute
        or ddp_config.num_distributed_optimizer_instances != 1
        or not getattr(before, "_retained_worker_hooks", None)
    ):
        raise ValueError(
            "Actor resize requires the benchmark's dense BF16 DDP configuration"
        )
    for hook_target in before._retained_worker_hooks:
        hook_target.clear()
    engine._ensure_weight_residency().release_grad_memory()
    if engine.checkpointer is not None:
        engine.checkpointer.close()
        engine.checkpointer = None
    engine.lr_scheduler.optimizer = None
    engine.optimizer = engine.model = None
    del before, leaves
    gc.collect()
    torch.cuda.empty_cache()

    lane = groups.lane
    pg = ProcessGroupCollection.use_mpu_process_groups(
        ["tp", "pp", "mp", "ep", "expt_tp", "tp_ep_pp", "tp_ep_pp_with_egtp_remat"]
    )
    pg.dp = pg.dp_cp = pg.expt_dp = lane
    pg.intra_dist_opt = groups.all_ranks
    for name in (
        "_DATA_PARALLEL_GROUP",
        "_DATA_PARALLEL_GROUP_WITH_CP",
        "_DATA_PARALLEL_GROUP_WITH_GTP_REMAT",
        "_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT",
        "_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP",
        "_INTRA_PARTIAL_DATA_PARALLEL_GROUP_WITH_CP_WITH_GTP_REMAT",
        "_EXPERT_DATA_PARALLEL_GROUP",
        "_INTRA_EXPERT_DATA_PARALLEL_GROUP",
    ):
        if hasattr(mpu, name):
            setattr(mpu, name, lane)
    for name in (
        "_TENSOR_AND_DATA_PARALLEL_GROUP",
        "_TENSOR_AND_DATA_PARALLEL_GROUP_WITH_CP",
        "_INTRA_DISTRIBUTED_OPTIMIZER_INSTANCE_GROUP",
    ):
        if hasattr(mpu, name):
            setattr(mpu, name, groups.all_ranks)
    if (mpu.get_data_parallel_world_size(), mpu.get_data_parallel_rank()) != (
        lane.size(),
        lane.rank(),
    ):
        raise RuntimeError("Megatron did not adopt the resized DP group")

    with removable_ddp_hooks():
        model = DistributedDataParallel(
            get_model_config(module), ddp_config, module, pg_collection=pg
        )
    model.vp_stage = 0
    engine.model = _MegatronModelList([model])
    engine.optimizer = get_megatron_optimizer(
        optimizer_config, engine.model, use_gloo_process_groups=False, pg_collection=pg
    )
    engine.lr_scheduler.optimizer = engine.optimizer
    engine._cpu_group = groups.cpu
    engine._set_optimizer_grad_scale_func()
    initialize_adam_state(engine)


def _optimizer_shards(engine: MegatronEngine) -> Shards:
    names = {
        id(param): name for name, param in engine.model[0].module.named_parameters()
    }
    shards = {}
    for leaf in iter_megatron_optimizer_leaves(engine.optimizer):
        for param in leaf.model_param_group_index_map:
            name = names[id(param)]
            bounds = leaf._get_model_param_range_map(param)["param"]
            states = leaf._get_main_param_and_optimizer_states(param)
            tensors = tuple(states[key].view(-1) for key in _OPTIMIZER_KEYS)
            if name in shards or any(
                t.dtype != torch.float32
                or not t.is_cuda
                or t.numel() != bounds.end - bounds.start
                for t in tensors
            ):
                raise ValueError(f"Unsupported optimizer shard for {name}")
            shards[name] = (bounds.start, bounds.end, tensors)
    if not shards:
        raise ValueError("Actor resize requires materialized Adam shards")
    return shards


def _bounds(shards: Shards) -> dict[str, tuple[int, int]]:
    return {name: (start, stop) for name, (start, stop, _) in shards.items()}


def _views(regions: Iterable[Region], shards: Shards) -> Iterator[torch.Tensor]:
    for name, start, stop in regions:
        first, _, tensors = shards[name]
        for tensor in tensors:
            yield tensor[start - first : stop - first]


def _transmit(
    group: dist.ProcessGroup, peer: int, tensor: torch.Tensor, send: bool
) -> None:
    # Use the communicator's local rank, independent of the bootstrap world.
    operation = group.send if send else group.recv
    elements = _CHUNK_BYTES // tensor.element_size()
    for chunk in tensor.view(-1).split(elements):
        operation([chunk], peer, 0).wait()


def _digest(tensors: Iterable[torch.Tensor]) -> str:
    samples = defaultdict(list)
    for tensor in tensors:
        if tensor.numel():
            flat = tensor.reshape(-1)
            samples[str(tensor.dtype)].extend(
                (flat[0], flat[flat.numel() // 2], flat[-1])
            )
    fingerprint = hashlib.sha256()
    for dtype, values in sorted(samples.items()):
        fingerprint.update(dtype.encode())
        fingerprint.update(
            torch.stack(values).cpu().view(torch.uint8).numpy().tobytes()
        )
    return fingerprint.hexdigest()


def _gpu_weights(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value
        for name, value in sorted(module.state_dict().items())
        if torch.is_tensor(value) and value.is_cuda
    }


@torch.no_grad()
def _copy_model(rank, donor_pairs, module, transport, store, label) -> int:
    for source, target in donor_pairs.items():
        if rank in (source, target):
            break
    else:
        return 0
    send = rank == source
    peer = transport.peers.index(target if send else source)
    weights = _gpu_weights(module)
    for tensor in weights.values():
        if tensor.numel():
            buffer = tensor.contiguous()
            _transmit(transport.lane, peer, buffer, send)
            if not send and buffer.data_ptr() != tensor.data_ptr():
                tensor.copy_(buffer)
    other = {
        name: value
        for name, value in module.state_dict().items()
        if name not in weights
    }
    key = f"{label}/model-extras/{source}"
    if send:
        store.set(key, pickle.dumps(other))
        return sum(t.numel() * t.element_size() for t in weights.values())
    if other:
        module.load_state_dict(weights | pickle.loads(store.get(key)), strict=True)
    return 0


def _steps(engine: MegatronEngine) -> list[list[int]]:
    return [
        [int(group.get("step", 0)) for group in leaf.optimizer.param_groups]
        for leaf in iter_megatron_optimizer_leaves(engine.optimizer)
    ]


@torch.no_grad()
def _copy_optimizer(
    rank: int,
    plan: dict[tuple[int, int], list[Region]],
    old: Shards,
    new: Shards,
    transport: ResizeGroups,
) -> tuple[int, int]:
    sent = local = 0
    for (src, dst), regions in plan.items():
        if rank == src == dst:
            for a, b in zip(_views(regions, old), _views(regions, new), strict=True):
                b.copy_(a)
                local += a.numel() * a.element_size()
        elif rank == src or rank == dst:
            send = rank == src
            peer = transport.peers.index(dst if send else src)
            for tensor in _views(regions, old if send else new):
                _transmit(transport.lane, peer, tensor, send)
                if send:
                    sent += tensor.numel() * tensor.element_size()
    return sent, local


@torch.no_grad()
def save_local_grads(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Keep TP-local gradients before DDP frees its storage."""
    return {
        name: p.main_grad.to("cpu", copy=True)
        for name, p in module.named_parameters()
        if p.requires_grad
    }


@torch.no_grad()
def merge_dp_grads(module: torch.nn.Module, lane: dist.ProcessGroup) -> None:
    """Include retiring ranks before the old DP group loses any TP peers."""
    for param in module.parameters():
        if param.requires_grad:
            dist.all_reduce(param.main_grad, group=lane)
            param.main_grad.div_(lane.size())


@torch.no_grad()
def restore_local_grads(
    module, saved, old_dp: int, new_dp: int, *, merged=False
) -> None:
    """For local loss sums scaled by DP / full-batch mass and a final DP mean."""
    if merged:
        if saved is None or not 0 < new_dp < old_dp:
            raise ValueError("DP shrink requires the old group's mean gradient")
    elif not 0 < old_dp < new_dp:
        raise ValueError("Unmerged gradients can only be used for DP expansion")
    grads = {k: p.main_grad for k, p in module.named_parameters() if p.requires_grad}
    if saved is None:  # Joining rank
        for grad in grads.values():
            grad.zero_()
        return
    if grads.keys() != saved.keys() or any(
        g.shape != saved[k].shape or g.dtype != saved[k].dtype for k, g in grads.items()
    ):
        raise ValueError("Trainable gradient layout changed during DP resize")
    for name, grad in grads.items():
        grad.copy_(saved[name])
        if not merged:
            grad.mul_(new_dp / old_dp)


def resize_actor(
    engine: MegatronEngine,
    rank: int,
    store: dist.TCPStore,
    label: str,
    before: tuple[int, ...],
    after: tuple[int, ...],
    *,
    donors: dict[int, int],
    previous: ResizeGroups | None,
    preserve_grads: bool = False,
) -> tuple[ResizeGroups | None, dict[str, int | float]]:
    """Rebuild DDP and repartition state on the existing and joining workers."""
    from megatron.core import parallel_state as mpu

    shrinking = len(after) < len(before)
    for ranks in (before, after):
        members = set(ranks)
        if (
            not members
            or len(members) != len(ranks)
            or any(r ^ 1 not in members for r in ranks)
        ):
            raise ValueError("DP resize requires complete, distinct TP2 pairs")
    if preserve_grads and engine.tf_config.calculate_per_token_loss:
        raise ValueError(
            "Retained gradients require DP averaging, not token-sum reduction"
        )
    if not shrinking:
        if (
            not set(before) < set(after)
            or not set(donors).issubset(before)
            or set(donors.values()) != set(after).difference(before)
            or len(set(donors.values())) != len(donors)
            or any(src % 2 != dst % 2 for src, dst in donors.items())
        ):
            raise ValueError(
                "Expansion must assign one same-lane donor to each new rank"
            )
    elif not set(after).issubset(before) or donors:
        raise ValueError("Shrink must select survivors from the active DP group")
    if previous is not None and previous.ranks != before:
        raise ValueError("Resize source differs from the active DP group")

    tp = mpu.get_tensor_model_parallel_group()
    module = engine.model[0].module
    old = _optimizer_shards(engine) if rank in before else {}
    if rank in before:
        store.set(
            f"{label}/old/{rank}",
            json.dumps(
                {
                    "bounds": _bounds(old),
                    "scheduler": engine.lr_scheduler.state_dict(),
                    "steps": _steps(engine),
                    "version": engine.get_version(),
                }
            ),
        )
    transport = previous
    if shrinking:
        if transport is None:
            transport = _build_groups(rank, before, label + "-old", store)
        if preserve_grads:
            merge_dp_grads(module, transport.lane)
    groups = _build_groups(rank, after, label, store) if rank in after else None
    if not shrinking:
        transport = groups
    if transport is None or not set(before).union(after).issubset(transport.ranks):
        raise ValueError("Resize transport must include source and target workers")
    groups_ready = monotonic()

    if groups:
        saved = save_local_grads(module) if preserve_grads and rank in before else None
        _rebind(engine, groups)
        if preserve_grads:
            engine.optimizer_zero_grad()
            restore_local_grads(
                module, saved, len(before) // 2, len(after) // 2, merged=shrinking
            )
            del saved
        if (
            engine.model[0].module is not module
            or mpu.get_tensor_model_parallel_group() is not tp
        ):
            raise RuntimeError("DP resize replaced the model or the TP group")
        new = _optimizer_shards(engine)
        store.set(f"{label}/new/{rank}", json.dumps(_bounds(new)))
    else:
        new = {}
    buffers_ready = monotonic()

    sources = {
        peer: json.loads(store.get(f"{label}/old/{peer}"))
        for peer in transport.peers
        if peer in before
    }
    targets = {
        peer: json.loads(store.get(f"{label}/new/{peer}"))
        for peer in transport.peers
        if peer in after
    }
    inherited = next(iter(sources.values()))
    for source in sources.values():
        if any(
            source[key] != inherited[key] for key in ("steps", "scheduler", "version")
        ):
            raise RuntimeError("Source workers disagree on Actor update progress")
    plan = plan_optimizer_migration(
        {r: row["bounds"] for r, row in sources.items()}, targets
    )

    model_sent = _copy_model(rank, donors, module, transport, store, label)
    sent, local = _copy_optimizer(rank, plan, old, new, transport)
    if groups:
        engine.set_version(inherited["version"])
        engine.lr_scheduler.num_steps = 0
        engine.lr_scheduler.load_state_dict(inherited["scheduler"])
        leaves = iter_megatron_optimizer_leaves(engine.optimizer)
        for leaf, steps in zip(leaves, inherited["steps"], strict=True):
            for group, step in zip(leaf.optimizer.param_groups, steps, strict=True):
                group["step"] = step
        if engine.lr_scheduler.state_dict() != inherited["scheduler"]:
            raise RuntimeError("Restored learning-rate schedule differs from source")
    torch.cuda.synchronize()
    dist.barrier(group=transport.cpu)
    state_ready = monotonic()

    for (src, dst), regions in plan.items():
        key = f"{label}/fingerprint/{src}/{dst}"
        if rank == src:
            store.set(key, _digest(_views(regions, old)))
        if rank == dst and _digest(_views(regions, new)) != store.get(key).decode():
            raise RuntimeError(
                f"Optimizer samples differ across transfer {src} → {dst}"
            )
    if groups:
        fingerprint = _digest(_gpu_weights(module).values())
        store.set(f"{label}/weights/{rank}", fingerprint)
        for peer in targets:
            if store.get(f"{label}/weights/{peer}").decode() != fingerprint:
                raise RuntimeError(f"GPU weight samples disagree with worker {peer}")
    dist.barrier(group=transport.cpu)
    if shrinking and previous is None:
        transport.close()
    return groups, {
        "groups_ready": groups_ready,
        "buffers_ready": buffers_ready,
        "state_ready": state_ready,
        "optimizer_sent_bytes": sent,
        "optimizer_local_bytes": local,
        "model_sent_bytes": model_sent,
        "version": inherited["version"],
    }
