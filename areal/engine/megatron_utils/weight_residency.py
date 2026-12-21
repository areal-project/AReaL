# SPDX-License-Identifier: Apache-2.0

"""Megatron flat-buffer GPU residency management.

This module deliberately has no AWEX transport or publication state.  It owns
the single source of truth for model-weight, optimizer-state, and gradient
buffer residency used by both persistent scoring workers and AWEX publishers.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from areal.engine.megatron_utils.optimizer_chain import (
    OptimizerResidencyEntry,
    OptimizerResidencyPlan,
    build_optimizer_residency_plan,
    checkpoint_awex_residency,
    iter_megatron_optimizer_leaves,
)
from areal.infra.platforms import current_platform
from areal.utils.logging import getLogger

if TYPE_CHECKING:
    from areal.engine.megatron_engine import MegatronEngine


logger = getLogger("MegatronResidency")


@dataclass(frozen=True)
class _HostSnapshot:
    storage: torch.UntypedStorage
    host: torch.Tensor
    device: torch.device


@dataclass(frozen=True)
class _MasterSnapshot:
    storage: torch.UntypedStorage
    size: int
    param: torch.Tensor
    owner: Any
    master: torch.Tensor
    digest: bytes


def _master_digest(master: torch.Tensor) -> bytes:
    # Hash only this contiguous FP32 view, including writes through .data.
    return hashlib.sha256(memoryview(master.detach().numpy()).cast("B")).digest()


class MegatronWeightResidency:
    """Own CPU/GPU residency for MCore DDP flat buffers and optimizer state."""

    def __init__(self, engine: MegatronEngine) -> None:
        self._engine = engine
        self._released_tags: set[str] = set()
        self._optimizer_residency_plan: OptimizerResidencyPlan | None = None
        self._ordinary_optimizer_restores: dict[
            int, list[tuple[torch.Tensor, torch.device]]
        ] = {}
        # Some optimizers use DDP gradient buffers without param_data. Keep
        # storage identity intact: optimizer owner schemas and tied views refer
        # to the original storage, even while its allocation is absent.
        self._unbuffered_weights: dict[int, _HostSnapshot] = {}
        self._master_backed_weights: dict[int, _MasterSnapshot] = {}

    @property
    def released_tags(self) -> frozenset[str]:
        """Return an immutable snapshot of currently offloaded state tags."""
        return frozenset(self._released_tags)

    def is_released(self, tag: str) -> bool:
        """Return whether one residency tag is currently offloaded."""
        return tag in self._released_tags

    def checkpoint_residency(self, *, with_model: bool, with_optimizer: bool):
        """Temporarily restore only resources required by a checkpoint."""
        return checkpoint_awex_residency(
            self,
            self._engine.optimizer,
            with_model=with_model,
            with_optimizer=with_optimizer,
        )

    def release_memory(self, tags: list[str] | None = None) -> None:
        tags = tags or ["optimizer", "weights"]
        tags_to_release = [t for t in tags if t not in self._released_tags]
        if not tags_to_release:
            return

        adapter = getattr(self._engine, "_weftmoe_adapter", None)
        if adapter is not None and (
            "weights" in tags_to_release
            or getattr(adapter, "master_weights", None) is None
        ):
            adapter.suspend()

        if "optimizer" in tags_to_release:
            self._offload_optimizer_states()
            self._released_tags.add("optimizer")
        if "weights" in tags_to_release:
            self._offload_model_weights()
            self._released_tags.add("weights")

        current_platform.clear_memory()
        logger.info("release_memory done: tags=%s", tags_to_release)

    def resume_memory(self, tags: list[str] | None = None) -> None:
        tags = tags or ["optimizer", "weights"]
        tags_to_resume = [t for t in tags if t in self._released_tags]
        if not tags_to_resume:
            return

        if "weights" in tags_to_resume:
            self._reload_model_weights(load_grad=False)
        if "optimizer" in tags_to_resume:
            self._reload_optimizer_states()
        current_platform.synchronize()
        self._released_tags.difference_update(tags_to_resume)
        if "optimizer" in tags_to_resume:
            self._optimizer_residency_plan = None
            self._ordinary_optimizer_restores.clear()
        logger.info("resume_memory done: tags=%s", tags_to_resume)

    def release_grad_memory(self) -> None:
        """Release gradient buffers while retaining sizes for training restore."""
        from megatron.core.distributed import DistributedDataParallel as DDP

        model = self._engine.model
        if model is None:
            return
        if not isinstance(model, (list, tuple)):
            model = [model]
        count = 0
        for chunk in model:
            if isinstance(chunk, DDP):
                for buffers in [chunk.buffers, chunk.expert_parallel_buffers]:
                    for buf in buffers:
                        if buf.grad_data.storage().size() > 0:
                            buf.grad_data_size = buf.grad_data.storage().size()
                            buf.grad_data.storage().resize_(0)
                            count += 1
        if count > 0:
            current_platform.clear_memory()
        logger.info("Released %d grad buffers", count)

    def ensure_grad_buffers(self) -> None:
        """Reallocate discarded gradient buffers before training."""
        from megatron.core.distributed import DistributedDataParallel as DDP

        model = self._engine.model
        if model is None:
            return
        if not isinstance(model, (list, tuple)):
            model = [model]
        count = 0
        for chunk in model:
            if isinstance(chunk, DDP):
                for buffers in [chunk.buffers, chunk.expert_parallel_buffers]:
                    for buf in buffers:
                        if (
                            hasattr(buf, "grad_data_size")
                            and buf.grad_data.storage().size() == 0
                        ):
                            buf.grad_data.storage().resize_(buf.grad_data_size)
                            buf.grad_data.zero_()
                            count += 1
        if count > 0:
            current_platform.synchronize()
            logger.info("Allocated %d grad buffers for training", count)

    def _offload_model_weights(self) -> None:
        from megatron.core.distributed import DistributedDataParallel as DDP

        model = self._engine.model
        if model is None:
            return
        if not isinstance(model, (list, tuple)):
            model = [model]
        if any(not isinstance(chunk, DDP) for chunk in model):
            raise RuntimeError(
                "Megatron flat-buffer residency requires MCore DDP; per-parameter weight offload is forbidden"
            )
        flat_storages = {
            buf.param_data.untyped_storage()._cdata
            for chunk in model
            for buf in (*chunk.buffers, *chunk.expert_parallel_buffers)
            if buf.param_data is not None
        }
        # A flat-buffer allocation may have failed after unbuffered snapshots
        # were committed. Keep those originals when retrying the remaining buffers.
        if not self._unbuffered_weights and not self._master_backed_weights:
            self._offload_unbuffered_weights(model, flat_storages)
        count = 0
        nbytes = 0
        for chunk in model:
            for buffers in [chunk.buffers, chunk.expert_parallel_buffers]:
                for buf in buffers:
                    move_params = (
                        getattr(buf, "_weftmoe_fp8_master_managed", False) is not True
                    )
                    if move_params and buf.param_data is not None:
                        size = buf.param_data.untyped_storage().nbytes()
                        nbytes += size
                        count += int(size > 0)
                    if hasattr(buf, "offload_to_cpu"):
                        # MCore otherwise creates a pageable copy of the whole
                        # flat buffer before allocating the persistent pinned copy.
                        # MCore releases shared MXFP8 storage via grad_data.
                        # A separate CPU copy would trigger a spurious reload.
                        grad = getattr(buf, "grad_data", None)
                        if (
                            move_params
                            and hasattr(buf, "param_data_cpu")
                            and buf.param_data_cpu is None
                            and buf.param_data is not None
                            and buf.param_data.untyped_storage().nbytes() > 0
                            and (
                                grad is None
                                or grad.untyped_storage().data_ptr()
                                != buf.param_data.untyped_storage().data_ptr()
                            )
                        ):
                            buf.param_data_cpu = torch.empty_like(
                                buf.param_data, device="cpu", pin_memory=True
                            )
                        buf.offload_to_cpu(move_params=move_params)
                        continue
                    if (
                        buf.param_data is not None
                        and move_params
                        and buf.param_data.storage().size() > 0
                    ):
                        if not hasattr(buf, "cpu_param_data"):
                            buf.cpu_param_data = torch.zeros(
                                buf.param_data.data.shape,
                                dtype=buf.param_data.data.dtype,
                                pin_memory=True,
                                device="cpu",
                            )
                        buf.cpu_param_data.copy_(buf.param_data.data)
                        buf.param_data_size = buf.param_data.storage().size()
                        buf.param_data.storage().resize_(0)
                    if buf.grad_data.storage().size() > 0:
                        buf.grad_data_size = buf.grad_data.storage().size()
                        buf.grad_data.storage().resize_(0)
        current_platform.synchronize()
        nbytes += sum(
            snapshot.host.numel() for snapshot in self._unbuffered_weights.values()
        )
        logger.info(
            "Offloaded %d flat weight buffers and %d unbuffered storages (%d bytes) to CPU; %d expert storages restored from existing FP32 masters",
            count,
            len(self._unbuffered_weights),
            nbytes,
            len(self._master_backed_weights),
        )

    @staticmethod
    def _storage_bytes(
        storage: torch.UntypedStorage, size: int, device: torch.device
    ) -> torch.Tensor:
        return torch.empty(0, dtype=torch.uint8, device=device).set_(
            storage, 0, (size,), (1,)
        )

    @torch.no_grad()
    def _offload_unbuffered_weights(
        self, model: Sequence[torch.nn.Module], flat_storages: set[int]
    ) -> None:
        if self._unbuffered_weights or self._master_backed_weights:
            raise RuntimeError("Unbuffered weights are already offloaded")
        storages = {}
        grad_storages = {
            grad.untyped_storage()._cdata
            for chunk in model
            for param in chunk.parameters()
            for grad in (getattr(param, "main_grad", None), param.grad)
            if grad is not None
        }
        for chunk in model:
            for param in chunk.parameters():
                storage = param.untyped_storage()
                if storage._cdata in flat_storages or storage.nbytes() == 0:
                    continue
                if not storage.resizable():
                    raise RuntimeError("Cannot offload non-resizable parameter storage")
                if storage._cdata in grad_storages:
                    raise RuntimeError("Parameter storage aliases a gradient buffer")
                storages[storage._cdata] = (storage, param.device)
        # Complete consumers before releasing any allocation. Copy entire
        # storages once, including shared views with nonzero offsets.
        has_device_storage = any(
            device.type != "cpu" for _, device in storages.values()
        )
        if has_device_storage:
            current_platform.synchronize()
        masters = self._expert_restore_sources(model, storages)
        master_snapshots = {}
        host_snapshots = {}
        try:
            for key, (storage, device) in storages.items():
                size = storage.nbytes()
                if key in masters:
                    param, owner, master = masters[key]
                    master_snapshots[key] = _MasterSnapshot(
                        storage, size, param, owner, master, _master_digest(master)
                    )
                    continue
                host = torch.empty(
                    size,
                    dtype=torch.uint8,
                    device="cpu",
                    pin_memory=device.type != "cpu",
                )
                host_snapshots[key] = _HostSnapshot(storage, host, device)
                host.copy_(
                    self._storage_bytes(storage, size, device), non_blocking=True
                )
        finally:
            if has_device_storage:
                current_platform.synchronize()
        self._master_backed_weights = master_snapshots
        self._unbuffered_weights = host_snapshots
        for storage, _ in storages.values():
            storage.resize_(0)

    @torch.no_grad()
    def _expert_restore_sources(
        self,
        model: Sequence[torch.nn.Module],
        storages: dict[int, tuple[torch.UntypedStorage, torch.device]],
    ) -> dict[int, tuple[torch.Tensor, Any, torch.Tensor]]:
        """Release BF16 expert copies using their authoritative FP32 masters.

        Drain pending writes before fingerprinting each eligible CPU master view.
        Tied or partially owned matrices retain byte snapshots. Checkpoints
        restore weights before changing masters.
        """
        optimizer = getattr(self._engine, "optimizer", None)
        providers = []
        for leaf in iter_megatron_optimizer_leaves(optimizer):
            owner = getattr(leaf, "optimizer", leaf)
            if callable(getattr(owner, "get_full_parameter_master", None)):
                drain = getattr(owner, "drain", None)
                if callable(drain):
                    drain()
                providers.append(owner)
        if not providers:
            return {}
        aliases = {}
        for chunk in model:
            for _, tensor in list(
                chunk.named_parameters(remove_duplicate=False)
            ) + list(chunk.named_buffers(remove_duplicate=False)):
                key = tensor.untyped_storage()._cdata
                aliases[key] = aliases.get(key, 0) + 1
        sources = {}
        for chunk in model:
            for param in chunk.parameters():
                key = param.untyped_storage()._cdata
                if (
                    key not in storages
                    or aliases.get(key) != 1
                    or getattr(param, "allreduce", True)
                    or param.dtype != torch.bfloat16
                    or not param.is_contiguous()
                    or param.storage_offset()
                    or param.numel() * param.element_size() != storages[key][0].nbytes()
                ):
                    continue
                for owner in providers:
                    master = owner.get_full_parameter_master(param)
                    if (
                        master is not None
                        and master.device.type == "cpu"
                        and master.is_contiguous()
                        and master.dtype == torch.float32
                        and master.numel() == param.numel()
                    ):
                        sources[key] = (param, owner, master)
                        break
        return sources

    @torch.no_grad()
    def _reload_unbuffered_weights(self) -> None:
        # Validate every source before restoring any storage. A changed master
        # while weights are released violates the residency lease ordering.
        for snapshot in self._master_backed_weights.values():
            if (
                snapshot.owner.get_full_parameter_master(snapshot.param)
                is not snapshot.master
                or _master_digest(snapshot.master) != snapshot.digest
            ):
                raise RuntimeError(
                    "Optimizer master changed while model weights were offloaded"
                )
        for snapshot in self._master_backed_weights.values():
            snapshot.storage.resize_(snapshot.size)
            param = snapshot.param
            param.data.copy_(snapshot.master.view(param.shape))
        for snapshot in self._unbuffered_weights.values():
            snapshot.storage.resize_(snapshot.host.numel())
            self._storage_bytes(
                snapshot.storage, snapshot.host.numel(), snapshot.device
            ).copy_(snapshot.host, non_blocking=True)
        if any(
            s.device.type != "cpu" for s in self._unbuffered_weights.values()
        ) or any(
            s.param.device.type != "cpu" for s in self._master_backed_weights.values()
        ):
            current_platform.synchronize()
        self._unbuffered_weights.clear()
        self._master_backed_weights.clear()

    def _reload_model_weights(self, load_grad: bool = False) -> None:
        from megatron.core.distributed import DistributedDataParallel as DDP

        model = self._engine.model
        if model is None:
            return
        if not isinstance(model, (list, tuple)):
            model = [model]
        for chunk in model:
            if isinstance(chunk, DDP):
                for buffers in [chunk.buffers, chunk.expert_parallel_buffers]:
                    for buf in buffers:
                        if hasattr(buf, "reload_from_cpu"):
                            buf.reload_from_cpu(
                                move_params=not getattr(
                                    buf, "_weftmoe_fp8_master_managed", False
                                ),
                                move_grads=load_grad,
                            )
                            continue
                        if buf.param_data is not None and not getattr(
                            buf, "_weftmoe_fp8_master_managed", False
                        ):
                            if buf.param_data.storage().size() == 0:
                                buf.param_data.storage().resize_(buf.param_data_size)
                            buf.param_data.copy_(buf.cpu_param_data, non_blocking=True)
                        if (
                            load_grad
                            and hasattr(buf, "grad_data_size")
                            and buf.grad_data.storage().size() == 0
                        ):
                            buf.grad_data.storage().resize_(buf.grad_data_size)
                            buf.grad_data.zero_()
            else:
                raise RuntimeError(
                    "Cannot reload Megatron weights without MCore DDP flat buffers"
                )
        self._reload_unbuffered_weights()
        current_platform.synchronize()
        logger.info("Reloaded model weights to GPU (load_grad=%s)", load_grad)

    def _offload_optimizer_states(self) -> None:
        optimizer = self._engine.optimizer
        plan = build_optimizer_residency_plan(optimizer)
        if self._ordinary_optimizer_restores:
            raise RuntimeError("stale ordinary optimizer state before AWEX release")
        ordinary_restores: dict[int, list[tuple[torch.Tensor, torch.device]]] = {}
        for index, entry in enumerate(plan.entries):
            if entry.managed_optimizer is not None:
                entry.managed_optimizer.offload_to_cpu()
            else:
                ordinary_restores[index] = self._release_ordinary_optimizer(entry)
        current_platform.synchronize()
        self._purge_te_cache()
        self._ordinary_optimizer_restores = ordinary_restores
        self._optimizer_residency_plan = plan
        logger.info(
            "Released optimizer state for %d managed and %d ordinary leaves",
            sum(entry.managed_optimizer is not None for entry in plan.entries),
            sum(entry.managed_optimizer is None for entry in plan.entries),
        )

    def _reload_optimizer_states(self) -> None:
        plan = self._optimizer_residency_plan
        if plan is None:
            return
        for index, entry in enumerate(plan.entries):
            if entry.managed_optimizer is not None:
                entry.managed_optimizer.restore_from_cpu()
                continue
            for tensor, device in self._ordinary_optimizer_restores.get(index, []):
                tensor.data = tensor.data.to(device, non_blocking=True)
        current_platform.synchronize()
        self._ordinary_optimizer_restores.clear()
        self._optimizer_residency_plan = None
        logger.info("Restored managed and ordinary optimizer state")

    def _release_ordinary_optimizer(
        self, entry: OptimizerResidencyEntry
    ) -> list[tuple[torch.Tensor, torch.device]]:
        """Mirror AWEX's original ordinary Megatron optimizer migration."""
        restores: list[tuple[torch.Tensor, torch.device]] = []

        def move_tensor(tensor: torch.Tensor) -> None:
            if not tensor.data.is_cuda:
                return
            device = tensor.device
            tensor.data = tensor.data.to("cpu", non_blocking=True)
            restores.append((tensor, device))

        leaf = entry.leaf
        for group in getattr(leaf, "shard_fp32_from_float16_groups", ()):
            tensors = group if isinstance(group, list) else [group]
            for tensor in tensors:
                if tensor is not None:
                    move_tensor(tensor)

        base_optimizer = entry.base_optimizer
        if base_optimizer is None:
            return restores
        state = getattr(base_optimizer, "state", None)
        if state is None:
            return restores
        if getattr(base_optimizer, "capturable", False):
            raise RuntimeError(
                "AWEX optimizer-state migration does not support capturable optimizers"
            )
        for param_state in state.values():
            for value in param_state.values():
                if isinstance(value, torch.Tensor):
                    move_tensor(value)
        return restores

    def _purge_te_cache(self) -> None:
        """Release Transformer Engine's private cached gradient buffers."""
        try:
            import transformer_engine.pytorch.module.base as te_base
        except ImportError:
            return
        cache = te_base._dummy_wgrads
        count = len(cache)
        cache.clear()
        if count:
            logger.info("Purged %d TE _dummy_wgrads cache entries", count)


__all__ = ["MegatronWeightResidency"]
