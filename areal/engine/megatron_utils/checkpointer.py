# SPDX-License-Identifier: Apache-2.0

# Modified from VeRL: verl/utils/checkpoint/megatron_checkpoint_manager.py
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os
import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from importlib import metadata

import numpy as np
import torch
import torch.distributed
from megatron.core import dist_checkpointing, mpu, tensor_parallel
from megatron.core.dist_checkpointing.mapping import ShardedObject
from megatron.core.dist_checkpointing.serialization import (
    get_default_load_sharded_strategy,
    get_default_save_sharded_strategy,
)
from megatron.core.dist_checkpointing.strategies.async_utils import (
    AsyncCallsQueue,
    AsyncRequest,
)
from megatron.core.dist_checkpointing.strategies.fully_parallel import (
    FullyParallelLoadStrategyWrapper,
    FullyParallelSaveStrategyWrapper,
)
from torch.distributed.checkpoint import CheckpointException

from areal.engine.megatron_utils.optimizer_chain import (
    get_managed_base_optimizer,
    iter_megatron_optimizer_leaves,
)
from areal.infra.platforms import current_platform
from areal.utils import logging, stats_tracker

logger = logging.getLogger("MegatronCheckpointer")


def log_with_rank(message: str, rank: int, log_only_rank_0: bool = False):
    if not log_only_rank_0 or rank == 0:
        logger.info(f"[Rank {rank}] {message}")


def get_device_name() -> str:
    if current_platform.is_available():
        device = current_platform.device_type
    else:
        device = "cpu"
    return device


def _release_cached_host_memory(rank: int) -> None:
    """Return unused D2H staging buffers without touching live async payloads."""
    if get_device_name() != "cuda":
        return
    # PyTorch 2.9 exposes only this private binding. Device empty_cache does
    # not release the separate pinned host allocator's cached checkpoint data.
    empty_cache = getattr(torch._C, "_host_emptyCache", None)
    if not callable(empty_cache):
        return

    def reserved_bytes() -> int | None:
        try:
            return torch.cuda.host_memory_stats().get("reserved_bytes.current")
        except Exception:
            # Stats are optional and must never prevent reclamation.
            return None

    before = reserved_bytes()
    try:
        empty_cache()
    except Exception as exc:
        # Cleanup is best effort: do not strand peers in later collectives or
        # turn an already published checkpoint into a reported save failure.
        logger.warning("[Rank %s] Pinned host cache cleanup failed: %s", rank, exc)
        return
    log_with_rank(
        f"Released checkpoint host cache: reserved_bytes={before}->{reserved_bytes()}",
        rank=rank,
    )


class _UnsupportedMCoreAsyncLayout(RuntimeError):
    """Raised when MCore's retained async payload cannot be released safely.

    This includes malformed async request arguments, write buckets, bucket
    payload tuples, or tensor payloads that are not mutable lists. The error
    is raised before the async save request is scheduled.
    """

    pass


def _mcore_version() -> str:
    try:
        return metadata.version("megatron-core")
    except metadata.PackageNotFoundError:
        return "unknown"


def _inspect_retained_payload(async_request: AsyncRequest) -> list[list]:
    """Validate MCore's retained payload layout before scheduling the save."""

    def unsupported(detail: str) -> _UnsupportedMCoreAsyncLayout:
        return _UnsupportedMCoreAsyncLayout(
            "Unsupported MCore async checkpoint layout "
            f"(megatron-core={_mcore_version()}): {detail}. "
            "Refusing to schedule the save because actor GPU payload references "
            "cannot be released safely."
        )

    # TODO(agent): Revalidate this internal contract when MCore's async
    # checkpoint request or write-bucket layout changes.
    args = getattr(async_request, "async_fn_args", None)
    if not isinstance(args, (list, tuple)) or len(args) != 3:
        raise unsupported("expected three async_fn_args")

    buckets = args[1]
    if not isinstance(buckets, list):
        raise unsupported("expected async_fn_args[1] to be a write_buckets list")

    tensor_lists = []
    for index, bucket in enumerate(buckets):
        if not isinstance(bucket, tuple) or len(bucket) != 3:
            raise unsupported(f"write_buckets[{index}] is not a three-item tuple")
        payload = bucket[2]
        if not isinstance(payload, tuple) or len(payload) != 2:
            raise unsupported(
                f"write_buckets[{index}][2] is not a (bytes_data, tensor_data) tuple"
            )
        tensor_data = payload[1]
        if not isinstance(tensor_data, list):
            raise unsupported(
                f"write_buckets[{index}] tensor_data is not a mutable list"
            )
        tensor_lists.append(tensor_data)

    return tensor_lists


def _release_retained_payload(tensor_lists: list[list]) -> None:
    """Drop parent-side GPU references after MCore finishes D2H staging.

    MCore retains the original request for finalization, whose writer still owns
    the original tensor lists through ``write_buckets``. Scheduling returns only
    after the child owns the staged CPU payload, while finalization needs the
    writer and outer bucket count but not the tensor contents. Preserve that
    structure and clear only the parent-side tensor lists.
    """
    for tensor_data in tensor_lists:
        tensor_data.clear()
    if any(tensor_data for tensor_data in tensor_lists):
        raise RuntimeError("Failed to release MCore's retained async-save payload")


def _run_checkpoint_publication(rank: int, finalize_fn: Callable[[], None]) -> None:
    _run_checkpoint_action(rank, "publication", finalize_fn)


def _run_checkpoint_action(
    rank: int, action: str, callback: Callable[[], None]
) -> None:
    """Broadcast a failure before peers enter the next checkpoint collective."""
    status: list[tuple[str, str] | None] = [None]
    if rank == 0:
        try:
            callback()
        except (Exception, CheckpointException) as e:
            # PyTorch's CheckpointException inherits directly from BaseException.
            status[0] = (type(e).__name__, str(e))

    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        torch.distributed.broadcast_object_list(status, src=0)
    if status[0] is not None:
        error_type, message = status[0]
        raise RuntimeError(
            f"Checkpoint {action} failed on rank 0: {error_type}: {message}"
        )


def save_dist_checkpointing(
    sharded_state_dict, ckpt_path, async_save=False, checkpoint_writer: str = "mcore"
) -> AsyncRequest | None:
    validate_sharding_integrity = True
    # Get checkpointing strategies
    if checkpoint_writer == "streaming":
        if async_save:
            raise ValueError("Streaming checkpoints require synchronous saving")
        from areal.engine.megatron_utils.streaming_checkpoint import (
            StreamingSaveStrategy,
        )

        save_strategy = StreamingSaveStrategy()
    elif checkpoint_writer == "mcore":
        save_strategy = get_default_save_sharded_strategy("torch_dist")
    else:
        raise ValueError(f"Unknown Megatron checkpoint writer: {checkpoint_writer!r}")
    save_strategy = FullyParallelSaveStrategyWrapper(
        save_strategy, mpu.get_data_parallel_group(with_context_parallel=True)
    )

    # Save model sharded state dicts. When async_save=True the actual IO is
    # deferred; the returned AsyncRequest must be scheduled by the caller via
    # AsyncCallsQueue.schedule_async_request(). Recent megatron-core versions
    # require an explicit async_strategy when async_sharded_save=True; "mcore"
    # selects the AsyncCallsQueue-backed implementation we use below.
    save_kwargs = dict(
        sharded_state_dict=sharded_state_dict,
        checkpoint_dir=ckpt_path,
        sharded_strategy=save_strategy,
        async_sharded_save=async_save,
        validate_access_integrity=validate_sharding_integrity,
    )
    if async_save:
        save_kwargs["async_strategy"] = "mcore"
    async_save_request = dist_checkpointing.save(**save_kwargs)

    return async_save_request


def load_dist_checkpointing(sharded_state_dict, ckpt_dir):
    # Get checkpointing strategies
    load_strategy = get_default_load_sharded_strategy(ckpt_dir)
    load_strategy = FullyParallelLoadStrategyWrapper(
        load_strategy, mpu.get_data_parallel_group(with_context_parallel=True)
    )

    # Load model sharded state dicts
    state_dict = dist_checkpointing.load(
        sharded_state_dict, ckpt_dir, sharded_strategy=load_strategy
    )

    return state_dict


@dataclass(frozen=True)
class CheckpointMetadata:
    """Optional replicated model state and its rank-zero preflight.

    A model may need to reject incompatible checkpoints even when it does
    not write any extra state in this run.
    """

    key: str
    value: dict | None
    validate_before_load: Callable[[str], None]


class MegatronCheckpointManager:
    """
    Checkpoint manager for Megatron-LM distributed training.

    This class manages the saving and loading of model checkpoints in a Megatron-LM
    distributed training environment. It handles various aspects of checkpointing
    including model states, optimizer states, learning rate schedulers, and random
    number generator states.

    Key features:
    - Distributed checkpoint saving and loading using Megatron's dist_checkpointing
    - Support for tensor parallel, pipeline parallel, and data parallel configurations
    - Automatic handling of model state dictionaries across multiple pipeline stages
    - Integration with HuggingFace model configurations and tokenizers
    - Random number generator state management for reproducibility
    - Support for both synchronous and asynchronous checkpoint operations

    The manager automatically handles:
    - Directory structure creation based on global steps and process ranks
    - Optimizer and scheduler state persistence
    - CUDA RNG state management for deterministic training
    - Checkpoint cleanup and retention policies

    Args:
        model: The Megatron model instance to checkpoint
        optimizer: The optimizer instance (optional)
        lr_scheduler: The learning rate scheduler instance (optional)

    Attributes:
        model: Reference to the Megatron model being checkpointed
        optimizer: Reference to the optimizer (if provided)
        lr_scheduler: Reference to the learning rate scheduler (if provided)
        rank: Current process rank in the distributed setup

    Example:
        ```python
        checkpoint_manager = MegatronCheckpointManager(
            model=megatron_model,
            optimizer=optimizer,
            lr_scheduler=scheduler
        )

        checkpoint_manager.save_checkpoint(
            local_path="checkpoints/step_1000",
            global_step=1000
        )

        checkpoint_manager.load_checkpoint(
            local_path="checkpoints/step_1000"
        )
        ```
    """

    def __init__(
        self,
        model: torch.nn.ModuleList,
        optimizer,
        lr_scheduler,
        use_distributed_optimizer: bool = True,
        use_checkpoint_opt_param_scheduler: bool = False,
        use_dist_checkpointing: bool = True,
        async_save: bool = False,
        checkpoint_writer: str = "mcore",
        model_metadata: CheckpointMetadata | None = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

        self.use_distributed_optimizer = use_distributed_optimizer
        assert self.use_distributed_optimizer, (
            "MegatronCheckpointManager now only support distributed optimizer"
        )
        self.use_checkpoint_opt_param_scheduler = use_checkpoint_opt_param_scheduler
        self.rank = torch.distributed.get_rank()
        self.use_dist_checkpointing = use_dist_checkpointing
        self.async_save = async_save
        self.checkpoint_writer = checkpoint_writer
        self.model_metadata = model_metadata
        self.load_failed = False
        # AsyncCallsQueue manages outstanding background save processes.
        # Created only when async_save is enabled; sync path keeps zero overhead.
        self._async_queue: AsyncCallsQueue | None = (
            AsyncCallsQueue() if async_save else None
        )

    def get_rng_state(
        self, use_dist_ckpt: bool = True, data_parallel_random_init: bool = False
    ):
        """collect rng state across data parallel ranks"""
        rng_state = {
            "random_rng_state": random.getstate(),
            "np_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "rng_tracker_states": tensor_parallel.get_cuda_rng_tracker().get_states(),
        }

        if get_device_name() != "cpu":
            rng_state[f"{get_device_name()}_rng_state"] = (
                current_platform.get_rng_state()
            )

        rng_state_list = None
        if (
            torch.distributed.is_initialized()
            and mpu.get_data_parallel_world_size() > 1
            and data_parallel_random_init
        ):
            rng_state_list = [None for i in range(mpu.get_data_parallel_world_size())]
            torch.distributed.all_gather_object(
                rng_state_list, rng_state, group=mpu.get_data_parallel_group()
            )
        else:
            rng_state_list = [rng_state]

        if use_dist_ckpt:
            pp_rank = mpu.get_pipeline_model_parallel_rank()
            pp_size = mpu.get_pipeline_model_parallel_world_size()
            tp_rank = mpu.get_tensor_model_parallel_rank()
            tp_size = mpu.get_tensor_model_parallel_world_size()
            rng_state_list = ShardedObject(
                "rng_state",
                rng_state_list,
                (pp_size, tp_size),
                (pp_rank, tp_rank),
                replica_id=mpu.get_data_parallel_rank(with_context_parallel=True),
            )

        return rng_state_list

    def get_checkpoint_name(
        self,
        checkpoints_path,
        pipeline_parallel=None,
        tensor_rank=None,
        pipeline_rank=None,
        cp_rank=None,
        expert_parallel=None,
        expert_rank=None,
        return_base_dir=True,
        basename="model.pt",
    ):
        """Determine the directory name for this rank's checkpoint."""
        # Use both the tensor and pipeline MP rank.
        if pipeline_parallel is None:
            pipeline_parallel = mpu.get_pipeline_model_parallel_world_size() > 1
        if tensor_rank is None:
            tensor_rank = mpu.get_tensor_model_parallel_rank()
        if pipeline_rank is None:
            pipeline_rank = mpu.get_pipeline_model_parallel_rank()
        if cp_rank is None:
            cp_rank = mpu.get_context_parallel_rank()
        if expert_parallel is None:
            expert_parallel = mpu.get_expert_model_parallel_world_size() > 1
        if expert_rank is None:
            expert_rank = mpu.get_expert_model_parallel_rank()

        # Use both the tensor and pipeline MP rank. If using the distributed
        # optimizer, then the optimizer's path must additionally include the
        # data parallel rank.

        # due to the fact that models are identical across cp ranks, cp rank is not used in the checkpoint path
        if not pipeline_parallel:
            common_path = os.path.join(checkpoints_path, f"mp_rank_{tensor_rank:02d}")
        else:
            common_path = os.path.join(
                checkpoints_path, f"mp_rank_{tensor_rank:02d}_{pipeline_rank:03d}"
            )

        if expert_parallel:
            common_path = common_path + f"_{expert_rank:03d}"

        os.makedirs(common_path, exist_ok=True)

        if return_base_dir:
            return common_path
        return os.path.join(common_path, basename)

    def generate_state_dict(
        self,
        with_model: bool = True,
        with_optimizer: bool = True,
        with_rng: bool = True,
        is_loading: bool = False,
    ):
        # For save dist checkpointing
        state_dict = {}

        # All ranks Save Model to reduce memory pressure
        if with_model:
            # Get sharded state dict, notice that state_dict will collect among dp groups, causing memory pressure
            for vpp_rank, model in enumerate(self.model):
                if len(self.model) > 1:
                    mpu.set_virtual_pipeline_model_parallel_rank(vpp_rank)
                    key = f"model{vpp_rank}" if len(self.model) > 1 else "model"
                else:
                    key = "model"
                if hasattr(model, "module"):
                    model = model.module
                state_dict[key] = model.sharded_state_dict()

        # Optimizer State Dict
        if with_optimizer:
            torch.distributed.barrier()
            # megatron-core v0.14+ removed flattened_range support (Megatron-LM
            # PR #2126), but the sharded_state_dict default
            # (fully_sharded_model_space) still emits it, so saving optimizer
            # state fails on the pinned 0.19.0. dp_reshardable is upstream's
            # current default. Trade-off: the optimizer state (not the model
            # weights) becomes reshardable only along DP -- load hard-asserts
            # the same bucket layout (per_bucket_numel_unpadded), so save and
            # load must use identical TP/PP. Fine today since recover enforces
            # the same topology; switch to fully_reshardable if cross-topology
            # resume is ever needed (also flattened_range-free, at the cost of
            # gathering optimizer state). is_loading=True pre-allocates
            # exp_avg/exp_avg_sq so the load template requests them --
            # otherwise DCP silently drops the moments on resume.
            optimizer_sharded_states = self.optimizer.sharded_state_dict(
                state_dict,
                is_loading=is_loading,
                metadata={"distrib_optim_sharding_type": "dp_reshardable"},
            )
            state_dict["optimizer"] = optimizer_sharded_states

            if self.lr_scheduler is not None:
                lr_state_dict = self.lr_scheduler.state_dict()
                state_dict["lr_scheduler"] = lr_state_dict

        # RNG States State Dict
        if with_rng:
            torch.distributed.barrier()
            rng_state = self.get_rng_state()
            state_dict["rng_state"] = rng_state

        extra = self.model_metadata
        if not is_loading and extra is not None and extra.value is not None:
            if extra.key in state_dict:
                raise ValueError(f"Duplicate checkpoint key {extra.key!r}")
            state_dict[extra.key] = ShardedObject(
                extra.key,
                extra.value,
                (1,),
                (0,),
                replica_id=self.rank,
            )

        return state_dict

    def load_rng_states(self, rng_states, data_parallel_random_init=False):
        # access rng_state for data parallel rank
        if data_parallel_random_init:
            rng_states = rng_states[mpu.get_data_parallel_rank()]
        else:
            rng_states = rng_states[0]
        random.setstate(rng_states["random_rng_state"])
        np.random.set_state(rng_states["np_rng_state"])
        torch.set_rng_state(rng_states["torch_rng_state"])

        if get_device_name() != "cpu":
            current_platform.set_rng_state(rng_states[f"{get_device_name()}_rng_state"])

        # Check for empty states array
        if not rng_states["rng_tracker_states"]:
            raise KeyError
        tensor_parallel.get_cuda_rng_tracker().set_states(
            rng_states["rng_tracker_states"]
        )

    def _managed_optimizers(self) -> tuple[object, ...]:
        managed = []
        seen: set[int] = set()
        for leaf in iter_megatron_optimizer_leaves(self.optimizer):
            base = get_managed_base_optimizer(leaf)
            if base is not None and id(base) not in seen:
                seen.add(id(base))
                managed.append(base)
        return tuple(managed)

    def load_checkpoint(
        self,
        local_path: str,
        with_model: bool = True,
        with_optimizer: bool = True,
        with_rng: bool = True,
    ):
        """Load synchronously; any failure requires process-level recovery."""
        self._run_managed_load(
            partial(
                self._load_checkpoint,
                local_path,
                with_model=with_model,
                with_optimizer=with_optimizer,
                with_rng=with_rng,
            )
        )

    def load_model_weights_only(self, load_fn: Callable[[], None]) -> None:
        """Load model weights and rebuild any managed optimizer's CPU state."""
        if not self._managed_optimizers():
            load_fn()
            return
        self._run_managed_load(load_fn, reset_from_model=True)

    def _run_managed_load(
        self, load_fn: Callable[[], None], *, reset_from_model: bool = False
    ) -> None:
        if self.load_failed:
            raise RuntimeError(
                "checkpoint manager is fail-stopped after a load error; restart "
                "the process and recover from a durable checkpoint"
            )
        managed = self._managed_optimizers()
        try:
            for optimizer in managed:
                optimizer.begin_checkpoint_load()
            load_fn()
            if reset_from_model:
                for optimizer in managed:
                    optimizer.reset_from_model_params()
            for optimizer in managed:
                optimizer.complete_checkpoint_load()
        except BaseException as error:
            self.load_failed = True
            for optimizer in managed:
                optimizer.mark_checkpoint_load_failed(error)
            raise

    def _load_checkpoint(
        self,
        local_path: str,
        with_model: bool = True,
        with_optimizer: bool = True,
        with_rng: bool = True,
    ):
        # If a prior save to the same directory is still flushing in the
        # background, block until it finishes so we don't load a half-written
        # checkpoint.
        self.wait_async_saves()

        if self.model_metadata is not None:
            extra = self.model_metadata
            _run_checkpoint_action(
                self.rank,
                f"{extra.key} validation",
                partial(extra.validate_before_load, local_path),
            )
        elif local_path is not None:
            assert os.path.exists(local_path), (
                f"Checkpoint path {local_path} does not exist."
            )
        dist_checkpoint_path = local_path

        # Get State Dict for loading
        sharded_state_dict = self.generate_state_dict(
            with_model, with_optimizer, with_rng, is_loading=True
        )
        # Load Dist Checkpointing
        state_dict = load_dist_checkpointing(
            sharded_state_dict=sharded_state_dict,
            ckpt_dir=dist_checkpoint_path,
        )

        if with_model:
            if self.use_dist_checkpointing:
                assert "model" in state_dict or any(
                    f"model{vpp_rank}" in state_dict
                    for vpp_rank in range(len(self.model))
                ), (
                    f"Model state dict not found in {state_dict.keys()}. Please check the checkpoint file {local_path}."
                )
                for vpp_rank, model in enumerate(self.model):
                    if len(self.model) == 1:
                        model_state_dict = state_dict["model"]
                    else:
                        assert f"model{vpp_rank}" in state_dict, (
                            f"model{vpp_rank} not found in state_dict"
                        )
                        model_state_dict = state_dict[f"model{vpp_rank}"]
                    mpu.set_virtual_pipeline_model_parallel_rank(vpp_rank)
                    self.model[vpp_rank].load_state_dict(model_state_dict)
                log_with_rank(
                    f"Loaded sharded model checkpoint from {local_path}",
                    rank=self.rank,
                )
            else:
                raise NotImplementedError("Please use dist checkpointing!")

            if not with_optimizer:
                for optimizer in self._managed_optimizers():
                    optimizer.reset_from_model_params()

        if with_optimizer:
            assert "optimizer" in state_dict, (
                f"Optimizer state dict not found in {state_dict.keys()}. Please check the checkpoint file {local_path}."
            )
            optimizer_state_dict = state_dict["optimizer"]
            self.optimizer.load_state_dict(optimizer_state_dict)
            from areal.engine.megatron_utils.hybrid_optimizer import (
                sync_loaded_hybrid_optimizer_state,
            )

            sync_loaded_hybrid_optimizer_state(self.optimizer)
            log_with_rank(
                f"Loaded optimizer checkpoint from {local_path}",
                rank=self.rank,
            )
            if self.use_checkpoint_opt_param_scheduler:
                assert "lr_scheduler" in state_dict, (
                    f"LR scheduler state dict not found in {state_dict.keys()}. Please check the checkpoint file "
                    f"{local_path}."
                )
                lr_scheduler_state_dict = state_dict["lr_scheduler"]
                if self.lr_scheduler is not None:
                    self.lr_scheduler.load_state_dict(lr_scheduler_state_dict)
                    log_with_rank(
                        f"Loaded LR scheduler checkpoint from {local_path}",
                        rank=self.rank,
                    )

        if with_rng:
            assert "rng_state" in state_dict, (
                f"RNG state dict not found in {state_dict.keys()}. Please check the checkpoint file {local_path}."
            )
            rng_state = state_dict["rng_state"]
            self.load_rng_states(rng_state)
            log_with_rank(f"Loaded RNG states from {local_path}", rank=self.rank)

    def save_checkpoint(
        self,
        local_path: str,
        with_model: bool = True,
        with_optimizer=True,
        with_rng: bool = True,
        finalize_fn: Callable[[], None] | None = None,
    ):
        if self.load_failed:
            raise RuntimeError(
                "cannot save after a failed checkpoint load; restart and recover"
            )
        dist_checkpoint_path = local_path

        if not self.use_dist_checkpointing:
            raise NotImplementedError("Please use dist checkpointing!")

        # Reap any previously scheduled async saves that have already finished.
        # Non-blocking: this only finalizes completed background processes and
        # writes their metadata.json. Pending saves remain queued.
        self._reap_finished_async_saves()

        # Generate state dict for saving
        state_dict = self.generate_state_dict(with_model, with_optimizer, with_rng)
        # Start Async save if enabled
        async_save_request = save_dist_checkpointing(
            sharded_state_dict=state_dict,
            ckpt_path=dist_checkpoint_path,
            async_save=self.async_save,
            checkpoint_writer=self.checkpoint_writer,
        )

        if self.async_save:
            # Invariant relies on save_dist_checkpointing using "torch_dist" +
            # FullyParallelSaveStrategyWrapper, both of which support async in
            # current megatron-core. A different strategy could legitimately
            # return None here; revisit if the save strategy changes.
            assert async_save_request is not None, (
                "Megatron returned no AsyncRequest despite async_sharded_save=True."
            )
            assert self._async_queue is not None
            tensor_lists = _inspect_retained_payload(async_save_request)
            if finalize_fn is not None:
                async_save_request.add_finalize_fn(
                    partial(_run_checkpoint_publication, self.rank, finalize_fn)
                )
            call_idx = self._async_queue.schedule_async_request(async_save_request)
            _release_retained_payload(tensor_lists)
            # By the time schedule_async_request returns, AsyncCallsQueue has
            # already done torch.cuda.synchronize() and forked the background
            # save process — so weights are durably staged off the GPU. The
            # wall-clock the trainer sees (timeperf/save) covers up to this
            # point. Disk IO continues in the background; success is observable
            # as ckpt/async_save_queue_depth dropping back to 0 (and a failing
            # finalize raises from wait_async_saves -> engine.destroy()).
            stats_tracker.scalar(
                **{
                    "ckpt/async_save_queue_depth": float(
                        self._async_queue.get_num_unfinalized_calls()
                    ),
                }
            )
            log_with_rank(
                f"Scheduled async checkpoint save #{call_idx} to {local_path} "
                f"(queue_depth={self._async_queue.get_num_unfinalized_calls()})",
                rank=self.rank,
                log_only_rank_0=True,
            )
        else:
            assert async_save_request is None, (
                "Async save request should be None when not using async save."
            )
            torch.distributed.barrier()
            if finalize_fn is not None:
                _run_checkpoint_publication(self.rank, finalize_fn)

        # Drop this frame's owners before asking the allocator to return cached
        # staging memory. An async writer still owns its live CPU payload; the
        # allocator preserves it until the queue reaps that completed request.
        del state_dict, async_save_request
        _release_cached_host_memory(self.rank)

    def _reap_finished_async_saves(self) -> None:
        """Non-blocking finalize of any background save processes that have finished.

        Must be called collectively on all ranks: maybe_finalize_async_calls
        runs an all_reduce internally to agree on which calls have completed.
        Safe to call when async_save is disabled (becomes a no-op).
        """
        if self._async_queue is None:
            return
        finalized = self._async_queue.maybe_finalize_async_calls(blocking=False)
        if finalized:
            _release_cached_host_memory(self.rank)
        for call_idx in finalized:
            log_with_rank(
                f"Finalized async checkpoint save #{call_idx}",
                rank=self.rank,
                log_only_rank_0=True,
            )

    def wait_async_saves(self) -> None:
        """Block until every previously scheduled async save has finalized.

        Must be called collectively on all ranks. Call before:
        - loading a checkpoint (so prior saves to the same dir are durable),
        - tearing down process groups,
        - exiting the training process.
        """
        if self._async_queue is None:
            return
        # Do NOT early-return when get_num_unfinalized_calls()==0: that count is
        # rank-local, but a previous non-blocking reap can leave ranks skewed
        # (process-exit timing differs). maybe_finalize_async_calls(blocking=True)
        # is a collective; if one rank skips it while another waits inside it,
        # the cluster deadlocks. The call is cheap when truly empty.
        pending = self._async_queue.get_num_unfinalized_calls()
        if pending > 0:
            log_with_rank(
                f"Waiting for {pending} pending async checkpoint save(s) to finalize",
                rank=self.rank,
                log_only_rank_0=True,
            )
        finalized = self._async_queue.maybe_finalize_async_calls(blocking=True)
        if finalized:
            _release_cached_host_memory(self.rank)
        for call_idx in finalized:
            log_with_rank(
                f"Finalized async checkpoint save #{call_idx}",
                rank=self.rank,
                log_only_rank_0=True,
            )

    def close(self) -> None:
        """Drain all pending async saves. Idempotent; safe to call multiple times."""
        self.wait_async_saves()
        self._async_queue = None
