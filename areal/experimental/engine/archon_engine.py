# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import gc
import math
import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.pipelining.schedules import (
    ScheduleDualPipeV,
    ScheduleZBVZeroBubble,
    get_schedule_class,
)
from transformers import (
    AutoConfig,
    PretrainedConfig,
    PreTrainedTokenizerFast,
)

from areal.api import (
    FinetuneSpec,
    ParallelStrategy,
    SaveLoadMeta,
    TrainEngine,
    WeightUpdateMeta,
)
from areal.api.cli_args import MicroBatchSpec
from areal.api.io_struct import DeviceRuntimeInfo
from areal.api.loss import (
    LossFunction,
    LossNormalizer,
    LossValue,
    strip_actor_loss_inputs,
)
from areal.engine.core.distributed import (
    patch_dist_group_timeout,
    warmup_process_groups,
)
from areal.engine.core.train_engine import (
    aggregate_eval_losses,
    compute_microbatch_loss_weight,
    compute_total_loss_weight,
    normalize_loss,
    reorder_and_pad_outputs,
)
from areal.engine.fsdp_utils.grad import fsdp2_clip_grad_norm
from areal.engine.r3.asserts import r3_error
from areal.engine.r3.config import R3MoEConfig, resolve_r3_moe_config
from areal.engine.r3.transport import localize_r3_tensor
from areal.experimental.engine.archon_checkpoint import (
    load_from_dcp,
    load_model_from_hf,
    load_optimizer_state,
    save_model_to_hf,
    save_optimizer_state,
    save_to_dcp,
)
from areal.experimental.engine.archon_r3 import (
    ArchonRouterReplayRef,
    clear_archon_router_replay_action,
    clear_archon_router_replay_state,
    discover_archon_router_replays,
    enqueue_archon_recorded_indices,
    prepare_archon_replay_slabs,
    resolve_archon_num_moe_experts,
    set_archon_router_replay_action,
    set_archon_target_indices,
)
from areal.experimental.engine.archon_runner import R3RunnerHooks, create_runner
from areal.experimental.engine.archon_utils import (
    create_lr_scheduler,
    create_optimizer,
    prepare_training_config,
)
from areal.experimental.engine.archon_weight_sync import (
    WeightSyncState,
    init_weight_update_group,
    update_weights_from_disk,
    update_weights_from_distributed,
)
from areal.experimental.models.archon import (
    ArchonParallelDims,
    BaseStateDictAdapter,
    ModelSpec,
    get_model_spec,
    get_supported_model_types,
    is_supported_model,
)
from areal.experimental.models.archon.activation_checkpoint import (
    ActivationCheckpointConfig,
)
from areal.experimental.models.archon.moe.router_replay import (
    ArchonRouterReplayAction,
)
from areal.experimental.models.archon.ulysses import (
    ulysses_gather_output,
    ulysses_slice_inputs,
)
from areal.infra.dist_rollout import DistRolloutCoordinator
from areal.infra.platforms import current_platform
from areal.models.tree_attn.functional import (
    _gather_packed_tree_logprobs,
    gather_packed_tree_logprobs_entropy,
    gather_packed_tree_vocab_stats,
    merge_packed_tree_results,
)
from areal.models.tree_attn.tree import TrieNode, build_packed_tree_batch
from areal.utils import logging, perf_tracer, stats_tracker
from areal.utils.constants import DEFAULT_PAGE_SIZE_BYTES, DIST_GROUP_DEFAULT_TIMEOUT
from areal.utils.data import (
    TRANSPORT_DUMMY_KEY,
    MicroBatchItem,
    MicroBatchList,
    amend_position_ids,
    broadcast_tensor,
    concat_batch,
    pack_tensor_dict,
    pad_mb_list,
    split_batch,
    split_padded_tensor_dict_into_mb_list,
    unsqueeze_mb_list,
)
from areal.utils.functional import gather_logprobs, gather_logprobs_entropy
from areal.utils.hf_utils import load_hf_tokenizer
from areal.utils.lock import DistributedLock
from areal.utils.moe_metrics import MoEMetrics
from areal.utils.offload import is_tms_enabled, torch_memory_saver
from areal.utils.training_metrics import export_training_metrics, record_training_batch

if TYPE_CHECKING:
    from collections.abc import Iterator

    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.pipelining import PipelineStage
    from torchdata.stateful_dataloader import StatefulDataLoader

    from areal.api import InferenceEngine, Scheduler, WorkflowLike
    from areal.api.cli_args import DPOEngineConfig, PerfTracerConfig, TrainEngineConfig
    from areal.experimental.engine.archon_runner import ForwardBackwardRunner


@dataclass
class ArchonTrainContext:
    """Context passed through Archon forward/backward pipeline.

    Attributes:
        mb_input: Original microbatch input.
        labels: Target token ids for loss computation (rolled from input_ids).
            None when using tree training (labels are computed via trie structure).
        pad_length: Batch-level padding added by pad_mb_list.
        trie_node: The root TrieNode for tree training (if applicable).
    """

    mb_input: dict[str, Any]
    labels: torch.Tensor | None = None
    pad_length: int = 0
    trie_node: TrieNode | None = None

    def to_dict(self) -> dict[str, Any]:
        """Shallow dict conversion (avoids ``dataclasses.asdict`` which would
        recurse into TrieNode and hit ``RecursionError``).
        """
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}


class ArchonEngine(TrainEngine):
    """Archon Engine is a torch-native training backend."""

    def __init__(self, config: TrainEngineConfig):
        # Configuration (immutable after init)
        self.config = config
        self.optimizer_config = config.optimizer
        self.enable_tree_training = config.enable_tree_training

        # Model Configuration (loaded during __init__)
        self.model_config: PretrainedConfig = AutoConfig.from_pretrained(
            pretrained_model_name_or_path=self.config.path,
            trust_remote_code=True,
        )
        self._validate_model_type()

        self.spec: ModelSpec = get_model_spec(
            getattr(self.model_config, "model_type", "")
        )

        # Core Components (initialized in initialize())
        self.model: nn.Module
        self.tokenizer: PreTrainedTokenizerFast
        self.optimizer: torch.optim.Optimizer
        self.lr_scheduler: torch.optim.lr_scheduler.LRScheduler
        self.state_dict_adapter: BaseStateDictAdapter | None = None
        self.runner: ForwardBackwardRunner

        # Distributed / Parallelism (initialized in create_process_group())
        self.rank: int
        self.world_size: int
        self.parallel_dims: ArchonParallelDims
        self._world_mesh: DeviceMesh
        self._cpu_group: dist.ProcessGroup
        self.own_global_group = False

        # Pipeline Parallelism (initialized in initialize())
        self.pp_stages: list[PipelineStage] = []
        self.model_parts: list[nn.Module] = []
        self.pp_has_first_stage: bool = True
        self.pp_has_last_stage: bool = True

        # Rollout / Inference Integration
        self._weight_sync_state: WeightSyncState
        self.engine_lock: DistributedLock
        self.rollout_engine: InferenceEngine | None = None
        self.rollout_coordinator: DistRolloutCoordinator | None = None

        # Runtime State (mutable during training)
        self._version: int = 0
        self._initialized = False
        self.is_offload = False
        self._offload_depth: int = 0

        # R3 (Router Replay) state (populated in initialize() when enabled)
        self._r3_enabled: bool = self.config.archon.enable_router_replay
        self._r3_router_groups: dict[int, list[ArchonRouterReplayRef]] = {}
        self._r3_local_moe_indices: dict[int, list[int]] = {}
        self._r3_moe_config: R3MoEConfig | None = None
        self._r3_num_moe_experts: int | None = None
        self._r3_pending_routed_experts: torch.Tensor | None = None
        self._r3_pending_valid: torch.Tensor | None = None

    def create_process_group(
        self,
        parallel_strategy: ParallelStrategy | None = None,
    ):
        patch_dist_group_timeout(DIST_GROUP_DEFAULT_TIMEOUT)

        backend = current_platform.communication_backend
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                timeout=DIST_GROUP_DEFAULT_TIMEOUT,
            )
            self.own_global_group = True

        self._cpu_group = dist.new_group(
            timeout=DIST_GROUP_DEFAULT_TIMEOUT, backend="gloo"
        )

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.logger = logging.getLogger(f"[Archon Engine Rank {self.rank}]")

        if parallel_strategy is None:
            parallel_strategy = ParallelStrategy()

        self.parallel_dims = ArchonParallelDims(
            dp_shard=parallel_strategy.data_parallel_size,
            tp=parallel_strategy.tensor_parallel_size,
            cp=parallel_strategy.context_parallel_size,
            pp=parallel_strategy.pipeline_parallel_size,
            ep=parallel_strategy.expert_parallel_size,
            etp=parallel_strategy.expert_tensor_parallel_size,
            world_size=self.world_size,
            device_type=current_platform.device_type,
        )

        self._world_mesh = self.parallel_dims.world_mesh

        # Data parallel rank (for data loading)
        dp_mesh = self.parallel_dims.get_mesh("dp")
        self._dp_rank = dp_mesh.get_local_rank() if dp_mesh is not None else 0

        # Pipeline parallel rank
        if self.parallel_dims.pp_enabled:
            self._pp_rank = self.parallel_dims.get_mesh("pp").get_local_rank()
            # Set in _apply_pipeline_parallelism() after pipeline setup
            self._pp_last_stage_rank = None
        else:
            self._pp_rank = 0
            self._pp_last_stage_rank = None

        # Context and model parallel group (pp_cp_tp)
        self._pp_cp_tp_group = self.parallel_dims.get_group("pp_cp_tp")

        # DP head: the rank that holds the batch for this pp_cp_tp group
        self._dp_head = dist.get_process_group_ranks(self._pp_cp_tp_group)[0]

        # Pipeline parallel head: dp_rank=0 and cp/tp rank=0
        cp_rank_is_zero = (
            not self.parallel_dims.cp_enabled
            or self.parallel_dims.get_mesh("cp").get_local_rank() == 0
        )
        tp_rank_is_zero = (
            not self.parallel_dims.tp_enabled
            or self.parallel_dims.get_mesh("tp").get_local_rank() == 0
        )
        self._is_pipeline_parallel_head = (
            self._dp_rank == 0 and cp_rank_is_zero and tp_rank_is_zero
        )

        # Cached parallel groups (None when the dimension is disabled)
        self._tp_group: dist.ProcessGroup | None = (
            self.parallel_dims.get_group("tp")
            if self.parallel_dims.tp_enabled
            else None
        )
        self._cp_group: dist.ProcessGroup | None = (
            self.parallel_dims.get_group("cp")
            if self.parallel_dims.cp_enabled
            else None
        )

        self.logger.info(
            f"Initialized Archon engine with parallel dims: "
            f"pp={self.parallel_dims.pp}, dp_shard={self.parallel_dims.dp_shard}, "
            f"tp={self.parallel_dims.tp}, cp={self.parallel_dims.cp} (Ulysses SP), "
            f"ep={self.parallel_dims.ep}, etp={self.parallel_dims.etp}"
        )

        # Eagerly initialize HCCL/NCCL communicators for the subgroups so
        # that lazy init doesn't race with colocated engines (issue #1099).
        warmup_process_groups(
            self.parallel_dims.world_mesh["dp"].get_group(),
            self._pp_cp_tp_group,
            self._tp_group,
            self._cp_group,
        )

    def initialize(self, addr: str | None, ft_spec: FinetuneSpec, *args, **kwargs):
        """Initialize model, optimizer, and apply parallelism."""
        assert addr is None, "ArchonEngine does not support remote initialization."
        assert ft_spec is not None, "ArchonEngine requires FinetuneSpec to initialize."

        # Initialize weight sync primitives
        self._weight_sync_state = WeightSyncState(self._pp_rank)
        self.engine_lock = DistributedLock("train_engine_lock")

        if is_tms_enabled():
            torch_memory_saver.hook_mode = "preload"

        self._create_device_model()
        self.state_dict_adapter = self._create_state_dict_adapter()

        self.param_dtype = getattr(torch, self.config.dtype)

        # FP8 conversion -- must run on meta device, before parallelism is applied.
        # This assertion covers the training path (Phase 1A): blockwise FP8 matmuls
        # require BF16 master weights. Loading an FP8 checkpoint into a BF16 model
        # (Phase 1B, archon_checkpoint.py) is a separate path and may relax this.
        if self.config.archon.fp8_config.enabled:
            if self.config.dtype != "bfloat16":
                raise ValueError(
                    f"FP8 training requires dtype=bfloat16 (master weights), "
                    f"got {self.config.dtype}"
                )
            from areal.experimental.models.archon.fp8 import (
                enable_fp8_experts,
                enable_fp8_linear,
            )

            fp8_cfg = self.config.archon.fp8_config
            enable_fp8_linear(
                self.model,
                exclude_fqns=set(fp8_cfg.exclude_modules),
                use_triton=fp8_cfg.use_triton,
            )
            if fp8_cfg.include_experts:
                enable_fp8_experts(self.model, use_triton=fp8_cfg.use_triton)

        # NOTE: may mutate self.config.pad_to_maximum and set env vars
        # (CUBLAS_WORKSPACE_CONFIG, NCCL_ALGO, TORCH_COMPILE_DETERMINISTIC).
        ac_config, enable_compile = prepare_training_config(
            config=self.config,
            parallel_dims=self.parallel_dims,
            model_config=self.model_config,
            enable_tree_training=self.enable_tree_training,
            logger=self.logger,
        )

        tik = time.perf_counter()

        self._setup_parallelism(ac_config, enable_compile)

        # Synchronize all ranks after parallelization (especially after torch.compile)
        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

        self.logger.info(
            f"Applied parallelism in {time.perf_counter() - tik:.2f} seconds"
        )

        if self.config.archon.fp8_config.enabled:
            from areal.experimental.models.archon.fp8 import (
                validate_fp8_shard_alignment,
            )

            parts = self.model_parts if self.parallel_dims.pp_enabled else [self.model]
            validate_fp8_shard_alignment(parts)

        self._materialize_and_load_weights()
        self._create_optimizer(ft_spec)
        self._initialize_r3_router_replay()

        from areal.experimental.models.archon.moe import MoE

        self._moe_metrics = MoEMetrics()
        for part in self.model_parts:
            layers = []
            for layer_id, layer in part.layers.items():
                for module in layer.modules():
                    if isinstance(module, MoE):
                        layers.append((str(layer_id), module))
            self._moe_metrics.attach_buffers(part, layers)

        self.runner = create_runner(
            pp_enabled=self.parallel_dims.pp_enabled,
            model_parts=self.model_parts,
            prepare_inputs_fn=self._prepare_pipelined_mb_inputs
            if self.parallel_dims.pp_enabled
            else self._prepare_mb_inputs,
            pp_stages=self.pp_stages,
            pp_schedule=self.config.archon.pp_schedule,
            pp_group_size=self.parallel_dims.pp,
            has_first_stage=self.pp_has_first_stage,
            has_last_stage=self.pp_has_last_stage,
        )

        self._initialized = True

    @property
    def world_mesh(self) -> DeviceMesh:
        return self._world_mesh

    @property
    def data_parallel_group(self) -> dist.ProcessGroup:
        return self.parallel_dims.world_mesh["dp"].get_group()

    @property
    def data_parallel_rank(self) -> int:
        return self._dp_rank

    @property
    def data_parallel_world_size(self) -> int:
        return self.parallel_dims.dp_shard

    def current_data_parallel_head(self) -> int:
        return self._dp_head

    def is_data_parallel_head(self) -> bool:
        return self.rank == self._dp_head

    @property
    def pipeline_parallel_rank(self) -> int:
        return self._pp_rank

    def is_pipeline_parallel_head(self) -> bool:
        return self._is_pipeline_parallel_head

    @property
    def context_and_model_parallel_group(self) -> dist.ProcessGroup:
        assert self._pp_cp_tp_group is not None
        return self._pp_cp_tp_group

    @property
    def cpu_group(self) -> dist.ProcessGroup:
        return self._cpu_group

    @property
    def initialized(self) -> bool:
        return self._initialized

    def destroy(self):
        """Clean up resources."""
        if getattr(self, "_r3_enabled", False):
            clear_archon_router_replay_state(self._all_r3_router_refs())
            self._r3_pending_routed_experts = None
            self._r3_pending_valid = None
        if hasattr(self, "_moe_metrics"):
            self._moe_metrics.close()
        if hasattr(self, "optimizer"):
            del self.optimizer
        if hasattr(self, "model") and self.model is not None:
            del self.model
        if hasattr(self, "model_parts"):
            self.model_parts.clear()
        gc.collect()
        current_platform.empty_cache()
        gc.collect()

        if dist.is_initialized() and self.own_global_group:
            # Pre-destroy synchronization on a CPU (gloo) group so that all
            # ranks leave the NCCL collective phase together. Without this
            # barrier, rank-0 (which owns the TCPStore server) may exit
            # before peers finish their final NCCL abort, causing
            # HeartbeatMonitor background threads on other ranks to observe
            # "recvValue failed" on the already-closed store. This is
            # harmless but produces a noisy stderr backtrace at teardown.
            if getattr(self, "_cpu_group", None) is not None:
                try:
                    dist.barrier(group=self._cpu_group)
                except Exception as e:
                    self.logger.warning(
                        f"pre-destroy CPU barrier failed (ignored): {e}"
                    )
            dist.destroy_process_group()
            # Make destroy() idempotent: if the controller calls destroy
            # more than once (e.g. via cleanup hooks), the second call
            # must not try to destroy already-destroyed groups.
            self.own_global_group = False
        self._initialized = False

    def train(self, mode: bool = True):
        for m in self.model_parts:
            m.train(mode=mode)
        return self

    def set_version(self, version: int):
        self._version = version

    def get_version(self) -> int:
        return self._version

    def optimizer_zero_grad(self):
        assert self.optimizer is not None
        self.optimizer.zero_grad()

    def optimizer_step(self):
        """Perform optimizer step with gradient clipping."""
        assert self.optimizer is not None
        assert self.optimizer_config is not None
        assert self.lr_scheduler is not None

        grad_norm = fsdp2_clip_grad_norm(
            self._get_all_parameters(),
            max_norm=self.optimizer_config.gradient_clipping,
            fsdp_group=self.data_parallel_group,
            tp_group=self._tp_group,
            pp_group=self.parallel_dims.get_group("pp")
            if self.parallel_dims.pp_enabled
            else None,
            offload_params=self.config.archon.offload_params,
        )

        if not math.isfinite(grad_norm):
            self.optimizer_zero_grad()
            update_successful = False
        else:
            self.optimizer.step()
            update_successful = True

        current_lr = self.lr_scheduler.get_last_lr()[0]
        return dict(
            update_successful=float(update_successful),
            grad_norm=float(grad_norm) if grad_norm is not None else float("nan"),
            lr=current_lr,
        )

    def lr_scheduler_step(self):
        assert self.lr_scheduler is not None
        self.lr_scheduler.step()

    def _initialize_r3_router_replay(self) -> None:
        if not self._r3_enabled:
            return
        if self.enable_tree_training:
            raise r3_error(
                "archon.enable_router_replay=True is not supported with "
                "enable_tree_training=True"
            )
        get_text_config = getattr(self.model_config, "get_text_config", None)
        text_cfg = (
            get_text_config()
            if callable(get_text_config)
            else (getattr(self.model_config, "text_config", None) or self.model_config)
        )
        sparse_step = int(getattr(text_cfg, "decoder_sparse_step", 1) or 1)
        if sparse_step != 1:
            raise r3_error(
                "Archon R3 does not support sparse/interleaved MoE "
                "(decoder_sparse_step != 1)",
                decoder_sparse_step=sparse_step,
            )

        self._r3_moe_config = resolve_r3_moe_config(self.model_config)
        self._r3_num_moe_experts = resolve_archon_num_moe_experts(self.model_config)
        if self._r3_moe_config.num_moe_layers <= 0:
            raise r3_error(
                "archon.enable_router_replay=True requires an MoE model",
                num_layers=self._r3_moe_config.num_layers,
                moe_layer_indices=self._r3_moe_config.moe_layer_indices,
            )

        self._r3_router_groups, self._r3_local_moe_indices = (
            discover_archon_router_replays(
                self.model_parts,
                self._r3_moe_config,
                self._r3_num_moe_experts,
            )
        )
        total_local_routers = sum(len(refs) for refs in self._r3_router_groups.values())
        if not self.parallel_dims.pp_enabled and total_local_routers == 0:
            raise r3_error(
                "archon.enable_router_replay=True discovered no MoE routers",
                num_model_parts=len(self.model_parts),
            )
        self.logger.info(
            "Initialized Archon R3 router replay on "
            f"{total_local_routers} local MoE router(s) across "
            f"{len(self._r3_router_groups)} stage(s) "
            f"(num_moe_layers={self._r3_moe_config.num_moe_layers}, "
            f"topk={self._r3_moe_config.topk}, "
            f"num_experts={self._r3_num_moe_experts})"
        )

    def _all_r3_router_refs(self) -> list[ArchonRouterReplayRef]:
        return [
            ref
            for refs in getattr(self, "_r3_router_groups", {}).values()
            for ref in refs
        ]

    def _prepare_r3_forward_context(
        self,
        mb_list: MicroBatchList,
    ) -> dict[str, Any] | None:
        routed_experts = self._r3_pending_routed_experts
        routing_valid = self._r3_pending_valid
        has_r3_data = routed_experts is not None or routing_valid is not None
        if not has_r3_data:
            return None
        if not self._r3_enabled:
            raise r3_error("Received R3 routed_experts but router replay is disabled")
        if self.enable_tree_training:
            raise r3_error(
                "R3 router replay is not supported with Archon tree training"
            )
        if routed_experts is None or routing_valid is None:
            raise r3_error("Both routed_experts and r3_routing_valid are required")

        routed_experts = localize_r3_tensor(routed_experts)
        routing_valid = localize_r3_tensor(routing_valid)
        if not torch.is_tensor(routed_experts) or not torch.is_tensor(routing_valid):
            raise r3_error(
                "R3 tensors must localize to torch.Tensor",
                routed_type=type(routed_experts).__name__,
                valid_type=type(routing_valid).__name__,
            )
        if routed_experts.ndim != 4:
            raise r3_error(
                "routed_experts must have shape [batch, seq_len, num_moe_layers, topk]",
                shape=tuple(routed_experts.shape),
            )
        if routing_valid.ndim != 1:
            raise r3_error(
                "r3_routing_valid must have shape [batch]",
                shape=tuple(routing_valid.shape),
            )
        if routed_experts.shape[0] != routing_valid.shape[0]:
            raise r3_error(
                "R3 routed_experts and r3_routing_valid batch size mismatch",
                routed_batch_size=routed_experts.shape[0],
                valid_batch_size=routing_valid.shape[0],
            )
        if self._r3_moe_config is None or self._r3_num_moe_experts is None:
            raise r3_error("R3 MoE config is not initialized")
        expected_shape_tail = (
            self._r3_moe_config.num_moe_layers,
            self._r3_moe_config.topk,
        )
        if tuple(routed_experts.shape[2:]) != expected_shape_tail:
            raise r3_error(
                "R3 routed_experts layer/topk dims do not match Archon MoE config",
                routed_shape=tuple(routed_experts.shape),
                expected_num_moe_layers=self._r3_moe_config.num_moe_layers,
                expected_topk=self._r3_moe_config.topk,
            )
        if routed_experts.numel() > 0:
            min_expert = int(routed_experts.min().item())
            max_expert = int(routed_experts.max().item())
            if min_expert < 0 or max_expert >= self._r3_num_moe_experts:
                raise r3_error(
                    "R3 routed_experts contains expert id outside Archon MoE range",
                    min_expert=min_expert,
                    max_expert=max_expert,
                    num_moe_experts=self._r3_num_moe_experts,
                )

        # Keep full routing tensor on CPU; only stage/CP-local slabs move to device.
        routed_experts = routed_experts.detach().to(device="cpu")
        routing_valid = routing_valid.detach().to(device="cpu", dtype=torch.bool)

        dummy_count = getattr(mb_list, "transport_dummy_count", 0)
        if dummy_count:
            routed_experts = torch.cat(
                [
                    routed_experts,
                    routed_experts.new_zeros((dummy_count, *routed_experts.shape[1:])),
                ]
            )
            routing_valid = torch.cat(
                [
                    routing_valid,
                    torch.zeros(dummy_count, dtype=torch.bool),
                ]
            )

        forward_indices = mb_list.forward_indices
        if forward_indices is not None:
            if len(forward_indices) != routed_experts.shape[0]:
                raise r3_error(
                    "R3 forward_indices length does not match routed_experts batch",
                    forward_indices_len=len(forward_indices),
                    routed_batch_size=routed_experts.shape[0],
                )
            routed_experts = routed_experts[forward_indices]
            routing_valid = routing_valid[forward_indices]

        routed_mbs: list[torch.Tensor] = []
        valid_mbs: list[torch.Tensor] = []
        offset = 0
        for mb in mb_list.mbs:
            cu_seqlens = mb.get("cu_seqlens")
            if cu_seqlens is None:
                raise r3_error("R3 micro-batch split requires packed cu_seqlens")
            n_seqs = int(cu_seqlens.view(-1).shape[0] - 1)
            routed_mbs.append(routed_experts[offset : offset + n_seqs])
            valid_mbs.append(routing_valid[offset : offset + n_seqs])
            offset += n_seqs
        if offset != routed_experts.shape[0]:
            raise r3_error(
                "R3 micro-batch split did not consume all routed_experts samples",
                consumed=offset,
                routed_batch_size=routed_experts.shape[0],
            )

        valid_samples = int(routing_valid.sum().item())
        total_samples = int(routing_valid.numel())
        token_padding = (
            int(sum(mb_list.padding_lengths))
            if mb_list.padding_lengths is not None
            else 0
        )
        padded_tokens = (
            int(sum(mb_list.padded_to_lengths))
            if mb_list.padded_to_lengths is not None
            else int(sum(mb_list.group_lens))
        )
        return {
            "routed_mbs": routed_mbs,
            "valid_mbs": valid_mbs,
            "real_tokens_by_mb": [int(x) for x in mb_list.group_lens],
            "stats": {
                "batches_with_side_channel": 1,
                "logical_microbatches": len(mb_list.mbs),
                "samples_total": total_samples,
                "routing_valid_samples": valid_samples,
                "routing_invalid_samples": total_samples - valid_samples,
                "routing_valid_fraction": valid_samples / max(total_samples, 1),
                "tokens_real": int(sum(mb_list.group_lens)),
                "tokens_padded": padded_tokens,
                "tokens_padding": token_padding,
                "replayed_microbatches": 0,
                "skipped_microbatches": 0,
                "invalid_samples": 0,
                "router_stage_microbatches": 0,
                "mode_replay_microbatches": 0,
                "mode_record_microbatches": 0,
                "mode_live_microbatches": 0,
                "mode_no_router_microbatches": 0,
                "replay_real_tokens": 0,
                "record_real_tokens": 0,
                "live_real_tokens": 0,
                "no_router_real_tokens": 0,
            },
        }

    def _validate_r3_microbatch_counters(
        self,
        counters: dict[int, int],
        expected_microbatches: int,
    ) -> None:
        expected_stages = set(range(len(self.model_parts)))
        mismatches = {
            stage_idx: counters.get(stage_idx, 0)
            for stage_idx in expected_stages
            if counters.get(stage_idx, 0) != expected_microbatches
        }
        extra = {
            stage_idx: count
            for stage_idx, count in counters.items()
            if stage_idx not in expected_stages
        }
        if mismatches or extra:
            raise r3_error(
                "R3 micro-batch counters do not match Archon stage schedule",
                expected_microbatches=expected_microbatches,
                expected_stages=sorted(expected_stages),
                counters=counters,
                mismatches=mismatches,
                extra=extra,
            )

    def _begin_r3_microbatch_replay(
        self,
        r3_context: dict[str, Any],
        *,
        stage_idx: int,
        mb_idx: int,
        mb_item: MicroBatchItem,
        forward_only: bool,
    ) -> tuple[list[ArchonRouterReplayRef], str] | None:
        routed_mbs = r3_context["routed_mbs"]
        if mb_idx >= len(routed_mbs):
            raise r3_error(
                "R3 micro-batch counter exceeded routed_experts split",
                stage_idx=stage_idx,
                mb_idx=mb_idx,
                num_microbatches=len(routed_mbs),
            )

        refs = self._r3_router_groups.get(stage_idx, [])
        stats = r3_context["stats"]
        real_tokens_by_mb = r3_context["real_tokens_by_mb"]
        real_tokens = (
            real_tokens_by_mb[mb_idx] if mb_idx < len(real_tokens_by_mb) else 0
        )
        if not refs:
            stats["mode_no_router_microbatches"] += 1
            stats["no_router_real_tokens"] += real_tokens
            return None

        routed_experts = routed_mbs[mb_idx]
        routing_valid = r3_context["valid_mbs"][mb_idx]
        stats["router_stage_microbatches"] += 1
        invalid_samples = int((~routing_valid).sum().item())
        if invalid_samples:
            stats["skipped_microbatches"] += 1
            stats["invalid_samples"] += invalid_samples
            stats["skip_invalid_sample"] = stats.get("skip_invalid_sample", 0) + 1
            if forward_only:
                stats["mode_live_microbatches"] += 1
                stats["live_real_tokens"] += real_tokens
                clear_archon_router_replay_action(refs)
                return refs, "live"
            stats["mode_record_microbatches"] += 1
            stats["record_real_tokens"] += real_tokens
            set_archon_router_replay_action(refs, ArchonRouterReplayAction.RECORD)
            return refs, "record"

        cp_size = self.parallel_dims.cp if self.parallel_dims.cp_enabled else 1
        cp_rank = (
            self.parallel_dims.get_mesh("cp").get_local_rank()
            if self.parallel_dims.cp_enabled
            else 0
        )
        slabs = prepare_archon_replay_slabs(
            routed_experts,
            routing_valid,
            mb_item,
            self._r3_local_moe_indices.get(stage_idx, []),
            cp_rank=cp_rank,
            cp_size=cp_size,
        )
        if slabs.skip_replay:
            stats["skipped_microbatches"] += 1
            reason = slabs.reason or "unknown"
            stats[f"skip_{reason}"] = stats.get(f"skip_{reason}", 0) + 1
            if forward_only:
                stats["mode_live_microbatches"] += 1
                stats["live_real_tokens"] += real_tokens
                clear_archon_router_replay_action(refs)
                return refs, "live"
            stats["mode_record_microbatches"] += 1
            stats["record_real_tokens"] += real_tokens
            set_archon_router_replay_action(refs, ArchonRouterReplayAction.RECORD)
            return refs, "record"
        if len(slabs.slabs) != len(refs):
            raise r3_error(
                "Archon R3 layout returned a different number of slabs than local routers",
                stage_idx=stage_idx,
                slab_count=len(slabs.slabs),
                router_count=len(refs),
                local_moe_indices=self._r3_local_moe_indices.get(stage_idx, []),
            )

        targets = []
        for slab in slabs.slabs:
            if slab.device.type == "cpu" and self.device.type == "cuda":
                slab = slab.pin_memory()
            targets.append(slab.to(self.device, non_blocking=True))
        set_archon_target_indices(refs, targets)
        set_archon_router_replay_action(refs, ArchonRouterReplayAction.REPLAY_FORWARD)
        stats["replayed_microbatches"] += 1
        stats["mode_replay_microbatches"] += 1
        stats["replay_real_tokens"] += real_tokens
        return refs, "replay"

    def _finish_r3_microbatch_forward(
        self,
        replay_token: tuple[list[ArchonRouterReplayRef], str] | None,
        *,
        forward_only: bool,
    ) -> None:
        if replay_token is None:
            return
        refs, mode = replay_token
        if mode == "live":
            return
        if forward_only:
            clear_archon_router_replay_state(refs)
            return
        if mode == "record":
            enqueue_archon_recorded_indices(refs)
        set_archon_router_replay_action(refs, ArchonRouterReplayAction.REPLAY_BACKWARD)

    def _finish_r3_microbatch_backward(
        self,
        replay_token: tuple[list[ArchonRouterReplayRef], str] | None,
    ) -> None:
        if replay_token is None:
            return
        refs, _ = replay_token
        clear_archon_router_replay_state(refs)

    def forward_backward_batch(
        self,
        mb_list: MicroBatchList,
        process_output_fn: Callable[
            [torch.Tensor, dict[str, Any]], torch.Tensor | None
        ],
        forward_only: bool = False,
    ) -> list[torch.Tensor] | None:
        """Forward and optionally backward through micro-batches."""
        r3_context: dict[str, Any] | None = None
        r3_mb_counters: dict[int, int] = {}
        r3_completed = False
        try:
            r3_context = self._prepare_r3_forward_context(mb_list)
            r3_hooks: R3RunnerHooks | None = None
            if r3_context is not None:

                def _begin(stage_idx: int, mb_idx: int, mb_item: MicroBatchItem):
                    r3_mb_counters[stage_idx] = r3_mb_counters.get(stage_idx, 0) + 1
                    return self._begin_r3_microbatch_replay(
                        r3_context,
                        stage_idx=stage_idx,
                        mb_idx=mb_idx,
                        mb_item=mb_item,
                        forward_only=forward_only,
                    )

                def _finish_fwd(token):
                    self._finish_r3_microbatch_forward(token, forward_only=forward_only)

                def _finish_bwd(token):
                    self._finish_r3_microbatch_backward(token)

                r3_hooks = R3RunnerHooks(
                    begin_microbatch=_begin,
                    finish_forward=_finish_fwd,
                    finish_backward=(
                        None if self.parallel_dims.pp_enabled else _finish_bwd
                    ),
                )

            out = self.runner.run(
                mb_list, process_output_fn, forward_only, r3_hooks=r3_hooks
            )
            if r3_context is not None:
                self._validate_r3_microbatch_counters(r3_mb_counters, len(mb_list))
            r3_completed = True
            return out
        finally:
            if self._r3_enabled and r3_context is not None:
                clear_archon_router_replay_state(self._all_r3_router_refs())
            self._r3_pending_routed_experts = None
            self._r3_pending_valid = None
            if r3_completed and r3_context is not None:
                r3_stats = r3_context["stats"]
                active_mbs = r3_stats["router_stage_microbatches"]
                r3_scalar_stats = {
                    f"r3/{key}": value for key, value in r3_stats.items()
                }
                r3_scalar_stats["r3/enabled"] = 1.0
                r3_scalar_stats["r3/replay_fraction_active"] = r3_stats[
                    "mode_replay_microbatches"
                ] / max(active_mbs, 1)
                r3_scalar_stats["r3/skip_fraction_active"] = r3_stats[
                    "skipped_microbatches"
                ] / max(active_mbs, 1)
                stats_tracker.scalar(**r3_scalar_stats)

    def train_batch(
        self,
        input_: list[dict[str, Any]] | dict[str, Any],
        loss_fn: LossFunction,
        loss_weight_fn: LossNormalizer,
    ) -> dict[str, float]:
        """Train on a batch of data."""
        assert self._initialized
        input_batched, _ = self._normalize_batch_input(input_)
        with record_training_batch(self, input_batched, self.model_config):
            self.optimizer_zero_grad()

            mb_list = self._prepare_mb_list(
                input_batched, allow_transport_padding=True
            ).to(self.device)

            total_loss_weight = compute_total_loss_weight(
                mb_list, loss_weight_fn, self.data_parallel_group
            )

            def process_output(
                logits: torch.Tensor, ctx_dict: dict[str, Any]
            ) -> torch.Tensor:
                ctx = ArchonTrainContext(**ctx_dict)
                return self._compute_logprobs_and_loss(
                    logits,
                    ctx,
                    loss_fn,
                    loss_weight_fn,
                    total_loss_weight,
                    loss_multiplier=self.data_parallel_world_size,
                )

            self.forward_backward_batch(mb_list, process_output, forward_only=False)

            stats = self.optimizer_step()
            stats["num_micro_batches"] = len(mb_list.mbs)
            return stats

    @torch.no_grad()
    def eval_batch(
        self,
        input_: list[dict[str, Any]] | dict[str, Any],
        loss_fn: LossFunction,
        loss_weight_fn: LossNormalizer,
    ) -> torch.Tensor | None:
        """Evaluate on a batch of data."""
        assert self._initialized

        input_batched, _ = self._normalize_batch_input(input_)

        mb_list = self._prepare_mb_list(input_batched, allow_transport_padding=True).to(
            self.device
        )

        total_loss_weight = compute_total_loss_weight(
            mb_list, loss_weight_fn, self.data_parallel_group
        )

        def process_output(
            logits: torch.Tensor, ctx_dict: dict[str, Any]
        ) -> torch.Tensor:
            ctx = ArchonTrainContext(**ctx_dict)
            return self._compute_logprobs_and_loss(
                logits,
                ctx,
                loss_fn,
                loss_weight_fn,
                total_loss_weight,
            )

        losses = self.forward_backward_batch(mb_list, process_output, forward_only=True)

        return aggregate_eval_losses(
            losses if self.pp_has_last_stage else None,
            self.data_parallel_group,
            self.pp_has_last_stage,
            self.parallel_dims.get_group("pp")
            if self.parallel_dims.pp_enabled
            else None,
            self._pp_last_stage_rank,
        )

    @torch.no_grad()
    def forward_batch(
        self,
        input_: list[dict[str, Any]] | dict[str, Any],
        output_seqlens: list[int] | None = None,
        aggregate_fn: Callable[[list[torch.Tensor]], torch.Tensor] = torch.cat,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Forward pass without gradient computation."""
        assert self._initialized

        input_batched, meta = self._normalize_batch_input(input_)

        if meta is not None:
            assert isinstance(input_, list)
            inferred_seqlens = [d["attention_mask"].shape[-1] for d in input_]
            if output_seqlens is not None and output_seqlens != inferred_seqlens:
                raise ValueError(
                    f"output_seqlens mismatch for list input: "
                    f"given {output_seqlens}, "
                    f"inferred {inferred_seqlens} from attention_mask shapes."
                )
            output_seqlens = inferred_seqlens
        if output_seqlens is None:
            output_seqlens = (
                input_batched["attention_mask"]
                .sum(dim=1, dtype=torch.int64)
                .cpu()
                .tolist()
            )
        assert output_seqlens is not None
        batch_size = len(output_seqlens)

        mb_list = self._prepare_mb_list(input_batched, allow_transport_padding=True).to(
            self.device
        )

        def process_output(
            logits: torch.Tensor, ctx_dict: dict[str, Any]
        ) -> torch.Tensor:
            ctx = ArchonTrainContext(**ctx_dict)
            return self._compute_forward_result(logits, ctx)

        outputs = self.forward_backward_batch(
            mb_list, process_output, forward_only=True
        )

        if self.pp_has_last_stage:
            assert outputs is not None
            if self.enable_tree_training:
                res = merge_packed_tree_results(outputs, batch_size)
            else:
                res = reorder_and_pad_outputs(
                    outputs, output_seqlens, mb_list, aggregate_fn
                )
        else:
            res = None
        if self.parallel_dims.pp_enabled:
            assert self._pp_last_stage_rank is not None
            res = broadcast_tensor(
                res,
                src_rank=self._pp_last_stage_rank,
                group=self.parallel_dims.get_group("pp"),
            )
        assert res is not None
        if meta is None:
            return res
        return split_batch(res, meta)

    def connect_engine(self, engine: InferenceEngine, meta: WeightUpdateMeta):
        """Connect to an inference engine for rollout."""
        if self.rollout_engine is not None and self.rollout_engine != engine:
            self.logger.warning(
                f"Connected rollout engine changed from {self.rollout_engine} to {engine}."
            )
        self.rollout_engine = engine
        self.rollout_coordinator = DistRolloutCoordinator(
            rollout_engine=engine, train_engine=self
        )

        if meta.type == "xccl" and not self._weight_sync_state.group_initialized:
            init_weight_update_group(
                state=self._weight_sync_state,
                meta=meta,
                engine=self,
            )

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

    def rollout_batch(
        self,
        data: list[dict[str, Any]],
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        group_size: int = 1,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
    ) -> list[dict[str, Any]]:
        """Perform rollout using connected inference engine."""
        self._check_rollout_engine_connected()
        return self.rollout_coordinator.rollout_batch(
            data,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            group_size=group_size,
            min_usable_group_size=min_usable_group_size,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
        )

    def prepare_batch(
        self,
        dataloader: StatefulDataLoader,
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: Callable[[dict[str, Any]], bool] | str | None = None,
        group_size: int = 1,
        dynamic_bs: bool = False,
        reward_normalization: bool = False,
        drop_incomplete_group: bool = False,
        min_usable_group_size: int = 1,
        reward_normalization_use_std: bool = True,
        should_accept_kwargs: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Prepare batch from dataloader with rollout."""
        self._check_rollout_engine_connected()
        return self.rollout_coordinator.prepare_batch(
            dataloader,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            should_accept_fn=should_accept_fn,
            should_accept_kwargs=should_accept_kwargs,
            group_size=group_size,
            min_usable_group_size=min_usable_group_size,
            dynamic_bs=dynamic_bs,
            reward_normalization=reward_normalization,
            reward_normalization_use_std=reward_normalization_use_std,
            drop_incomplete_group=drop_incomplete_group,
        )

    def clear_batches(self, shard_ids: list[str] | None = None) -> None:
        """Drain this worker's client-side RTensor fetch buffer.

        Called via RPC by ``TrainController.clear_batches`` at step end so
        cross-node consumer DP heads release cached tensors. See #1209.
        Non-DP-head ranks receive no positional args via
        ``_call_workers`` (see train_controller.py:575-577) — accept the
        no-args call and noop, since their ``_fetch_buffer`` is empty.
        """
        from areal.infra.rpc.rtensor import clear_fetch_buffer

        if shard_ids:
            clear_fetch_buffer(shard_ids)

    def fetch_buffer_stats(self) -> dict[str, int]:
        """Expose local fetch-buffer stats for post-step drain verification."""
        from areal.infra.rpc.rtensor import fetch_buffer_stats

        return fetch_buffer_stats()

    def update_weights(self, meta: WeightUpdateMeta):
        """Update weights to inference engine."""
        self._check_rollout_engine_connected()
        with self._offload_aware_context():
            if meta.type == "xccl":
                assert self._weight_sync_state.group_initialized
                update_weights_from_distributed(
                    state=self._weight_sync_state,
                    meta=meta,
                    engine=self,
                )
            elif meta.type == "disk":
                update_weights_from_disk(
                    meta=meta,
                    engine=self,
                )
            else:
                raise ValueError(f"Unknown weight update type {meta.type}")

    def save(self, meta: SaveLoadMeta):
        """Save model in HuggingFace or DCP format."""
        with self._offload_aware_context():
            if meta.weight_format == "hf":
                save_model_to_hf(self, meta.path, meta.tokenizer, meta.processor)
            elif meta.weight_format == "dcp":
                save_to_dcp(self, meta.path, meta.with_optim)
            else:
                raise ValueError(f"Unknown weight format {meta.weight_format}.")

            if meta.with_optim and meta.weight_format == "hf":
                save_optimizer_state(self, meta.path)

    def load(self, meta: SaveLoadMeta):
        """Load model from HuggingFace or DCP format."""
        with self._offload_aware_context():
            if meta.weight_format == "hf":
                load_model_from_hf(self, meta.path)
            elif meta.weight_format == "dcp":
                load_from_dcp(self, meta.path, meta.with_optim)
            else:
                raise ValueError(f"Unknown weight format {meta.weight_format}.")

            if meta.with_optim and meta.weight_format == "hf":
                load_optimizer_state(self, meta.path)

    @contextmanager
    def _offload_aware_context(self):
        """Temporarily onload parameters for offload-unsafe operations.

        Reentrant: nested calls increment depth; only the outermost
        call performs actual onload/offload transitions.
        """
        if not self.is_offload:
            yield
            return

        self._offload_depth += 1
        if self._offload_depth == 1:
            self.onload()
        try:
            yield
        finally:
            self._offload_depth -= 1
            if self._offload_depth == 0:
                self.offload()

    def offload(self) -> None:
        """Offload model memory to CPU using torch_memory_saver."""
        if not is_tms_enabled():
            raise RuntimeError(
                "torch_memory_saver requires `enable_offload=True` in yaml config."
            )

        self.get_device_stats().log("before offload model")

        current_platform.clear_memory()
        torch_memory_saver.pause()

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)
        self.get_device_stats().log("after offload model")

        self.is_offload = True

    def onload(self) -> None:
        """Onload model memory from CPU back to GPU using torch_memory_saver."""
        torch_memory_saver.resume()

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)
        self.get_device_stats().log("after onload model")

        self.is_offload = False

    def export_stats(self) -> dict[str, float]:
        assert self._initialized
        with self._offload_aware_context():
            data = stats_tracker.export_all(
                reduce_group=self.data_parallel_group,
            )
            data.update(
                self._moe_metrics.export(
                    reduce_group=self.parallel_dims.get_group("dp_cp"),
                    pp_group=self.parallel_dims.get_group("pp")
                    if self.parallel_dims.pp_enabled
                    else None,
                )
            )
            data.update(export_training_metrics(self))
        if self.parallel_dims.pp_enabled:
            data_list = [data]
            dist.broadcast_object_list(
                data_list,
                src=self._pp_last_stage_rank,
                group=self.parallel_dims.get_group("pp"),
            )
            data.update(data_list[0])
        return data

    def get_device_stats(self) -> DeviceRuntimeInfo:
        return DeviceRuntimeInfo.get_current()

    def save_perf_tracer(self, step: int | None = None, force: bool = False) -> None:
        perf_tracer.save(step=step, force=force)

    def config_perf_tracer(
        self, config: PerfTracerConfig, rank: int, role: str
    ) -> None:
        perf_tracer.configure(config, rank=rank, role=role)

    # =========================================================================
    # Internal methods
    # =========================================================================

    def _check_rollout_engine_connected(self) -> None:
        if self.rollout_engine is None or self.rollout_coordinator is None:
            raise RuntimeError(
                "Rollout engine not connected. Call connect_engine()"
                " before using rollout/update_weight methods."
            )

    def _validate_model_type(self) -> None:
        model_type = getattr(self.model_config, "model_type", "")
        if not is_supported_model(model_type):
            supported = ", ".join(sorted(get_supported_model_types()))
            raise ValueError(
                f"Archon Engine does not support model type '{model_type}'. "
                f"Supported model types: {supported}. "
                f"Please use FSDPEngine for unsupported models."
            )

    def _setup_parallelism(
        self,
        ac_config: ActivationCheckpointConfig | None,
        enable_compile: bool,
    ) -> None:
        if self.parallel_dims.pp_enabled:
            self._apply_pipeline_parallelism(ac_config, enable_compile)
        else:
            self._apply_parallelism(ac_config, enable_compile)

    def _apply_pipeline_parallelism(
        self,
        ac_config: ActivationCheckpointConfig | None,
        enable_compile: bool,
    ) -> None:
        """Apply pipeline parallelism using pipelining_fn."""
        if self.spec.pipelining_fn is None:
            raise RuntimeError(
                f"Pipeline Parallel is enabled but {self.spec.name} "
                f"does not support pipelining"
            )

        (
            self.pp_stages,
            self.model_parts,
            self.pp_has_first_stage,
            self.pp_has_last_stage,
        ) = self.spec.pipelining_fn(
            model=self.model,
            device=self.device,
            parallel_dims=self.parallel_dims,
            archon_config=self.config.archon,
            parallelize_fn=self.spec.parallelize_fn,
            param_dtype=self.param_dtype,
            reduce_dtype=torch.float32,
            loss_parallel=True,
            cpu_offload=self.config.archon.offload_params,
            reshard_after_forward_policy=self.config.archon.reshard_after_forward_policy,
            ac_config=ac_config,
            enable_compile=enable_compile,
        )

        # Delete original model to free memory
        del self.model

        # Determine which rank holds the last pipeline stage
        pp_ranks = dist.get_process_group_ranks(self.parallel_dims.get_group("pp"))
        if get_schedule_class(self.config.archon.pp_schedule) in (
            ScheduleZBVZeroBubble,
            ScheduleDualPipeV,
        ):
            # V-style: rank 0 holds stages (0, num_stages-1)
            self._pp_last_stage_rank = pp_ranks[0]
        else:
            # Loop-style: last rank has last stage
            self._pp_last_stage_rank = pp_ranks[-1]

        self.logger.info(
            f"PP enabled: has_first={self.pp_has_first_stage}, "
            f"has_last={self.pp_has_last_stage}"
        )

    def _apply_parallelism(
        self,
        ac_config: ActivationCheckpointConfig | None,
        enable_compile: bool,
    ) -> None:
        """Apply parallelism using parallelize_fn."""
        self.spec.parallelize_fn(
            model=self.model,
            parallel_dims=self.parallel_dims,
            param_dtype=self.param_dtype,
            reduce_dtype=torch.float32,
            loss_parallel=True,
            cpu_offload=self.config.archon.offload_params,
            reshard_after_forward_policy=self.config.archon.reshard_after_forward_policy,
            ac_config=ac_config,
            enable_compile=enable_compile,
        )
        self.model_parts = [self.model]

    def _prepare_mb_inputs(
        self, mb_item: MicroBatchItem
    ) -> tuple[dict[str, Any], ArchonTrainContext]:
        inputs = dict(mb_item.padded_mb)

        # Extract trie_node for tree training (if present)
        trie_node = inputs.pop("trie_node", None)
        inputs.pop("turn_ids", None)
        inputs.pop("is_truncated", None)
        strip_actor_loss_inputs(inputs, getattr(self, "_loss_input_keys", ()))

        # Tree training: labels are derived from trie structure, not torch.roll.
        # (Tree input_ids is 1D packed format, so roll would be wrong anyway.)
        if self.enable_tree_training:
            assert trie_node is not None
            ctx = ArchonTrainContext(
                mb_input=mb_item.orig_mb,
                pad_length=mb_item.padding_length,
                trie_node=trie_node,
            )
        else:
            labels = torch.roll(inputs["input_ids"], shifts=-1, dims=-1)

            if self.parallel_dims.cp_enabled:
                cp_mesh = self.parallel_dims.get_mesh("cp")
                inputs, labels = ulysses_slice_inputs(
                    inputs,
                    labels,
                    cp_mesh.get_local_rank(),
                    self.parallel_dims.cp,
                )

            if labels.ndim == 2 and labels.shape[0] == 1:
                labels = labels.squeeze(0)

            ctx = ArchonTrainContext(
                mb_input=mb_item.orig_mb,
                labels=labels,
                pad_length=mb_item.padding_length,
            )
        return inputs, ctx

    def _prepare_pipelined_mb_inputs(
        self,
        mb_list: MicroBatchList,
    ) -> tuple[tuple, dict, torch.Tensor | None, list[ArchonTrainContext]]:
        """Concatenate microbatch inputs for pipeline scheduler's step()/eval() API."""
        input_ids_list: list[torch.Tensor] = []
        positions_list: list[torch.Tensor] = []
        cu_seqlens_list: list[torch.Tensor] = []
        max_seqlen_list: list[int] = []
        target_list: list[torch.Tensor] = []
        contexts: list[ArchonTrainContext] = []

        def ensure_2d(t: torch.Tensor) -> torch.Tensor:
            return t.unsqueeze(0) if t.ndim == 1 else t

        for mb_item in mb_list:
            inputs, ctx = self._prepare_mb_inputs(mb_item)
            contexts.append(ctx)

            input_ids_list.append(ensure_2d(inputs["input_ids"]))
            positions_list.append(ensure_2d(inputs["position_ids"]))
            cu_seqlens_list.append(ensure_2d(inputs["cu_seqlens"]))
            max_seqlen_list.append(int(inputs["max_seqlen"]))

            # For tree training, labels are None (computed via trie structure)
            if self.pp_has_last_stage and ctx.labels is not None:
                target_list.append(ensure_2d(ctx.labels))

        # Pad cu_seqlens to same length using last value to create zero-length sequences
        max_cu_len = max(cs.shape[1] for cs in cu_seqlens_list)
        padded_cu_seqlens = [
            torch.cat([cs, cs[:, -1:].expand(-1, max_cu_len - cs.shape[1])], dim=1)
            if cs.shape[1] < max_cu_len
            else cs
            for cs in cu_seqlens_list
        ]

        batched_args = (
            (torch.cat(input_ids_list, dim=0),) if self.pp_has_first_stage else ()
        )
        batched_kwargs = {
            "positions": torch.cat(positions_list, dim=0),
            "cu_seqlens": torch.cat(padded_cu_seqlens, dim=0),
            "max_seqlen": torch.tensor(max_seqlen_list),
        }
        # For tree training, target_list is empty (labels computed via trie)
        batched_target = (
            torch.cat(target_list, dim=0)
            if self.pp_has_last_stage and target_list
            else None
        )

        return batched_args, batched_kwargs, batched_target, contexts

    def _create_state_dict_adapter(self) -> BaseStateDictAdapter | None:
        return self.spec.state_dict_adapter_class(
            self.model_config, hf_assets_path=self.config.path
        )

    def _get_all_parameters(self) -> list[nn.Parameter]:
        return [p for m in self.model_parts for p in m.parameters()]

    def _get_model_name_parameters(self) -> Iterator[tuple[str, nn.Parameter]]:
        for m in self.model_parts:
            yield from m.named_parameters()

    def _create_device_model(self):
        device_index = current_platform.local_device_index(
            int(os.environ["LOCAL_RANK"])
        )
        current_platform.set_device(device_index)
        current_platform.set_numa_affinity(device_index)
        if current_platform.device_type == "cpu":
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device_index)

        self.tokenizer = load_hf_tokenizer(self.config.path)

        tik = time.perf_counter()

        # Meta device mode: create structure only, no memory allocation
        # Parameters exist only as metadata until materialized after FSDP
        with torch.device("meta"):
            model = self._create_model_structure()
        model = model.to(getattr(torch, self.config.dtype))
        self.model = model

        self.logger.info(
            f"Model structure created on meta device in "
            f"{time.perf_counter() - tik:.2f}s"
        )
        self.get_device_stats().log("after create model structure")

    def _create_model_structure(self) -> nn.Module:
        """Create model structure on meta device without loading weights."""
        # Use tree attention type when tree training is enabled
        attn_type = self.config.archon.attn_type
        if self.enable_tree_training:
            if attn_type != "tree":
                self.logger.warning(
                    f"Tree training enabled, overriding attn_type '{self.config.archon.attn_type}' -> 'tree'"
                )
                attn_type = "tree"
        elif attn_type == "tree":
            self.logger.warning(
                "attn_type is 'tree' but tree training is disabled. Overriding to 'varlen'."
            )
            attn_type = "varlen"

        # Map moe_router_dtype string config to torch.dtype; None means no override
        router_dtype = (
            torch.float32 if self.config.archon.moe_router_dtype == "fp32" else None
        )
        model_args = self.spec.model_args_class.from_hf_config(
            self.model_config,
            is_critic=self.config.is_critic,
            attn_type=attn_type,
            router_dtype=router_dtype,
        )
        return self.spec.model_class(model_args)

    def _materialize_and_load_weights(self):
        """Materialize meta tensors and load weights after FSDP parallelization."""
        if self.config.archon.offload_params:
            init_device = "cpu"
            buffer_device = current_platform.device_type
        else:
            init_device = current_platform.device_type
            buffer_device = init_device

        tik = time.perf_counter()

        for model in self.model_parts:
            model.to_empty(device=init_device)

        if not self.config.init_from_scratch:
            load_model_from_hf(self, self.config.path)
        else:
            with torch.no_grad():
                for model in self.model_parts:
                    model.init_weights()

        for model in self.model_parts:
            model.init_buffers(buffer_device=buffer_device)

        dist.barrier(group=self.cpu_group)

        self.logger.info(
            f"Materialized and loaded weights in {time.perf_counter() - tik:.2f}s"
        )
        self.get_device_stats().log("after materialize and load weights")

    def _create_optimizer(self, ft_spec: FinetuneSpec):
        if self.optimizer_config is None:
            return

        tik = time.perf_counter()

        self.optimizer = create_optimizer(
            self._get_all_parameters(), self.optimizer_config
        )
        self.lr_scheduler = create_lr_scheduler(
            self.optimizer, self.optimizer_config, ft_spec.total_train_steps
        )

        self.logger.info(f"Created optimizer in {time.perf_counter() - tik:.2f}s")

    @staticmethod
    def _normalize_batch_input(
        input_: list[dict[str, Any]] | dict[str, Any],
    ) -> tuple[dict[str, Any], Any | None]:
        if isinstance(input_, list):
            return concat_batch(input_)
        return input_, None

    def _prepare_mb_list(
        self,
        input_: dict[str, Any],
        *,
        allow_transport_padding: bool = False,
    ) -> MicroBatchList:
        assert "attention_mask" in input_ and "input_ids" in input_
        input_ = input_.copy()

        # Tree training path
        # Note: CP/PP incompatibility is validated in initialize().
        if self.enable_tree_training:
            mb_list = build_packed_tree_batch(
                input_,
                mb_spec=self.config.mb_spec,
                pad_to_maximum=self.config.pad_to_maximum,
                dp_group=self.data_parallel_group,
                parallel_size=self.parallel_dims.tp,
            )
            self.logger.info(
                f"Packed tree #microbatch: {len(mb_list)}, microbatch #tokens: {mb_list.group_lens}, "
                f"padded to: {mb_list.padded_to_lengths}, padding lengths: {mb_list.padding_lengths}."
            )
            return mb_list

        input_ = amend_position_ids(input_)

        # Pipeline parallelism requires n_microbatches >= num_total_stages
        if self.parallel_dims.pp_enabled:
            pp_size = self.parallel_dims.pp
            stages_per_rank = len(self.pp_stages)
            num_total_stages = pp_size * stages_per_rank
            n_seqs = input_["attention_mask"].shape[0]
            if n_seqs < num_total_stages and not allow_transport_padding:
                raise RuntimeError(
                    f"Pipeline parallelism requires at least {num_total_stages} "
                    f"sequences (pp_size={pp_size} * stages_per_rank="
                    f"{stages_per_rank}), but got {n_seqs}. "
                    f"Increase batch size or reduce PP degree/stages."
                )
            min_n_mbs = num_total_stages
            mb_spec = MicroBatchSpec.new(
                self.config.mb_spec,
                n_mbs=max(min_n_mbs, self.config.mb_spec.n_mbs or 1),
                n_mbs_divisor=pp_size,
            )
        else:
            mb_spec = self.config.mb_spec

        mb_list = split_padded_tensor_dict_into_mb_list(
            input_,
            mb_spec,
            group=self.data_parallel_group if allow_transport_padding else None,
            allow_transport_padding=allow_transport_padding,
        )
        mb_list.mbs = [pack_tensor_dict(mb) for mb in mb_list.mbs]

        # LCM ensures page-aligned memory and exact CP slicing without extra padding.
        model_config = (
            self.model_config.text_config
            if hasattr(self.model_config, "text_config")
            else self.model_config
        )
        page_size = max(
            DEFAULT_PAGE_SIZE_BYTES
            // model_config.hidden_size
            // torch.empty([], dtype=self.param_dtype).element_size(),
            1,
        )
        batch_align_to = math.lcm(page_size, self.parallel_dims.seq_len_divisor)
        mb_list = pad_mb_list(
            mb_list,
            pad_value=0.0,
            pad_to_maximum=self.config.pad_to_maximum,
            batch_align_to=batch_align_to,
        )

        self.logger.info(
            f"Microbatch #tokens (rank {self.rank}): {mb_list.group_lens}, "
            f"padded to: {mb_list.padded_to_lengths}"
        )

        mb_list = unsqueeze_mb_list(mb_list)

        assert mb_list.padded_mbs is not None
        for i, mb in enumerate(mb_list.mbs):
            mb_list.mbs[i] = dict(**mb)
        for i, mb in enumerate(mb_list.padded_mbs):
            mb_list.padded_mbs[i] = dict(**mb)

        return mb_list

    def _compute_logprobs_and_loss(
        self,
        logits: torch.Tensor,
        ctx: ArchonTrainContext,
        loss_fn: LossFunction,
        loss_weight_fn: LossNormalizer,
        total_loss_weight: LossValue,
        loss_multiplier: float = 1.0,
    ) -> torch.Tensor:
        """Compute logprobs/entropy and return scaled loss."""
        if ctx.mb_input.get(TRANSPORT_DUMMY_KEY) is True:
            return logits.float().mean() * 0.0
        local_weight = compute_microbatch_loss_weight(ctx.mb_input, loss_weight_fn)
        if isinstance(local_weight, torch.Tensor) and local_weight == 0:
            return logits.mean() * 0.0

        if not self.config.is_critic:
            result = self._gather_actor_train_outputs(logits, ctx)
            if result is None:
                return logits.mean() * 0.0
            logprobs, entropy, vocab_min_logits, vocab_max_logits = result
            loss = loss_fn(
                logprobs,
                entropy,
                ctx.mb_input,
                vocab_min_logits=vocab_min_logits,
                vocab_max_logits=vocab_max_logits,
            )
        else:
            values = self._gather_critic_output(logits, ctx)
            loss = loss_fn(values, ctx.mb_input)

        return normalize_loss(loss, local_weight, total_loss_weight, loss_multiplier)

    def _compute_forward_result(
        self,
        logits: torch.Tensor,
        ctx: ArchonTrainContext,
    ) -> torch.Tensor | dict[int, torch.Tensor]:
        """Compute forward output (logprobs or values)."""
        if not self.config.is_critic:
            return self._gather_actor_forward_output(logits, ctx)
        return self._gather_critic_output(logits, ctx)

    def _gather_actor_train_outputs(
        self,
        logits: torch.Tensor,
        ctx: ArchonTrainContext,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Compute (logprobs, entropy, vocab_min, vocab_max) for actor training."""
        if self.enable_tree_training:
            # Handle dummy trie (empty tree for DP synchronization)
            if ctx.trie_node is None or not ctx.trie_node.all_sequence_ids:
                return None
            vocab_min, vocab_max = gather_packed_tree_vocab_stats(logits, ctx.trie_node)
            logprobs, entropy = gather_packed_tree_logprobs_entropy(
                logits,
                ctx.trie_node,
                ctx.mb_input["input_ids"],
                temperature=self.config.temperature,
                tp_group=self._tp_group,
                chunk_size=self.config.logprobs_chunk_size,
            )
            return logprobs, entropy, vocab_min, vocab_max

        assert ctx.labels is not None
        logprobs, entropy = gather_logprobs_entropy(
            logits,
            ctx.labels,
            temperature=self.config.temperature,
            tp_group=self._tp_group,
            chunk_size=self.config.logprobs_chunk_size,
        )
        vocab_min, vocab_max = self._get_vocab_min_max_logits(logits)

        if self._cp_group is not None:
            logprobs = ulysses_gather_output(logprobs, self._cp_group)
            entropy = ulysses_gather_output(entropy, self._cp_group)
            vocab_min = ulysses_gather_output(vocab_min, self._cp_group)
            vocab_max = ulysses_gather_output(vocab_max, self._cp_group)

        if ctx.pad_length > 0:
            logprobs = logprobs[: -ctx.pad_length]
            entropy = entropy[: -ctx.pad_length]
            vocab_min = vocab_min[: -ctx.pad_length]
            vocab_max = vocab_max[: -ctx.pad_length]

        return logprobs, entropy, vocab_min, vocab_max

    def _gather_actor_forward_output(
        self,
        logits: torch.Tensor,
        ctx: ArchonTrainContext,
    ) -> torch.Tensor | dict[int, torch.Tensor]:
        """Compute actor logprobs for forward-only path."""
        if self.enable_tree_training:
            assert ctx.trie_node is not None
            return _gather_packed_tree_logprobs(
                logits,
                ctx.trie_node,
                ctx.mb_input["input_ids"],
                temperature=self.config.temperature,
                tp_group=self._tp_group,
                chunk_size=self.config.logprobs_chunk_size,
            )

        assert ctx.labels is not None
        result = gather_logprobs(
            logits,
            ctx.labels,
            temperature=self.config.temperature,
            tp_group=self._tp_group,
            chunk_size=self.config.logprobs_chunk_size,
        )

        if self._cp_group is not None:
            result = ulysses_gather_output(result, self._cp_group)
        if ctx.pad_length > 0:
            result = result[: -ctx.pad_length]

        return result

    def _gather_critic_output(
        self,
        logits: torch.Tensor,
        ctx: ArchonTrainContext,
    ) -> torch.Tensor:
        """Compute critic values with CP gather and pad trimming."""
        values = logits.squeeze(-1)

        if self._cp_group is not None:
            values = ulysses_gather_output(values, self._cp_group)
        if ctx.pad_length > 0:
            values = values[: -ctx.pad_length]

        return values

    def _get_vocab_min_max_logits(
        self,
        logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Get vocab min/max logits for non-tree training path."""
        vocab_min_logits = logits.detach().min(-1).values.float()
        vocab_max_logits = logits.detach().max(-1).values.float()
        return vocab_min_logits, vocab_max_logits


class ArchonPPOActor(ArchonEngine):
    """PPO Actor implementation using Archon backend."""

    def __init__(self, config):
        from areal.trainer.ppo.actor import PPOActor

        super().__init__(config)
        self.actor = PPOActor(config, self)
        if self.actor.actor_loss is not None:
            self._loss_input_keys = self.actor.actor_loss.loss_input_keys

    def configure_mopd_loss(self, config) -> None:
        self.actor.configure_mopd_loss(config)

    @torch.no_grad()
    def compute_logp(self, *args, **kwargs) -> list[torch.Tensor] | None:
        return self.actor.compute_logp(*args, **kwargs)

    @torch.no_grad()
    def compute_advantages(self, *args, **kwargs) -> list[dict[str, Any]]:
        return self.actor.compute_advantages(*args, **kwargs)

    def prepare_mopd_batch(self, *args, **kwargs) -> list[dict[str, Any]]:
        return self.actor.prepare_mopd_batch(*args, **kwargs)

    def ppo_update(self, *args, **kwargs) -> None:
        self.actor.ppo_update(*args, **kwargs)

    @classmethod
    def as_controller(cls, config, scheduler: Scheduler):
        if config._version == "v2":
            from areal.trainer.ppo.actor import PPOActorControllerV2

            return PPOActorControllerV2(
                train_engine=cls,
                config=config,
                scheduler=scheduler,
            )

        from areal.trainer.ppo.actor import PPOActorController

        return PPOActorController(train_engine=cls, config=config, scheduler=scheduler)


class ArchonPPOCritic(ArchonEngine):
    """PPO Critic implementation using Archon backend."""

    def __init__(self, config):
        from areal.trainer.ppo.critic import PPOCritic

        super().__init__(config)
        self.critic = PPOCritic(config, self)

    @torch.no_grad()
    def compute_values(self, *args, **kwargs) -> torch.Tensor:
        return self.critic.compute_values(*args, **kwargs)

    def ppo_update(self, *args, **kwargs) -> None:
        self.critic.ppo_update(*args, **kwargs)

    @classmethod
    def as_controller(cls, config, scheduler: Scheduler):
        if config._version == "v2":
            from areal.trainer.ppo.critic import PPOCriticControllerV2

            return PPOCriticControllerV2(
                train_engine=cls,
                config=config,
                scheduler=scheduler,
            )

        from areal.trainer.ppo.critic import PPOCriticController

        return PPOCriticController(train_engine=cls, config=config, scheduler=scheduler)


class ArchonLMEngine(ArchonEngine):
    """Archon-based LM Engine for SFT training."""

    def __init__(self, config: TrainEngineConfig):
        from areal.trainer.sft.lm_engine import LMEngine

        super().__init__(config)
        self.lm_engine = LMEngine(self)

    def train_lm(self, data):
        return self.lm_engine.train_lm(data)

    def evaluate_lm(self, data):
        return self.lm_engine.evaluate_lm(data)

    @classmethod
    def as_controller(cls, config: TrainEngineConfig, scheduler: Scheduler):
        if config._version == "v2":
            from areal.trainer.sft.lm_engine import LMControllerV2

            return LMControllerV2(
                train_engine=cls,
                config=config,
                scheduler=scheduler,
            )

        from areal.trainer.sft.lm_engine import LMController

        return LMController(train_engine=cls, config=config, scheduler=scheduler)


class ArchonRWEngine(ArchonEngine):
    """Archon-based RW Engine for reward modeling."""

    def __init__(self, config: TrainEngineConfig):
        from copy import deepcopy

        from areal.trainer.rw.rw_engine import RWEngine

        super().__init__(config)
        self.rw_engine = RWEngine(self)
        if self.config.mb_spec.granularity != 2:
            rw_logger = logging.getLogger("RWEngine")
            rw_logger.warning("mb_spec.granularity must be 2 for reward modeling")
            self.config = deepcopy(self.config)
            self.config.mb_spec.granularity = 2

    def train_rw(self, data):
        return self.rw_engine.train_rw(data)

    def evaluate_rw(self, data):
        return self.rw_engine.evaluate_rw(data)

    @classmethod
    def as_controller(cls, config: TrainEngineConfig, scheduler: Scheduler):
        if config._version == "v2":
            from areal.trainer.rw.rw_engine import RWControllerV2

            return RWControllerV2(train_engine=cls, config=config, scheduler=scheduler)

        from areal.trainer.rw.rw_engine import RWController

        return RWController(train_engine=cls, config=config, scheduler=scheduler)


class ArchonDPOEngine(ArchonEngine):
    """Archon-based DPO Engine for direct preference optimization."""

    def __init__(self, config: DPOEngineConfig):
        from copy import deepcopy

        from areal.trainer.dpo.dpo_engine import DPOEngine

        super().__init__(config)
        self.dpo_engine = DPOEngine(self)
        if self.config.mb_spec.granularity != 2:
            dpo_logger = logging.getLogger("DPOEngine")
            dpo_logger.warning("mb_spec.granularity must be 2 for DPO training")
            self.config = deepcopy(self.config)
            self.config.mb_spec.granularity = 2

    def train_dpo(self, data):
        return self.dpo_engine.train_dpo(data)

    def evaluate_dpo(self, data):
        return self.dpo_engine.evaluate_dpo(data)

    def compute_logp(self, data: list[dict[str, Any]]) -> list[torch.Tensor] | None:
        return self.dpo_engine.compute_logp(data)

    @classmethod
    def as_controller(
        cls,
        config: DPOEngineConfig,
        scheduler: Scheduler,
    ):
        if config._version == "v2":
            from areal.trainer.dpo.dpo_engine import DPOControllerV2

            return DPOControllerV2(train_engine=cls, config=config, scheduler=scheduler)

        from areal.trainer.dpo.dpo_engine import DPOController

        return DPOController(train_engine=cls, config=config, scheduler=scheduler)
