# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import gc
import json
import math
import os
import re
import struct
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from datetime import datetime
from typing import TYPE_CHECKING, Any

import mbridge
import torch
import torch.distributed as dist
from megatron.core import parallel_state as mpu
from megatron.core import tensor_parallel
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import finalize_model_grads
from megatron.core.optimizer import OptimizerConfig as MCoreOptimizerConfig
from megatron.core.optimizer import get_megatron_optimizer
from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
from megatron.core.pipeline_parallel import get_forward_backward_func
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.transformer_block import get_num_layers_to_build
from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
from megatron.core.utils import get_model_config
from torch import nn
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PretrainedConfig

import areal.models.mcore.bailing_moe_bridge  # noqa: F401  # register bridge
import areal.models.mcore.bailing_v3_bridge  # noqa: F401  # register bridge
from areal.api import (
    FinetuneSpec,
    InferenceEngine,
    MegatronParallelStrategy,
    ParallelStrategy,
    ParamSpec,
    SaveLoadMeta,
    TrainEngine,
    WeightUpdateMeta,
    WorkflowLike,
)
from areal.api.cli_args import MicroBatchSpec, PerfTracerConfig, TrainEngineConfig
from areal.api.io_struct import DeviceRuntimeInfo
from areal.api.loss import (
    LossFunction,
    LossNormalizer,
    LossValue,
    is_named_loss_normalizer,
)
from areal.engine.awex.dte.delta_config import DTERuntimeConfig
from areal.engine.awex.memory_trace import trace_memory
from areal.engine.core import (
    aggregate_eval_losses,
    compute_microbatch_loss_weight,
    compute_total_loss_weight,
    normalize_loss,
    reorder_and_pad_outputs,
)
from areal.engine.core.distributed import (
    init_custom_process_group,
    warmup_process_groups,
)
from areal.engine.core.model import (
    SequencePackingMode,
    disable_dropout_in_model,
    is_qwen3_5_model,
    is_valid_vision_model,
    lang_config,
    requires_padded_seq,
    resolve_sequence_packing_mode,
    validate_model_packed_seq_dependencies,
)
from areal.engine.megatron_utils.activation_storage import (
    install_activation_storage_tracking,
    track_activation_storage,
)
from areal.engine.megatron_utils.bailing_v3 import (
    BailingV3MlaWeightPairs,
    is_bailing_v3,
    validate_bailing_v3_weight_update,
)
from areal.engine.megatron_utils.checkpointer import MegatronCheckpointManager
from areal.engine.megatron_utils.deterministic import set_deterministic_algorithms
from areal.engine.megatron_utils.fp8 import FP8BlockwiseTensorHelper
from areal.engine.megatron_utils.gpu_staged_optimizer import (
    GPUStagedAdamWConfig,
    get_megatron_optimizer_with_gpu_staged_adamw,
)
from areal.engine.megatron_utils.loss import (
    compute_global_token_count,
    scale_named_loss_for_native,
)
from areal.engine.megatron_utils.megatron import (
    all_gather_param,
    convert_to_hf,
    get_named_parameters,
    remove_padding,
)
from areal.engine.megatron_utils.megatron_lora import get_vllm_lora_target_modules
from areal.engine.megatron_utils.optimizer_chain import iter_megatron_optimizer_leaves
from areal.engine.megatron_utils.packed_context_parallel import (
    _VLM_FORWARD_KEYS,
    _is_multi_modal_payload_key,
    extract_vision_from_multi_modal,
    packed_context_parallel_forward,
    prepare_microbatches_for_sequence_layout,
    prepare_vision_microbatch,
    reassemble_cp_packed_logprobs,
    split_packed_seqs_for_context_parallel,
)
from areal.engine.megatron_utils.pipeline_parallel import (
    configure_pipeline_layer_splits,
)
from areal.engine.megatron_utils.transport import (
    nonempty_microbatch_target,
    validate_transport_padding,
)
from areal.engine.r3.asserts import r3_error
from areal.engine.r3.config import (
    R3MoEConfig,
    resolve_moe_layer_indices,
    resolve_r3_moe_config,
)
from areal.engine.r3.discovery import (
    NativeRouterReplayRef,
    discover_native_router_replay,
)
from areal.engine.r3.layout import prepare_native_replay_slabs
from areal.engine.r3.orchestration import (
    clear_router_replay_action,
    clear_router_replay_state,
    enqueue_recorded_indices,
    set_router_replay_action,
    set_target_indices,
)
from areal.engine.r3.transport import localize_r3_tensor
from areal.infra.dist_rollout import DistRolloutCoordinator
from areal.infra.platforms import current_platform, is_npu_available
from areal.models.mcore.bailing_v3_bridge import BailingV3Bridge
from areal.models.mcore.hf_load import load_weights_from_hf_with_mbridge_fast
from areal.models.mcore.hf_save import (
    save_critic_value_head,
    save_weights_to_hf_with_mbridge_fast,
)
from areal.models.mcore.mcore_bridge_adapter import MCoreBridgeAdapter
from areal.models.mcore.mcore_bridge_checkpoint import (
    finalize_mcore_bridge_checkpoint,
)
from areal.models.mcore.registry import (
    make_hf_and_mcore_config,
    make_mcore_model,
    unwrap_to_gpt_model,
)
from areal.models.mcore.vision_checkpoint import checkpoint_qwen3_5_vision_blocks
from areal.models.mcore.vocab_parallel_head import (
    ChunkedLMHeadOutput,
    chunked_lm_head_logprobs_entropy,
)
from areal.models.tree_attn.functional import (
    _gather_packed_tree_logprobs,
    gather_packed_tree_logprobs_entropy,
    gather_packed_tree_vocab_stats,
    merge_packed_tree_results,
)
from areal.models.tree_attn.module import (
    build_tree_attn_kwargs,
    patch_bridge_for_tree_training,
)
from areal.models.tree_attn.tree import build_packed_tree_batch
from areal.utils import logging, name_resolve, names, perf_tracer, stats_tracker
from areal.utils.constants import (
    DEFAULT_VECTORIZED_ALIGNMENT_BYTES,
    DIST_GROUP_DEFAULT_TIMEOUT,
)
from areal.utils.data import (
    TRANSPORT_DUMMY_KEY,
    MicroBatchItem,
    MicroBatchList,
    amend_position_ids,
    batched_call,
    broadcast_tensor,
    concat_batch,
    has_multi_modal_tensors,
    pack_tensor_dict,
    split_batch,
    split_padded_tensor_dict_into_mb_list,
    tensor_container_to,
    unpad_logits,
)
from areal.utils.functional import gather_logprobs, gather_logprobs_entropy
from areal.utils.hf_utils import (
    finalize_hf_export,
    hf_module_lock,
    load_hf_config_snapshot,
    load_hf_processor_and_tokenizer,
    load_hf_tokenizer,
)
from areal.utils.lock import DistributedLock
from areal.utils.lr_scheduler import get_num_warmup_steps
from areal.utils.moe_metrics import MoEMetrics
from areal.utils.network import find_free_ports, format_host_for_url, gethostip
from areal.utils.offload import is_tms_enabled, torch_memory_saver
from areal.utils.perf_tracer import trace_perf, trace_scope
from areal.utils.seeding import get_seed
from areal.utils.training_metrics import export_training_metrics, record_training_batch

if TYPE_CHECKING:
    from megatron.bridge.peft.lora import LoRA as MegatronBridgeLoRA

    from areal.api import Scheduler
    from areal.api.cli_args import (
        DPOEngineConfig,
        MOPDTeacherEngineConfig,
        PPOActorConfig,
        PPOCriticConfig,
    )
    from areal.engine.awex.adapters.megatron_adapter import AwexMegatronAdapter
    from areal.engine.megatron_utils.weight_residency import MegatronWeightResidency


# `model.named_modules()` yields LOCAL layer indices on each PP rank, while
# `get_named_parameters` rewrites them to GLOBAL indices via layer_offset. Strip
# the index so the GLU detection set matches across PP ranks. Also strip trailing
# numeric suffixes on `weight`/`bias` so TEGroupedLinear MoE expert weights
# (`weight0`, `weight1`, …, `weight{global_expert_idx}` after expert_offset
# rewriting) collapse to the same canonical form.
_LAYER_IDX_RE = re.compile(r"\.layers\.\d+\.")
_EXPERT_NUM_RE = re.compile(r"\.(weight|bias)\d+$")


def _normalize_glu_param_name(name: str) -> str:
    name = _LAYER_IDX_RE.sub(".layers.", name)
    name = _EXPERT_NUM_RE.sub(r".\1", name)
    return name


def _float16_wrapper_fp32_output(
    enable_chunked_logits: bool,
    model_dtype: torch.dtype,
) -> bool | None:
    if enable_chunked_logits and model_dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        # The AReaL LM Head already produced FP32 logits. Bypass Megatron's
        # output cast so the fused loss can reuse the original GEMM storage.
        return False
    # Omitting the override preserves Float16Module's default FP32 output.
    return None


def _reuse_chunked_logits_storage(
    enable_chunked_logits: bool,
    entropy_requires_grad: bool,
) -> bool:
    # Storage reuse makes entropy non-differentiable, so only enable it when
    # entropy gradients are disabled.
    return enable_chunked_logits and not entropy_requires_grad


def _warn_if_areal_lm_head_entropy_is_nondifferentiable(
    logger: Any,
    *,
    global_rank: int,
    is_critic: bool,
    enable_chunked_logits: bool,
    entropy_requires_grad: bool,
) -> None:
    if (
        global_rank != 0
        or is_critic
        or not enable_chunked_logits
        or entropy_requires_grad
    ):
        return
    logger.warning(
        "AReaL LM Head destructive logits-storage reuse is enabled; entropy is "
        "non-differentiable and will not contribute gradients. Set "
        "megatron.entropy_requires_grad=true to use the differentiable fallback."
    )


def _validate_areal_lm_head_compatibility(
    enable_chunked_logits: bool,
    *,
    enable_tree_training: bool,
    npu_available: bool,
) -> None:
    if not enable_chunked_logits:
        return
    if npu_available:
        raise NotImplementedError("AReaL LM Head does not support NPU training")
    if enable_tree_training:
        raise NotImplementedError("AReaL LM Head does not support tree training")


def _map_chunked_lm_head_output(
    output: ChunkedLMHeadOutput,
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> ChunkedLMHeadOutput:
    return ChunkedLMHeadOutput(*(fn(tensor) for tensor in output))


def _padded_lm_head_labels(
    input_ids: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    """Build next-token labels matching Megatron's padded ``[S, B, H]`` layout."""
    if input_ids.ndim != 1:
        raise ValueError(
            "padded LM Head expects packed 1D input_ids before BSHD reconstruction, "
            f"got shape {tuple(input_ids.shape)}"
        )
    seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    mask = (
        torch.arange(max_seqlen, device=input_ids.device)[None, :] < seq_lens[:, None]
    )
    padded_ids = torch.zeros(
        (seq_lens.numel(), max_seqlen),
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    padded_ids[mask] = input_ids
    return torch.roll(padded_ids, shifts=-1, dims=-1).transpose(0, 1).contiguous()


def _repack_padded_lm_head_output(
    tensor: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
) -> torch.Tensor:
    """Restore flattened padded LM Head values to packed sequence order."""
    seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    batch_size = seq_lens.numel()
    expected_tokens = batch_size * max_seqlen
    if tensor.shape[0] != expected_tokens:
        raise ValueError(
            "padded LM Head output does not match the BSHD token layout: "
            f"got shape {tuple(tensor.shape)}, expected first dimension "
            f"{batch_size} * {max_seqlen} = {expected_tokens}"
        )
    mask = torch.arange(max_seqlen, device=tensor.device)[None, :] < seq_lens[:, None]
    padded = tensor.reshape(max_seqlen, batch_size, *tensor.shape[1:])
    return padded.transpose(0, 1)[mask]


def _mbridge_precision_args(
    enable_chunked_logits: bool,
    enable_fp32_lm_head: bool,
    cross_entropy_loss_fusion: bool,
) -> dict[str, bool]:
    args = {}
    if not enable_chunked_logits and enable_fp32_lm_head:
        args["enable_fp32_lm_head"] = True
    if cross_entropy_loss_fusion:
        args["cross_entropy_loss_fusion"] = True
    return args


class _MegatronModelList(list):
    """List wrapper that exposes module-like helpers for Megatron model chunks."""

    def forward(self, *args, **kwargs) -> Any:
        if len(self) == 1:
            return self[0](*args, **kwargs)
        raise RuntimeError(
            "Direct forward calls are only supported for single-chunk model list."
        )

    def named_parameters(self, *args, **kwargs) -> Iterator[tuple[str, nn.Parameter]]:
        for module in self:
            yield from module.named_parameters(*args, **kwargs)

    def parameters(self, *args, **kwargs) -> Iterator[nn.Parameter]:
        for _, parameter in self.named_parameters(*args, **kwargs):
            yield parameter


class MegatronEngine(TrainEngine):
    # Trainers use this capability flag to release RPC/full-batch GPU payloads
    # before constructing optimizer microbatches.
    stream_microbatches_from_cpu = True
    cpu_staged_rpc_methods = frozenset(
        {
            "compute_logp",
            "compute_values",
            "eval_batch",
            "evaluate_dpo",
            "evaluate_lm",
            "evaluate_rw",
            "forward",
            "forward_batch",
            "ppo_update",
            "train_batch",
            "train_dpo",
            "train_lm",
            "train_rw",
        }
    )

    def __init__(self, config: TrainEngineConfig):
        self.config = config
        self.hf_config: PretrainedConfig
        self.tf_config: TransformerConfig
        self.model: _MegatronModelList | None = None
        self.dtype = getattr(torch, self.config.dtype)
        self.device = None
        self.optimizer_config = config.optimizer
        self.mcore_config = config.megatron
        self.parallel_strategy = None
        self.optimizer = None
        self.lr_scheduler = None
        self.bridge = None
        self.process_group_initialized = False
        self._initialized = False
        self._has_finalized_model_grads = False
        self.rollout_engine: InferenceEngine | None = None
        self.rollout_coordinator: DistRolloutCoordinator | None = None
        self.weight_update_group_initialized: bool = False
        self.weight_update_group_name: str
        self.weight_update_master_addr: str
        self.weight_update_master_port: int
        self._version: int = 0
        self.rank: int | None = None
        self.is_pp_head: bool
        self.world_size: int | None = None
        self.rank_generator: mpu.RankGenerator | None = None
        self.checkpointer: MegatronCheckpointManager | None = None
        self.lr_scheduler: OptimizerParamScheduler | None = None
        self.seed: int = 0
        self.own_global_group: bool = False
        self.is_offload: bool = False
        self._offload_depth: int = 0
        self._weight_residency: MegatronWeightResidency | None = None
        self._awex_adapter: AwexMegatronAdapter | None = None
        self._dte_runtime_config = DTERuntimeConfig.from_env()
        self._warned_unbounded_microbatch = False
        self.enable_tree_training: bool = self.config.enable_tree_training
        _validate_areal_lm_head_compatibility(
            self.mcore_config.enable_chunked_logits,
            enable_tree_training=self.enable_tree_training,
            npu_available=is_npu_available,
        )
        # FP8 configuration
        self.fp8_config = self.mcore_config.fp8_config
        self.enable_fp8: bool = self.fp8_config is not None
        self.fp8_direct_convert: bool = (
            self.fp8_config.direct_convert if self.enable_fp8 else False
        )
        self.quantization_config: dict[str, int | str | list[str]] | None = None
        self.bridge_cls: str = getattr(self.mcore_config, "bridge_type", "mbridge")
        self.bridge_lora: MegatronBridgeLoRA | None = None
        self.is_vision_model: bool = False
        self.sequence_packing_mode: SequencePackingMode | None = None
        self.use_model_packed_seq: bool = False
        self.processor = None
        self._r3_enabled: bool = self.mcore_config.enable_router_replay
        self._r3_router_groups: dict[int, list[NativeRouterReplayRef]] = {}
        self._r3_local_moe_indices: dict[int, list[int]] = {}
        self._r3_moe_config: R3MoEConfig | None = None
        self._r3_num_moe_experts: int | None = None
        self._r3_pending_routed_experts: torch.Tensor | None = None
        self._r3_pending_valid: torch.Tensor | None = None

        if self._r3_enabled and self.mcore_config.enable_mtp:
            raise ValueError("R3 router replay does not support MTP layers.")
        if self._r3_enabled and self.mcore_config.moe_router_fusion:
            raise ValueError(
                "megatron.enable_router_replay=True is incompatible with "
                "megatron.moe_router_fusion=True. Disable moe_router_fusion to "
                "use Megatron-Core native RouterReplay."
            )

    def create_process_group(self, parallel_strategy: ParallelStrategy | None = None):
        if parallel_strategy is None:
            parallel_strategy = ParallelStrategy()
        self.parallel_strategy = self._make_parallel_strategy(parallel_strategy)
        backend = current_platform.communication_backend
        if not dist.is_initialized():
            # NOTE: device_id **SHOULD NOT** be passed into init_process_group,
            # otherwise initializing the NCCL weight update group will be wrong!
            dist.init_process_group(
                backend=backend,
                timeout=DIST_GROUP_DEFAULT_TIMEOUT,
            )
            # Initialize Megatron parallel states
            # NOTE: we assume all MegatronEngine has the same parallel strategy.
            vpp_size = self.parallel_strategy.virtual_pipeline_parallel_size
            mpu.initialize_model_parallel(
                tensor_model_parallel_size=self.parallel_strategy.tensor_parallel_size,
                pipeline_model_parallel_size=self.parallel_strategy.pipeline_parallel_size,
                virtual_pipeline_model_parallel_size=vpp_size if vpp_size > 1 else None,
                use_sharp=False,
                order="tp-cp-ep-dp-pp",
                context_parallel_size=self.parallel_strategy.context_parallel_size,
                expert_model_parallel_size=self.parallel_strategy.expert_parallel_size,
                expert_tensor_parallel_size=self.parallel_strategy.expert_tensor_parallel_size,
                distributed_timeout_minutes=int(
                    DIST_GROUP_DEFAULT_TIMEOUT.seconds / 60
                ),
            )
            # Set megatron model parallel seed
            tensor_parallel.model_parallel_cuda_manual_seed(self.seed)
            self.own_global_group = True
        self.logger = logging.getLogger(f"[MegatronEngine Rank {dist.get_rank()}]")
        self._context_and_model_parallel_group = None
        self._cpu_model_parallel_group = None
        self._init_context_and_model_parallel_group()
        # This is needed for barrier synchronization when models are moved to CPU
        self._cpu_group = dist.new_group(
            timeout=DIST_GROUP_DEFAULT_TIMEOUT, backend="gloo"
        )
        self.process_group_initialized = True

        # Eagerly initialize HCCL/NCCL communicators for the subgroups so
        # that lazy init doesn't race with colocated engines (issue #1099).
        warmup_process_groups(
            self._context_and_model_parallel_group,
            mpu.get_data_parallel_group(),
        )

    def _apply_megatron_bridge_lora(self) -> None:
        from megatron.bridge.peft.lora import LoRA as MegatronBridgeLoRA

        from areal.engine.megatron_utils.megatron_lora import (
            apply_megatron_bridge_lora_patch,
        )

        apply_megatron_bridge_lora_patch()
        assert self.model is not None, "Model must be initialized before applying LoRA."
        assert self.bridge_cls == "megatron-bridge"

        target_modules = list(self.config.target_modules or [])
        if not target_modules or "all-linear" in target_modules:
            # Expand all-linear to explicit Megatron-Bridge linear module targets.
            target_modules = [
                "linear_qkv",
                "linear_proj",
                "linear_fc1",
                "linear_fc2",
            ]
        self.bridge_lora = MegatronBridgeLoRA(
            target_modules=target_modules,
            dim=self.config.lora_rank,
            alpha=self.config.lora_alpha,
            dropout=0.0,
        )
        self.model = _MegatronModelList(self.bridge_lora(self.model, training=True))
        self.bridge_lora.set_params_to_save(self.model)

        total_params = sum(param.numel() for param in self.model.parameters())
        trainable_params = sum(
            param.numel() for param in self.model.parameters() if param.requires_grad
        )
        self.logger.info(
            "Applied Megatron Bridge LoRA: target_modules=%s, rank=%s, alpha=%s, trainable=%s/%s (%.4f%%)",
            target_modules,
            self.config.lora_rank,
            self.config.lora_alpha,
            trainable_params,
            total_params,
            100.0 * trainable_params / max(total_params, 1),
        )

    def initialize(self, addr: str | None, ft_spec: FinetuneSpec, *args, **kwargs):
        self._packed_sft_files = tuple(ft_spec.packed_sft_files)
        self._supervised_lm_head = ft_spec.supervised_lm_head
        self._plan_vision = None
        try:
            self.seed = get_seed()
        except ValueError:
            self.logger.warning("Seed not set, using default seed 42.")
            self.seed = 42

        assert addr is None, "FSDPEngine does not support remote initialization."

        self._normalize_adam_bf16_config()

        if is_tms_enabled():
            torch_memory_saver.hook_mode = "preload"

        device_index = current_platform.local_device_index(
            int(os.environ["LOCAL_RANK"])
        )
        current_platform.set_device(device_index)
        current_platform.set_numa_affinity(device_index)
        self.device = torch.device(device_index)
        self.rank = int(os.environ["RANK"])
        self.world_size = int(os.environ["WORLD_SIZE"])
        self.is_pp_head = (
            mpu.get_data_parallel_rank(with_context_parallel=True) == 0
            and mpu.get_tensor_model_parallel_rank() == 0
        )
        self.weight_update_group_name = (
            f"update_weight_group_{mpu.get_pipeline_model_parallel_rank()}"
        )
        self.engine_lock = DistributedLock("train_engine_lock")

        if self.config.use_lora and self.bridge_cls != "megatron-bridge":
            raise NotImplementedError(
                "MegatronEngine LoRA POC currently only supports bridge_type='megatron-bridge'. "
                "mbridge does not support LoRA in this path."
            )

        self.tokenizer = load_hf_tokenizer(self.config.path)

        with patch_bridge_for_tree_training(
            self.enable_tree_training and self.bridge_cls == "mbridge"
        ):
            self.bridge = self._build_hf_mcore_bridge()

            self.hf_config, self.tf_config = make_hf_and_mcore_config(
                self.config.path,
                dtype=self.dtype,
                bridge=self.bridge,
                bridge_type=self.bridge_cls,
            )
            self.tf_config = configure_pipeline_layer_splits(
                self.parallel_strategy, self.hf_config, self.tf_config
            )

            # deterministic_mode must be engaged before the model is built:
            # TP linear layers and TE modules copy config flags at __init__,
            # so the post-build call below only reaches runtime consumers
            # such as loss fusions.
            if self.mcore_config.use_deterministic_algorithms:
                set_deterministic_algorithms(self.tf_config, prebuild=True)

            self.is_vision_model = is_valid_vision_model(self.hf_config.model_type)
            self.sequence_packing_mode = resolve_sequence_packing_mode(
                self.hf_config.model_type, self.bridge_cls
            )
            self.use_model_packed_seq = (
                self.sequence_packing_mode == SequencePackingMode.MODEL_THD
            )
            if ft_spec.expert_placement_csv is not None or self._supervised_lm_head:
                if (
                    not self._packed_sft_files
                    or self.bridge_cls != "mbridge"
                    or self.hf_config.model_type != "bailing_moe_v3_vl"
                    or not self.use_model_packed_seq
                    or self.config.is_critic
                    or self.enable_tree_training
                    or self.mcore_config.enable_mtp
                    or self.mcore_config.enable_mtp_training
                ):
                    raise ValueError(
                        "expert_placement and supervised_lm_head require packed Ling "
                        "mbridge SFT without MTP or tree training"
                    )
            if ft_spec.expert_placement_csv is not None:
                if not self.tf_config.moe_grouped_gemm:
                    raise ValueError("expert_placement requires grouped experts")
                from areal.models.mcore.ling_placement import ExpertPlacement

                self.bridge.expert_placement = ExpertPlacement.from_csv(
                    ft_spec.expert_placement_csv,
                    layers=self.tf_config.num_layers,
                    first_moe=getattr(
                        self.bridge.hf_config, "first_k_dense_replace", 0
                    ),
                    experts=self.tf_config.num_moe_experts,
                    ep=self.parallel_strategy.expert_parallel_size,
                )
                self.logger.info("Using static expert placement for packed Ling SFT")
            if self._supervised_lm_head:
                if (
                    getattr(self.config, "use_score_centering", False)
                    or self.mcore_config.lm_head_loss_chunk_size
                    or (
                        self.parallel_strategy.tensor_parallel_size > 1
                        and not self.tf_config.sequence_parallel
                    )
                ):
                    raise ValueError(
                        "supervised_lm_head requires Ling mbridge packed SFT, SP for TP>1, "
                        "no MTP, tree, score centering or chunked LM Head loss"
                    )
                self.logger.info("Projecting only supervised rows for packed Ling SFT")
            validate_model_packed_seq_dependencies(
                self.hf_config.model_type,
                self.bridge_cls,
                self.parallel_strategy.context_parallel_size,
            )
            # ``PADDED`` is the input-routing fallback for every VLM without a
            # model-owned THD contract. ``use_padded_seq`` is narrower: it
            # enables Qwen3.5/GDN-specific dense-mask and LM-head semantics.
            self.use_padded_seq = requires_padded_seq(
                self.hf_config.model_type, self.bridge_cls
            )
            if (
                self._r3_enabled
                and self.bridge_cls == "mcore-bridge"
                and not self._supports_r3_qwen4_exp_replay()
            ):
                raise ValueError(
                    "R3 with mcore-bridge requires the Qwen4Exp all-MoE "
                    "WRAPPER_THD path with zigzag CP and native routing replay."
                )
            if self.is_vision_model:
                if (
                    self.parallel_strategy.context_parallel_size > 1
                    and self.sequence_packing_mode == SequencePackingMode.PADDED
                ):
                    raise NotImplementedError(
                        "Context parallel (CP > 1) requires a VLM with a "
                        "model-owned or wrapper-owned THD contract. "
                        f"Got context_parallel_size={self.parallel_strategy.context_parallel_size} "
                        f"for model_type={self.hf_config.model_type} and "
                        f"bridge_type={self.bridge_cls}."
                    )
                self.processor, self.tokenizer = load_hf_processor_and_tokenizer(
                    self.config.path
                )
                self.logger.info(
                    f"VLM model detected (type={self.hf_config.model_type}). "
                    f"Loaded processor and tokenizer."
                )

            if self.use_padded_seq and self.parallel_strategy.context_parallel_size > 1:
                raise NotImplementedError(
                    f"Context parallel (CP > 1) is not supported for "
                    f"model_type={self.hf_config.model_type!r}, which requires the "
                    "padded BSHD forward (it operates on [B, S] tensors while the "
                    "CP path packs sequences). "
                    f"Got context_parallel_size={self.parallel_strategy.context_parallel_size}."
                )

            self.quantization_config = getattr(
                self.hf_config, "quantization_config", None
            )

            self._check_and_apply_fp8_config()
            self._validate_fp8_consistency()

            # Warn once if bridge-delegated weight sync was requested but a
            # fallback condition forces the registry conversion path (the
            # dispatch in _update_weights_from_distributed silently falls back).
            if self.mcore_config.use_bridge_for_update_weights:
                fallback_reasons = []
                if self.bridge_cls not in ("megatron-bridge", "mcore-bridge"):
                    fallback_reasons.append(f"bridge_type={self.bridge_cls!r}")
                if self.quantization_config:
                    fallback_reasons.append("FP8/quantized training")
                if self.config.use_lora:
                    fallback_reasons.append("LoRA enabled")
                if fallback_reasons:
                    self.logger.warning(
                        "use_bridge_for_update_weights=True, but live weight sync "
                        "will use the registry conversion path instead because: "
                        f"{', '.join(fallback_reasons)}."
                    )

            with self.device:
                models = make_mcore_model(
                    hf_config=self.hf_config,
                    tf_config=self.tf_config,
                    mcore_config=self.mcore_config,
                    bridge=self.bridge,
                    bridge_type=self.bridge_cls,
                    is_critic=self.config.is_critic,
                    use_lora=self.config.use_lora,
                )
                if self.config.gradient_checkpointing:
                    vision_blocks = checkpoint_qwen3_5_vision_blocks(models)
                    if vision_blocks:
                        self.logger.info(
                            "Enabled activation checkpointing for %d Qwen3.5 vision blocks",
                            vision_blocks,
                        )

        self.model = _MegatronModelList(models)
        if self.enable_fp8 and self.fp8_config.only_routed_experts_fp8:
            routed_linears = 0
            high_precision_linears = 0
            for model in models:
                for name, module in model.named_modules():
                    if not hasattr(module, "te_quant_params"):
                        continue
                    params = module.te_quant_params
                    routed = ".mlp.experts." in name and name.endswith(
                        (".linear_fc1", ".linear_fc2")
                    )
                    if (
                        params is None
                        or params.training_recipe.override_quantized_autocast == routed
                    ):
                        raise RuntimeError(f"Unexpected routed FP8 recipe for {name}")
                    if routed:
                        routed_linears += 1
                    else:
                        high_precision_linears += 1
            self.logger.info(
                "Verified TransformerEngine recipes on %d routed FP8 and %d high-precision linears",
                routed_linears,
                high_precision_linears,
            )
        _warn_if_areal_lm_head_entropy_is_nondifferentiable(
            self.logger,
            global_rank=self.rank,
            is_critic=self.config.is_critic,
            enable_chunked_logits=self.mcore_config.enable_chunked_logits,
            entropy_requires_grad=self.mcore_config.entropy_requires_grad,
        )

        if self.config.use_lora:
            self._apply_megatron_bridge_lora()

        with self.device:
            self._load_model_from_hf(self.config.path)

        # NOTE: Clear high_precision_init_val for FP8 parameters.
        #
        # Background: When using distributed optimizer, Megatron uses
        # high_precision_init_val to initialize optimizer's main parameters.
        # TransformerEngine (TE) provides this via get_high_precision_init_val().
        #
        # Problem with publicly available HF FP8 models:
        # - Megatron sets preserve_high_precision_init_val=True when loading FP8 models
        # - This causes TE (transformer_engine/pytorch/module/base.py) to use the
        #   init_method's random initialization as high_precision_init_val
        # - But for pre-trained HF models, we load actual weights AFTER initialization,
        #   so high_precision_init_val still holds the random init values, not the
        #   loaded weights
        #
        # Solution: Clear high_precision_init_val here after loading HF weights.
        # The optimizer will then use the actual FP8 weights (upcast to high precision)
        # instead of stale random initialization values.
        for model in self.model:
            for _, param in model.named_parameters():
                if hasattr(param, "get_high_precision_init_val"):
                    param.clear_high_precision_init_val()
                    delattr(param, "get_high_precision_init_val")
                    delattr(param, "clear_high_precision_init_val")

        assert self.model, "Megatron models failed to initialize."

        self._glu_fc1_names: set[str] = self._build_glu_fc1_names()

        modules = [m.module if isinstance(m, DDP) else m for m in self.model]
        total_params = sum(
            param.numel() for module in modules for param in module.parameters()
        )
        self.logger.info(
            f"Model parameter count: {total_params / 1e6:.2f}M, pp_stage={mpu.get_pipeline_model_parallel_rank()}, vpp_chunks={len(self.model)}"
        )

        if self.config.disable_dropout:
            for model in self.model:
                disable_dropout_in_model(model)

        primary_model = self.model[0]
        model_config = get_model_config(primary_model)
        self._ling_kda_pending = bool(
            self._packed_sft_files
            and self.bridge_cls == "mbridge"
            and self.hf_config.model_type == "bailing_moe_v3_vl"
        )
        self._ling_flat_rope = (
            self._ling_kda_pending and os.environ.get("AREAL_LING_PACKED_ROPE") == "1"
        )
        # Only native, non-overlapped DDP guarantees a zero main_grad for
        # unused vision replicas and no per-image parameter collectives.
        if (
            self._packed_sft_files
            and self.bridge_cls == "mbridge"
            and self.hf_config.model_type == "bailing_moe_v3_vl"
            and isinstance(primary_model, DDP)
            and not self.mcore_config.ddp.overlap_grad_reduce
            and not self.mcore_config.ddp.overlap_param_gather
            and not self.mcore_config.overlap_param_gather_with_optimizer_step
            and mpu.is_pipeline_first_stage()
        ):
            from areal.dataset.packed_sft import packed_sft_has_images

            # A text-only run should never pay for TP vision gradient sync.
            if packed_sft_has_images(self._packed_sft_files):
                model = unwrap_to_gpt_model(primary_model)
                self._plan_vision = model.enable_packed_vision()
                if self._plan_vision is not None:
                    self.logger.info(
                        "Sharding packed Ling images across TP=%d and CP=%d",
                        model_config.tensor_model_parallel_size,
                        model_config.context_parallel_size,
                    )

        # NOTE: It is recommended to set this option to True for RL training on MoE models for stability.
        if self.mcore_config.use_deterministic_algorithms:
            set_deterministic_algorithms(model_config)

        # Set a stable vp_stage on every local model chunk. R3 discovery and
        # runtime counters both key off this value, including non-DDP VPP chunks.
        for i, model_chunk in enumerate(self.model):
            unwrapped = (
                model_chunk.module if hasattr(model_chunk, "module") else model_chunk
            )
            vp_stage = getattr(model_chunk, "vp_stage", None)
            if vp_stage is None:
                vp_stage = getattr(unwrapped, "vp_stage", None)
            if vp_stage is None:
                vp_stage = getattr(
                    model_chunk, "virtual_pipeline_model_parallel_rank", None
                )
            if vp_stage is None:
                vp_stage = getattr(
                    unwrapped, "virtual_pipeline_model_parallel_rank", None
                )
            if vp_stage is None:
                vp_stage = i if len(self.model) > 1 else 0
            vp_stage = int(vp_stage or 0)
            self.logger.info(f"Setting vp_stage {vp_stage} for model chunk {i}.")
            setattr(model_chunk, "vp_stage", vp_stage)
            if hasattr(model_chunk, "module"):
                setattr(model_chunk.module, "vp_stage", vp_stage)

        self._initialize_r3_router_replay()

        if self.mcore_config.ddp.overlap_grad_reduce and isinstance(primary_model, DDP):
            model_config.no_sync_func = [
                model_chunk.no_sync for model_chunk in self.model
            ]
            if len(self.model) == 1:
                model_config.no_sync_func = model_config.no_sync_func[0]

        if (
            self.mcore_config.ddp.overlap_param_gather
            and self.mcore_config.ddp.align_param_gather
        ):
            model_config.param_sync_func = [
                model_chunk.start_param_sync for model_chunk in self.model
            ]
            if len(self.model) == 1:
                model_config.param_sync_func = model_config.param_sync_func[0]
        model_config.finalize_model_grads_func = self._finalize_model_grads
        self._mark_duplicated_params()
        self._create_optimizer(ft_spec)
        self._set_optimizer_grad_scale_func()

        from megatron.core.transformer.moe.router import TopKRouter

        self._moe_metrics = MoEMetrics()
        for part in self.model:
            routers = [
                (str(module.layer_number - 1), module)
                for module in part.modules()
                if isinstance(module, TopKRouter) and not module.is_mtp_layer
            ]
            self._moe_metrics.attach(part, routers, lambda output: output[1].sum(dim=0))
        self._initialized = True

    def _finalize_model_grads(self, *args: Any, **kwargs: Any) -> None:
        if not self._has_finalized_model_grads:
            # With non-overlapped reduction, the first gradient collective runs
            # after the whole batch. Variable-length microbatches may have filled
            # the allocator cache by then. NCCL allocates outside that cache and
            # cannot reclaim it on OOM, even when most reserved memory is unused.
            self.get_device_stats().log(
                "before first gradient synchronization", rank=None
            )
            current_platform.empty_cache()
            self.get_device_stats().log(
                "after reclaiming gradient sync cache", rank=None
            )
        finalize_model_grads(*args, **kwargs)
        self._has_finalized_model_grads = True

    def _set_optimizer_grad_scale_func(self) -> None:
        """Use one optimizer loss scale for the main and auxiliary losses.

        MCore seeds MTP and MoE auxiliary-loss gradients separately from the
        main backward graph. Wiring the optimizer hook here ensures FP16
        unscaling does not shrink those auxiliary gradients by the loss scale.
        """
        if self.optimizer is None:
            return

        grad_scale_func = self.optimizer.scale_loss
        configured: set[int] = set()
        for model_chunk in self.model:
            model_config = get_model_config(model_chunk)
            if id(model_config) in configured:
                continue
            model_config.grad_scale_func = grad_scale_func
            configured.add(id(model_config))

    def _build_glu_fc1_names(self) -> set[str]:
        """Detect which `linear_fc1` parameters belong to GLU MLPs.

        Compares weight shapes: if ``fc1.weight.shape[0] == 2 * fc2.weight.shape[1]``
        at the TP-local level, the MLP is gated and fc1 needs stride-2 de-interleave
        at TP>1. Shape-based detection is model-agnostic and doesn't rely on config
        flags. Names are stored with layer indices and per-expert numeric suffixes
        stripped so they match across PP ranks (`model.named_modules()` yields LOCAL
        indices while `get_named_parameters` rewrites to GLOBAL via `layer_offset`)
        and across TEGroupedLinear MoE expert weights (`weight0`, `weight1`, ...).
        """
        glu_fc1_names: set[str] = set()
        for model in self.model:
            for mod_name, module in model.named_modules():
                fc1 = getattr(module, "linear_fc1", None)
                fc2 = getattr(module, "linear_fc2", None)
                if fc1 is None or fc2 is None:
                    continue
                # Pick a representative weight: standard linear has `.weight`;
                # TEGroupedLinear has `weight0` per local expert (all experts
                # share the same shape).
                fc1_w = getattr(fc1, "weight", None)
                if fc1_w is None:
                    fc1_w = getattr(fc1, "weight0", None)
                fc2_w = getattr(fc2, "weight", None)
                if fc2_w is None:
                    fc2_w = getattr(fc2, "weight0", None)
                if fc1_w is None or fc2_w is None:
                    continue
                fc1_out = fc1_w.shape[0]
                fc2_in = fc2_w.shape[1] if fc2_w.dim() >= 2 else fc2_w.shape[0]
                if fc1_out != 2 * fc2_in:
                    continue
                # Iterate fc1's direct parameters (recurse=False) and pick
                # `weight`/`bias` plus their grouped-MoE numbered variants.
                for p_name, _ in fc1.named_parameters(recurse=False):
                    base = p_name.rstrip("0123456789")
                    if base not in ("weight", "bias"):
                        continue
                    full_name = (
                        f"{mod_name}.linear_fc1.{p_name}"
                        if mod_name
                        else f"linear_fc1.{p_name}"
                    )
                    glu_fc1_names.add(_normalize_glu_param_name(full_name))
        return glu_fc1_names

    def _build_hf_mcore_bridge(self):
        if self.bridge_cls == "mbridge":
            hf_config = PretrainedConfig.from_pretrained(
                self.config.path, trust_remote_code=True
            )
            architectures = getattr(hf_config, "architectures", None) or []
            is_ling_vl = "BailingMoeV3VLForConditionalGeneration" in architectures
            freeze_vision = getattr(self.mcore_config, "freeze_vision_model", None)
            freeze_projection = getattr(
                self.mcore_config, "freeze_vision_projection", None
            )
            if not is_ling_vl and (
                freeze_vision is not None or freeze_projection is not None
            ):
                raise ValueError("Vision freezing with mbridge requires Ling VL")
            if is_ling_vl:
                from transformers import AutoConfig

                from areal.models.mcore.ling_vl_bridge import LingVLBridge

                with hf_module_lock():
                    vl_config = AutoConfig.from_pretrained(
                        self.config.path, trust_remote_code=True
                    )
                self.bridge = LingVLBridge(
                    vl_config,
                    freeze_vision_model=bool(freeze_vision),
                    freeze_vision_projection=bool(freeze_projection),
                    packed_sft=bool(self._packed_sft_files),
                )
            elif "BailingMoeV3ForCausalLM" in architectures:
                if self.mcore_config.enable_mtp:
                    raise ValueError(
                        "BailingMoeV3 mbridge does not support enable_mtp; "
                        "the first open-source implementation intentionally "
                        "drops the MTP head."
                    )
                if (self.mcore_config.virtual_pipeline_parallel_size or 1) > 1:
                    raise ValueError(
                        "BailingMoeV3 does not support virtual pipeline "
                        "parallelism; set virtual_pipeline_parallel_size=1."
                    )
                # BailingMoeV3 flash checkpoints keep model_type="bailing_hybrid",
                # which overlaps the v2.5 bridge registration. Dispatch by
                # architecture so KDA + gated-MLA weights use the v3 bridge.
                self.bridge = BailingV3Bridge(hf_config)
            else:
                with hf_module_lock():
                    self.bridge = mbridge.AutoBridge.from_pretrained(
                        self.config.path, trust_remote_code=True
                    )
            self.bridge.dtype = self.dtype
            if self.mcore_config.disable_parameter_transpose_cache:
                self.bridge.set_extra_args(disable_parameter_transpose_cache=True)
            if self.config.gradient_checkpointing:
                self.bridge.set_extra_args(
                    recompute_granularity=self.mcore_config.recompute_granularity,
                    recompute_method=self.mcore_config.recompute_method,
                    recompute_num_layers=self.mcore_config.recompute_num_layers,
                    distribute_saved_activations=self.mcore_config.distribute_saved_activations,
                    recompute_modules=self.mcore_config.recompute_modules,
                )

            # Set MoE configuration overrides (aux-loss-free balancing, z-loss).
            # mbridge extra_args override per-model bridge kwargs, so fields
            # whose cli default may disagree with a bridge's deliberate
            # default are forwarded only when explicitly configured
            # (None = keep the bridge default).
            moe_extra_args: dict = {
                "moe_token_dispatcher_type": self.mcore_config.moe_token_dispatcher_type,
                "moe_permute_fusion": self.mcore_config.moe_permute_fusion,
                "moe_router_fusion": self.mcore_config.moe_router_fusion,
            }
            if self._r3_enabled:
                moe_extra_args["moe_enable_routing_replay"] = True
            if self.mcore_config.moe_shared_expert_overlap is not None:
                moe_extra_args["moe_shared_expert_overlap"] = (
                    self.mcore_config.moe_shared_expert_overlap
                )
            if self.mcore_config.moe_router_bias_update_rate is not None:
                moe_extra_args["moe_router_bias_update_rate"] = (
                    self.mcore_config.moe_router_bias_update_rate
                )
            if self.mcore_config.moe_router_dtype is not None:
                moe_extra_args["moe_router_dtype"] = self.mcore_config.moe_router_dtype
            if self.mcore_config.moe_z_loss_coeff is not None:
                moe_extra_args["moe_z_loss_coeff"] = self.mcore_config.moe_z_loss_coeff
            if self.mcore_config.moe_enable_deepep:
                moe_extra_args["moe_enable_deepep"] = True
            # Filter out args not accepted by the target TransformerConfig class.
            accepted = {
                f.name for f in dataclasses.fields(self.bridge.TransformerConfigClass)
            }
            moe_extra_args = {k: v for k, v in moe_extra_args.items() if k in accepted}
            self.bridge.set_extra_args(**moe_extra_args)

            # AReaL handles FP32 output itself when its LM Head is enabled.
            # Otherwise, preserve mbridge's native FP32 LM Head option.
            precision_args = _mbridge_precision_args(
                self.mcore_config.enable_chunked_logits,
                self.mcore_config.enable_fp32_lm_head,
                self.mcore_config.cross_entropy_loss_fusion,
            )
            if precision_args:
                skipped_precision_args = [
                    k for k in precision_args if k not in accepted
                ]
                precision_args = {
                    k: v for k, v in precision_args.items() if k in accepted
                }
                if skipped_precision_args:
                    self.logger.warning(
                        "Some precision/loss args are not supported by this model "
                        f"config ({self.bridge.TransformerConfigClass.__name__}); "
                        f"skipping: {skipped_precision_args}"
                    )
                if precision_args:
                    self.bridge.set_extra_args(**precision_args)

            self.logger.info(
                "Using mbridge to create models and hf model save/load in MegatronEngine."
            )

        elif self.bridge_cls == "megatron-bridge":
            from megatron.bridge import AutoBridge as MegatronBridgeAutoBridge

            if self.enable_tree_training:
                raise NotImplementedError(
                    "Tree training is not supported with bridge_type='megatron-bridge'."
                )
            with hf_module_lock():
                self.bridge = MegatronBridgeAutoBridge.from_hf_pretrained(
                    self.config.path,
                    trust_remote_code=True,
                    dtype=self.config.dtype,
                )
            self.logger.info(
                "Using megatron-bridge to create models and hf model save/load in MegatronEngine."
            )

        elif self.bridge_cls == "mcore-bridge":
            if self.mcore_config.enable_mtp_training:
                raise NotImplementedError(
                    "The pinned mcore-bridge does not support MCore 0.19 MTP "
                    "supervision; set enable_mtp_training=False."
                )
            if self.enable_tree_training:
                raise NotImplementedError(
                    "Tree training is not supported with bridge_type='mcore-bridge'."
                )
            transformer_config_overrides = {
                "moe_token_dispatcher_type": self.mcore_config.moe_token_dispatcher_type,
                "moe_permute_fusion": self.mcore_config.moe_permute_fusion,
                "moe_router_fusion": self.mcore_config.moe_router_fusion,
                "cross_entropy_loss_fusion": self.mcore_config.cross_entropy_loss_fusion,
            }
            if self._r3_enabled:
                transformer_config_overrides["moe_enable_routing_replay"] = True
            for name in (
                "moe_shared_expert_overlap",
                "moe_router_bias_update_rate",
                "moe_router_dtype",
                "moe_z_loss_coeff",
            ):
                value = getattr(self.mcore_config, name)
                if value is not None:
                    transformer_config_overrides[name] = value
            if self.mcore_config.moe_enable_deepep:
                transformer_config_overrides["moe_enable_deepep"] = True
            self.bridge = MCoreBridgeAdapter(
                self.config.path,
                dtype=self.dtype,
                tensor_model_parallel_size=self.parallel_strategy.tensor_parallel_size,
                pipeline_model_parallel_size=self.parallel_strategy.pipeline_parallel_size,
                context_parallel_size=self.parallel_strategy.context_parallel_size,
                expert_model_parallel_size=self.parallel_strategy.expert_parallel_size,
                expert_tensor_parallel_size=self.parallel_strategy.expert_tensor_parallel_size,
                virtual_pipeline_model_parallel_size=self.parallel_strategy.virtual_pipeline_parallel_size,
                gradient_checkpointing=self.config.gradient_checkpointing,
                recompute_granularity=self.mcore_config.recompute_granularity,
                recompute_method=self.mcore_config.recompute_method,
                recompute_num_layers=self.mcore_config.recompute_num_layers,
                distribute_saved_activations=self.mcore_config.distribute_saved_activations,
                recompute_modules=self.mcore_config.recompute_modules,
                language_model_only=self.mcore_config.language_model_only,
                transformer_config_overrides=transformer_config_overrides,
                freeze_ple_table=self.mcore_config.freeze_ple_table,
            )
            self.logger.info(
                "Using ModelScope mcore-bridge to create models and HF weight IO in MegatronEngine."
            )

        else:
            self.logger.info(
                "Not using bridge to create models and hf model save/load in MegatronEngine."
            )
            self.bridge = None
        return self.bridge

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def data_parallel_rank(self) -> int:
        assert self.process_group_initialized
        return mpu.get_data_parallel_rank()

    @property
    def data_parallel_world_size(self) -> int:
        assert self.process_group_initialized
        return mpu.get_data_parallel_world_size()

    @property
    def data_parallel_group(self) -> dist.ProcessGroup:
        assert self.process_group_initialized
        return mpu.get_data_parallel_group()

    def current_data_parallel_head(self) -> int:
        """Get the rank of the head of the current data parallel group."""
        assert self.process_group_initialized
        ranks = dist.get_process_group_ranks(self.context_and_model_parallel_group)
        return ranks[0]

    def is_data_parallel_head(self) -> bool:
        assert self.process_group_initialized
        ranks = dist.get_process_group_ranks(self.context_and_model_parallel_group)
        return ranks[0] == self.rank

    @property
    def pipeline_parallel_rank(self) -> int:
        assert self.process_group_initialized
        return mpu.get_pipeline_model_parallel_rank()

    def is_pipeline_parallel_head(self) -> bool:
        assert self.process_group_initialized
        return self.is_pp_head

    @property
    def context_and_model_parallel_group(self) -> dist.ProcessGroup:
        assert self.process_group_initialized
        return self._context_and_model_parallel_group

    @property
    def cpu_model_parallel_group(self) -> dist.ProcessGroup:
        assert self.process_group_initialized
        return self._cpu_model_parallel_group

    @property
    def cpu_group(self) -> dist.ProcessGroup:
        assert self.process_group_initialized
        return self._cpu_group

    def destroy(self):
        if hasattr(self, "_moe_metrics"):
            self._moe_metrics.close()
        self._initialized = False
        self.process_group_initialized = False
        # Drain any pending async checkpoint saves before tearing down process
        # groups; the background save workers issue collectives during finalize.
        if getattr(self, "checkpointer", None) is not None:
            self.checkpointer.close()
        if hasattr(self, "optimizer"):
            del self.optimizer
        if hasattr(self, "model"):
            self.model = None
        gc.collect()
        current_platform.empty_cache()
        gc.collect()
        # NOTE: if `own_global_group` is true, we assume that
        # no communications are needed after `destroy`, so we
        # directly destroy all groups. Otherwise, process group
        # handles still exist and we expect another engine to
        # clean up these groups.
        if dist.is_initialized() and self.own_global_group:
            # Pre-destroy synchronization on a CPU (gloo) group so that all
            # ranks leave the NCCL collective phase together. Without this
            # barrier, rank-0 (which owns the TCPStore server) may exit
            # before peers finish their final NCCL abort, causing
            # HeartbeatMonitor background threads on other ranks to observe
            # "recvValue failed" on the already-closed store.
            if getattr(self, "_cpu_group", None) is not None:
                try:
                    dist.barrier(group=self._cpu_group)
                except Exception as e:  # pragma: no cover - best-effort
                    self.logger.warning(
                        f"pre-destroy CPU barrier failed (ignored): {e}"
                    )
            mpu.destroy_model_parallel()
            dist.destroy_process_group()
            self.own_global_group = False

    def train(self, mode: bool = True):
        assert self.model is not None
        for model in self.model:
            model.train(mode=mode)
        return self

    def connect_engine(self, engine: InferenceEngine, meta: WeightUpdateMeta):
        if self.bridge_cls == "mcore-bridge":
            if meta.type == "awex":
                if self.hf_config.architectures != ["Qwen4ExpForConditionalGeneration"]:
                    raise NotImplementedError(
                        "mcore-bridge AWEX requires the explicit Qwen4Exp adapter."
                    )
                from areal.models.mcore.qwen4_exp_awex_binding import (
                    actor_frozen_binder,
                )

                actor_frozen_binder(self)
            if (
                meta.type == "xccl"
                and not self.mcore_config.use_bridge_for_update_weights
            ):
                raise ValueError(
                    "mcore-bridge with weight_update_mode='xccl' requires "
                    "megatron.use_bridge_for_update_weights=True."
                )
        if self.rollout_engine is not None and self.rollout_engine != engine:
            self.logger.warning(
                f"Connected rollout engine changed from {self.rollout_engine} to {engine}."
            )
        self.rollout_engine = engine
        self.rollout_coordinator = DistRolloutCoordinator(
            rollout_engine=engine, train_engine=self
        )

        if meta.type == "xccl" and not self.weight_update_group_initialized:
            self._init_weight_update_from_distributed(meta)
            self.weight_update_group_initialized = True
        elif meta.type == "awex":
            adapter = self._ensure_awex_adapter()
            adapter.init_legacy_colocate_weight_update(
                meta_server_addr=meta.nccl_master_address,
                pair_name=meta.nccl_group_name or "default",
                transfer_rank=self.rank or 0,
            )
            self.logger.info("Initialized AWEX colocate adapter")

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

    def update_weights(self, meta: WeightUpdateMeta):
        self._check_rollout_engine_connected()
        if meta.type == "awex":
            # Colocate mode flow (mirrors the AWEX reference integration):
            # 1. execute_legacy_colocate_weight_update: release grad → convert → offload
            #    weights → signal offloaded → IPC serialize → wait reader done →
            #    cleanup shared → signal write_finished
            # 2. finish: wait all infer engines done → cleanup MetaServer keys
            # Restoring the rollout must happen in the controller after every
            # actor worker returns. Calling back into the rollout from this RPC
            # creates a nested controller/rollout call while the actor collective
            # is still active and deadlocks at the final barrier.
            if self._awex_adapter is None:
                raise RuntimeError(
                    "AWEX weight update requested before adapter initialization"
                )
            self._awex_adapter.execute_legacy_colocate_weight_update(meta.version or 0)
            trace_memory("actor", "writer_returned")
            # Do NOT flip is_offload here: residency tracks released memory,
            # and the trainer onloads explicitly
            # at the next train phase. Marking is_offload would make every
            # _offload_aware_context RPC (e.g. export_stats) reload optimizer
            # states onto a GPU already fully occupied by the resumed rollout.

            dist.barrier(group=self.cpu_group)

            self._awex_adapter.finish_legacy_colocate_weight_update(
                training_world_size=dist.get_world_size(self.cpu_group)
            )

            dist.barrier(group=self.cpu_group)
            return
        with self._offload_aware_context():
            if meta.type == "xccl":
                assert self.weight_update_group_initialized
                self._update_weights_from_distributed(meta)
            elif meta.type == "disk":
                self._update_weights_from_disk(meta)
            else:
                raise ValueError(f"Unknown weight update type {meta.type}")

    def set_version(self, version: int):
        self._version = version

    def get_version(self) -> int:
        return self._version

    def save(self, meta: SaveLoadMeta):
        if self._weight_residency is not None:
            # Post-ppo_update the fp32 grad buffers (~2x param bytes) are
            # dead weight until the next train_batch (which rebuilds them via
            # ensure_grad_buffers); drop them here to fund the HF saver's TP
            # coalesced all-gather transient.
            self._weight_residency.release_grad_memory()
            gc.collect()
            current_platform.clear_memory()
        with self._checkpoint_aware_context(
            with_model=True, with_optimizer=meta.with_optim
        ):
            if meta.weight_format == "hf":
                if meta.with_optim:
                    raise ValueError(
                        "HF format does not support optimizer state saving, please use DCP format instead."
                    )
                # HF export all-gathers full tensors across TP; reclaim allocator
                # headroom first. Kept out of the dcp/recover path, which is
                # frequency-driven and should not pay a full-heap GC per save.
                gc.collect()
                current_platform.empty_cache()
                self._save_model_to_hf(
                    meta.path,
                    tokenizer=meta.tokenizer,
                    processor=meta.processor,
                    base_model_path=meta.base_model_path,
                )
            elif meta.weight_format == "dcp":
                if self.checkpointer is None:
                    raise NotImplementedError(
                        "DCP checkpoint save is not available for this Megatron configuration "
                        "(e.g., LoRA path without distributed optimizer support). "
                        "Please use weight_format='hf' for adapter/full-model export."
                    )
                pointer_fields = (
                    meta.checkpoint_pointer_path,
                    meta.checkpoint_pointer_value,
                )
                if (pointer_fields[0] is None) != (pointer_fields[1] is None):
                    raise ValueError(
                        "checkpoint_pointer_path and checkpoint_pointer_value "
                        "must be provided together"
                    )
                finalize_fn = None
                if meta.checkpoint_pointer_path is not None:
                    from areal.utils.checkpoint_pointer import (
                        LATEST_FILENAME,
                        publish_latest,
                    )

                    if (
                        os.path.basename(meta.checkpoint_pointer_path)
                        != LATEST_FILENAME
                    ):
                        raise ValueError(
                            "checkpoint_pointer_path must name the recovery "
                            f"pointer {LATEST_FILENAME!r}"
                        )
                    finalize_fn = functools.partial(
                        publish_latest,
                        os.path.dirname(meta.checkpoint_pointer_path),
                        meta.checkpoint_pointer_value,
                    )
                save_kwargs: dict[str, Any] = {"with_optimizer": meta.with_optim}
                if finalize_fn is not None:
                    save_kwargs["finalize_fn"] = finalize_fn
                self.checkpointer.save_checkpoint(meta.path, **save_kwargs)
                if meta.wait_for_async_save:
                    self.checkpointer.wait_async_saves()
            else:
                raise ValueError(f"Unknown weight format {meta.weight_format}. ")

    def load(self, meta: SaveLoadMeta):
        binder = getattr(self, "_qwen4_awex_frozen_binder", None)
        if binder is not None:
            binder.invalidate()
        with self._checkpoint_aware_context(
            with_model=True, with_optimizer=meta.with_optim
        ):
            if meta.weight_format == "hf":
                if meta.with_optim:
                    raise ValueError(
                        "HF format does not support optimizer state loading, please use DCP format instead."
                    )
                if self.checkpointer is None:
                    self._load_model_from_hf(meta.path)
                else:
                    self.checkpointer.load_model_weights_only(
                        functools.partial(self._load_model_from_hf, meta.path)
                    )
            elif meta.weight_format == "dcp":
                if self.checkpointer is None:
                    raise NotImplementedError(
                        "DCP checkpoint load is not available for this Megatron configuration "
                        "(e.g., LoRA path without distributed optimizer support). "
                        "Please use weight_format='hf' for adapter/full-model load."
                    )
                self.checkpointer.load_checkpoint(
                    meta.path, with_optimizer=meta.with_optim
                )
            else:
                raise ValueError(f"Unknown weight format {meta.weight_format}. ")

    @contextmanager
    def _checkpoint_aware_context(self, *, with_model: bool, with_optimizer: bool):
        """Lease AWEX-released resources without onloading managed state."""
        if self._weight_residency is None:
            with self._offload_aware_context():
                yield
            return

        lease = self._weight_residency.checkpoint_residency(
            with_model=with_model, with_optimizer=with_optimizer
        )
        with lease:
            if with_model:
                self._assert_checkpoint_model_resident()
            yield

    def _assert_checkpoint_model_resident(self) -> None:
        """Reject checkpoint access to AWEX-resized model storage."""
        for chunk_index, chunk in enumerate(self.model):
            for name, param in chunk.named_parameters():
                if param.numel() and param.untyped_storage().nbytes() == 0:
                    raise RuntimeError(
                        "AWEX model weights are not resident for checkpoint: "
                        f"chunk={chunk_index}, parameter={name!r}"
                    )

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

    def optimizer_zero_grad(self):
        assert self.optimizer is not None, "Optimizer is not initialized."
        self.optimizer.zero_grad()
        for model in self.model:
            model.zero_grad_buffer()

    def optimizer_step(self):
        if self._dte_runtime_config.enabled:
            # The LR scheduler advances before the subsequent weight update.
            # Preserve the LR consumed by this optimizer step for AdamW
            # inversion instead of reading the next-step LR later.
            for param_group in self.optimizer.param_groups:
                param_group["_areal_last_step_lr"] = float(param_group["lr"])
        with trace_scope("megatron_engine.step"):
            update_successful, grad_norm, _ = self.optimizer.step()
        # MTP-only pipeline stages without an MTP block have no parameter
        # groups. Their stub optimizer must still step for global grad stats.
        current_lr = (
            self.optimizer.param_groups[0]["lr"]
            if self.optimizer.param_groups
            else self.lr_scheduler.get_lr({})
        )

        return dict(
            update_successful=float(update_successful),
            grad_norm=float(grad_norm) if grad_norm is not None else float("nan"),
            lr=current_lr,
        )

    def lr_scheduler_step(self):
        assert self.lr_scheduler is not None, "LR Scheduler is not initialized."
        self.lr_scheduler.step(1)

    def _model_vp_stage(self, model: torch.nn.Module) -> int:
        return int(getattr(model, "vp_stage", 0) or 0)

    def _resolve_r3_num_moe_experts(self) -> int:
        for field_name in ("num_moe_experts", "num_experts"):
            value = getattr(self.tf_config, field_name, None)
            if value is None:
                continue
            value = int(value)
            if value <= 0:
                raise r3_error(
                    "Megatron MoE expert count must be positive for R3",
                    field=field_name,
                    value=value,
                )
            return value
        raise r3_error(
            "Unable to resolve Megatron MoE expert count for R3",
            candidate_fields=("num_moe_experts", "num_experts"),
        )

    def _supports_r3_qwen4_exp_replay(self) -> bool:
        """The bridge preserves token rows through this packed multimodal path."""
        hf_config = getattr(self, "hf_config", None)
        tf_config = getattr(self, "tf_config", None)
        if not (
            self.bridge_cls == "mcore-bridge"
            and getattr(hf_config, "model_type", None) == "qwen4_exp"
            and getattr(hf_config, "architectures", None)
            == ["Qwen4ExpForConditionalGeneration"]
            and self.sequence_packing_mode == SequencePackingMode.WRAPPER_THD
            and getattr(tf_config, "cp_partition_mode", "zigzag") == "zigzag"
            and getattr(tf_config, "moe_enable_routing_replay", False)
            and not getattr(tf_config, "mtp_num_layers", None)
        ):
            return False
        # This bridge's integer periodic-layer convention differs from native
        # MCore. Restrict this path to the deployed all-MoE decoder layout.
        return len(resolve_moe_layer_indices(tf_config)) == tf_config.num_layers

    def _supports_r3_ling_vl_replay(self) -> bool:
        """LingVL packs expanded visual rows inside the model before zigzag CP."""
        hf = getattr(self, "hf_config", None)
        tf = getattr(self, "tf_config", None)
        if not (
            self.bridge_cls == "mbridge"
            and getattr(hf, "model_type", None) == "bailing_moe_v3_vl"
            and getattr(hf, "architectures", None)
            == ["BailingMoeV3VLForConditionalGeneration"]
            and self.sequence_packing_mode == SequencePackingMode.MODEL_THD
            and getattr(tf, "cp_partition_mode", "zigzag") == "zigzag"
            and getattr(tf, "moe_enable_routing_replay", False)
            and not getattr(tf, "mtp_num_layers", None)
        ):
            return False
        text = getattr(hf, "text_config", hf)
        dense = getattr(text, "first_k_dense_replace", 0)
        # SGLang emits empty slots for leading dense layers only.
        return resolve_moe_layer_indices(tf) == tuple(range(dense, tf.num_layers))

    def _validate_r3_packing(self) -> None:
        supported_vision = self.is_vision_model and (
            self._supports_r3_qwen4_exp_replay() or self._supports_r3_ling_vl_replay()
        )
        use_padded_seq = getattr(self, "use_padded_seq", False)
        if (
            self.enable_tree_training
            or (self.is_vision_model and not supported_vision)
            or use_padded_seq
        ):
            raise r3_error(
                "R3 requires packed text, supported Qwen4Exp WRAPPER_THD or LingVL MODEL_THD",
                enable_tree_training=self.enable_tree_training,
                is_vision_model=self.is_vision_model,
                use_padded_seq=use_padded_seq,
                packing_mode=getattr(self, "sequence_packing_mode", None),
            )

    def _initialize_r3_router_replay(self) -> None:
        if not self._r3_enabled:
            return
        assert self.model is not None, "Model must be initialized before R3 discovery."

        if bool(getattr(self.tf_config, "moe_router_fusion", False)):
            raise r3_error(
                "R3 router replay is incompatible with effective "
                "Megatron moe_router_fusion=True",
                moe_router_fusion=getattr(self.tf_config, "moe_router_fusion", None),
            )

        self._validate_r3_packing()
        self._r3_moe_config = resolve_r3_moe_config(self.tf_config)
        self._r3_num_moe_experts = self._resolve_r3_num_moe_experts()
        if self._r3_moe_config.num_moe_layers <= 0:
            raise r3_error(
                "R3 router replay is enabled but Megatron config has no MoE layers",
                num_layers=self._r3_moe_config.num_layers,
                moe_layer_indices=self._r3_moe_config.moe_layer_indices,
            )

        self._r3_router_groups = discover_native_router_replay(self.model)
        self._r3_local_moe_indices = {}
        for vp_stage, refs in self._r3_router_groups.items():
            local_moe_indices = self._resolve_r3_local_moe_indices(vp_stage, refs)
            self._r3_local_moe_indices[vp_stage] = local_moe_indices
            if len(refs) != len(local_moe_indices):
                raise r3_error(
                    "R3 local router count does not match local MoE layer count",
                    vp_stage=vp_stage,
                    router_count=len(refs),
                    local_moe_count=len(local_moe_indices),
                )

        total_local_routers = sum(len(refs) for refs in self._r3_router_groups.values())
        self.logger.info(
            "Initialized R3 native RouterReplay refs: vp_stages=%s, local_routers=%s.",
            {
                vp_stage: [ref.name for ref in refs]
                for vp_stage, refs in self._r3_router_groups.items()
            },
            total_local_routers,
        )

    def _resolve_r3_local_moe_indices(
        self,
        vp_stage: int,
        refs: list[NativeRouterReplayRef],
    ) -> list[int]:
        assert self._r3_moe_config is not None
        layer_offset = get_transformer_layer_offset(self.tf_config, vp_stage=vp_stage)
        num_layers_to_build = get_num_layers_to_build(self.tf_config, vp_stage=vp_stage)
        expected_global_layers = [
            layer_idx
            for layer_idx in self._r3_moe_config.moe_layer_indices
            if layer_offset <= layer_idx < layer_offset + num_layers_to_build
        ]
        expected_moe_indices = [
            self._r3_moe_config.global_to_moe_index[layer_idx]
            for layer_idx in expected_global_layers
        ]
        if len(refs) != len(expected_moe_indices):
            raise r3_error(
                "R3 discovered router count does not match PP/VPP local MoE layers",
                vp_stage=vp_stage,
                layer_offset=layer_offset,
                num_layers_to_build=num_layers_to_build,
                expected_global_layers=expected_global_layers,
                expected_moe_indices=expected_moe_indices,
                discovered_router_names=[ref.name for ref in refs],
                discovered_layer_numbers=[ref.layer_number for ref in refs],
            )

        local_moe_indices: list[int] = []
        for idx, ref in enumerate(refs):
            if ref.layer_number is None:
                local_moe_indices.append(expected_moe_indices[idx])
                continue

            candidates = (
                (ref.layer_number,)
                if ref.layer_number_is_global
                else (layer_offset + ref.layer_number, ref.layer_number)
            )
            resolved_global = next(
                (
                    candidate
                    for candidate in candidates
                    if candidate in expected_global_layers
                    and candidate in self._r3_moe_config.global_to_moe_index
                ),
                None,
            )
            if resolved_global is None:
                raise r3_error(
                    "Unable to map discovered R3 router to a global MoE layer",
                    vp_stage=vp_stage,
                    router_name=ref.name,
                    router_layer_number=ref.layer_number,
                    layer_offset=layer_offset,
                    expected_global_layers=expected_global_layers,
                )
            local_moe_indices.append(
                self._r3_moe_config.global_to_moe_index[resolved_global]
            )
        return local_moe_indices

    def _all_r3_router_refs(self) -> list[NativeRouterReplayRef]:
        return [ref for refs in self._r3_router_groups.values() for ref in refs]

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
        self._validate_r3_packing()
        if routed_experts is None or routing_valid is None:
            raise r3_error("Both routed_experts and r3_routing_valid are required")

        routed_experts = localize_r3_tensor(routed_experts)
        routing_valid = localize_r3_tensor(routing_valid)
        ragged = isinstance(routed_experts, tuple)
        if not (ragged or torch.is_tensor(routed_experts)) or not torch.is_tensor(
            routing_valid
        ):
            raise r3_error(
                "R3 side-channel values must be torch tensors after localization",
                routed_type=type(routed_experts).__name__,
                valid_type=type(routing_valid).__name__,
            )
        if not ragged and routed_experts.ndim != 4:
            raise r3_error(
                "routed_experts must have shape [batch, seq_len, num_moe_layers, topk]",
                shape=tuple(routed_experts.shape),
            )
        if routing_valid.ndim != 1:
            raise r3_error(
                "r3_routing_valid must have shape [batch]",
                shape=tuple(routing_valid.shape),
            )
        if len(routed_experts) != routing_valid.shape[0]:
            raise r3_error(
                "R3 routed_experts and r3_routing_valid batch size mismatch",
                routed_batch_size=len(routed_experts),
                valid_batch_size=routing_valid.shape[0],
            )
        if self._r3_moe_config is None or self._r3_num_moe_experts is None:
            raise r3_error("R3 MoE config is not initialized")
        expected_shape_tail = (
            self._r3_moe_config.num_moe_layers,
            self._r3_moe_config.topk,
        )
        chunks = (
            (row.unsqueeze(0) for row in routed_experts)
            if ragged
            else (routed_experts,)
        )
        for chunk in chunks:
            if tuple(chunk.shape[2:]) != expected_shape_tail:
                raise r3_error(
                    "R3 routed_experts layer/topk dims do not match Megatron MoE config",
                    routed_shape=tuple(chunk.shape),
                    expected_num_moe_layers=self._r3_moe_config.num_moe_layers,
                    expected_topk=self._r3_moe_config.topk,
                )
            if chunk.numel() > 0:
                min_expert = int(chunk.min().item())
                max_expert = int(chunk.max().item())
                if min_expert < 0 or max_expert >= self._r3_num_moe_experts:
                    raise r3_error(
                        "R3 routed_experts contains expert id outside Megatron MoE range",
                        min_expert=min_expert,
                        max_expert=max_expert,
                        num_moe_experts=self._r3_num_moe_experts,
                    )

        # Keep the full routing batch on CPU, like the token microbatches.
        if ragged:
            routed_experts = tuple(row.detach().cpu() for row in routed_experts)
        else:
            routed_experts = routed_experts.detach().cpu()
        routing_valid = routing_valid.detach().to(device="cpu", dtype=torch.bool)

        # The new scheduler can append transport-only rows before reordering.
        # Their routing is invalid and must use live/record fallback.
        dummy_count = getattr(mb_list, "transport_dummy_count", 0)
        if dummy_count:
            if ragged:
                # Invalid transport rows never enter replay.
                routed_experts += (routed_experts[0][:0],) * dummy_count
            else:
                routed_experts = torch.cat(
                    [
                        routed_experts,
                        routed_experts.new_zeros(
                            (dummy_count, *routed_experts.shape[1:])
                        ),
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
            if len(forward_indices) != len(routed_experts):
                raise r3_error(
                    "R3 forward_indices length does not match routed_experts batch",
                    forward_indices_len=len(forward_indices),
                    routed_batch_size=len(routed_experts),
                )
            if ragged:
                routed_experts = tuple(routed_experts[i] for i in forward_indices)
            else:
                routed_experts = routed_experts[forward_indices]
            routing_valid = routing_valid[forward_indices]

        routed_mbs: list[torch.Tensor | tuple[torch.Tensor, ...]] = []
        valid_mbs: list[torch.Tensor] = []
        offset = 0
        for mb in mb_list.mbs:
            cu_seqlens = mb.get("cu_seqlens")
            if cu_seqlens is None:
                raise r3_error("R3 micro-batch split requires packed cu_seqlens")
            n_seqs = int(cu_seqlens.shape[0] - 1)
            routed_mbs.append(routed_experts[offset : offset + n_seqs])
            valid_mbs.append(routing_valid[offset : offset + n_seqs])
            offset += n_seqs
        if offset != len(routed_experts):
            raise r3_error(
                "R3 micro-batch split did not consume all routed_experts samples",
                consumed=offset,
                routed_batch_size=len(routed_experts),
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
        expected_vp_stages = {
            self._model_vp_stage(model_chunk) for model_chunk in self.model
        }
        mismatches = {
            vp_stage: counters.get(vp_stage, 0)
            for vp_stage in expected_vp_stages
            if counters.get(vp_stage, 0) != expected_microbatches
        }
        extra = {
            vp_stage: count
            for vp_stage, count in counters.items()
            if vp_stage not in expected_vp_stages
        }
        if mismatches or extra:
            raise r3_error(
                "R3 micro-batch counters do not match Megatron VP schedule",
                expected_microbatches=expected_microbatches,
                expected_vp_stages=sorted(expected_vp_stages),
                counters=counters,
                mismatches=mismatches,
                extra=extra,
            )

    def _begin_r3_microbatch_replay(
        self,
        r3_context: dict[str, Any],
        *,
        vp_stage: int,
        mb_idx: int,
        mb_input: MicroBatchItem,
        forward_only: bool,
        sequence_parallel: bool,
    ) -> tuple[list[NativeRouterReplayRef], str] | None:
        routed_mbs = r3_context["routed_mbs"]
        if mb_idx >= len(routed_mbs):
            raise r3_error(
                "R3 micro-batch counter exceeded routed_experts split",
                vp_stage=vp_stage,
                mb_idx=mb_idx,
                num_microbatches=len(routed_mbs),
            )

        refs = self._r3_router_groups.get(vp_stage, [])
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
                clear_router_replay_action(refs)
                return refs, "live"
            stats["mode_record_microbatches"] += 1
            stats["record_real_tokens"] += real_tokens
            set_router_replay_action(refs, "RECORD")
            return refs, "record"

        slabs = prepare_native_replay_slabs(
            routed_experts,
            routing_valid,
            mb_input,
            self._r3_local_moe_indices.get(vp_stage, []),
            sequence_parallel=sequence_parallel,
        )
        if slabs.skip_replay:
            stats["skipped_microbatches"] += 1
            reason = slabs.reason or "unknown"
            stats[f"skip_{reason}"] = stats.get(f"skip_{reason}", 0) + 1
            if forward_only:
                stats["mode_live_microbatches"] += 1
                stats["live_real_tokens"] += real_tokens
                clear_router_replay_action(refs)
                return refs, "live"
            stats["mode_record_microbatches"] += 1
            stats["record_real_tokens"] += real_tokens
            set_router_replay_action(refs, "RECORD")
            return refs, "record"
        if len(slabs.slabs) != len(refs):
            raise r3_error(
                "R3 layout returned a different number of slabs than local routers",
                vp_stage=vp_stage,
                slab_count=len(slabs.slabs),
                router_count=len(refs),
                local_moe_indices=self._r3_local_moe_indices.get(vp_stage, []),
            )

        # Only this rank's PP/CP/SP slabs reach the accelerator. Do not move
        # the full [batch, sequence, global_layers, topk] routing tensor.
        targets = []
        for slab in slabs.slabs:
            if slab.device.type == "cpu" and self.device.type == "cuda":
                slab = slab.pin_memory()
            targets.append(slab.to(self.device, non_blocking=True))
        set_target_indices(refs, targets)
        set_router_replay_action(refs, "REPLAY_FORWARD")
        stats["replayed_microbatches"] += 1
        stats["mode_replay_microbatches"] += 1
        stats["replay_real_tokens"] += real_tokens
        return refs, "replay"

    def _finish_r3_microbatch_replay(
        self,
        refs: list[NativeRouterReplayRef],
        mode: str,
        *,
        forward_only: bool,
    ) -> None:
        if mode == "live":
            return
        if forward_only:
            # set_target_indices also queues backward replay. No backward will
            # consume it during compute-logp, so release this microbatch now.
            clear_router_replay_state(refs)
            return
        if mode == "record":
            enqueue_recorded_indices(refs)
        set_router_replay_action(refs, "REPLAY_BACKWARD")

    def forward_backward_batch(
        self,
        mb_list: MicroBatchList,
        process_output_fn: Callable[
            [torch.Tensor | ChunkedLMHeadOutput, dict[str, Any]],
            torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
        ],
        forward_only: bool = False,
        gather_cp_output: bool = False,
    ) -> None:
        self._ensure_ready()
        validate_transport_padding(
            mb_list,
            has_internal_objectives=bool(self.tf_config.num_moe_experts)
            or self.mcore_config.enable_mtp_training,
            cpu_group=self.cpu_group,
        )

        r3_context: dict[str, Any] | None = None
        r3_mb_counters: dict[int, int] = {}
        r3_completed = False

        def forward_step(batch_iter, model):
            source_mb: MicroBatchItem = next(batch_iter)
            packed_sft = "sft_pack_indices" in source_mb.padded_mb
            if packed_sft:
                from areal.dataset.packed_sft import load_pack_vision

                padded = dict(source_mb.padded_mb)
                rows = padded.pop("sft_pack_indices")
                if getattr(self, "_ling_flat_rope", False):
                    padded["ling_flat_rope"] = True
                plan_vision = None
                if self._plan_vision is not None:
                    plan_vision = functools.partial(
                        self._plan_vision,
                        input_ids=padded["input_ids"],
                        cu_seqlens=padded["cu_seqlens"],
                    )
                padded.update(
                    load_pack_vision(
                        self._packed_sft_files,
                        rows,
                        pixels=mpu.is_pipeline_first_stage(),
                        plan_vision=plan_vision,
                    )
                )
                if (
                    not forward_only
                    and getattr(self, "_supervised_lm_head", False)
                    and mpu.is_pipeline_last_stage()
                ):
                    from areal.models.mcore.ling_sft_head import plan_supervised_rows

                    tp = mpu.get_tensor_model_parallel_world_size()
                    cp = mpu.get_context_parallel_world_size()
                    rank = mpu.get_tensor_and_context_parallel_rank()
                    if (
                        rank
                        != mpu.get_context_parallel_rank() * tp
                        + mpu.get_tensor_model_parallel_rank()
                    ):
                        raise ValueError(
                            "Ling supervised head requires TP-fastest group order"
                        )
                    padded["sft_head"] = plan_supervised_rows(
                        source_mb, tp=tp, cp=cp, rank=rank
                    )
                source_mb = source_mb._replace(padded_mb=padded)
            # Keep MicroBatchList CPU-only. The returned accelerator dictionaries
            # are owned solely by this forward step and cannot accumulate in the
            # source list as the schedule consumes more microbatches.
            mb_input = (
                prepare_vision_microbatch(source_mb)
                if self.is_vision_model
                and not self.enable_tree_training
                and has_multi_modal_tensors(source_mb.padded_mb)
                else source_mb
            ).to(
                self.device,
                non_blocking=True,
            )
            model_vp_stage = self._model_vp_stage(model)

            cu_seqlens = mb_input.padded_mb.get("cu_seqlens", None)

            # Lazily create tree attention metadata just before forward.
            # dense_mask=True because Megatron's gradient checkpointing uses
            # save_for_backward() which can only save torch.Tensor objects;
            # BlockMask is recreated inside PytorchFlexAttention.forward().
            tree_attn_keys: list[str] = []
            if self.enable_tree_training:
                trie_node = mb_input.padded_mb.get("trie_node", None)
                # Ensure trie_node is also in orig_mb for _compute_logprobs_and_loss
                if trie_node is not None and "trie_node" not in mb_input.orig_mb:
                    mb_input.orig_mb["trie_node"] = trie_node
                padded_size = mb_input.padded_to_length
                if trie_node is not None:
                    assert padded_size is not None
                    tree_kwargs = build_tree_attn_kwargs(
                        trie_node,
                        padded_size,
                        mb_input.padded_mb["input_ids"].device,
                        dense_mask=True,
                    )
                    mb_input.padded_mb.update(tree_kwargs)
                    tree_attn_keys = list(tree_kwargs.keys())

            cp_size = mpu.get_context_parallel_world_size()
            # CP-local forward keeps the vocabulary logits sharded by sequence.
            # Consumers reconstruct token scalars only; gathering logits here
            # creates the full-vocabulary CP memory spike MOPD must avoid.
            cp_local = cp_size > 1 and not gather_cp_output

            r3_replay: tuple[list[NativeRouterReplayRef], str] | None = None
            if r3_context is not None:
                mb_idx = r3_mb_counters.get(model_vp_stage, 0)
                r3_mb_counters[model_vp_stage] = mb_idx + 1
                model_config = get_model_config(model)
                r3_replay = self._begin_r3_microbatch_replay(
                    r3_context,
                    vp_stage=model_vp_stage,
                    mb_idx=mb_idx,
                    mb_input=source_mb,
                    forward_only=forward_only,
                    sequence_parallel=bool(
                        getattr(model_config, "sequence_parallel", False)
                    ),
                )
            is_pipeline_last_stage = mpu.is_pipeline_last_stage(
                ignore_virtual=False, vp_stage=model_vp_stage
            )
            use_chunked_lm_head = (
                self.mcore_config.lm_head_loss_chunk_size > 0
                and self.mcore_config.enable_chunked_logits
                and not self.config.is_critic
                and not self.enable_tree_training
                and is_pipeline_last_stage
            )
            has_vision_inputs = any(
                _is_multi_modal_payload_key(key) for key in mb_input.padded_mb
            )
            qwen4_wrapper_thd = (
                self.bridge_cls == "mcore-bridge"
                and self.sequence_packing_mode == SequencePackingMode.WRAPPER_THD
                and self.hf_config.architectures == ["Qwen4ExpForConditionalGeneration"]
            )
            qwen35_model_thd = self.use_model_packed_seq and is_qwen3_5_model(
                self.hf_config.model_type
            )
            # Both wrappers retain visual embedding/fusion and mRoPE before
            # their THD/CP split. Hidden-state mode bypasses only the inner
            # language model's final projection, so image/video inputs do not
            # change the chunked LM Head's hidden-state or label contract.
            if (
                use_chunked_lm_head
                and not (qwen4_wrapper_thd or qwen35_model_thd)
                and (
                    has_vision_inputs
                    or (self.is_vision_model and not self.use_padded_seq)
                )
            ):
                raise NotImplementedError(
                    "chunked LM Head vision inputs require Qwen3.5 "
                    "megatron-bridge model-owned THD or Qwen4Exp "
                    "mcore-bridge wrapper-owned THD; text-only Qwen3.5 "
                    "also supports padded BSHD"
                )

            # MTP training: pass the token loss mask through the model's actual
            # THD or BSHD layout. MCore 0.19 derives MTP labels directly from
            # input_ids when the main forward keeps labels=None, so AReaL only
            # needs to provide the aligned supervision mask.
            # This is intentionally enabled by the training config rather than
            # gated by the model family: Qwen3.5 is registered as vision-capable
            # but its text-only and multimodal batches use the same padded MTP
            # label path. The token loss mask excludes prompt/image tokens;
            # synchronized rolling additionally removes unavailable future-token
            # targets at sequence and padding boundaries. For packed CP, the
            # forward wrapper applies the same zigzag split to these channels as
            # input_ids before MCore performs its CP-aware target rolling.
            if not forward_only and self.mcore_config.enable_mtp_training:
                mtp_loss_mask = mb_input.padded_mb.get("loss_mask")
                if mtp_loss_mask is None:
                    raise ValueError(
                        "MTP training requires a token-aligned loss_mask so prompt, "
                        "multimodal, padding, and sequence-boundary positions are "
                        "not used as MTP supervision."
                    )
                input_ids = mb_input.padded_mb["input_ids"]
                if mtp_loss_mask.shape != input_ids.shape:
                    raise ValueError(
                        "MTP training requires loss_mask to match input_ids before "
                        f"layout conversion, got {mtp_loss_mask.shape} and "
                        f"{input_ids.shape}."
                    )
                mb_input.padded_mb["mtp_loss_mask"] = mtp_loss_mask
                mtp_version_mask = mb_input.padded_mb.get("mtp_version_mask")
                if (
                    mtp_version_mask is not None
                    and mtp_version_mask.shape != input_ids.shape
                ):
                    raise ValueError(
                        "MTP version mask must match input_ids before layout "
                        f"conversion, got {mtp_version_mask.shape} and {input_ids.shape}."
                    )
            else:
                # The actor carries this mask with policy-version filtering,
                # but it only applies to an active MTP training objective.
                mb_input.padded_mb.pop("mtp_version_mask", None)

            output = packed_context_parallel_forward(
                model,
                mb_input.padded_mb,
                gather_cp_output=not cp_local and "sft_head" not in mb_input.padded_mb,
                is_vision_model=self.is_vision_model,
                use_padded_seq=self.use_padded_seq,
                use_model_packed_seq=self.use_model_packed_seq,
                fp32_output=_float16_wrapper_fp32_output(
                    self.mcore_config.enable_chunked_logits,
                    self.dtype,
                ),
                return_hidden_states=use_chunked_lm_head,
                use_wrapper_packed_seq=(
                    self.bridge_cls == "mcore-bridge"
                    and self.sequence_packing_mode == SequencePackingMode.WRAPPER_THD
                ),
                language_model_only=(
                    self.bridge_cls == "mcore-bridge"
                    and self.mcore_config.language_model_only
                ),
            )
            if r3_replay is not None:
                self._finish_r3_microbatch_replay(
                    r3_replay[0],
                    r3_replay[1],
                    forward_only=forward_only,
                )

            if use_chunked_lm_head:
                padded_lm_head = self.use_padded_seq and cu_seqlens is not None
                if padded_lm_head:
                    labels = _padded_lm_head_labels(
                        mb_input.padded_mb["input_ids"],
                        cu_seqlens,
                        mb_input.padded_mb["max_seqlen"],
                    )
                else:
                    rolled_ids = torch.roll(
                        mb_input.padded_mb["input_ids"], shifts=-1, dims=-1
                    )
                if not padded_lm_head and cp_size > 1 and cu_seqlens is not None:
                    labels = split_packed_seqs_for_context_parallel(
                        rolled_ids, mb_input.padded_mb["cu_seqlens"]
                    )
                elif not padded_lm_head and rolled_ids.ndim == 2:
                    labels = rolled_ids.transpose(0, 1).contiguous()
                elif not padded_lm_head:
                    labels = rolled_ids

                gpt_model = unwrap_to_gpt_model(model)
                output_layer = gpt_model.output_layer
                if gpt_model.share_embeddings_and_output_weights:
                    output_weight = gpt_model.shared_embedding_or_output_weight()
                else:
                    output_weight = output_layer.weight
                logit_scale = (
                    gpt_model.config.mup_output_mult
                    if gpt_model.config.use_mup
                    else 1.0
                )
                output = chunked_lm_head_logprobs_entropy(
                    output_layer,
                    output,
                    output_weight,
                    labels,
                    temperature=self.config.temperature,
                    chunk_size=self.mcore_config.lm_head_loss_chunk_size,
                    logit_scale=logit_scale,
                )

                if padded_lm_head:
                    output = _map_chunked_lm_head_output(
                        output,
                        lambda tensor: _repack_padded_lm_head_output(
                            tensor,
                            cu_seqlens,
                            mb_input.padded_mb["max_seqlen"],
                        ),
                    )
                if cp_size > 1 and cu_seqlens is not None and not cp_local:
                    padded_cu_seqlens = mb_input.padded_mb["cu_seqlens"]
                    output = _map_chunked_lm_head_output(
                        output,
                        lambda tensor: reassemble_cp_packed_logprobs(
                            tensor, padded_cu_seqlens
                        ),
                    )
                if not cp_local:
                    output = _map_chunked_lm_head_output(
                        output,
                        lambda tensor: unpad_logits(
                            tensor,
                            padding_length=mb_input.padding_length,
                            cu_seqlens=cu_seqlens,
                            old_cu_seqlens=mb_input.old_cu_seqlens,
                        ),
                    )

            # Release the MTP-only model input after the forward pass.
            mb_input.padded_mb.pop("mtp_loss_mask", None)

            # Release tree attention metadata after forward pass
            for key in tree_attn_keys:
                del mb_input.padded_mb[key]

            def _process_output(input_, output_):
                loss_output = process_output_fn(output_, input_)
                if loss_output is None:
                    device = (
                        output_.logprobs.device
                        if isinstance(output_, ChunkedLMHeadOutput)
                        else output_.device
                    )
                    loss_output = torch.tensor(1.0, device=device)
                if isinstance(loss_output, tuple):
                    loss, num_tokens = loss_output
                    return loss, num_tokens, {}
                return loss_output, {}

            if is_pipeline_last_stage:
                if "sft_head" in mb_input.padded_mb:
                    head_inputs = dict(
                        mb_input.orig_mb, _sft_head=mb_input.padded_mb["sft_head"]
                    )
                    return output, functools.partial(_process_output, head_inputs)
                if use_chunked_lm_head:
                    if cp_local and cu_seqlens is not None:
                        cp_inputs = dict(mb_input.orig_mb)
                        cp_inputs["_cp_padded_cu_seqlens"] = mb_input.padded_mb[
                            "cu_seqlens"
                        ]
                        cp_inputs["_cp_padding_length"] = mb_input.padding_length
                        cp_inputs["_cp_old_cu_seqlens"] = mb_input.old_cu_seqlens
                        return output, functools.partial(_process_output, cp_inputs)
                    return output, functools.partial(_process_output, mb_input.orig_mb)
                # Do not slice [T, V/TP] per row. Plan one reconstruction of
                # the token scalars on CPU while the device finishes the head.
                if (
                    packed_sft
                    and not forward_only
                    and (cp_size == 1 or cp_local)
                    and not self.config.is_critic
                    and self.bridge_cls == "mbridge"
                    and self.hf_config.model_type == "bailing_moe_v3_vl"
                    and not getattr(self.config, "use_score_centering", False)
                ):
                    from areal.models.mcore.ling_sft_head import plan_dense_rows

                    plan = plan_dense_rows(
                        source_mb, cp=cp_size, rank=mpu.get_context_parallel_rank()
                    )
                    cp_inputs = dict(
                        mb_input.orig_mb,
                        _cp_dense_rows=tensor_container_to(
                            plan, self.device, non_blocking=True
                        ),
                    )
                    return output, functools.partial(_process_output, cp_inputs)
                if cp_local and cu_seqlens is not None:
                    padded_cu_seqlens = mb_input.padded_mb["cu_seqlens"]
                    rolled_ids = torch.roll(
                        mb_input.padded_mb["input_ids"], shifts=-1, dims=-1
                    )
                    cp_labels = split_packed_seqs_for_context_parallel(
                        rolled_ids, padded_cu_seqlens
                    )
                    cp_inputs = dict(mb_input.orig_mb)
                    cp_inputs["_cp_local_labels"] = cp_labels
                    if (
                        getattr(self.config, "use_score_centering", False)
                        and "sampler_head_ids" in mb_input.padded_mb
                    ):
                        # Plain forward_batch requests do not carry sampler heads.
                        for key in ("sampler_head_ids", "sampler_head_logprobs"):
                            cp_inputs[f"_cp_local_{key}"] = (
                                split_packed_seqs_for_context_parallel(
                                    mb_input.padded_mb[key], padded_cu_seqlens
                                )
                            )
                    cp_inputs["_cp_padded_cu_seqlens"] = padded_cu_seqlens
                    cp_inputs["_cp_padding_length"] = mb_input.padding_length
                    cp_inputs["_cp_old_cu_seqlens"] = mb_input.old_cu_seqlens
                    return output, functools.partial(_process_output, cp_inputs)
                else:
                    output = unpad_logits(
                        output,
                        padding_length=mb_input.padding_length,
                        cu_seqlens=cu_seqlens,
                        old_cu_seqlens=mb_input.old_cu_seqlens,
                    )
            return output, functools.partial(_process_output, mb_input.orig_mb)

        forward_backward_func = get_forward_backward_func()
        try:
            r3_context = self._prepare_r3_forward_context(mb_list)
            with trace_scope("megatron_engine.forward_backward"):
                if len(self.model) > 1:
                    data_iterator = [iter(mb_list) for _ in range(len(self.model))]
                else:
                    data_iterator = iter(mb_list)
                forward_backward_func(
                    forward_step_func=forward_step,
                    data_iterator=data_iterator,
                    model=self.model if len(self.model) > 1 else self.model[0],
                    num_microbatches=len(mb_list),
                    seq_length=mb_list.max_seqlen,  # no use when input_shapes was set
                    micro_batch_size=1,  # no use when input_shapes was set
                    forward_only=forward_only,
                )
            if r3_context is not None:
                self._validate_r3_microbatch_counters(r3_mb_counters, len(mb_list))
            r3_completed = True
        finally:
            if self._r3_enabled:
                clear_router_replay_state(self._all_r3_router_refs())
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
        self._ensure_ready()
        if self._weight_residency is not None:
            self._weight_residency.ensure_grad_buffers()
        trace_memory("actor", "before_train")
        input_batched, _ = self._normalize_batch_input(input_)
        with record_training_batch(self, input_batched, self.hf_config):
            self.optimizer_zero_grad()

            # Step 1: Prepare micro-batches
            mb_list = self._prepare_mb_list(
                tensor_container_to(input_batched, "cpu"), allow_transport_padding=True
            )

            # Step 2: Select the normalization path from the model's effective config.
            # Megatron Core requires a 3-tuple loss callback when per-token loss is
            # enabled. It accumulates the provided token counts and normalizes all
            # gradients, including MoE auxiliary losses, in finalize_model_grads.
            # Preserve the existing 2-tuple/manual-normalization path for every model
            # that does not explicitly enable calculate_per_token_loss.
            model_config = get_model_config(self.model[0])
            per_token_loss = model_config.calculate_per_token_loss
            total_token_count = None
            if per_token_loss and is_named_loss_normalizer(loss_weight_fn):
                # Every PP stage resolves the same per-term masses before scheduling.
                total_loss_weight = compute_total_loss_weight(
                    mb_list,
                    loss_weight_fn,
                    mpu.get_data_parallel_group(with_context_parallel=True),
                    device=self.device,
                )
                total_token_count = compute_global_token_count(
                    mb_list.mbs, mpu.get_data_parallel_group(), self.device
                )
                loss_multiplier = 1.0
            elif per_token_loss:
                # MCore normalizes auxiliary gradients by original tokens. Convert
                # the external objective's weight units to that same denominator.
                total_loss_weight = None
                loss_multiplier = self._per_token_loss_multiplier(
                    mb_list, loss_weight_fn
                )
            else:
                # Use DP+CP group: after CP all-gather each rank computes the
                # full-sequence loss, so all_gather's backward (reduce_scatter) sums
                # cp_size identical gradients. Including CP in the weight all-reduce
                # introduces a matching factor in the denominator.
                total_loss_weight = compute_total_loss_weight(
                    mb_list,
                    loss_weight_fn,
                    mpu.get_data_parallel_group(with_context_parallel=True),
                    device=self.device,
                )
                loss_multiplier = mpu.get_data_parallel_world_size() * len(mb_list)

            def process_output(
                output: torch.Tensor, inputs: dict[str, Any]
            ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
                return self._compute_logprobs_and_loss(
                    output,
                    inputs,
                    loss_fn,
                    loss_weight_fn,
                    total_loss_weight,
                    loss_multiplier=loss_multiplier,
                    per_token_loss=per_token_loss,
                    total_token_count=total_token_count,
                )

            # Each pipeline stage enters here before waiting for its first activation.
            if getattr(self, "_ling_kda_pending", False):
                from areal.models.mcore.ling_kda_tuning import prepare_ling_kda

                prepare_ling_kda(self.model, self.device, self.dtype)
                self._ling_kda_pending = False

            activation_context = nullcontext()
            if self._weight_residency is not None:
                install_activation_storage_tracking()
                model_chunks = (
                    self.model
                    if isinstance(self.model, (list, tuple))
                    else [self.model]
                )
                protected_tensors = [
                    tensor
                    for model_chunk in model_chunks
                    # Megatron DDP shadows nn.Module.buffers with its grad buffers.
                    for tensor in (
                        *model_chunk.parameters(),
                        *torch.nn.Module.buffers(model_chunk),
                    )
                ]
                activation_context = track_activation_storage(protected_tensors)
            with activation_context as activation_tracker:
                self.forward_backward_batch(
                    mb_list,
                    process_output,
                    forward_only=False,
                )

            if activation_tracker is not None:
                released_storages, released_bytes = activation_tracker.release()
                if released_storages:
                    self.logger.debug(
                        "Released %d retained Megatron/TE activation storages (%.3f GiB)",
                        released_storages,
                        released_bytes / 1024**3,
                    )

            # Step 4: Optimizer step
            stats = self.optimizer_step()
            stats["num_micro_batches"] = len(mb_list.mbs)

            # Step 5: Surface the auxiliary MTP loss for logging (if enabled).
            mtp_loss = self._collect_mtp_loss(len(mb_list.mbs))
            if mtp_loss is not None:
                stats["mtp_loss"] = mtp_loss
            return stats

    def _per_token_loss_multiplier(
        self,
        mb_list: MicroBatchList,
        loss_weight_fn: LossNormalizer,
    ) -> torch.Tensor:
        local_totals = []
        for mb in mb_list.mbs:
            weight = compute_microbatch_loss_weight(mb, loss_weight_fn)
            tokens = self._per_token_count(mb, weight)
            local_totals.append(torch.stack((weight.float(), tokens.float())))
        totals = torch.stack(local_totals).sum(dim=0).detach().to(self.device)
        # Loss-side microbatches contain full sequences on every CP replica.
        dist.all_reduce(totals, group=mpu.get_data_parallel_group())
        weight, tokens = totals.unbind()
        return tokens / torch.where(weight > 0, weight, 1.0)

    @staticmethod
    def _per_token_count(
        inputs: dict[str, Any], loss_weight: torch.Tensor
    ) -> torch.Tensor:
        # Reward-model batches have no token mask; retain their callback's unit.
        if inputs.get(TRANSPORT_DUMMY_KEY) is True or "loss_mask" not in inputs:
            return loss_weight
        return inputs["loss_mask"].count_nonzero()

    def _collect_mtp_loss(self, num_microbatches: int) -> float | None:
        """Reduce and return the per-microbatch Multi-Token-Prediction loss.

        Megatron-Core's ``process_mtp_loss`` accumulates the (detached) per-layer
        MTP loss across micro-batches into ``MTPLossLoggingHelper.tracker`` and
        records the reduce/avg groups. The tracker only holds ``loss_values`` on the
        last pipeline stage (where the MTP loss is computed); other stages skip
        the reduction. The reduce step's collectives stay matched because the
        avg_group (data-parallel + context-parallel) is contained within a single
        pipeline stage. Returns ``None`` on ranks without an MTP loss value.
        """
        if not self.mcore_config.enable_mtp_training:
            return None

        from megatron.core.transformer.multi_token_prediction import (
            MTPLossLoggingHelper,
        )

        tracker = MTPLossLoggingHelper.tracker
        if "loss_values" not in tracker:
            return None

        MTPLossLoggingHelper.reduce_metrics_in_tracker()
        # `loss_values` is summed over micro-batches; normalize to a
        # per-microbatch loss.
        mtp_loss = tracker["loss_values"].sum().item() / max(num_microbatches, 1)
        MTPLossLoggingHelper.clean_metrics_in_tracker()
        return mtp_loss

    @torch.no_grad()
    def eval_batch(
        self,
        input_: list[dict[str, Any]] | dict[str, Any],
        loss_fn: LossFunction,
        loss_weight_fn: LossNormalizer,
    ) -> torch.Tensor | None:
        self._ensure_ready()

        input_batched, _ = self._normalize_batch_input(input_)

        # Step 1: Prepare micro-batches
        mb_list = self._prepare_mb_list(
            tensor_container_to(input_batched, "cpu"), allow_transport_padding=True
        )

        # Step 2: Compute total loss weight (DP+CP, see train_batch comment).
        total_loss_weight = compute_total_loss_weight(
            mb_list,
            loss_weight_fn,
            mpu.get_data_parallel_group(with_context_parallel=True),
            device=self.device,
        )

        # Step 3: Forward using Megatron's pipeline function, collecting losses
        losses: list[torch.Tensor] = []

        def process_output(
            output: torch.Tensor, inputs: dict[str, Any]
        ) -> torch.Tensor:
            loss = self._compute_logprobs_and_loss(
                output, inputs, loss_fn, loss_weight_fn, total_loss_weight
            )
            # MCore scales its callback tensor in-place, even during evaluation.
            # Keep the already normalized metric independent of that storage.
            losses.append(loss.detach().clone())
            return loss

        self.forward_backward_batch(mb_list, process_output, forward_only=True)

        # Step 4: Aggregate losses
        if mpu.is_pipeline_last_stage():
            return aggregate_eval_losses(
                losses, mpu.get_data_parallel_group(with_context_parallel=True)
            )
        return None

    @torch.no_grad()
    def forward_batch(
        self,
        input_: list[dict[str, Any]] | dict[str, Any],
        output_seqlens: list[int] | None = None,
        aggregate_fn: Callable[[list[torch.Tensor]], torch.Tensor] = torch.cat,
    ) -> torch.Tensor | list[torch.Tensor]:
        self._ensure_ready()

        input_batched, meta = self._normalize_batch_input(input_)

        # Step 1: Prepare sequence lengths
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

        # Step 2: Prepare micro-batches
        mb_list = self._prepare_mb_list(
            tensor_container_to(input_batched, "cpu"), allow_transport_padding=True
        )

        # Step 3: Forward using Megatron's pipeline function, collecting results
        outputs: list[torch.Tensor] = []

        def process_output(output: torch.Tensor, inputs: dict[str, Any]) -> None:
            result = self._compute_forward_result(output, inputs)
            outputs.append(result)
            return None

        self.forward_backward_batch(
            mb_list, process_output, forward_only=True, gather_cp_output=False
        )

        # Step 4: Aggregate, reorder, and broadcast outputs
        res = None
        if mpu.is_pipeline_last_stage():
            if self.enable_tree_training:
                res = merge_packed_tree_results(outputs, batch_size)
            else:
                res = reorder_and_pad_outputs(
                    outputs, output_seqlens, mb_list, aggregate_fn
                )
        res = broadcast_tensor(
            res,
            src_rank=mpu.get_pipeline_model_parallel_last_rank(),
            group=mpu.get_pipeline_model_parallel_group(),
        )
        if meta is None:
            return res
        return split_batch(res, meta)

    def export_stats(self) -> dict[str, float]:
        key_sync_group = None
        if self.parallel_strategy.context_parallel_size > 1:
            key_sync_group = mpu.get_data_parallel_group(with_context_parallel=True)
        with self._offload_aware_context():
            data = stats_tracker.export_all(
                reduce_group=self.data_parallel_group,
                key_sync_group=key_sync_group,
            )
            data.update(
                self._moe_metrics.export(
                    reduce_group=mpu.get_tensor_and_data_parallel_group(
                        with_context_parallel=True
                    ),
                    pp_group=mpu.get_pipeline_model_parallel_group(),
                    replicas=1
                    if self.tf_config.sequence_parallel
                    else mpu.get_tensor_model_parallel_world_size(),
                )
            )
            data.update(export_training_metrics(self))
        if mpu.get_pipeline_model_parallel_world_size() > 1:
            # Some log info only exist in last pipeline rank
            data_list = [data]
            dist.broadcast_object_list(
                data_list,
                src=mpu.get_pipeline_model_parallel_last_rank(),
                group=mpu.get_pipeline_model_parallel_group(),
            )
            data.update(data_list[0])
        trace_memory("actor", "stats_exported")
        return data

    def init_awex_adapter(self, meta_server_addr: str | None = None) -> None:
        """Create the AWEX adapter early for colocated weight transfer.

        Must be called before offload() in colocate mode so that offload uses
        flat-buffer residency instead of TMS, which is all-or-nothing and can
        OOM when SGLang already occupies the GPU.
        """
        adapter = self._ensure_awex_adapter()
        adapter.eager_publish_train_info(meta_server_addr)

    def _ensure_weight_residency(self) -> MegatronWeightResidency:
        if self._weight_residency is None:
            from areal.engine.megatron_utils.weight_residency import (
                MegatronWeightResidency,
            )

            self._weight_residency = MegatronWeightResidency(self)
            self.logger.info("Created Megatron weight residency manager")
        return self._weight_residency

    def _ensure_awex_adapter(self) -> AwexMegatronAdapter:
        residency = self._ensure_weight_residency()
        if self._awex_adapter is None:
            from areal.engine.awex.adapters.megatron_adapter import AwexMegatronAdapter

            self._awex_adapter = AwexMegatronAdapter(self, residency)
            self.logger.info("Created AWEX weight adapter")
        elif self._awex_adapter.residency is not residency:
            raise RuntimeError("AWEX adapter does not share the engine residency")
        return self._awex_adapter

    def init_weight_residency_adapter(self) -> None:
        """Enable DDP-flat-buffer residency without AWEX publication state."""
        self._ensure_weight_residency()

    def _log_weight_residency_stats(self, phase: str) -> None:
        """Log per-rank CUDA residency for persistent/AWEX flat buffers."""
        trace_memory("actor", phase)
        stats = self.get_device_stats()
        rank = dist.get_rank(self.cpu_group)
        self.logger.info(
            "[Megatron residency] rank=%d phase=%s allocated_gb=%.3f "
            "reserved_gb=%.3f allocator_conf=%r",
            rank,
            phase,
            stats.mem_allocated,
            stats.mem_reserved,
            os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
        )

    def offload(self) -> None:
        """Offload model memory to CPU.

        With explicit Megatron residency: manual tag-based flat-buffer offload.
        Otherwise: torch_memory_saver pause.

        Ref: https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/actor.py
        """
        if self._weight_residency is not None:
            self._log_weight_residency_stats("before_offload")
            self.get_device_stats().log("before offload model")
            current_platform.clear_memory()
            self._weight_residency.release_memory(tags=["optimizer", "weights"])
            current_platform.synchronize()
            dist.barrier(group=self.cpu_group)
            self._log_weight_residency_stats("after_offload")
            self.get_device_stats().log("after offload model")
            self.is_offload = True
            return

        if not is_tms_enabled():
            raise RuntimeError(
                "torch_memory_saver requires `enable_offload=True` in yaml config."
            )

        self.get_device_stats().log("before offload model")

        # Discard gradient buffers via Megatron's native API *before* TMS pause.
        # `DDP.offload_grad_buffers()` releases grad storage in-place
        # (storage().resize_(0)); views like param.main_grad recover automatically
        # on restore. Since grads are recomputed every step, they need no CPU
        # backup. Doing this before pause() means the grad region has no physical
        # memory left for TMS to back up.
        if self.mcore_config.disable_grad_buffers_cpu_backup:
            for m in self.model:
                if isinstance(m, DDP):
                    m.offload_grad_buffers(synchronize=False, empty_cache=False)

        current_platform.clear_memory()
        torch_memory_saver.pause()

        # TODO: NCCL offload
        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)
        self.get_device_stats().log("after offload model")

        self.is_offload = True

    def onload(self) -> None:
        """Onload model memory from CPU back to GPU.

        Uses explicit Megatron residency when available, otherwise TMS.

        Ref: https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/actor.py
        """
        if self._weight_residency is not None:
            self._weight_residency.resume_memory(tags=["optimizer", "weights"])
            current_platform.clear_memory()
            current_platform.synchronize()
            dist.barrier(group=self.cpu_group)
            self._log_weight_residency_stats("after_onload")
            self.get_device_stats().log("after onload model")
            self.is_offload = False
            return

        torch_memory_saver.resume()

        # Reallocate gradient buffers released in offload(). resize_() restores
        # storage and zeroes it; param.main_grad views become valid again.
        if self.mcore_config.disable_grad_buffers_cpu_backup:
            for m in self.model:
                if isinstance(m, DDP):
                    m.restore_grad_buffers(synchronize=False)

        current_platform.clear_memory()

        # TODO: NCCL onload
        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)
        self.get_device_stats().log("after onload model")

        self.is_offload = False

    def clear_batches(self, shard_ids: list[str] | None = None) -> int:
        """Drain this worker's client-side RTensor fetch buffer.

        Called via RPC by ``TrainController.clear_batches`` at step end so
        cross-node consumer DP heads release cached tensors. See #1209.
        Non-DP-head ranks receive no positional args via
        ``_call_workers`` (see train_controller.py:575-577) — accept the
        no-args call and noop, since their ``_fetch_buffer`` is empty.
        """
        from areal.infra.rpc.rtensor import clear_fetch_buffer

        if not shard_ids:
            return 0
        return clear_fetch_buffer(shard_ids)

    def fetch_buffer_stats(self, shard_ids: list[str] | None = None) -> dict[str, int]:
        """Expose local fetch-buffer stats for post-step drain verification."""
        from areal.infra.rpc.rtensor import (
            fetch_buffer_matching_stats,
            fetch_buffer_stats,
        )

        if shard_ids is not None:
            return fetch_buffer_matching_stats(shard_ids)
        return fetch_buffer_stats()

    def _normalize_adam_bf16_config(self) -> None:
        if self.optimizer_config is None or self.optimizer_config.type != "adam_bf16":
            return
        if self.mcore_config.cpu_staged_offload.enabled:
            raise ValueError(
                "optimizer.type='adam_bf16' is not supported with "
                "megatron.cpu_staged_offload.enabled=true; use optimizer.type='adam'"
            )

        self.logger.info(
            "Detected 'adam_bf16' optimizer with Megatron Engine. "
            "Automatically converting to 'adam' with precision-aware optimizer "
            "and setting exp_avg_dtype/exp_avg_sq_dtype to 'bfloat16'."
        )

        self.optimizer_config.type = "adam"
        self.mcore_config.use_precision_aware_optimizer = True
        self.mcore_config.exp_avg_dtype = "bfloat16"
        self.mcore_config.exp_avg_sq_dtype = "bfloat16"

        if self.dtype != torch.bfloat16:
            self.logger.warning(
                "Overriding dtype from %s to bfloat16 for adam_bf16 optimizer.",
                self.config.dtype,
            )
            self.dtype = torch.bfloat16
            self.config.dtype = "bfloat16"

    def _check_and_apply_fp8_config(self):
        if not self.enable_fp8:
            return
        fp8_config = self.fp8_config
        fp8_config.apply_to(self.tf_config)
        self.logger.info(
            f"FP8 training enabled: mode={fp8_config.mode}, "
            f"recipe={fp8_config.recipe}, "
            f"param={fp8_config.param}"
        )
        # fp8_param_gather is passed from make_mcore_model()

    def _validate_fp8_consistency(self):
        """Validate source storage separately from FP8 compute precision."""
        train_fp8 = self.enable_fp8
        if (
            train_fp8
            and self.bridge_cls == "megatron-bridge"
            and self.hf_config.model_type in ("qwen3_5", "qwen3_5_text")
        ):
            if (
                self.dtype != torch.bfloat16
                or self.fp8_config.param
                or self.mcore_config.ddp.fp8_param_gather
            ):
                raise ValueError(
                    "Qwen3.5 FP8 with Megatron-Bridge requires BF16 parameter "
                    "storage: set dtype=bfloat16, fp8_config.param=false and "
                    "ddp.fp8_param_gather=false."
                )
            if self.quantization_config:
                raise ValueError(
                    "Load a BF16 Qwen3.5 checkpoint for FP8 training; configure the "
                    "FP8 rollout checkpoint separately in sglang.model_path."
                )
            return
        weights_fp8 = (
            self.quantization_config is not None
            and self.quantization_config.get("quant_method", None) == "fp8"
        )

        if train_fp8 and not weights_fp8:
            raise RuntimeError(
                "FP8 configuration error: "
                "If training uses FP8, quantization_config must exist "
                "and quant_method must be 'fp8' (weights must be FP8). "
                f"Training fp8={train_fp8}, "
                f"weights fp8={weights_fp8}, "
                f"quantization_config={self.quantization_config}"
            )

    def get_device_stats(self) -> DeviceRuntimeInfo:
        return DeviceRuntimeInfo.get_current()

    def start_memory_profile(self, max_entries: int = 100000) -> None:
        torch.cuda.memory._record_memory_history(max_entries=max_entries)

    def stop_memory_profile(self, snapshot_dir: str) -> None:
        pp = mpu.get_pipeline_model_parallel_rank()
        dp = mpu.get_data_parallel_rank()
        cp = mpu.get_context_parallel_rank()
        tp = mpu.get_tensor_model_parallel_rank()
        filename = f"snapshot_rank{self.rank:02d}_p{pp}d{dp}c{cp}t{tp}.pickle"
        path = os.path.join(snapshot_dir, filename)
        torch.cuda.memory._dump_snapshot(path)
        torch.cuda.memory._record_memory_history(enabled=None)

    def save_perf_tracer(self, step: int | None = None, force: bool = False) -> None:
        perf_tracer.save(step=step, force=force)

    def config_perf_tracer(
        self, config: PerfTracerConfig, rank: int, role: str
    ) -> None:
        if perf_tracer.is_configured():
            return
        perf_tracer.configure(config, rank=rank, role=role)

    def _make_parallel_strategy(
        self, parallel_strategy: ParallelStrategy
    ) -> MegatronParallelStrategy:
        base_strategy = dataclasses.asdict(parallel_strategy)
        vpp_size = self.mcore_config.virtual_pipeline_parallel_size
        return MegatronParallelStrategy(
            use_sequence_parallel=parallel_strategy.tensor_parallel_size > 1,
            virtual_pipeline_parallel_size=vpp_size,
            **base_strategy,
        )

    def _init_context_and_model_parallel_group(self) -> None:
        # Initialize context and model parallel groups, which are only used in AReaL
        # for data distribution
        rank_generator = mpu.RankGenerator(
            tp=self.parallel_strategy.tensor_parallel_size,
            ep=1,
            dp=self.parallel_strategy.data_parallel_size,
            pp=self.parallel_strategy.pipeline_parallel_size,
            cp=self.parallel_strategy.context_parallel_size,
            order="tp-cp-ep-dp-pp",
            rank_offset=0,
        )
        context_and_model_parallel_ranks = rank_generator.get_ranks("tp-cp-pp")
        # create context and model_parallel_groups
        for dp_rank, ranks in enumerate(context_and_model_parallel_ranks):
            group = mpu.create_group(
                ranks,
                timeout=DIST_GROUP_DEFAULT_TIMEOUT,
                pg_options=mpu.get_nccl_options("tp-cp-pp", {}),
                group_desc="CONTEXT_AND_MODEL_PARALLEL_GROUP",
            )
            if dp_rank == mpu.get_data_parallel_rank():
                self._context_and_model_parallel_group = group
        # Offloaded engines and CPU-staged streaming RPCs cannot use accelerator
        # collectives for payload distribution, so both require a gloo mirror.
        if self.config.offload or self.stream_microbatches_from_cpu:
            for dp_rank, ranks in enumerate(context_and_model_parallel_ranks):
                cpu_group = dist.new_group(
                    ranks, timeout=DIST_GROUP_DEFAULT_TIMEOUT, backend="gloo"
                )
                if dp_rank == mpu.get_data_parallel_rank():
                    self._cpu_model_parallel_group = cpu_group

    def _create_optimizer(self, ft_spec: FinetuneSpec) -> None:
        if self.optimizer_config is None:
            return
        assert self.model is not None and len(self.model) > 0

        staged_settings = self.mcore_config.cpu_staged_offload
        staged = staged_settings.enabled
        optimizer_type = self.optimizer_config.type
        if staged and optimizer_type != "adam":
            raise ValueError(
                "CPU-staged offload supports optimizer.type='adam', "
                f"got {optimizer_type!r}"
            )
        if staged and not self.mcore_config.ddp.use_distributed_optimizer:
            raise ValueError(
                "CPU-staged AdamW requires megatron.ddp.use_distributed_optimizer=true"
            )

        use_distributed_optimizer = (
            False
            if self.config.use_lora
            else self.mcore_config.ddp.use_distributed_optimizer
        )

        assert self.optimizer_config.type in [
            "adam",
            "sgd",
        ], "Only AdamW/SGD optimizer is supported in this engine."
        if self.optimizer_config.type == "sgd":
            self.logger.warning(
                "Using the 'sgd' optimizer with Megatron may be less stable. Consider using the 'adam' (AdamW) optimizer for improved stability."
            )

        total_train_steps = ft_spec.total_train_steps
        warmup_steps = get_num_warmup_steps(
            self.optimizer_config,
            total_train_steps,
        )
        if total_train_steps <= 0:
            raise ValueError(
                "Megatron Core OptimizerParamScheduler requires "
                "total_train_steps to be positive, "
                f"got {total_train_steps}"
            )
        if warmup_steps >= total_train_steps:
            raise ValueError(
                "Megatron Core OptimizerParamScheduler requires warmup steps "
                "to be less than total_train_steps, "
                f"got {warmup_steps} warmup steps and "
                f"total_train_steps={total_train_steps}"
            )

        staged_adamw_config = (
            GPUStagedAdamWConfig(
                buffer_count=staged_settings.buffer_count,
                bucket_size_mb=staged_settings.bucket_size_mb,
            )
            if staged and optimizer_type == "adam"
            else None
        )
        # Make megatron optimizer config
        mcore_opt_config = MCoreOptimizerConfig(
            optimizer=self.optimizer_config.type,
            lr=self.optimizer_config.lr,
            min_lr=self.optimizer_config.min_lr_ratio * self.optimizer_config.lr,
            weight_decay=self.optimizer_config.weight_decay,
            bf16=self.dtype is torch.bfloat16,
            fp16=self.dtype is torch.float16,
            adam_beta1=self.optimizer_config.beta1,
            adam_beta2=self.optimizer_config.beta2,
            adam_eps=self.optimizer_config.eps,
            use_distributed_optimizer=use_distributed_optimizer,
            params_dtype=self.dtype,
            clip_grad=self.optimizer_config.gradient_clipping,
            # MCore uses this optimizer field to select FP8 parameter storage
            # and allocate GPU master shards. Compute-only FP8 leaves staged
            # AdamW owning the FP32 master and receiving BF16 shard gradients.
            fp8_recipe=(
                self.fp8_config.recipe
                if self.enable_fp8 and (not staged or self.fp8_config.param)
                else None
            ),
            overlap_param_gather_with_optimizer_step=(
                self.mcore_config.overlap_param_gather_with_optimizer_step
            ),
            use_precision_aware_optimizer=(
                staged_adamw_config is not None
                or self.mcore_config.use_precision_aware_optimizer
            ),
            main_grads_dtype=getattr(torch, self.mcore_config.main_grads_dtype),
            main_params_dtype=(
                torch.float32
                if staged_adamw_config is not None
                else getattr(torch, self.mcore_config.main_params_dtype)
            ),
            exp_avg_dtype=getattr(torch, self.mcore_config.exp_avg_dtype),
            exp_avg_sq_dtype=getattr(torch, self.mcore_config.exp_avg_sq_dtype),
        )

        optimizer_kwargs = {}
        if (
            self.bridge_cls == "mcore-bridge"
            and self.hf_config.model_type == "qwen4_exp"
        ):
            from areal.models.mcore.mcore_bridge_adapter import (
                qwen4_exp_optimizer_overrides,
            )

            optimizer_kwargs["config_overrides"] = qwen4_exp_optimizer_overrides(
                mcore_opt_config
            )
        if (
            self.optimizer_config.lr_scale_patterns
            and self.optimizer_config.lr_scale != 1.0
        ):
            from megatron.core.optimizer import get_standard_config_overrides
            from megatron.core.optimizer.optimizer_config import ParamKey
            from megatron.core.optimizer_param_scheduler import ParamGroupOverride

            # Passing explicit overrides replaces MCore's default weight decay rules.
            overrides = optimizer_kwargs.get("config_overrides")
            if overrides is None:
                overrides = get_standard_config_overrides(mcore_opt_config)
            scale = self.optimizer_config.lr_scale
            key = ParamKey(name=tuple(self.optimizer_config.lr_scale_patterns))
            overrides[key] = ParamGroupOverride(
                max_lr=mcore_opt_config.lr * scale,
                min_lr=mcore_opt_config.min_lr * scale,
            )
            optimizer_kwargs["config_overrides"] = overrides
        if staged_adamw_config is None:
            self.optimizer = get_megatron_optimizer(
                mcore_opt_config, self.model, **optimizer_kwargs
            )
        else:
            self.optimizer = get_megatron_optimizer_with_gpu_staged_adamw(
                mcore_opt_config, self.model, staged_adamw_config, **optimizer_kwargs
            )

            # Check local checkpoint layout before an expensive rollout.
            for leaf in iter_megatron_optimizer_leaves(self.optimizer):
                if getattr(leaf, "is_stub_optimizer", False) or leaf.optimizer is None:
                    continue
                leaf.sharded_param_state_dp_reshardable({})

        if mcore_opt_config.optimizer_cpu_offload:
            from areal.engine.megatron_utils.hybrid_optimizer import (
                install_hybrid_optimizer_checkpoint_compat,
            )

            install_hybrid_optimizer_checkpoint_compat(self.optimizer)

        lr_scheduler = OptimizerParamScheduler(
            self.optimizer,
            # Keep this independent of the current warmup configuration because
            # Megatron checkpoints restore lr_warmup_steps but not init_lr.
            # Zero-warmup schedules never read init_lr.
            init_lr=0.0,
            max_lr=self.optimizer_config.lr,
            min_lr=self.optimizer_config.min_lr_ratio * self.optimizer_config.lr,
            lr_warmup_steps=warmup_steps,
            # Megatron Core treats `lr_decay_steps` as the absolute step at
            # which decay ends (it subtracts `lr_warmup_steps` internally to
            # get the decay-phase length). Previously this was passed as
            # `total_train_steps - warmup_steps`, which caused Megatron to
            # subtract warmup twice and the cosine schedule to reach min_lr
            # ~one full warmup earlier than intended (e.g. lr=0 at step 198
            # for a 220-step run). Pass the raw total so cosine spans
            # [warmup_steps, total_train_steps], matching HF's
            # get_cosine_schedule_with_warmup used by the FSDP engine.
            lr_decay_steps=total_train_steps,
            lr_decay_style=self.optimizer_config.lr_scheduler_type,
            start_wd=self.optimizer_config.weight_decay,
            end_wd=self.optimizer_config.weight_decay,
            wd_incr_steps=total_train_steps,
            wd_incr_style="constant",
        )
        self.lr_scheduler = lr_scheduler

        if not self.config.use_lora:
            is_ling = self.hf_config.model_type == "bailing_moe_v3_vl"
            placement = (
                getattr(self.bridge, "expert_placement", None) if is_ling else None
            )
            self.checkpointer = MegatronCheckpointManager(
                model=self.model,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                use_distributed_optimizer=use_distributed_optimizer,
                use_checkpoint_opt_param_scheduler=self.mcore_config.use_checkpoint_opt_param_scheduler,
                async_save=self.mcore_config.async_save,
                checkpoint_writer=self.mcore_config.checkpoint_writer,
                check_ling_placement=is_ling,
                expert_placement=placement.checkpoint(
                    tp=self.parallel_strategy.tensor_parallel_size,
                    cp=self.parallel_strategy.context_parallel_size,
                    pp=self.parallel_strategy.pipeline_parallel_size,
                    etp=self.parallel_strategy.expert_tensor_parallel_size,
                )
                if placement is not None
                else None,
            )

    def _check_rollout_engine_connected(self) -> None:
        """Validate that rollout engine has been connected via connect_engine()."""
        if self.rollout_engine is None or self.rollout_coordinator is None:
            raise RuntimeError(
                "Rollout engine not connected. Call connect_engine()"
                " before using rollout/update_weight methods."
            )

    @staticmethod
    def _normalize_batch_input(
        input_: list[dict[str, Any]] | dict[str, Any],
    ) -> tuple[dict[str, Any], Any | None]:
        if isinstance(input_, list):
            return concat_batch(input_)
        return input_, None

    def _ensure_ready(self) -> None:
        if self.is_offload:
            self.onload()

        if self.model is None:
            raise RuntimeError("Model is not initialized.")

    def _update_bucket_weights_from_distributed(
        self,
        meta: WeightUpdateMeta,
        converted_named_tensors: list[tuple[str, nn.Parameter | torch.Tensor]],
    ) -> None:
        # Early exit when chunk size is relatively small
        if not converted_named_tensors:
            return

        self.engine_lock.acquire()

        param_specs = [
            ParamSpec(
                name=name,
                shape=tuple(tensor.shape),
                dtype=str(tensor.dtype).split("torch.")[1],
            )
            for name, tensor in converted_named_tensors
        ]

        if self.config.use_lora:
            meta.peft_config = {
                "r": self.config.lora_rank,
                "lora_alpha": self.config.lora_alpha,
                "target_modules": get_vllm_lora_target_modules(
                    list(self.config.target_modules or [])
                ),
                "bias": "none",
            }

        fut = self.rollout_engine.update_weights_from_distributed(meta, param_specs)

        handles = []
        for _, param in converted_named_tensors:
            handles.append(
                dist.broadcast(
                    param.data, 0, group=self.weight_update_group, async_op=True
                )
            )
        for handle in handles:
            handle.wait()

        fut.result()

        converted_named_tensors.clear()

        self.engine_lock.release()

    @property
    def _duplicated_param_names(self) -> set[str]:
        """Parameter names whose parent module has parallel_mode='duplicated'.

        These params are replicated (not TP-sharded) but TE incorrectly marks
        them with tensor_model_parallel=True. Cached after first computation.
        """
        if not hasattr(self, "_cached_duplicated_param_names"):
            duplicated = set()
            if self.model is not None:
                for model in self.model:
                    for mod_name, module in model.named_modules():
                        if getattr(module, "parallel_mode", None) == "duplicated":
                            for p_name, _ in module.named_parameters(recurse=False):
                                full = f"{mod_name}.{p_name}" if mod_name else p_name
                                duplicated.add(full)
            self._cached_duplicated_param_names = duplicated
        return self._cached_duplicated_param_names

    def _mark_duplicated_params(self) -> None:
        """Fix TP metadata for params whose parent module is duplicated.

        These params are replicated (not TP-sharded), but TE can mark them with
        ``tensor_model_parallel=True``. Megatron's optimizer uses that attribute
        to decide which TP ranks contribute to grad norm/clipping, so leaving it
        true double-counts duplicated params when TP > 1. We also keep
        ``_is_duplicated`` for weight collection code that needs the same signal.

        Detection uses module.tp_size == 1 instead of module.parallel_mode ==
        'duplicated', because Megatron's TELinear converts 'duplicated' to
        te_parallel_mode=None before calling the TE base class, so
        module.parallel_mode ends up as None.  tp_size=1 is reliably set for
        duplicated mode while TP-sharded modules have tp_size > 1.

        Expert modules with explicit TP communication also have tp_size=1
        (Megatron pre-divides sizes), but their weights ARE TP-sharded.
        These are excluded by checking the module name for "expert".
        """
        if getattr(self, "_duplicated_params_marked", False):
            return
        if self.model is not None:
            for model in self.model:
                for mod_name, module in model.named_modules():
                    if getattr(module, "tp_size", None) == 1:
                        if "expert" in mod_name:
                            continue
                        for _, param in module.named_parameters(recurse=False):
                            if getattr(param, "tensor_model_parallel", False):
                                param._is_duplicated = True
                                param.tensor_model_parallel = False
        self._duplicated_params_marked = True

    def _collect_param(
        self,
        name: str,
        param: nn.Parameter | torch.Tensor,
    ) -> tuple[nn.Parameter | torch.Tensor, int]:
        """Collect and prepare a parameter for conversion.

        This method handles:
        - All-gathering the parameter across tensor parallel ranks
        - Removing padding for vocabulary-related parameters
        - Dequantizing FP8 parameters to bf16s
        - Calculating the parameter size in bytes

        Returns:
            Tuple of (prepared_param, param_size_in_bytes)
        """
        normalized = _normalize_glu_param_name(name)
        is_glu = any(normalized.endswith(glu_name) for glu_name in self._glu_fc1_names)
        param = all_gather_param(
            name,
            param,
            self.fp8_direct_convert,
            quantization_config=self.quantization_config,
            duplicated_param_names=self._duplicated_param_names,
            gated_linear_unit=is_glu,
        )
        param = remove_padding(name, param, lang_config(self.hf_config).vocab_size)

        if isinstance(param, FP8BlockwiseTensorHelper):
            # FP8 is stored as uint8, so element_size is 1 byte
            param_size = param.numel()
        else:
            param_size = param.numel() * param.element_size()

        return param, param_size

    def _impl_update_weight_from_distributed(
        self,
        meta: WeightUpdateMeta,
        name: str,
        param: nn.Parameter | torch.Tensor,
        converted_named_tensors: list[tuple[str, nn.Parameter | torch.Tensor]],
        buffer_size: int,
        weight_chunked_mem_size: int,
        mla_weight_pairs: BailingV3MlaWeightPairs | None = None,
    ) -> int:
        param, param_size = self._collect_param(name, param)

        if not self.is_pipeline_parallel_head():
            return buffer_size

        if (
            mla_weight_pairs is None
            and buffer_size + param_size > weight_chunked_mem_size
        ):
            self._update_bucket_weights_from_distributed(meta, converted_named_tensors)
            buffer_size = 0

        model_name = self.hf_config.model_type
        if self.config.use_lora:
            model_name = f"{model_name}_lora"

        converted = convert_to_hf(
            self.tf_config,
            model_name,
            name,
            param,
            quantization_config=self.quantization_config,
            fp8_direct_convert=self.fp8_direct_convert,
            hf_config=self.hf_config,
            bridge=getattr(self, "bridge", None),
        )
        if mla_weight_pairs is not None:
            converted = mla_weight_pairs.group(converted)
            if not converted:
                return buffer_size
            param_size = sum(t.numel() * t.element_size() for _, t in converted)
            if buffer_size + param_size > weight_chunked_mem_size:
                self._update_bucket_weights_from_distributed(
                    meta, converted_named_tensors
                )
                buffer_size = 0
        converted_named_tensors.extend(converted)
        buffer_size += param_size
        return buffer_size

    def _update_bucket_expert_weights_from_distributed(
        self,
        meta: WeightUpdateMeta,
        named_tensors: list[tuple[str, nn.Parameter | torch.Tensor]],
    ) -> None:
        """Gather a bucket of MoE expert weights and broadcast them.

        This function handles the distributed update for a bucket of Mixture-of-Experts
        (MoE) parameters. Since expert parameters are sharded across the expert
        parallel group, this function first performs an `all_gather` to collect all
        shards from all expert ranks.

        Once the full expert parameters are reconstructed on the pipeline parallel
        head, it converts them to the HuggingFace format and calls
        `_update_bucket_weights_from_distributed` to perform the actual broadcast
        to the inference engine.
        """

        # Early exit when chunk size is relatively small
        if not named_tensors:
            return

        group = mpu.get_expert_model_parallel_group()
        world_size = mpu.get_expert_model_parallel_world_size()

        names = [name for name, _ in named_tensors]
        all_names: list[list[str]] = [None] * world_size
        dist.all_gather_object(all_names, names, group=group)

        for rank_names in all_names:
            if len(named_tensors) != len(rank_names):
                raise RuntimeError(
                    "Named tensor count mismatch across expert parallel ranks: "
                    f"expected {len(rank_names)} but got {len(named_tensors)}"
                )

        gathered_params = [[] for _ in range(world_size)]
        handles = []
        for idx, (_, tensor) in enumerate(named_tensors):
            params = [
                torch.empty_like(tensor.data, device=current_platform.current_device())
                for _ in range(world_size)
            ]
            handle = dist.all_gather(params, tensor.data, group=group, async_op=True)
            handles.append(handle)
            for ep_rank, rank_names in enumerate(all_names):
                gathered_params[ep_rank].append((rank_names[idx], params[ep_rank]))

        for handle in handles:
            handle.wait()

        named_tensors.clear()
        if not self.is_pipeline_parallel_head():
            return

        gathered_params = sum(gathered_params, [])

        converted_hf_tensors = []
        for name, param in gathered_params:
            converted_hf_tensors.extend(
                convert_to_hf(
                    self.tf_config,
                    self.hf_config.model_type,
                    name,
                    param,
                    quantization_config=self.quantization_config,
                    fp8_direct_convert=self.fp8_direct_convert,
                    hf_config=self.hf_config,
                    bridge=getattr(self, "bridge", None),
                )
            )

        self._update_bucket_weights_from_distributed(meta, converted_hf_tensors)

    def _impl_update_expert_weight_from_distributed(
        self,
        meta: WeightUpdateMeta,
        name: str,
        param: nn.Parameter | torch.Tensor,
        named_tensors: list[tuple[str, nn.Parameter | torch.Tensor]],
        buffer_size: int,
        weight_chunked_mem_size: int,
    ) -> int:
        param, param_size = self._collect_param(name, param)

        if (
            buffer_size + param_size
        ) * mpu.get_expert_model_parallel_world_size() > weight_chunked_mem_size:
            self._update_bucket_expert_weights_from_distributed(meta, named_tensors)
            buffer_size = 0

        named_tensors.append((name, param))
        buffer_size += param_size
        return buffer_size

    def _init_weight_update_from_distributed(self, meta: WeightUpdateMeta) -> None:
        assert meta.type == "xccl"
        if is_bailing_v3(self.hf_config):
            validate_bailing_v3_weight_update(
                self.hf_config,
                use_lora=self.config.use_lora,
                quantization_config=self.quantization_config,
                fp8_direct_convert=self.fp8_direct_convert,
            )
        gen_pp_size = meta.gen_allocation.parallel.pp_size if meta.gen_allocation else 1
        gen_backend = meta.gen_allocation.backend if meta.gen_allocation else None

        # NOTE: Processes launched with torchrun will set the following env var to True,
        # which blocks creating another TCP store for weight update.
        os.environ["TORCHELASTIC_USE_AGENT_STORE"] = str(False)

        # The per-PP-rank path is specific to SGLang: its rollout-side
        # `build_init_weights_group_request` forms one NCCL group per PP stage
        # (see areal/engine/sglang_remote.py), so it requires a 1:1 mapping to
        # the training PP stages. vLLM instead joins a single flat group
        # spanning every inference worker (see areal/engine/vllm_remote.py) and
        # therefore does not need train_pp_size == gen_pp_size.
        if gen_backend == "sglang" and gen_pp_size > 1:
            # Per-PP-rank weight sync requires a 1:1 mapping between training
            # PP stages and inference (sglang) PP stages, because each training
            # PP head creates exactly the group update_weight_group_{train_pp_rank}
            # and each sglang PP stage joins update_weight_group_{gen_pp_rank}.
            # If the two sizes differ:
            #   * train_pp_size > gen_pp_size: training heads with
            #     train_pp_rank >= gen_pp_size create a group sglang never joins
            #     -> rendezvous hang;
            #   * train_pp_size < gen_pp_size: sglang stages with
            #     gen_pp_rank >= train_pp_size find no training source
            #     -> rendezvous hang.
            # Fail fast here on every rank with a clear error.
            train_pp_size = self.parallel_strategy.pipeline_parallel_size
            if train_pp_size != gen_pp_size:
                raise ValueError(
                    f"Per-PP-rank weight sync requires train_pp_size == gen_pp_size, "
                    f"got train_pp_size={train_pp_size}, gen_pp_size={gen_pp_size}. "
                    f"Set the inference allocation pp_size to match the training "
                    f"pipeline_parallel_size."
                )
            # PP>1: every PP source rank (dp=0, tp=0) creates its own per-PP-rank
            # NCCL group. The group contains only the inference workers at the
            # corresponding PP rank (TP * DP workers) plus one training rank.
            if self.is_pipeline_parallel_head():
                assert meta.gen_allocation is not None

                self.engine_lock.acquire()
                try:
                    meta.nccl_master_address = self.weight_update_master_addr = (
                        gethostip()
                    )
                    meta.nccl_master_port = self.weight_update_master_port = (
                        find_free_ports(1)[0]
                    )
                    meta.nccl_group_name = self.weight_update_group_name

                    fut = self.rollout_engine.init_weights_update_group(meta)

                    per_pp_world_size = (
                        meta.gen_allocation.parallel.world_size // gen_pp_size
                    )
                    init_method = (
                        f"tcp://{format_host_for_url(meta.nccl_master_address)}"
                        f":{meta.nccl_master_port}"
                    )
                    self.logger.info(
                        f"Initializing per-PP-rank weight update group: "
                        f"type={meta.type} init_method={init_method} "
                        f"group={self.weight_update_group_name} "
                        f"per_pp_world_size={per_pp_world_size}"
                    )
                    self.weight_update_group = init_custom_process_group(
                        backend=current_platform.communication_backend,
                        world_size=per_pp_world_size + 1,
                        init_method=init_method,
                        rank=0,
                        group_name=self.weight_update_group_name,
                        timeout=DIST_GROUP_DEFAULT_TIMEOUT,
                    )

                    fut.result()
                finally:
                    self.engine_lock.release()
            else:
                # Non-PP-head ranks do not create NCCL groups.  Set placeholder values so
                # the attributes exist; they are never used for network I/O
                # on non-PP-head ranks.
                self.weight_update_master_addr = ""
                self.weight_update_master_port = 0
        else:
            # Single-group path: taken when the inference side needs only one
            # flat group per training PP stage. This covers both
            #   * gen_pp_size == 1 (any backend), and
            #   * vLLM with gen_pp_size > 1 (vLLM joins one flat group over all
            #     inference workers regardless of its internal PP).
            # Each training PP-stage head (dp=tp=0, one per PP rank) creates its
            # own group update_weight_group_{pp_rank} spanning all inference
            # workers and later broadcasts the parameters owned by that stage.
            # When train_pp_size == 1 only one PP head exists, so no port race
            # is possible; with train_pp_size > 1 the per-head engine_lock and
            # distinct group names keep the concurrent heads isolated.
            if self.is_pipeline_parallel_head():
                assert meta.gen_allocation is not None

                meta.nccl_master_address = self.weight_update_master_addr = gethostip()
                meta.nccl_master_port = self.weight_update_master_port = (
                    find_free_ports(1)[0]
                )
                meta.nccl_group_name = self.weight_update_group_name

                self.engine_lock.acquire()
                try:
                    fut = self.rollout_engine.init_weights_update_group(meta)

                    gen_world_size = meta.gen_allocation.parallel.world_size
                    init_method = (
                        f"tcp://{format_host_for_url(meta.nccl_master_address)}"
                        f":{meta.nccl_master_port}"
                    )
                    self.logger.info(
                        f"Initializing weight update group: type={meta.type} "
                        f"init_method={init_method} "
                        f"group={self.weight_update_group_name}"
                    )
                    self.weight_update_group = init_custom_process_group(
                        backend=current_platform.communication_backend,
                        world_size=gen_world_size + 1,
                        init_method=init_method,
                        rank=0,
                        group_name=self.weight_update_group_name,
                        timeout=DIST_GROUP_DEFAULT_TIMEOUT,
                    )

                    fut.result()
                finally:
                    self.engine_lock.release()
            else:
                self.weight_update_master_addr = ""
                self.weight_update_master_port = 0

    @trace_perf("megatron_engine.update_weights_from_distributed", category="comm")
    def _update_weights_from_distributed(self, meta: WeightUpdateMeta) -> None:
        # Reset weight weight meta with local info
        meta.nccl_master_address = self.weight_update_master_addr
        meta.nccl_master_port = self.weight_update_master_port
        meta.nccl_group_name = self.weight_update_group_name

        if dist.get_rank() == 0:
            self.rollout_engine.pause_generation()

        dist.barrier(group=self.cpu_group)

        # Bridge delegation: when a bridge backend and the user opts in, stream
        # HF tensors directly from its export method. Falls back to the hand-rolled
        # registry path for FP8 and LoRA, whose conversion contracts differ.
        use_bridge = (
            self.bridge_cls in ("megatron-bridge", "mcore-bridge")
            and self.mcore_config.use_bridge_for_update_weights
            and not self.quantization_config
            and not self.config.use_lora
        )
        if use_bridge:
            self._update_weights_via_bridge(meta)
        else:
            self._update_weights_via_registry(meta)

        if dist.get_rank() == 0:
            self.rollout_engine.continue_generation()

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

    def _update_weights_via_registry(self, meta: WeightUpdateMeta) -> None:
        """Hand-rolled conversion path via convert_to_hf registry.

        Used for FP8, LoRA, and models with a converter entry. Iterates this PP
        rank's local params, TP-gathers per param, converts to HF layout, and
        bucket-broadcasts to the rollout engine.
        """
        num_moe_experts = self.tf_config.num_moe_experts
        weight_chunked_mem_size = meta.weight_chunked_mem_mb * 1024 * 1024

        buffer_size = 0
        converted_named_tensors = []
        mla_weight_pairs = (
            BailingV3MlaWeightPairs()
            if is_bailing_v3(self.hf_config)
            and getattr(self.hf_config, "q_lora_rank", None) is not None
            else None
        )

        for name, param in get_named_parameters(self.model, num_moe_experts):
            if ".experts." in name and not self.config.use_lora:
                continue
            if self.config.use_lora and (
                ".adapter." not in name or not getattr(param, "requires_grad", False)
            ):
                continue
            buffer_size = self._impl_update_weight_from_distributed(
                meta,
                name,
                param,
                converted_named_tensors,
                buffer_size,
                weight_chunked_mem_size,
                mla_weight_pairs=mla_weight_pairs,
            )

        if mla_weight_pairs is not None:
            mla_weight_pairs.finish()

        # Only pipeline parallel heads CAN contain named tensors here
        if converted_named_tensors:
            self._update_bucket_weights_from_distributed(meta, converted_named_tensors)
        elif self.config.use_lora and self.is_pipeline_parallel_head():
            self.logger.warning(
                "No tensors were collected for distributed update at version %s.",
                meta.version,
            )

        dist.barrier(group=self.cpu_group)

        buffer_size = 0
        named_tensors = []

        for name, param in get_named_parameters(self.model, num_moe_experts):
            if ".experts." not in name or self.config.use_lora:
                continue
            buffer_size = self._impl_update_expert_weight_from_distributed(
                meta,
                name,
                param,
                named_tensors,
                buffer_size,
                weight_chunked_mem_size,
            )

        if named_tensors:
            # This function will early return if not pipeline parallel head
            self._update_bucket_expert_weights_from_distributed(meta, named_tensors)

        dist.barrier(group=self.cpu_group)

    def _update_weights_via_bridge(self, meta: WeightUpdateMeta) -> None:
        """Delegate live weight sync to megatron-bridge.export_hf_weights.

        Streams (hf_name, hf_tensor) directly from the bridge, which handles
        TP/EP/PP gather and layout transformation internally. Each PP rank
        iterates the global parameter set (vs registry path which iterates only
        local layers); non-PP-heads participate in collectives but do not bucket.
        MoE expert weights are yielded inline by the bridge's grouped-export
        path, so no separate second pass is needed.
        """
        weight_chunked_mem_size = meta.weight_chunked_mem_mb * 1024 * 1024
        bucket: list[tuple[str, torch.Tensor]] = []
        bucket_size = 0

        for hf_name, hf_tensor in self.bridge.export_hf_weights(
            self.model,
            cpu=False,
            show_progress=False,
        ):
            if not self.is_pipeline_parallel_head() or hf_tensor is None:
                continue
            size = hf_tensor.numel() * hf_tensor.element_size()
            if bucket_size + size > weight_chunked_mem_size:
                self._update_bucket_weights_from_distributed(meta, bucket)
                bucket_size = 0
            # Some bridges assemble export shards (e.g. PLE) on CPU even with
            # cpu=False. Stage only this bucket, after draining the previous one,
            # so accelerator memory is bounded by the bucket or one large shard.
            bucket.append(
                (
                    hf_name,
                    hf_tensor.to(
                        device=self.device, memory_format=torch.contiguous_format
                    ).contiguous(),
                )
            )
            bucket_size += size

        if bucket:
            self._update_bucket_weights_from_distributed(meta, bucket)

        dist.barrier(group=self.cpu_group)

    @trace_perf("megatron_engine.update_weights_from_disk", category="io")
    def _update_weights_from_disk(self, meta: WeightUpdateMeta) -> None:
        fut = Future()

        if dist.get_rank() == 0:
            self.rollout_engine.pause_generation()
            fut = self.rollout_engine.update_weights_from_disk(meta)

        self._save_model_to_hf(meta.path, self.tokenizer, self.processor)
        # dist.barrier() are called when _save_model_to_hf finished

        if dist.get_rank() == 0:
            update_name = names.update_weights_from_disk(
                self.config.experiment_name,
                self.config.trial_name,
                self.get_version(),
            )
            name_resolve.add(
                update_name, str(datetime.now().timestamp()), keepalive_ttl=120
            )

            fut.result()
            self.rollout_engine.continue_generation()
        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

    def _save_model_to_hf(
        self,
        path: str,
        tokenizer: Any | None = None,
        processor: Any | None = None,
        base_model_path: str | None = None,
    ) -> None:
        assert self.model is not None, "Model is not initialized."
        os.makedirs(path, exist_ok=True)
        restored_mtp = False

        if self.bridge_cls == "megatron-bridge":
            if self.config.is_critic:
                raise ValueError(
                    "Saving critic model is not supported with megatron-bridge."
                )
            if self.config.use_lora:
                self.bridge.save_hf_adapter(
                    self.model,
                    path=path,
                    peft_config=self.bridge_lora,
                    base_model_name_or_path=base_model_path or self.config.path,
                )
            else:
                if self._mtp_head_dropped and os.path.realpath(
                    path
                ) == os.path.realpath(self.bridge.hf_pretrained.state.source.path):
                    raise ValueError(
                        "HF export must not overwrite the frozen MTP source directory"
                    )
                # When the MTP head was dropped (enable_mtp=False), the export
                # yields no mtp.* tensors and strict=True would silently skip
                # every source shard containing an MTP key -- discarding the
                # non-MTP weights packed in those shards (e.g. lm_head).
                # strict=False writes such shards with all present keys, so the
                # export loses only the intentionally dropped MTP weights.
                self.bridge.save_hf_pretrained(
                    self.model,
                    path,
                    source_path=base_model_path,
                    strict=not self._mtp_head_dropped,
                )
        elif self.bridge_cls == "mcore-bridge":
            if self.config.is_critic:
                raise ValueError(
                    "Saving critic model is not supported with mcore-bridge."
                )
            self.bridge.save_weights(self.model, path, cpu_group=self.cpu_group)
            finalize_mcore_bridge_checkpoint(
                self.bridge.model_path,
                path,
                hf_config=self.hf_config,
                language_model_only=self.mcore_config.language_model_only,
                mtp_enabled=self.mcore_config.enable_mtp,
                cpu_group=self.cpu_group,
                tokenizer=tokenizer,
                processor=processor,
            )
            current_platform.synchronize()
            dist.barrier(group=self.cpu_group)
            return
        else:
            if self.mcore_config.use_mbridge_save and not self.config.is_critic:
                source_config = (
                    load_hf_config_snapshot(base_model_path)
                    if dist.get_rank() == 0
                    else None
                )
                # when loading model using AreaL's fast hf load, the safetensor_io is never set
                if (
                    not hasattr(self.bridge, "safetensor_io")
                    or self.bridge.safetensor_io is None
                ):
                    self.bridge.safetensor_io = self.bridge._get_safetensor_io(
                        self.config.path
                    )
                self.bridge.save_weights(models=self.model, weights_path=path)
                if dist.get_rank() == 0:
                    finalize_hf_export(
                        self.bridge.hf_config,
                        path,
                        source_model_path=base_model_path,
                        source_config=source_config,
                    )
            else:
                if self.mcore_config.use_mbridge_save and dist.get_rank() == 0:
                    self.logger.warning(
                        "Native mbridge save cannot exclude the critic ValueHead. "
                        "Using AReaL's fast HF exporter for the critic instead, "
                        "which may increase peak GPU memory."
                    )
                restored_mtp = save_weights_to_hf_with_mbridge_fast(
                    bridge=self.bridge,
                    models=self.model,
                    weights_path=path,
                    base_model_path=base_model_path,
                    max_shard_size_byte=int(3e9),
                    max_workers=None,
                    fp8_direct_convert=self.fp8_direct_convert,
                    is_critic=self.config.is_critic,
                )

            if self.config.is_critic:
                save_critic_value_head(self.model, path)

        if dist.get_rank() == 0:
            if tokenizer is not None:
                tokenizer.save_pretrained(path)
            if processor is not None:
                processor.save_pretrained(path)
            if self._mtp_head_dropped and not self.config.use_lora:
                if self.bridge_cls == "megatron-bridge":
                    from areal.utils.mtp_checkpoint import restore_frozen_mtp_weights

                    # The bridge resolves Hub IDs to the actual local weights.
                    # base_model_path controls exported assets, not provenance.
                    restored_mtp = restore_frozen_mtp_weights(
                        str(self.bridge.hf_pretrained.state.source.path), path
                    )
                # The Ling fast exporter may already have copied the frozen
                # draft layer and finalized its HF config and index.
                if not restored_mtp:
                    self._scrub_mtp_from_saved_config(path)
                    self._rebuild_index_from_saved_shards(path)

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

    @property
    def _mtp_head_dropped(self) -> bool:
        """True when the model declares an MTP head but enable_mtp left it unbuilt."""
        is_bailing_v3_mbridge = self.bridge_cls == "mbridge" and isinstance(
            self.bridge, BailingV3Bridge
        )
        if self.bridge_cls != "megatron-bridge" and not is_bailing_v3_mbridge:
            return False
        if not is_bailing_v3_mbridge and getattr(
            self.mcore_config, "enable_mtp", False
        ):
            return False
        text_config = getattr(self.hf_config, "text_config", self.hf_config)
        return any(
            bool(getattr(text_config, key, 0))
            for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers")
        )

    def _scrub_mtp_from_saved_config(self, path: str) -> None:
        """Zero MTP layer counts in an exported config.json so it matches the
        MTP-stripped weights (the head is dropped when enable_mtp=False)."""
        cfg_path = os.path.join(path, "config.json")
        if not os.path.exists(cfg_path):
            return
        with open(cfg_path) as f:
            cfg = json.load(f)

        def _walk(node: Any) -> bool:
            changed = False
            if isinstance(node, dict):
                for key, value in node.items():
                    if (
                        key in ("mtp_num_hidden_layers", "num_nextn_predict_layers")
                        and value
                    ):
                        node[key] = 0
                        changed = True
                    else:
                        changed |= _walk(value)
            elif isinstance(node, list):
                for item in node:
                    changed |= _walk(item)
            return changed

        if _walk(cfg):
            with open(cfg_path, "w") as f:
                json.dump(cfg, f, indent=2, sort_keys=True)
            self.logger.info(
                "Exported checkpoint is MTP-stripped (enable_mtp=False); "
                "zeroed MTP layer counts in %s.",
                cfg_path,
            )

    def _rebuild_index_from_saved_shards(self, path: str) -> None:
        """Rewrite model.safetensors.index.json from the shard files' actual
        contents. megatron-bridge's strict=False save marks each shard's full
        expected key set as saved, leaving ghost entries for the dropped mtp.*
        tensors and a stale metadata.total_size."""
        index_path = os.path.join(path, "model.safetensors.index.json")
        if not os.path.exists(index_path):
            return
        weight_map: dict[str, str] = {}
        total_size = 0
        for filename in sorted(os.listdir(path)):
            if not filename.endswith(".safetensors"):
                continue
            with open(os.path.join(path, filename), "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            for key, meta in header.items():
                if key == "__metadata__":
                    continue
                weight_map[key] = filename
                begin, end = meta["data_offsets"]
                total_size += end - begin
        with open(index_path) as f:
            index = json.load(f)
        ghosts = set(index.get("weight_map", {})) - set(weight_map)
        index["weight_map"] = weight_map
        index.setdefault("metadata", {})["total_size"] = total_size
        with open(index_path, "w") as f:
            json.dump(index, f, indent=2, sort_keys=True)
        if ghosts:
            self.logger.info(
                "Rebuilt safetensors index from shard contents; removed %d ghost "
                "entries (e.g. %s).",
                len(ghosts),
                sorted(ghosts)[:3],
            )

    def _load_model_from_hf(self, path: str) -> None:
        assert self.model is not None, "Model is not initialized."

        if self.bridge_cls == "megatron-bridge":
            if self.config.is_critic:
                raise ValueError(
                    "Loading critic model is not supported with megatron-bridge."
                )
            # megatron-bridge's load path builds shard-index tensors via
            # ``torch.arange(...)`` to index HF weights that live on CPU. Under
            # the caller's ``with self.device:`` (CUDA) context, those indices
            # become CUDA tensors and the CPU-tensor indexing raises
            # ``RuntimeError: indices should be either on cpu or on the same
            # device as the indexed tensor (cpu)`` — triggered by ChunkedMapping
            # for any model with GDN/Mamba-style conv1d weights (e.g. Qwen3.5).
            # Force CPU as the factory-op default here; tensor data assignment
            # to GPU model params is unaffected (handled by .copy_()).
            with torch.device("cpu"):
                self.bridge.load_hf_weights(self.model, hf_path=path)
        elif self.bridge_cls == "mcore-bridge":
            if self.config.is_critic:
                raise ValueError(
                    "Loading critic model is not supported with mcore-bridge."
                )
            with torch.device("cpu"):
                self.bridge.load_weights(self.model, path)
        else:
            load_weights_from_hf_with_mbridge_fast(
                bridge=self.bridge,
                models=self.model,
                weights_path=path,
                max_workers=None,
                is_critic=self.config.is_critic,
                fp8_direct_convert=self.fp8_direct_convert,
            )

    def _prepare_mb_list(
        self,
        input_: dict[str, Any],
        *,
        allow_transport_padding: bool = False,
    ) -> MicroBatchList:
        if "sft_pack_indices" in input_:
            from areal.dataset.packed_sft import packed_sft_microbatches

            if (
                self.sequence_packing_mode != SequencePackingMode.MODEL_THD
                or self.config.pad_to_maximum
            ):
                raise ValueError(
                    "Packed SFT requires model-owned THD without pad_to_maximum"
                )
            alignment = math.lcm(
                16,
                2
                * self.parallel_strategy.context_parallel_size
                * self.parallel_strategy.tensor_parallel_size,
            )
            batches, groups = packed_sft_microbatches(
                input_,
                self._packed_sft_files,
                self.config.mb_spec,
                alignment,
            )
            ling_sft = (
                self.bridge_cls == "mbridge"
                and self.hf_config.model_type == "bailing_moe_v3_vl"
            )
            pack_alignment = alignment
            preferred_pack_alignment = None
            if (
                self.enable_fp8
                and self.fp8_config.recipe == "blockwise"
                and not self.fp8_config.only_routed_experts_fp8
            ):
                tp = self.parallel_strategy.tensor_parallel_size
                shards = tp * self.parallel_strategy.context_parallel_size
                pack_alignment = 16 * shards
                if ling_sft and tp > 1 and self.tf_config.sequence_parallel:
                    # TE blockwise FP8 all-gather needs 128 rows per SP rank.
                    # Decide per pack so a partial final block never drops a row.
                    preferred_pack_alignment = 128 * shards
            if self.config.mb_spec.max_tokens_per_mb % pack_alignment:
                raise ValueError(
                    f"Packed SFT token budget must be divisible by {pack_alignment}"
                )
            batches = prepare_microbatches_for_sequence_layout(
                batches,
                self.sequence_packing_mode,
                False,
                alignment,
                pack_align_to=pack_alignment,
                preferred_pack_align_to=preferred_pack_alignment,
            )
            for batch, rows in zip(batches.padded_mbs, groups, strict=True):
                batch["sft_pack_indices"] = rows
            if ling_sft:
                from areal.models.mcore.ling_moe import prepare_ling_padding

                for item in batches:
                    prepare_ling_padding(
                        item, sequence_parallel=self.tf_config.sequence_parallel
                    )
            return batches
        assert "attention_mask" in input_ and "input_ids" in input_
        # Parallel sizes
        pp_size = self.parallel_strategy.pipeline_parallel_size
        cp_size = self.parallel_strategy.context_parallel_size
        tp_size = self.parallel_strategy.tensor_parallel_size
        if self.enable_tree_training:
            assert cp_size == 1, (
                "Context parallelism is not supported in tree training."
            )
            mb_list = build_packed_tree_batch(
                input_,
                mb_spec=self.config.mb_spec,
                pad_to_maximum=self.config.pad_to_maximum,
                dp_group=self.data_parallel_group,
                parallel_size=tp_size,
            )
            recommended_min_n_mbs = 2 * pp_size if pp_size > 1 else 1
            self.logger.info(
                f"Packed tree #microbatch: {len(mb_list)}, microbatch #tokens: {mb_list.group_lens}, "
                f"padded to: {mb_list.padded_to_lengths}, padding lengths: {mb_list.padding_lengths}."
            )
            if len(mb_list) < recommended_min_n_mbs:
                self.logger.warning(
                    f"Number of tree micro-batches ({len(mb_list)}) is less than recommended"
                    f" minimum ({recommended_min_n_mbs}) to avoid pipeline bubbles."
                )
            # The schedule only consumes mbs/padded_mbs and metadata. Releasing
            # the original dense batch avoids retaining a third CPU copy.
            mb_list.data = {}
            return mb_list
        if (
            self.bridge_cls == "mcore-bridge"
            and self.hf_config.model_type == "qwen4_exp"
        ):
            from areal.engine.megatron_utils.qwen4_exp_mrope import (
                prepare_qwen4_exp_mrope_inputs,
            )

            input_ = prepare_qwen4_exp_mrope_inputs(
                input_,
                hf_config=self.hf_config,
                processor=self.processor,
                language_model_only=self.mcore_config.language_model_only,
            )
            if (
                input_.get("position_ids") is not None
                and input_["position_ids"].ndim == 3
                and self.tf_config.position_embedding_type != "mrope"
            ):
                raise ValueError(
                    "Qwen4Exp vision inputs require mrope in the Megatron model config."
                )
        elif not self.is_vision_model:
            input_ = amend_position_ids(input_)
        # Split the input into micro-batches
        # NOTE: Here we use 2*pp_size in forward to align logprob precision
        # TODO: Performance check
        min_n_mbs = (
            2 * pp_size if pp_size > 1 else 1
        )  # avoid pipeline bubbles in training
        if self.config.mb_spec.max_tokens_per_mb is None and not getattr(
            self, "_warned_unbounded_microbatch", False
        ):
            self.logger.warning(
                "Megatron CPU streaming bounds full-batch input residency, but "
                "mb_spec.max_tokens_per_mb is unset. A growing batch can still "
                "form a growing microbatch and increase activation memory."
            )
            self._warned_unbounded_microbatch = True
        # NOTE: self.config.mb_spec.max_tokens_per_mb determines
        # the expected **total** number of tokens per micro-batch **in the forward pass**.
        # The micro batch list splitted here will be splitted to each
        # context parallel rank, so the total number of tokens per
        # GPU in a forward pass here will be `max_tokens_per_mb / cp_size`.
        requested_n_mbs = max(min_n_mbs, self.config.mb_spec.n_mbs)
        divisor = pp_size
        if allow_transport_padding:
            real_groups = (
                input_["attention_mask"].shape[0] // self.config.mb_spec.granularity
            )
            # Non-interleaved 1F1B can drain a partial pipeline. With a single
            # DP replica all stages see the same batch. Rounding up here can
            # require more nonempty microbatches than there are real groups.
            if (
                real_groups % pp_size
                and self.parallel_strategy.data_parallel_size == 1
                and (self.mcore_config.virtual_pipeline_parallel_size or 1) == 1
            ):
                divisor = 1
            requested_n_mbs = nonempty_microbatch_target(
                requested_n_mbs, real_groups, divisor, min_n_mbs
            )
        mb_spec = MicroBatchSpec.new(
            self.config.mb_spec,
            n_mbs=requested_n_mbs,
            n_mbs_divisor=divisor,
        )
        # Account for the per-sequence padding required by context/sequence
        # parallelism while allocating micro-batches. Otherwise a group that is
        # within max_tokens_per_mb before alignment can exceed it in the forward.
        align_to_multiple_of = tp_size * cp_size * 2 if cp_size > 1 else tp_size
        pack_align_to = None
        if self.enable_fp8:
            fp8_alignment = DEFAULT_VECTORIZED_ALIGNMENT_BYTES
            if (
                self.fp8_config.recipe == "blockwise"
                and not self.fp8_config.only_routed_experts_fp8
            ):
                # TE validates local SP rows before all-gather. Blockwise wgrad
                # also needs 16-row alignment after CP partitioning.
                fp8_alignment = 16 * tp_size * cp_size
                if (
                    self.sequence_packing_mode == SequencePackingMode.MODEL_THD
                    and not self.config.pad_to_maximum
                ):
                    limit = mb_spec.max_tokens_per_mb
                    # Prefer whole 128-row SP quantization blocks when this
                    # does not lower the configured microbatch capacity.
                    block = 128 * tp_size * cp_size
                    if tp_size > 1 and (limit is None or limit % block == 0):
                        fp8_alignment = block
                    pack_align_to = math.lcm(align_to_multiple_of, fp8_alignment)
                    if limit is not None:
                        budget = limit - limit % pack_align_to
                        if not budget:
                            raise ValueError(
                                f"max_tokens_per_mb={limit} is smaller than the "
                                f"FP8 pack alignment {pack_align_to}"
                            )
                        mb_spec = MicroBatchSpec.new(mb_spec, max_tokens_per_mb=budget)
            if pack_align_to is None:
                align_to_multiple_of = math.lcm(align_to_multiple_of, fp8_alignment)
        mb_list = split_padded_tensor_dict_into_mb_list(
            input_,
            mb_spec,
            group=mpu.get_data_parallel_group(),
            seq_align_to=align_to_multiple_of,
            padded=self.sequence_packing_mode == SequencePackingMode.PADDED,
            allow_transport_padding=allow_transport_padding,
        )
        mb_list.mbs = [pack_tensor_dict(mb) for mb in mb_list.mbs]
        # Project each micro-batch to the model's sequence layout. Wrapper-owned
        # THD can use a trailing padding segment to reduce memory fragmentation;
        # The default BSHD/model-owned THD path cannot, because reconstruction
        # would turn that segment into a synthetic batch row. Every layout
        # still aligns each real sequence for Megatron parallelism.
        assert self.sequence_packing_mode is not None
        mb_list = prepare_microbatches_for_sequence_layout(
            mb_list,
            sequence_packing_mode=self.sequence_packing_mode,
            pad_to_maximum=self.config.pad_to_maximum,
            seq_align_to=align_to_multiple_of,
            pack_align_to=pack_align_to,
        )
        self.logger.info(
            f"#microbatch: {len(mb_list.group_lens)}, microbatch #tokens: {mb_list.group_lens}, "
            f"aligned to: {mb_list.align_to_lengths}, padded to: {mb_list.padded_to_lengths}, "
            f"padding lengths: {mb_list.padding_lengths}."
        )
        # Modern model implementations takes a dict as the input.
        # This eliminates a bug of Qwen2.5-VL for transformers<=4.53.1
        for i, mb in enumerate(mb_list.mbs):
            mb_list.mbs[i] = dict(**mb)
        for i, mb in enumerate(mb_list.padded_mbs):
            mb_list.padded_mbs[i] = dict(**mb)
        for mb in mb_list.mbs:
            mb["max_seqlen"] = int(mb["max_seqlen"])
        for mb in mb_list.padded_mbs:
            mb["max_seqlen"] = int(mb["max_seqlen"])

        # Keep shared CPU vision tensors on the forward side. Concatenate only
        # when forward_step consumes a microbatch, avoiding a second full batch
        # of pixels while the microbatch list waits for the schedule.
        if self.is_vision_model:
            for mb, padded_mb in zip(mb_list.mbs, mb_list.padded_mbs):
                if has_multi_modal_tensors((mb, padded_mb)):
                    if "multi_modal_input" in mb:
                        padded_mb["multi_modal_input"] = mb["multi_modal_input"]
                    # Drop stale batched fields that eager extraction would
                    # overwrite; do not retain another batch of pixels while
                    # deferring the concatenation. Top-level-only fields stay.
                    images = padded_mb.get("multi_modal_input") or ()
                    for key in _VLM_FORWARD_KEYS:
                        if any(key in image for image in images):
                            padded_mb.pop(key, None)
                    for key in list(mb):
                        if _is_multi_modal_payload_key(key):
                            mb.pop(key)
                else:
                    # VLM text-only/empty-image microbatches retain the eager
                    # preparation path; they need no lazy vision assembly.
                    extract_vision_from_multi_modal(mb, padded_mb)

        # No Megatron schedule or output reordering path consumes the original
        # dense batch after packing. Keep only the CPU microbatch sources.
        mb_list.data = {}

        return mb_list

    def _compute_logprobs_and_loss(
        self,
        output: torch.Tensor | ChunkedLMHeadOutput,
        inputs: dict[str, Any],
        loss_fn: LossFunction,
        loss_weight_fn: LossNormalizer,
        total_loss_weight: LossValue | None,
        loss_multiplier: float | torch.Tensor = 1.0,
        per_token_loss: bool = False,
        total_token_count: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        local_weight = compute_microbatch_loss_weight(inputs, loss_weight_fn)
        native_named = per_token_loss and isinstance(local_weight, dict)
        if native_named and total_token_count is None:
            raise ValueError("Native named losses require prepared total token counts")
        if per_token_loss:
            if native_named:
                if inputs.get(TRANSPORT_DUMMY_KEY) is True:
                    token_count = total_token_count.new_zeros(())
                elif "loss_mask" not in inputs:
                    raise ValueError(
                        "Native named losses require an explicit loss_mask"
                    )
                else:
                    token_count = inputs["loss_mask"].count_nonzero()
            else:
                token_count = self._per_token_count(inputs, local_weight)
        if inputs.get(TRANSPORT_DUMMY_KEY) is True or (
            isinstance(local_weight, torch.Tensor) and local_weight == 0
        ):
            connected_output = (
                output.logprobs if isinstance(output, ChunkedLMHeadOutput) else output
            )
            loss = connected_output.float().mean() * 0.0
            if native_named:
                return scale_named_loss_for_native(
                    loss,
                    token_count,
                    total_token_count,
                    mpu.get_context_parallel_world_size(),
                    mpu.get_context_parallel_rank(),
                )
            if per_token_loss:
                return self._build_per_token_loss_output(
                    loss, local_weight, loss_multiplier, token_count=token_count
                )
            return loss

        if self.config.is_critic and self.enable_tree_training:
            raise NotImplementedError(
                "Tree training with critic model is not supported yet."
            )
        if not self.config.is_critic:
            sc_kwargs = {}
            cp_padded_cu_seqlens = inputs.get("_cp_padded_cu_seqlens")
            if getattr(self.config, "use_score_centering", False):
                if self.enable_tree_training or isinstance(output, ChunkedLMHeadOutput):
                    raise ValueError(
                        "Score centering requires ordinary packed Megatron logits."
                    )
                from areal.utils.score_centering import (
                    resolve_score_centering_rejection,
                    score_centering_logprobs,
                )

                labels = inputs.get("_cp_local_labels")
                if labels is None:
                    labels = torch.roll(inputs["input_ids"], shifts=-1, dims=-1)
                ids = inputs.get(
                    "_cp_local_sampler_head_ids", inputs["sampler_head_ids"]
                )
                q = inputs.get(
                    "_cp_local_sampler_head_logprobs", inputs["sampler_head_logprobs"]
                )
                if (
                    ids.ndim != 2
                    or ids.shape[0] != output.shape[0]
                    or ids.shape != q.shape
                ):
                    raise ValueError(
                        "Packed sampler heads must have shape [real_tokens, K]."
                    )
                logprobs, entropy, correction = score_centering_logprobs(
                    output,
                    labels,
                    ids,
                    q,
                    chunk_size=self.config.logprobs_chunk_size,
                    **resolve_score_centering_rejection(
                        getattr(self.config, "rejection_sampling", None)
                    ),
                    tp_group=mpu.get_tensor_model_parallel_group()
                    if mpu.get_tensor_model_parallel_world_size() > 1
                    else None,
                    vocab_size=lang_config(self.hf_config).vocab_size,
                )
                sc_kwargs["sc_correction"] = correction
                vocab_min_logits = output.detach().min(-1).values.float()
                vocab_max_logits = output.detach().max(-1).values.float()
                vocab_mean_logits = output.detach().mean(-1, dtype=torch.float32)
                vocab_norm_logits = torch.linalg.vector_norm(
                    output.detach(),
                    dim=-1,
                    dtype=torch.float64
                    if output.dtype == torch.float64
                    else torch.float32,
                ).float()
            elif self.enable_tree_training:
                # Handle dummy trie (empty tree for DP synchronization)
                # When trie has no sequences, return zero loss with grad connection
                trie_node = inputs.get("trie_node")
                if trie_node is None or not trie_node.all_sequence_ids:
                    # Return zero loss that maintains gradient connection to output
                    # This ensures backward() works correctly for distributed synchronization
                    loss = output.float().mean() * 0.0
                    if native_named:
                        return scale_named_loss_for_native(
                            loss,
                            token_count,
                            total_token_count,
                            mpu.get_context_parallel_world_size(),
                            mpu.get_context_parallel_rank(),
                        )
                    if per_token_loss:
                        return self._build_per_token_loss_output(
                            loss, local_weight, loss_multiplier, token_count=token_count
                        )
                    return loss

                # For tree training, use gather_packed_tree_vocab_stats to properly
                # unpack vocab stats from tree structure back to per-sequence format.
                # This is necessary because the logits are in packed tree format where
                # multiple sequences share prefix positions.
                vocab_min_logits, vocab_max_logits = gather_packed_tree_vocab_stats(
                    output, trie_node
                )
                # Tree training only supports packed min/max vocab stats; mean/norm
                # would need per-sequence unpacking, so leave them unset.
                vocab_mean_logits = None
                vocab_norm_logits = None
                logprobs, entropy = gather_packed_tree_logprobs_entropy(
                    output,
                    trie_node,
                    inputs["input_ids"],
                    temperature=self.config.temperature,
                    tp_group=mpu.get_tensor_model_parallel_group()
                    if mpu.get_tensor_model_parallel_world_size() > 1
                    else None,
                    chunk_size=self.config.logprobs_chunk_size,
                )
            else:
                if isinstance(output, ChunkedLMHeadOutput):
                    (
                        logprobs,
                        entropy,
                        vocab_min_logits,
                        vocab_max_logits,
                        vocab_mean_logits,
                        vocab_norm_logits,
                    ) = output
                else:
                    head = inputs.get("_sft_head")
                    dense_rows = inputs.get("_cp_dense_rows")
                    cp_local_labels = inputs.get("_cp_local_labels")
                    if head is not None:
                        labels = head.labels
                    elif dense_rows is not None:
                        labels = dense_rows.labels
                    elif cp_local_labels is not None:
                        labels = cp_local_labels
                    else:
                        labels = torch.roll(inputs["input_ids"], shifts=-1, dims=-1)
                    # The fused Megatron loss path destructively reuses FP32 logits as
                    # softmax/dlogits storage, so diagnostics must consume logits first.
                    vocab_min_logits = output.detach().min(-1).values.float()
                    vocab_max_logits = output.detach().max(-1).values.float()
                    vocab_mean_logits = output.detach().mean(-1, dtype=torch.float32)
                    vocab_norm_logits = torch.linalg.vector_norm(
                        output.detach(), dim=-1, dtype=torch.float32
                    )
                    logprobs, entropy = gather_logprobs_entropy(
                        output,
                        labels,
                        temperature=self.config.temperature,
                        tp_group=mpu.get_tensor_model_parallel_group()
                        if mpu.get_tensor_model_parallel_world_size() > 1
                        else None,
                        chunk_size=self.config.logprobs_chunk_size,
                        reuse_logits=_reuse_chunked_logits_storage(
                            self.mcore_config.enable_chunked_logits,
                            self.mcore_config.entropy_requires_grad,
                        ),
                    )
                    if head is not None or dense_rows is not None:
                        from areal.models.mcore.ling_sft_head import (
                            restore_dense_rows,
                            restore_supervised_rows,
                        )

                        scalars = (
                            logprobs,
                            entropy,
                            vocab_min_logits,
                            vocab_max_logits,
                            vocab_mean_logits,
                            vocab_norm_logits,
                        )
                        if head is not None:
                            restored = restore_supervised_rows(head, *scalars)
                        else:
                            restored = restore_dense_rows(dense_rows, *scalars)
                            inputs = {
                                k: v for k, v in inputs.items() if k != "_cp_dense_rows"
                            }
                        (
                            logprobs,
                            entropy,
                            vocab_min_logits,
                            vocab_max_logits,
                            vocab_mean_logits,
                            vocab_norm_logits,
                        ) = restored
            if cp_padded_cu_seqlens is not None:
                logprobs = reassemble_cp_packed_logprobs(logprobs, cp_padded_cu_seqlens)
                entropy = reassemble_cp_packed_logprobs(entropy, cp_padded_cu_seqlens)
                vocab_min_logits = reassemble_cp_packed_logprobs(
                    vocab_min_logits, cp_padded_cu_seqlens
                )
                vocab_max_logits = reassemble_cp_packed_logprobs(
                    vocab_max_logits, cp_padded_cu_seqlens
                )
                vocab_mean_logits = reassemble_cp_packed_logprobs(
                    vocab_mean_logits, cp_padded_cu_seqlens
                )
                vocab_norm_logits = reassemble_cp_packed_logprobs(
                    vocab_norm_logits, cp_padded_cu_seqlens
                )
                cp_padding_length = inputs.get("_cp_padding_length", 0)
                cp_old_cu_seqlens = inputs.get("_cp_old_cu_seqlens")
                logprobs = unpad_logits(
                    logprobs,
                    cp_padding_length,
                    cp_padded_cu_seqlens,
                    cp_old_cu_seqlens,
                )
                entropy = unpad_logits(
                    entropy,
                    cp_padding_length,
                    cp_padded_cu_seqlens,
                    cp_old_cu_seqlens,
                )
                vocab_min_logits = unpad_logits(
                    vocab_min_logits,
                    cp_padding_length,
                    cp_padded_cu_seqlens,
                    cp_old_cu_seqlens,
                )
                vocab_max_logits = unpad_logits(
                    vocab_max_logits,
                    cp_padding_length,
                    cp_padded_cu_seqlens,
                    cp_old_cu_seqlens,
                )
                vocab_mean_logits = unpad_logits(
                    vocab_mean_logits,
                    cp_padding_length,
                    cp_padded_cu_seqlens,
                    cp_old_cu_seqlens,
                )
                vocab_norm_logits = unpad_logits(
                    vocab_norm_logits,
                    cp_padding_length,
                    cp_padded_cu_seqlens,
                    cp_old_cu_seqlens,
                )
                if "sc_correction" in sc_kwargs:
                    sc_kwargs["sc_correction"] = unpad_logits(
                        reassemble_cp_packed_logprobs(
                            sc_kwargs["sc_correction"], cp_padded_cu_seqlens
                        ),
                        cp_padding_length,
                        cp_padded_cu_seqlens,
                        cp_old_cu_seqlens,
                    )
                inputs = {k: v for k, v in inputs.items() if not k.startswith("_cp_")}

            loss = loss_fn(
                logprobs,
                entropy,
                inputs,
                vocab_min_logits=vocab_min_logits,
                vocab_max_logits=vocab_max_logits,
                vocab_mean_logits=vocab_mean_logits,
                vocab_norm_logits=vocab_norm_logits,
                **sc_kwargs,
            )
        else:
            values = output.squeeze(-1)
            loss = loss_fn(values, inputs)

        if native_named:
            assert total_loss_weight is not None
            return scale_named_loss_for_native(
                normalize_loss(loss, local_weight, total_loss_weight),
                token_count,
                total_token_count,
                mpu.get_context_parallel_world_size(),
                mpu.get_context_parallel_rank(),
            )
        if per_token_loss:
            return self._build_per_token_loss_output(
                loss, local_weight, loss_multiplier, token_count=token_count
            )
        assert total_loss_weight is not None
        return normalize_loss(loss, local_weight, total_loss_weight, loss_multiplier)

    def _build_per_token_loss_output(
        self,
        loss: torch.Tensor,
        loss_weight: torch.Tensor,
        loss_multiplier: float | torch.Tensor,
        *,
        token_count: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Preserve external loss weights and MCore's auxiliary token denominator.

        Main numerators are replicated across CP, so divide them evenly. Split
        original integer token counts exactly; MCore sums these over DP+CP and
        divides all gradients by their total. The T/W multiplier compensates
        only the main objective, leaving auxiliary normalization unchanged.
        """
        token_count = token_count.detach().to(device=loss.device, dtype=torch.int64)
        cp_size = mpu.get_context_parallel_world_size()
        cp_rank = mpu.get_context_parallel_rank()
        local_tokens = torch.div(token_count, cp_size, rounding_mode="floor")
        remainder = torch.remainder(token_count, cp_size)
        local_tokens = local_tokens + (remainder > cp_rank).to(local_tokens.dtype)
        loss_weight = loss_weight.detach().to(device=loss.device, dtype=loss.dtype)
        loss_numerator = loss * loss_weight * loss_multiplier / cp_size
        return loss_numerator, local_tokens

    def _compute_forward_result(
        self,
        output: torch.Tensor | ChunkedLMHeadOutput,
        inputs: dict[str, Any],
    ) -> torch.Tensor | dict[int, torch.Tensor]:
        if self.config.is_critic and self.enable_tree_training:
            raise NotImplementedError(
                "Tree training with critic model is not supported yet."
            )
        if not self.config.is_critic:
            if isinstance(output, ChunkedLMHeadOutput):
                return self._reassemble_cp_forward_scalars(output.logprobs, inputs)
            if self.enable_tree_training:
                logprobs = _gather_packed_tree_logprobs(
                    output,
                    inputs["trie_node"],
                    inputs["input_ids"],
                    temperature=self.config.temperature,
                    tp_group=mpu.get_tensor_model_parallel_group()
                    if mpu.get_tensor_model_parallel_world_size() > 1
                    else None,
                    chunk_size=self.config.logprobs_chunk_size,
                )
                return logprobs
            labels = inputs.get("_cp_local_labels")
            if labels is None:
                labels = torch.roll(inputs["input_ids"], shifts=-1, dims=-1)
            logprobs = gather_logprobs(
                output,
                labels,
                temperature=self.config.temperature,
                tp_group=mpu.get_tensor_model_parallel_group()
                if mpu.get_tensor_model_parallel_world_size() > 1
                else None,
                chunk_size=self.config.logprobs_chunk_size,
            )
            return self._reassemble_cp_forward_scalars(logprobs, inputs)
        else:
            values = output.squeeze(-1)
            return self._reassemble_cp_forward_scalars(values, inputs)

    @staticmethod
    def _reassemble_cp_forward_scalars(
        local_values: torch.Tensor, inputs: dict[str, Any]
    ) -> torch.Tensor:
        """Reassemble CP token scalars without ever gathering vocabulary logits."""
        padded_cu_seqlens = inputs.get("_cp_padded_cu_seqlens")
        if padded_cu_seqlens is None:
            return local_values
        values = reassemble_cp_packed_logprobs(local_values, padded_cu_seqlens)
        return unpad_logits(
            values,
            inputs.get("_cp_padding_length", 0),
            padded_cu_seqlens,
            inputs.get("_cp_old_cu_seqlens"),
        )

    def assert_mopd_runtime_topology(self) -> None:
        """Verify that MOPD scoring uses the configured MCore pipeline size."""
        configured_pp_size = self.parallel_strategy.pipeline_parallel_size
        runtime_pp_size = mpu.get_pipeline_model_parallel_world_size()
        if runtime_pp_size != configured_pp_size:
            raise RuntimeError(
                "MOPD compute_logp pipeline topology mismatch: "
                f"configured PP={configured_pp_size}, runtime PP={runtime_pp_size}"
            )


# =============================================================================
# Algorithm-specific Megatron Engines
# =============================================================================


class MegatronScoringEngine(MegatronEngine):
    """Forward-only Megatron engine used by persistent MOPD teachers."""

    def __init__(self, config: MOPDTeacherEngineConfig):
        super().__init__(config)

    @torch.no_grad()
    def compute_logp(self, data: list[dict[str, Any]]) -> list[torch.Tensor] | None:
        return batched_call(self._compute_logp, data)

    def _compute_logp(self, data: dict[str, Any]) -> torch.Tensor | None:
        self.eval()
        return self.forward(
            input_=data,
            aggregate_fn=lambda xs: torch.cat(xs, dim=-1),
        )

    @classmethod
    def as_controller(
        cls,
        config: MOPDTeacherEngineConfig,
        scheduler: Scheduler,
    ):
        from areal.trainer.mopd.scoring import MOPDTeacherController

        return MOPDTeacherController(
            train_engine=cls,
            config=config,
            scheduler=scheduler,
        )


class MegatronPPOActor(MegatronEngine):
    """PPO Actor implementation using Megatron backend."""

    def __init__(self, config: PPOActorConfig):
        from areal.trainer.ppo.actor import PPOActor

        super().__init__(config)
        self.actor = PPOActor(config, self)

    def initialize(
        self,
        addr: str | None,
        ft_spec: FinetuneSpec,
        *args,
        **kwargs,
    ) -> None:
        super().initialize(addr, ft_spec, *args, **kwargs)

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

    def aggregate_mopd_targets(self, *args, **kwargs):
        return self.actor.aggregate_mopd_targets(*args, **kwargs)

    def ppo_update(self, *args, **kwargs) -> None:
        self.actor.ppo_update(*args, **kwargs)

    @classmethod
    def as_controller(cls, config: PPOActorConfig, scheduler: Scheduler):
        if config._version == "v2":
            from areal.trainer.ppo.actor import PPOActorControllerV2

            return PPOActorControllerV2(
                train_engine=cls,
                config=config,
                scheduler=scheduler,
            )

        from areal.trainer.ppo.actor import PPOActorController

        return PPOActorController(train_engine=cls, config=config, scheduler=scheduler)


class MegatronPPOCritic(MegatronEngine):
    """PPO Critic implementation using Megatron backend."""

    def __init__(self, config: PPOCriticConfig):
        from areal.trainer.ppo.critic import PPOCritic

        super().__init__(config)
        self.critic = PPOCritic(config, self)

    @torch.no_grad()
    def compute_values(self, *args, **kwargs) -> torch.Tensor:
        return self.critic.compute_values(*args, **kwargs)

    def ppo_update(self, *args, **kwargs) -> None:
        self.critic.ppo_update(*args, **kwargs)

    @classmethod
    def as_controller(cls, config: PPOCriticConfig, scheduler: Scheduler):
        if config._version == "v2":
            from areal.trainer.ppo.critic import PPOCriticControllerV2

            return PPOCriticControllerV2(
                train_engine=cls,
                config=config,
                scheduler=scheduler,
            )

        from areal.trainer.ppo.critic import PPOCriticController

        return PPOCriticController(train_engine=cls, config=config, scheduler=scheduler)


class MegatronLMEngine(MegatronEngine):
    """Language model engine for SFT using Megatron backend."""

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


class MegatronRWEngine(MegatronEngine):
    """Reward model engine using Megatron backend."""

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


class MegatronDPOEngine(MegatronEngine):
    """DPO training engine using Megatron backend."""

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
