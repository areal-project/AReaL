# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
# Module-level code (MindSpeed adaptor init) must precede other imports.

from __future__ import annotations

import dataclasses
import functools
import gc
import importlib.util
import math
import os
import re
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from datetime import datetime
from typing import TYPE_CHECKING, Any

import areal.engine.megatron_utils.ascend_log_patches  # noqa: F401 isort: skip  # before MindSpeed
from areal.utils.torch_npu_compat import import_mindspeed_adaptor  # isort: skip
import areal.engine.megatron_utils.triton_l2norm_patch  # noqa: F401 isort: skip  # before MindSpeed: fast GDN l2norm
from areal.engine.megatron_utils.mindspeed_args_patch import (
    ensure_mindspeed_args_sanitized,
)  # isort: skip

import_mindspeed_adaptor()
ensure_mindspeed_args_sanitized()

# Install the Transformer Engine import shim before the first ``import mbridge``.
import areal.utils.mbridge_compat  # noqa: F401, I001  # isort: skip

import mbridge

# Apply compatibility that depends on mbridge classes being defined.
areal.utils.mbridge_compat.apply_post_mbridge()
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
from megatron.core.utils import get_model_config
from omegaconf import OmegaConf
from torch import nn
from torchdata.stateful_dataloader import StatefulDataLoader
from transformers import PretrainedConfig

import areal.models.mcore.bailing_moe_bridge  # noqa: F401  # register bridge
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
from areal.engine.awex_writer import AwexMegatronWriterAdapter
from areal.engine.core import (
    aggregate_eval_losses,
    compute_total_loss_weight,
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
    resolve_sequence_packing_mode,
    validate_context_parallel_mode,
)
from areal.engine.megatron_utils.checkpointer import MegatronCheckpointManager
from areal.engine.megatron_utils.deterministic import set_deterministic_algorithms
from areal.engine.megatron_utils.fp8 import FP8BlockwiseTensorHelper
from areal.engine.megatron_utils.megatron import (
    all_gather_param,
    convert_to_hf,
    get_named_parameters,
    get_named_parameters_lora_merged,
    patch_torch_all_gather_object,
    remove_padding,
)
from areal.engine.megatron_utils.megatron_lora import (
    get_vllm_lora_target_modules,
    normalize_bridge_lora_name,
    patch_mbridge_name_mapping,
)
from areal.engine.megatron_utils.packed_context_parallel import (
    _is_multi_modal_payload_key,
    extract_vision_from_multi_modal,
    packed_context_parallel_forward,
    reassemble_cp_packed_logprobs,
    split_packed_seqs_for_context_parallel,
)
from areal.engine.megatron_utils.pipeline_parallel import (
    PipelineParallelLayerLayout,
    configure_pipeline_layer_splits,
)
from areal.infra.dist_rollout import DistRolloutCoordinator
from areal.infra.platforms import current_platform, is_npu_available
from areal.models.mcore.hf_load import load_weights_from_hf_with_mbridge_fast
from areal.models.mcore.hf_save import (
    save_critic_value_head,
    save_weights_to_hf_with_mbridge_fast,
)
from areal.models.mcore.registry import (
    make_hf_and_mcore_config,
    make_mcore_model,
    unwrap_to_gpt_model,
)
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
    MicroBatchItem,
    MicroBatchList,
    amend_position_ids,
    broadcast_tensor,
    concat_batch,
    pack_tensor_dict,
    pad_mb_list,
    split_batch,
    split_padded_tensor_dict_into_mb_list,
    unpad_logits,
)
from areal.utils.functional import gather_logprobs, gather_logprobs_entropy
from areal.utils.hf_utils import load_hf_processor_and_tokenizer, load_hf_tokenizer
from areal.utils.lock import DistributedLock
from areal.utils.network import find_free_ports, format_host_for_url, gethostip
from areal.utils.offload import is_tms_enabled, torch_memory_saver
from areal.utils.perf_tracer import trace_perf, trace_scope
from areal.utils.seeding import get_seed

logger = logging.getLogger("MegatronEngine")

if TYPE_CHECKING:
    from megatron.bridge.peft.lora import LoRA as MegatronBridgeLoRA

    from areal.api import Scheduler
    from areal.api.cli_args import DPOEngineConfig, PPOActorConfig, PPOCriticConfig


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
    del npu_available
    if not enable_chunked_logits:
        return
    if enable_tree_training:
        raise NotImplementedError("AReaL LM Head does not support tree training")


def _supports_chunked_lm_head_layout(
    *,
    model_type: str,
    is_vision_model: bool,
    use_padded_seq: bool,
    use_model_packed_seq: bool,
    has_vision_inputs: bool,
) -> bool:
    if has_vision_inputs:
        return False
    if not is_vision_model or use_padded_seq:
        return True
    # Qwen3.5/Qwen3.6 checkpoints use the Qwen3.5 model types. Their
    # model-owned THD output remains token-aligned for text-only batches.
    return use_model_packed_seq and is_qwen3_5_model(model_type)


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
    def __init__(self, config: TrainEngineConfig):
        self.config = config
        self.hf_config: PretrainedConfig
        self.tf_config: TransformerConfig
        self.model: _MegatronModelList | None = None
        self.dtype = getattr(torch, self.config.dtype)
        self.device = None
        self.optimizer_config = config.optimizer
        self.mcore_config = config.megatron
        self.mindspeed_config = config.mindspeed
        self.parallel_strategy = None
        self.optimizer = None
        self.lr_scheduler = None
        self.bridge = None
        self._frozen_mtp_state = None
        self.process_group_initialized = False
        self._initialized = False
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
        self.moe_token_dispatcher_type = (
            self.mindspeed_config.validate_moe_token_dispatcher(self.bridge_cls)
            if is_npu_available
            else self.mcore_config.moe_token_dispatcher_type
        )
        if is_npu_available:
            for name, default in (
                ("moe_permute_fusion", False),
                ("moe_token_dispatcher_type", "alltoall"),
            ):
                value = getattr(self.mcore_config, name)
                if value != default:
                    logger.warning(
                        "Ignoring non-default megatron.%s=%r on NPU; using mindspeed.%s=%r.",
                        name,
                        value,
                        name,
                        getattr(self.mindspeed_config, name),
                    )
        elif self.bridge_cls == "megatron-bridge":
            if self.moe_token_dispatcher_type != "alltoall":
                logger.warning(
                    "Ignoring megatron.moe_token_dispatcher_type=%r for Megatron Bridge; using 'alltoall'.",
                    self.moe_token_dispatcher_type,
                )
            self.moe_token_dispatcher_type = "alltoall"
        if self.bridge_cls == "megatron-bridge" and is_npu_available:
            # On NPU, megatron-bridge runs from source on PYTHONPATH (the wheels
            # have CUDA-only deps), so require the package rather than block it.
            if importlib.util.find_spec("megatron.bridge") is None:
                raise ValueError(
                    "bridge_type='megatron-bridge' on NPU requires the "
                    "Megatron-Bridge source tree on PYTHONPATH. Use "
                    "bridge_type='mbridge' instead."
                )
        self.bridge_lora: MegatronBridgeLoRA | None = None
        self.is_vision_model: bool = False
        self.sequence_packing_mode: SequencePackingMode | None = None
        self.use_model_packed_seq: bool = False
        self.processor = None
        self.awex_writer: AwexMegatronWriterAdapter | None = None
        self.lora_mode = self.config.use_lora or self.config.use_merged_lora

        self.released_tags: set[str] = set()

    def create_process_group(self, parallel_strategy: ParallelStrategy | None = None):
        if parallel_strategy is None:
            parallel_strategy = ParallelStrategy()
        self.parallel_strategy = self._make_parallel_strategy(parallel_strategy)
        # need to patch mindspeed here as it needs access to parallel strategy to init various internal groups
        # as well as patch depending on parallelism sizes
        self._patch_mindspeed(parallel_strategy)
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

    def _create_megatron_bridge_lora_hook(self):
        """Create a hook that injects LoRA before mixed precision and DDP wrapping."""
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
        from megatron.bridge.peft.lora import LoRA as MegatronBridgeLoRA

        from areal.engine.megatron_utils.megatron_bridge_patches import (
            patch_qwen35_hybrid_lora_specs,
        )

        if is_qwen3_5_model(self.hf_config.model_type):
            patch_qwen35_hybrid_lora_specs()

        self.bridge_lora = MegatronBridgeLoRA(
            target_modules=target_modules,
            dim=self.config.lora_rank,
            alpha=self.config.lora_alpha,
            dropout=self.config.lora_dropout,
        )

        def apply_lora(model):
            model = self.bridge_lora(model, training=True)
            self.bridge_lora.set_params_to_save(model)
            total_params = sum(
                param.numel() for chunk in model for param in chunk.parameters()
            )
            trainable_params = sum(
                param.numel()
                for chunk in model
                for param in chunk.parameters()
                if param.requires_grad
            )
            self.logger.info(
                "Applied Megatron Bridge LoRA before DDP wrapping: "
                "target_modules=%s, rank=%s, alpha=%s, trainable=%s/%s (%.4f%%)",
                target_modules,
                self.config.lora_rank,
                self.config.lora_alpha,
                trainable_params,
                total_params,
                100.0 * trainable_params / max(total_params, 1),
            )
            return model

        return apply_lora

    def _apply_merged_lora(self) -> None:
        """Inject PEFT LoRA layers while retaining full-weight synchronization."""
        assert self.model is not None, "Model must be initialized before applying LoRA."
        from peft import LoraConfig, get_peft_model

        config = {
            "num_layers": self.hf_config.num_hidden_layers,
            "hidden_size": self.hf_config.hidden_size,
            "num_attention_heads": self.hf_config.num_attention_heads,
            "num_query_groups": self.hf_config.num_key_value_heads,
            "ffn_hidden_size": self.hf_config.intermediate_size,
            "layernorm_epsilon": self.hf_config.rms_norm_eps,
            "attention_dropout": self.hf_config.attention_dropout,
            "hidden_dropout": getattr(self.hf_config, "hidden_dropout", 0.0),
            "num_moe_experts": getattr(
                self.hf_config,
                "num_experts",
                getattr(self.hf_config, "n_routed_experts", None),
            ),
            "moe_router_topk": getattr(self.hf_config, "num_experts_per_tok", None),
            "moe_ffn_hidden_size": getattr(
                self.hf_config, "moe_intermediate_size", None
            ),
            "tensor_model_parallel_size": self.parallel_strategy.tensor_parallel_size,
            "pipeline_model_parallel_size": self.parallel_strategy.pipeline_parallel_size,
            "sequence_parallel": self.parallel_strategy.use_sequence_parallel,
            "expert_model_parallel_size": self.parallel_strategy.expert_parallel_size,
            "expert_tensor_parallel_size": self.parallel_strategy.expert_tensor_parallel_size,
            "bf16": self.dtype is torch.bfloat16,
            "fp16": self.dtype is torch.float16,
            "params_dtype": self.dtype,
            "pipeline_dtype": self.dtype,
            "normalization": "RMSNorm",
            "gated_linear_unit": True,
            "add_bias_linear": False,
            "add_qkv_bias": False,
            "qk_layernorm": getattr(self.hf_config, "use_qk_norm", False),
            "use_cpu_initialization": True,
            "init_method_std": self.hf_config.initializer_range,
        }
        config = {key: value for key, value in config.items() if value is not None}
        peft_config = LoraConfig(
            r=self.config.lora_rank,
            lora_alpha=self.config.lora_alpha,
            target_modules=self.config.target_modules,
            lora_dropout=self.config.lora_dropout,
            bias="none",
            megatron_config=config,
            megatron_core="megatron.core",
        )

        # get_peft_model injects adapters into the supplied module in place. Keep
        # AReaL's model list rather than the Transformers-oriented PEFT wrapper.
        get_peft_model(self.model[0], peft_config)
        total_params = sum(param.numel() for param in self.model.parameters())
        trainable_params = sum(
            param.numel() for param in self.model.parameters() if param.requires_grad
        )
        self.logger.info(
            "Applied merged LoRA: target_modules=%s, rank=%s, alpha=%s, "
            "dropout=%s, trainable=%s/%s (%.4f%%)",
            self.config.target_modules,
            self.config.lora_rank,
            self.config.lora_alpha,
            self.config.lora_dropout,
            trainable_params,
            total_params,
            100.0 * trainable_params / max(total_params, 1),
        )

    def _configure_pipeline_layer_splits(self) -> None:
        """Select an explicit layout, automatic splitting, or legacy split options."""
        if (
            self.bridge_cls == "megatron-bridge"
            and not self.mcore_config.enable_mtp_training
        ):
            self.tf_config.mtp_num_layers = None
        if self.mcore_config.pipeline_model_parallel_layout is not None:
            self._apply_explicit_pipeline_layout()
            return

        split_fields = (
            "num_layers_in_first_pipeline_stage",
            "num_layers_in_last_pipeline_stage",
            "account_for_embedding_in_pipeline_split",
            "account_for_loss_in_pipeline_split",
        )
        if not any(getattr(self.mcore_config, name, None) for name in split_fields):
            self.tf_config = configure_pipeline_layer_splits(
                self.parallel_strategy, self.hf_config, self.tf_config
            )
            return

        if self.bridge_cls == "mbridge":
            target_config = self.bridge.config
        elif self.bridge_cls == "megatron-bridge":
            target_config = self.tf_config
        else:
            raise ValueError(f"Unsupported bridge_cls: {self.bridge_cls}")

        for name in split_fields:
            setattr(target_config, name, getattr(self.mcore_config, name))

    def _apply_explicit_pipeline_layout(self) -> None:
        """Validate the requested native layout before changing the model config."""
        config = self.mcore_config
        if (
            config.num_layers_in_first_pipeline_stage is not None
            or config.num_layers_in_last_pipeline_stage is not None
            or config.account_for_embedding_in_pipeline_split
            or config.account_for_loss_in_pipeline_split
        ):
            raise ValueError(
                "pipeline_model_parallel_layout cannot be combined with "
                "first/last pipeline layer counts or embedding/loss split options."
            )

        layout = config.pipeline_model_parallel_layout
        if OmegaConf.is_config(layout):
            layout = OmegaConf.to_container(layout, resolve=True)
        mtp_num_layers = (
            (getattr(self.tf_config, "mtp_num_layers", 0) or 0)
            if config.enable_mtp_training
            else 0
        )
        vpp_size = self.parallel_strategy.virtual_pipeline_parallel_size or 1
        try:
            layout = PipelineParallelLayerLayout(
                layout, self.parallel_strategy.pipeline_parallel_size
            )
            if layout.virtual_pipeline_model_parallel_size != vpp_size:
                raise ValueError(
                    "pipeline_model_parallel_layout stage count must match "
                    "PP * VPP; set virtual_pipeline_parallel_size explicitly."
                )
            mtp_standalone = layout.validate_layer_layout(
                num_layers=self.tf_config.num_layers, mtp_num_layers=mtp_num_layers
            )
        except (
            AssertionError,
            IndexError,
            KeyError,
            TypeError,
            NotImplementedError,
        ) as exc:
            raise ValueError(f"Invalid pipeline_model_parallel_layout: {exc}") from exc

        # mbridge shares this config; megatron-bridge receives the layout through
        # the existing registry path and derives mtp_standalone at finalize().
        self.tf_config.pipeline_model_parallel_layout = layout
        self.tf_config.mtp_standalone = mtp_standalone

    def initialize(self, addr: str | None, ft_spec: FinetuneSpec, *args, **kwargs):
        try:
            self.seed = get_seed()
        except ValueError:
            self.logger.warning("Seed not set, using default seed 42.")
            self.seed = 42

        assert addr is None, "FSDPEngine does not support remote initialization."

        self._normalize_adam_bf16_config()

        if is_tms_enabled():
            torch_memory_saver.hook_mode = "preload"

        current_platform.set_device(int(os.environ["LOCAL_RANK"]))
        current_platform.set_numa_affinity(int(os.environ["LOCAL_RANK"]))
        self.device = torch.device(int(os.environ["LOCAL_RANK"]))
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
        if self.config.use_merged_lora and self.bridge_cls not in (
            "mbridge",
            "megatron-bridge",
        ):
            raise NotImplementedError(
                "Merged LoRA requires bridge_type='mbridge' or 'megatron-bridge'."
            )

        self.tokenizer = load_hf_tokenizer(self.config.path)

        with patch_bridge_for_tree_training(
            self.enable_tree_training and self.bridge_cls == "mbridge"
        ):
            self.bridge = self._build_hf_mcore_bridge()

            if self.config.use_merged_lora and self.bridge_cls == "mbridge":
                self.bridge = patch_mbridge_name_mapping(self.bridge)

            self.hf_config, self.tf_config = make_hf_and_mcore_config(
                self.config.path,
                dtype=self.dtype,
                bridge=self.bridge,
                bridge_type=self.bridge_cls,
                moe_token_dispatcher_type=self.moe_token_dispatcher_type,
                moe_permute_fusion=(
                    self.mindspeed_config.moe_permute_fusion
                    if is_npu_available
                    else None
                ),
            )
            self.tf_config.moe_token_dispatcher_type = self.moe_token_dispatcher_type
            if is_npu_available:
                self.tf_config.moe_permute_fusion = (
                    self.mindspeed_config.moe_permute_fusion
                )
                self.tf_config.use_fused_moe_token_permute_and_unpermute = (
                    self.mindspeed_config.moe_permute_fusion
                )
                self.logger.info(
                    "MoE permutation fusion: %s (mindspeed.moe_permute_fusion)",
                    self.tf_config.moe_permute_fusion,
                )

            self._configure_pipeline_layer_splits()

            self.is_vision_model = is_valid_vision_model(self.hf_config.model_type)
            # Model-packed THD forward: the megatron-bridge Qwen3VLModel family
            # (Qwen3-VL and Qwen3.5, whose checkpoints are natively multimodal)
            # accepts padded [B, S] input plus PackedSeqParams and packs to THD
            # internally after the vision merge / mRoPE computation. On NPU,
            # _patch_mindspeed also activates the packed-capable GatedDeltaNet.
            self.sequence_packing_mode = resolve_sequence_packing_mode(
                self.hf_config.model_type, self.bridge_cls
            )
            self.use_model_packed_seq = (
                self.sequence_packing_mode == SequencePackingMode.MODEL_THD
            )
            # GDN/SSM models (e.g. Qwen3.5) reject packed THD input in stock
            # megatron-core and must run the padded BSHD forward unless the
            # model-packed THD path above is active. Derived from model type
            # rather than a config flag so the layout can't be mis-set.
            self.use_padded_seq = (
                self.sequence_packing_mode == SequencePackingMode.PADDED
            )
            validate_context_parallel_mode(
                self.sequence_packing_mode,
                self.parallel_strategy.context_parallel_size,
                self.hf_config.model_type,
            )
            if self.use_model_packed_seq and is_qwen3_5_model(
                self.hf_config.model_type
            ):
                from megatron.core.models.gpt import (
                    experimental_attention_variant_module_specs as attention_specs,
                )
                from megatron.core.ssm.gated_delta_net import GatedDeltaNet
                from mindspeed.core.ssm import gated_delta_net as mindspeed_gdn

                from areal.engine.megatron_utils.mindspeed_gdn_patch import (
                    has_mindspeed_gdn_conv1d,
                    has_mindspeed_gdn_model_classes,
                )

                if not has_mindspeed_gdn_model_classes(
                    GatedDeltaNet, attention_specs.GatedDeltaNet
                ):
                    raise RuntimeError(
                        "Packed (THD) forward for Qwen3.5-family models requires "
                        "MindSpeed's GatedDeltaNet, but a stock megatron-core class "
                        "is active in the GDN module or model specifications."
                    )
                if not has_mindspeed_gdn_conv1d(mindspeed_gdn):
                    raise RuntimeError(
                        "Packed (THD) forward for Qwen3.5-family models requires a "
                        "varlen causal_conv1d from MindSpeed's GDN backend, but none "
                        "is bound in the GDN module."
                    )
            if self.is_vision_model:
                self.processor, self.tokenizer = load_hf_processor_and_tokenizer(
                    self.config.path
                )
                self.logger.info(
                    f"VLM model detected (type={self.hf_config.model_type}). "
                    f"Loaded processor and tokenizer."
                )

            self.quantization_config = getattr(
                self.hf_config, "quantization_config", None
            )

            self._check_and_apply_fp8_config()
            self._validate_fp8_consistency()

            # Warn once if bridge-delegated weight sync was requested but a
            # fallback condition forces the registry conversion path.
            if self.mcore_config.use_bridge_for_update_weights:
                fallback_reasons = []
                if self.bridge_cls != "megatron-bridge":
                    fallback_reasons.append(f"bridge_type={self.bridge_cls!r}")
                if self.quantization_config:
                    fallback_reasons.append("FP8/quantized training")
                if fallback_reasons:
                    self.logger.warning(
                        "use_bridge_for_update_weights=True, but live weight sync "
                        "will use the registry conversion path instead because: "
                        f"{', '.join(fallback_reasons)}."
                    )

            pre_wrap_hook = None
            if self.lora_mode and self.bridge_cls == "megatron-bridge":
                pre_wrap_hook = self._create_megatron_bridge_lora_hook()

            with self.device:
                models = make_mcore_model(
                    hf_config=self.hf_config,
                    tf_config=self.tf_config,
                    mcore_config=self.mcore_config,
                    bridge=(
                        None
                        if self.config.use_merged_lora and self.bridge_cls == "mbridge"
                        else self.bridge
                    ),
                    bridge_type=self.bridge_cls,
                    is_critic=self.config.is_critic,
                    use_lora=self.lora_mode,
                    pre_wrap_hook=pre_wrap_hook,
                    mindspeed_config=self.mindspeed_config,
                )

        self.model = _MegatronModelList(models)
        _warn_if_areal_lm_head_entropy_is_nondifferentiable(
            self.logger,
            global_rank=self.rank,
            is_critic=self.config.is_critic,
            enable_chunked_logits=self.mcore_config.enable_chunked_logits,
            entropy_requires_grad=self.mcore_config.entropy_requires_grad,
        )

        if self.config.use_merged_lora and self.bridge_cls == "mbridge":
            self._apply_merged_lora()

        if self.config.init_from_scratch:
            if self._mtp_head_dropped:
                raise ValueError(
                    "Frozen MTP preservation requires loading an HF checkpoint"
                )
            self.logger.info("init_from_scratch=True; skipping HF weight loading.")
        else:
            with self.device:
                self._load_model_from_hf(self.config.path)

        if (
            self.lora_mode
            and self.bridge_cls == "megatron-bridge"
            and self.mcore_config.wrap_with_ddp
        ):
            missing_main_grad = [
                name
                for chunk in self.model
                for name, param in chunk.named_parameters()
                if param.requires_grad and not hasattr(param, "main_grad")
            ]
            if missing_main_grad:
                raise RuntimeError(
                    "LoRA parameters were not registered in Megatron DDP gradient "
                    f"buffers: {missing_main_grad[:8]}"
                )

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

        # NOTE: It is recommended to set this option to True for RL training on MoE models for stability.
        if self.mcore_config.use_deterministic_algorithms:
            set_deterministic_algorithms(model_config)

        # Set vp_stage for DDP models
        for i, model_chunk in enumerate(self.model):
            if (
                isinstance(model_chunk, DDP)
                and self.mcore_config.virtual_pipeline_parallel_size > 1
            ):
                vp_stage = getattr(model_chunk.module, "vp_stage", None)
                self.logger.info(f"Setting vp_stage {vp_stage} for model chunk {i}.")
                setattr(model_chunk, "vp_stage", vp_stage)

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
        model_config.finalize_model_grads_func = finalize_model_grads
        self._mark_duplicated_params()
        if self.mcore_config.enable_mtp_training:
            from areal.engine.megatron_utils.mtp_tv import (
                install_lazy_mtp_tv_asserts,
                install_mtp_tv_wiring,
            )

            install_mtp_tv_wiring(
                self.mcore_config,
                temperature=self.config.temperature,
            )
            install_lazy_mtp_tv_asserts(self)
        if self._chunked_lm_head_active():
            self.logger.info(
                "[MTP-CHUNKED] Active chunked_lm_head_size=%d",
                self.mcore_config.chunked_lm_head_size,
            )
        self._create_optimizer(ft_spec)
        self._set_optimizer_grad_scale_func()
        self._initialized = True

    def _set_optimizer_grad_scale_func(self) -> None:
        """Use one optimizer loss scale for the main and auxiliary losses."""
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
            self.bridge = mbridge.AutoBridge.from_pretrained(
                self.config.path, trust_remote_code=True
            )
            self.bridge.dtype = self.dtype
            extra_args = {"moe_token_dispatcher_type": self.moe_token_dispatcher_type}
            if is_npu_available:
                extra_args["moe_permute_fusion"] = (
                    self.mindspeed_config.moe_permute_fusion
                )
                extra_args["use_fused_moe_token_permute_and_unpermute"] = (
                    self.mindspeed_config.moe_permute_fusion
                )
            if self.config.gradient_checkpointing:
                extra_args.update(
                    recompute_granularity=self.mcore_config.recompute_granularity,
                    recompute_method=self.mcore_config.recompute_method,
                    recompute_num_layers=self.mcore_config.recompute_num_layers,
                    distribute_saved_activations=self.mcore_config.distribute_saved_activations,
                    recompute_modules=self.mcore_config.recompute_modules,
                )
            if extra_args:
                self.bridge.set_extra_args(**extra_args)

            # Set MoE configuration overrides (aux-loss-free balancing, z-loss).
            moe_extra_args: dict = {
                "moe_token_dispatcher_type": self.moe_token_dispatcher_type,
                "moe_permute_fusion": (
                    self.mindspeed_config.moe_permute_fusion
                    if is_npu_available
                    else self.mcore_config.moe_permute_fusion
                ),
                "moe_router_fusion": self.mcore_config.moe_router_fusion,
                "moe_shared_expert_overlap": self.mcore_config.moe_shared_expert_overlap,
                "moe_router_bias_update_rate": self.mcore_config.moe_router_bias_update_rate,
            }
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
            if self.enable_tree_training:
                raise NotImplementedError(
                    "Tree training is not supported with bridge_type='megatron-bridge'."
                )
            from megatron.bridge import AutoBridge as MegatronBridgeAutoBridge

            self.bridge = MegatronBridgeAutoBridge.from_hf_pretrained(
                self.config.path,
                trust_remote_code=True,
                dtype=self.config.dtype,
            )
            self.logger.info(
                "Using megatron-bridge to create models and hf model save/load in MegatronEngine."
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

    @property
    def data_parallel_group_gloo(self) -> dist.ProcessGroup:
        assert self.process_group_initialized
        return mpu.get_data_parallel_group_gloo()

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
    def cpu_group(self) -> dist.ProcessGroup:
        assert self.process_group_initialized
        return self._cpu_group

    def destroy(self):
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
        if self.rollout_engine is not None and self.rollout_engine != engine:
            self.logger.warning(
                f"Connected rollout engine changed from {self.rollout_engine} to {engine}."
            )
        self.rollout_engine = engine
        self.rollout_coordinator = DistRolloutCoordinator(
            rollout_engine=engine, train_engine=self
        )

        if self.mcore_config.enable_mtp_training:
            if meta.type == "awex":
                raise ValueError(
                    "AWEX does not exchange trained Qwen MTP weights; use disk or "
                    "XCCL with use_bridge_for_update_weights=True."
                )
            if (
                meta.type == "xccl"
                and not self.mcore_config.use_bridge_for_update_weights
            ):
                raise ValueError(
                    "MTP XCCL updates require use_bridge_for_update_weights=True"
                )
        if meta.type == "awex":
            if not meta.meta_server_addr:
                raise ValueError("meta_server_addr must be set for awex weight update.")
            if self.awex_writer is None:
                self.awex_writer = AwexMegatronWriterAdapter(self, meta)
                self.awex_writer.initialize()

        if meta.type == "xccl" and not self.weight_update_group_initialized:
            self._init_weight_update_from_distributed(meta)
            self.weight_update_group_initialized = True

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

    def rollout_batch(
        self,
        data: list[dict[str, Any]],
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        group_size: int = 1,
    ) -> list[dict[str, Any]]:
        self._check_rollout_engine_connected()
        return self.rollout_coordinator.rollout_batch(
            data,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            group_size=group_size,
        )

    def prepare_batch(
        self,
        dataloader: StatefulDataLoader,
        workflow: WorkflowLike,
        workflow_kwargs: dict[str, Any] | None = None,
        should_accept_fn: Callable[[dict[str, Any]], bool] | str | None = None,
        group_size: int = 1,
        dynamic_bs: bool = False,
    ) -> list[dict[str, Any]]:
        self._check_rollout_engine_connected()
        return self.rollout_coordinator.prepare_batch(
            dataloader,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            should_accept_fn=should_accept_fn,
            group_size=group_size,
            dynamic_bs=dynamic_bs,
        )

    def update_weights(self, meta: WeightUpdateMeta):
        self._check_rollout_engine_connected()
        context = self._offload_aware_context()
        if meta.colocate_mode and meta.colocate_stage == 1 and meta.type == "disk":
            context = nullcontext()
        with context:
            if meta.type == "xccl":
                assert self.weight_update_group_initialized
                self._update_weights_from_distributed(meta)
            elif meta.type == "awex":
                self._update_weights_from_awex(meta)
            elif meta.type == "disk" and meta.colocate_mode:
                self._update_weights_from_disk_stage(meta)
            elif meta.type == "disk":
                self._update_weights_from_disk(meta)
            else:
                raise ValueError(f"Unknown weight update type {meta.type}")

    def set_version(self, version: int):
        self._version = version

    def get_version(self) -> int:
        return self._version

    def save(self, meta: SaveLoadMeta):
        with self._offload_aware_context():
            if meta.weight_format == "hf":
                if meta.with_optim:
                    raise ValueError(
                        "HF format does not support optimizer state saving, please use DCP format instead."
                    )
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
                self.checkpointer.save_checkpoint(
                    meta.path, with_optimizer=meta.with_optim
                )
            else:
                raise ValueError(f"Unknown weight format {meta.weight_format}. ")

    def load(self, meta: SaveLoadMeta):
        with self._offload_aware_context():
            if meta.weight_format == "hf":
                if meta.with_optim:
                    raise ValueError(
                        "HF format does not support optimizer state loading, please use DCP format instead."
                    )
                self._load_model_from_hf(meta.path)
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
        mtp_abs_lr = getattr(self, "_mtp_absolute_lr", None)
        if mtp_abs_lr is not None:
            from areal.engine.megatron_utils.mtp_grad_clip import (
                apply_mtp_absolute_lr,
            )

            apply_mtp_absolute_lr(
                self.optimizer,
                mtp_abs_lr,
            )
        with trace_scope("megatron_engine.step"):
            update_successful, grad_norm, _ = self.optimizer.step()
        policy_groups = [
            g for g in self.optimizer.param_groups if not g.get("is_mtp", False)
        ]
        current_lr = (
            policy_groups[0]["lr"]
            if policy_groups
            else self.optimizer.param_groups[0]["lr"]
        )

        result = dict(
            update_successful=float(update_successful),
            grad_norm=float(grad_norm) if grad_norm is not None else float("nan"),
            lr=current_lr,
        )
        if mtp_abs_lr is not None:
            result["mtp_lr"] = float(mtp_abs_lr)
        mtp_opt_stats = getattr(self.optimizer, "_areal_mtp_opt_stats", None)
        if mtp_opt_stats:
            for key, value in mtp_opt_stats.items():
                result[key] = float(value)
        return result

    def lr_scheduler_step(self):
        assert self.lr_scheduler is not None, "LR Scheduler is not initialized."
        self.lr_scheduler.step(1)
        mtp_abs_lr = getattr(self, "_mtp_absolute_lr", None)
        if mtp_abs_lr is not None:
            from areal.engine.megatron_utils.mtp_grad_clip import (
                apply_mtp_absolute_lr,
            )

            apply_mtp_absolute_lr(
                self.optimizer,
                mtp_abs_lr,
            )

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

        def forward_step(batch_iter, model):
            mb_input: MicroBatchItem = next(batch_iter)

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

            model_vp_stage = getattr(model, "vp_stage", 0)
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
            use_chunked_policy_lm_head = (
                getattr(self.mcore_config, "chunked_lm_head_size", 0) > 0
                and not self.config.is_critic
                and not self.enable_tree_training
                and is_pipeline_last_stage
            )
            has_vision_inputs = any(
                _is_multi_modal_payload_key(key) for key in mb_input.padded_mb
            )
            if use_chunked_lm_head and not _supports_chunked_lm_head_layout(
                model_type=self.hf_config.model_type,
                is_vision_model=self.is_vision_model,
                use_padded_seq=self.use_padded_seq,
                use_model_packed_seq=self.use_model_packed_seq,
                has_vision_inputs=has_vision_inputs,
            ):
                raise NotImplementedError(
                    "chunked LM Head loss does not support vision inputs or this "
                    "VLM sequence layout; text-only Qwen3.5/Qwen3.6 model-owned "
                    "THD is supported"
                )

            mtp_bwd_ctx_token = None
            if use_chunked_policy_lm_head and not forward_only:
                from areal.engine.megatron_utils.mtp_tv import enter_mtp_chunked_bwd

                mtp_bwd_ctx_token = enter_mtp_chunked_bwd()
            try:
                output = packed_context_parallel_forward(
                    model,
                    mb_input.padded_mb,
                    gather_cp_output=not cp_local,
                    is_vision_model=self.is_vision_model,
                    use_padded_seq=self.use_padded_seq,
                    use_model_packed_seq=self.use_model_packed_seq,
                    fp32_output=(
                        False
                        if use_chunked_policy_lm_head
                        else _float16_wrapper_fp32_output(
                            self.mcore_config.enable_chunked_logits,
                            self.dtype,
                        )
                    ),
                    return_hidden_states=use_chunked_lm_head,
                    bypass_output_layer=use_chunked_policy_lm_head,
                )
            finally:
                if mtp_bwd_ctx_token is not None:
                    from areal.engine.megatron_utils.mtp_tv import exit_mtp_chunked_bwd

                    exit_mtp_chunked_bwd(mtp_bwd_ctx_token)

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

            # Release tree attention metadata after forward pass
            for key in tree_attn_keys:
                del mb_input.padded_mb[key]

            def _process_output(input_, output_):
                loss = process_output_fn(output_, input_)
                if isinstance(loss, tuple):
                    loss, num_tokens = loss
                    return loss, num_tokens, {}
                if loss is None:
                    device = (
                        output_.logprobs.device
                        if isinstance(output_, ChunkedLMHeadOutput)
                        else output_.device
                    )
                    loss = torch.tensor(1.0, device=device)
                return loss, {}

            if is_pipeline_last_stage:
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

    def train_batch(
        self,
        input_: list[dict[str, Any]] | dict[str, Any],
        loss_fn: Callable[..., torch.Tensor],
        loss_weight_fn: Callable[[dict[str, Any]], torch.Tensor],
    ) -> dict[str, float]:
        self._ensure_ready()
        self.optimizer_zero_grad()

        input_batched, _ = self._normalize_batch_input(input_)

        # Step 1: Prepare micro-batches
        mb_list = self._prepare_mb_list(input_batched).to(self.device)

        # Loss metadata is replicated across CP. One DP+CP reduction provides
        # both the manual loss denominator and the physical-token multiplier.
        total_loss_weight, total_tokens = self._compute_loss_totals(
            mb_list, loss_weight_fn
        )

        # Step 2: Select the normalization path from the model's effective config.
        # Megatron Core requires a 3-tuple loss callback when per-token loss is
        # enabled. It accumulates the provided token counts and normalizes all
        # gradients, including MoE auxiliary losses, in finalize_model_grads.
        # Preserve the existing 2-tuple/manual-normalization path for every model
        # that does not explicitly enable calculate_per_token_loss.
        model_config = get_model_config(self.model[0])
        per_token_loss = model_config.calculate_per_token_loss

        mtp_batch = None
        if self.mcore_config.enable_mtp_training:
            from areal.engine.megatron_utils.mtp import (
                mtp_backward_scale,
                prepare_mtp_mask,
            )

            if self.enable_tree_training:
                raise ValueError("MTP training does not support tree attention")
            mtp_batch = {
                "metrics": torch.zeros(2, dtype=torch.float32, device=self.device),
            }
            target_counts = []
            for mb in mb_list:
                mask = mb.padded_mb.get("loss_mask")
                if mask is None or mask.shape != mb.padded_mb["input_ids"].shape:
                    raise ValueError(
                        "MTP training requires loss_mask matching input_ids"
                    )
                mask, count = prepare_mtp_mask(
                    mask, mb.padded_mb.get("cu_seqlens"), mb.old_cu_seqlens
                )
                mb.padded_mb["mtp_kwargs"] = {
                    "mtp_labels": mb.padded_mb["input_ids"],
                    "mtp_loss_mask": mask,
                    "batch": mtp_batch,
                }
                target_counts.append(count)
            mtp_tokens = torch.stack(target_counts).sum()
            dist.all_reduce(mtp_tokens, group=mpu.get_data_parallel_group())
            mtp_batch["scale"] = mtp_backward_scale(
                total_tokens,
                mtp_tokens,
                cp_size=mpu.get_context_parallel_world_size(),
                dp_cp_size=mpu.get_data_parallel_world_size(with_context_parallel=True),
                num_microbatches=len(mb_list),
                per_token=per_token_loss,
            )

        if per_token_loss:
            # MCore normalizes auxiliary gradients by original tokens. Convert
            # the external objective's weight units to that same denominator.
            loss_multiplier = total_tokens / total_loss_weight
            total_loss_weight = None
        else:
            # The two-value callback is already globally normalized; compensate
            # Megatron's division by num_microbatches and DDP's averaging.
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
            )

        # Step 3: Forward-backward using Megatron's pipeline function.
        self.forward_backward_batch(
            mb_list,
            process_output,
            forward_only=False,
        )

        # Step 4: Optimizer step
        stats = self.optimizer_step()
        stats["num_micro_batches"] = len(mb_list.mbs)
        if mtp_batch is not None:
            metrics = mtp_batch["metrics"]
            dist.all_reduce(
                metrics, group=mpu.get_data_parallel_group(with_context_parallel=True)
            )
            dist.all_reduce(metrics, group=mpu.get_pipeline_model_parallel_group())
            stats["mtp_loss"] = (metrics[0] / metrics[1].clamp(min=1)).item()
            mtp_tv_diag = mtp_batch.get("mtp_tv_diag")
            if mtp_tv_diag:
                for key, value in mtp_tv_diag.items():
                    stats[key] = float(value)
        return stats

    def _compute_loss_totals(
        self,
        mb_list: MicroBatchList,
        loss_weight_fn: Callable[[dict[str, Any]], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        local_totals = []
        for mb in mb_list.mbs:
            weight = loss_weight_fn(mb)
            tokens = self._per_token_count(mb, weight)
            local_totals.append(torch.stack((weight.float(), tokens.float())))
        totals = torch.stack(local_totals).sum(dim=0).detach().to(self.device)
        dist.all_reduce(
            totals, group=mpu.get_data_parallel_group(with_context_parallel=True)
        )
        weight, tokens = totals.unbind()
        assert weight > 0, "Global total loss weight must be positive after all_reduce"
        # Positive response weights do not imply positive action-token counts.
        # Reject globally empty steps before routing can produce auxiliary grads.
        if tokens <= 0:
            raise ValueError(
                "Global valid token count must be positive for an optimizer step."
            )
        return weight, tokens

    @staticmethod
    def _per_token_count(
        inputs: dict[str, Any], loss_weight: torch.Tensor
    ) -> torch.Tensor:
        # Reward-model batches have no token mask; retain their callback's unit.
        if "loss_mask" not in inputs:
            return loss_weight
        return inputs["loss_mask"].count_nonzero()

    @torch.no_grad()
    def eval_batch(
        self,
        input_: list[dict[str, Any]] | dict[str, Any],
        loss_fn: Callable[..., torch.Tensor],
        loss_weight_fn: Callable[[dict[str, Any]], torch.Tensor],
    ) -> torch.Tensor | None:
        self._ensure_ready()

        input_batched, _ = self._normalize_batch_input(input_)

        # Step 1: Prepare micro-batches
        mb_list = self._prepare_mb_list(input_batched).to(self.device)

        # Step 2: Compute total loss weight (DP+CP, see train_batch comment).
        total_loss_weight = compute_total_loss_weight(
            mb_list,
            loss_weight_fn,
            mpu.get_data_parallel_group(with_context_parallel=True),
        )

        # Step 3: Forward using Megatron's pipeline function, collecting losses
        losses: list[torch.Tensor] = []

        def process_output(
            output: torch.Tensor, inputs: dict[str, Any]
        ) -> torch.Tensor:
            loss = self._compute_logprobs_and_loss(
                output, inputs, loss_fn, loss_weight_fn, total_loss_weight
            )
            losses.append(loss.detach())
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
        cu_seqlens = pack_tensor_dict(input_batched)["cu_seqlens"]
        if output_seqlens is None:
            output_seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).cpu().numpy().tolist()
        assert output_seqlens is not None
        batch_size = len(output_seqlens)

        # Step 2: Prepare micro-batches
        mb_list = self._prepare_mb_list(input_batched).to(self.device)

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
        key_sync_gloo_group = None
        if self.parallel_strategy.context_parallel_size > 1:
            key_sync_group = mpu.get_data_parallel_group(with_context_parallel=True)
            key_sync_gloo_group = mpu.get_data_parallel_group_gloo(
                with_context_parallel=True
            )
        with self._offload_aware_context():
            data = stats_tracker.export_all(
                reduce_group=self.data_parallel_group,
                gloo_group=self.data_parallel_group_gloo,
                key_sync_group=key_sync_group,
                key_sync_gloo_group=key_sync_gloo_group,
            )
        if mpu.get_pipeline_model_parallel_world_size() > 1:
            # Some log info only exist in last pipeline rank
            data_list = [data]
            dist.broadcast_object_list(
                data_list,
                src=mpu.get_pipeline_model_parallel_last_rank(),
                group=mpu.get_pipeline_model_parallel_group(),
            )
            data.update(data_list[0])
        return data

    def offload(self) -> None:
        """Offload model memory to CPU using torch_memory_saver.

        Ref: https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/actor.py
        """
        if not is_tms_enabled():
            return self.release_memory_occupation()

        self.get_device_stats().log("before offload model")

        # Discard gradient buffers via Megatron's native API *before* TMS pause.
        # `DDP.offload_grad_buffers()` releases grad storage in-place
        # (storage().resize_(0)); views like param.main_grad recover automatically
        # on restore. Since grads are recomputed every step, they need no CPU
        # backup. Doing this before pause() means the grad region has no physical
        # memory left for TMS to back up.
        if self.mcore_config.disable_grad_buffers_cpu_backup:
            for m in self.model:
                m.offload_grad_buffers(synchronize=False, empty_cache=False)

        current_platform.clear_memory()
        torch_memory_saver.pause()

        # TODO: NCCL offload
        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)
        self.get_device_stats().log("after offload model")

        self.is_offload = True

    def onload(self) -> None:
        """Onload model memory from CPU back to GPU using torch_memory_saver.

        Ref: https://github.com/THUDM/slime/blob/main/slime/backends/megatron_utils/actor.py
        """
        if not is_tms_enabled():
            return self.resume_memory_occupation()

        torch_memory_saver.resume()

        # Reallocate gradient buffers released in offload(). resize_() restores
        # storage and zeroes it; param.main_grad views become valid again.
        if self.mcore_config.disable_grad_buffers_cpu_backup:
            for m in self.model:
                m.restore_grad_buffers(synchronize=False)

        current_platform.clear_memory()

        # TODO: NCCL onload
        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)
        self.get_device_stats().log("after onload model")

        self.is_offload = False

    def release_memory_occupation(self, tags: list[str] | None = None) -> None:
        """Release GPU memory for specified tags by offloading to CPU.

        Supported tags:
            - "optimizer": Offload optimizer state tensors (exp_avg, exp_avg_sq, etc.)
            - "weights": Offload model parameters
        """
        tags = tags or ["optimizer", "weights"]
        tags_to_release = [t for t in tags if t not in self.released_tags]
        if not tags_to_release:
            self.logger.info("release_memory: tags=%s already released, skipping", tags)
            return
        self.get_device_stats().log("before release model")

        self.logger.info("release_memory: offloading tags=%s", tags_to_release)

        if "optimizer" in tags_to_release:
            if not self.mindspeed_config.swap_optimizer:
                self._release_optimizer_states()

            self.released_tags.add("optimizer")

        if "weights" in tags_to_release:
            self._release_model_weights()
            self.released_tags.add("weights")

        current_platform.clear_memory()
        self.get_device_stats().log("after release model")
        self.logger.info("release_memory: done for tags=%s", tags_to_release)

    def resume_memory_occupation(self, tags: list[str] | None = None) -> None:
        """Resume GPU memory for specified tags by reloading from CPU.

        Supported tags:
            - "optimizer": Reload optimizer state tensors to GPU
            - "weights": Reload model parameters to GPU
        """
        tags = tags or ["optimizer", "weights"]
        tags_to_resume = [t for t in tags if t in self.released_tags]
        if not tags_to_resume:
            self.logger.info("resume_memory: tags=%s not released, skipping", tags)
            return

        self.logger.info("resume_memory: reloading tags=%s", tags_to_resume)

        if "weights" in tags_to_resume:
            self._resume_model_weights()
            self.released_tags.discard("weights")

        if "optimizer" in tags_to_resume:
            if not self.mindspeed_config.swap_optimizer:
                self._resume_optimizer_states()

            self.released_tags.discard("optimizer")

        current_platform.synchronize()
        self.get_device_stats().log("after resume model")
        self.logger.info("resume_memory: done for tags=%s", tags_to_resume)

    @torch.no_grad()
    def _offload_megatron_copy_params(self, optimizers):
        from megatron.core.optimizer import ChainedOptimizer

        def _iter_opts(opt):
            if isinstance(opt, ChainedOptimizer):
                return opt.chained_optimizers
            return [opt]

        def offload_tensor_to_cpu(tensor):
            if tensor is None:
                return
            tensor.data = tensor.data.to("cpu", non_blocking=True)

        def offload_group_to_cpu(group):
            if group is None:
                return

            if isinstance(group, list):
                for param_group in group:
                    if isinstance(param_group, list):
                        for param in param_group:
                            offload_tensor_to_cpu(param)
                    else:
                        offload_tensor_to_cpu(param_group)
            else:
                offload_tensor_to_cpu(group)

        # Offload all parameter groups to CPU for each underlying optimizer

        for _opt in _iter_opts(optimizers):
            if hasattr(_opt, "shard_fp32_from_float16_groups"):
                offload_group_to_cpu(_opt.shard_fp32_from_float16_groups)

    def _release_optimizer_states(self) -> None:
        """Move optimizer state tensors to CPU, keeping references for reload."""
        optimizers = self.optimizer
        if optimizers is None:
            self.logger.warning("No optimizer found, skipping optimizer offload")
            return
        from megatron.core.optimizer import ChainedOptimizer
        from megatron.core.parallel_state import get_global_memory_buffer

        def _iter_opts(opt):
            if isinstance(opt, ChainedOptimizer):
                return opt.chained_optimizers
            return [opt]

        for _opt in _iter_opts(optimizers):
            self._offload_megatron_copy_params(_opt)
            ## worker may hold zero parameter when enabling custom pipeline layout
            if _opt.optimizer is not None:
                # HybridDeviceOptimizer: offload all sub-optimizer states to CPU
                # TODO: this should be a method in Megatron-LM's HybridDeviceOptimizer
                hdo = _opt.optimizer
                if all(
                    hasattr(hdo, attr)
                    for attr in ("sub_optimizers", "inner_param_to_orig_param", "state")
                ):
                    for optimizer in hdo.sub_optimizers:
                        for param, state in optimizer.state.items():
                            for k, v in state.items():
                                if not isinstance(v, torch.Tensor):
                                    continue
                                orig_param = hdo.inner_param_to_orig_param.get(
                                    param, param
                                )
                                hdo.state[orig_param][k] = state[k] = v.to("cpu")
                else:
                    opt_state_dict_values = _opt.optimizer.state.values()
                    for v in opt_state_dict_values:
                        if "exp_avg" in v:
                            v["exp_avg"] = v["exp_avg"].to("cpu", non_blocking=True)
                        if "exp_avg_sq" in v:
                            v["exp_avg_sq"] = v["exp_avg_sq"].to(
                                "cpu", non_blocking=True
                            )

            try:
                # Free TransformerEngine's dummy weight gradients cache
                # https://github.com/NVIDIA/TransformerEngine/blob/release_v2.10/transformer_engine/pytorch/module/base.py#L64
                from transformer_engine.pytorch.module.base import _dummy_wgrads

                _dummy_wgrads.clear()
            except ImportError:
                pass

            # Free Megatron-LM's global memory buffer
            get_global_memory_buffer().buffer.clear()

        self.logger.info("Released optimizer states.")

    @torch.no_grad()
    def _load_megatron_copy_params(self, optimizers):
        from megatron.core.optimizer import ChainedOptimizer

        """
        Load optimizer parameters back to GPU. Handles ChainedOptimizer.

        Args:
            optimizers: Optimizer or ChainedOptimizer instance.
        """

        def _iter_opts(opt):
            if isinstance(opt, ChainedOptimizer):
                return opt.chained_optimizers
            return [opt]

        def load_tensor_to_gpu(tensor):
            if tensor is None:
                return
            tensor.data = tensor.data.to(self.device, non_blocking=True)

        def load_group_to_gpu(group):
            if group is None:
                return

            if isinstance(group, list):
                for param_group in group:
                    if isinstance(param_group, list):
                        for param in param_group:
                            load_tensor_to_gpu(param)
                    else:
                        load_tensor_to_gpu(param_group)
            else:
                load_tensor_to_gpu(group)

        # Load all parameter groups to GPU for each underlying optimizer

        for _opt in _iter_opts(optimizers):
            if hasattr(_opt, "shard_fp32_from_float16_groups"):
                load_group_to_gpu(_opt.shard_fp32_from_float16_groups)

    def _resume_optimizer_states(self) -> None:
        """Restore optimizer state tensors from CPU back to GPU."""
        optimizers = self.optimizer
        if optimizers is None:
            return
        from megatron.core.optimizer import ChainedOptimizer

        def _iter_opts(opt):
            if isinstance(opt, ChainedOptimizer):
                return opt.chained_optimizers
            return [opt]

        for _opt in _iter_opts(optimizers):
            self._load_megatron_copy_params(_opt)
            ## worker may hold zero parameter when enabling custom pipeline layout
            if _opt.optimizer is not None:
                # if we are using HybridDeviceOptimizer, we need to only move gpu optimizer state to gpu
                if hasattr(_opt.optimizer, "_move_new_state_to_right_device"):
                    _opt.optimizer._move_new_state_to_right_device()
                else:
                    opt_state_dict_values = _opt.optimizer.state.values()
                    for v in opt_state_dict_values:
                        if "exp_avg" in v:
                            v["exp_avg"] = v["exp_avg"].to(
                                self.device, non_blocking=True
                            )
                        if "exp_avg_sq" in v:
                            v["exp_avg_sq"] = v["exp_avg_sq"].to(
                                self.device, non_blocking=True
                            )

        self.logger.info("Resume optimizer states to GPU")

    @torch.no_grad()
    def _release_model_weights(self) -> None:
        """Move model parameters to CPU, keeping references for reload."""
        if self.model is None:
            return
        for model_chunk in self.model:
            if isinstance(model_chunk, DDP):
                model_chunk_all_buffers = [
                    model_chunk.buffers,
                    model_chunk.expert_parallel_buffers,
                ]
                for buffers in model_chunk_all_buffers:
                    for buffer in buffers:
                        # offload parameters
                        if buffer.param_data.storage().size() > 0:
                            existing = getattr(buffer.param_data, "cpu_data", None)
                            if existing is None:
                                buffer.param_data.cpu_data = torch.empty(
                                    buffer.param_data.size(),
                                    dtype=buffer.param_data.dtype,
                                    device="cpu",
                                    pin_memory=True,
                                )
                                buffer.param_data_size = (
                                    buffer.param_data.storage().size()
                                )
                            else:
                                assert existing.shape == buffer.param_data.shape, (
                                    f"cpu_data shape {tuple(existing.shape)} != "
                                    f"param_data shape {tuple(buffer.param_data.shape)}; "
                                    "reallocating would reintroduce the 2x peak."
                                )
                                assert existing.dtype == buffer.param_data.dtype, (
                                    f"cpu_data dtype {existing.dtype} != "
                                    f"param_data dtype {buffer.param_data.dtype}; "
                                    "reallocating would reintroduce the 2x peak."
                                )

                            buffer.param_data.cpu_data.copy_(
                                buffer.param_data.data, non_blocking=False
                            )
                            buffer.param_data.storage().resize_(0)

                        assert (
                            buffer.param_data_size
                            == buffer.param_data.cpu_data.storage().size()
                        )

                        if buffer.grad_data.storage().size() > 0:
                            # if the grad_data size is already zero, we assume that it is already offloaded
                            buffer.grad_data_size = buffer.grad_data.storage().size()
                            buffer.grad_data.storage().resize_(0)

                for param in model_chunk.module.parameters():
                    if not param.requires_grad and param.device.type != "cpu":
                        param.data = param.data.to("cpu", non_blocking=True)
            else:
                # we need this for ref module
                for _, param in model_chunk.named_parameters():
                    param.data = param.data.to("cpu", non_blocking=True)
                    if param.grad is not None:
                        param.grad = param.grad.to("cpu", non_blocking=True)

        self.logger.info("Offloaded model weight tensors to CPU")

    def _resume_model_weights(self) -> None:
        """Restore model parameters from CPU back to GPU."""
        if self.model is None:
            return
        load_grad = True
        load_frozen_params = True

        device_id = self.device
        for model_chunk in self.model:
            if isinstance(model_chunk, DDP):
                model_chunk_all_buffers = [
                    model_chunk.buffers,
                    model_chunk.expert_parallel_buffers,
                ]
                for buffers in model_chunk_all_buffers:
                    for buffer in buffers:
                        # sometimes, we don't want to load grad for pure inference
                        if load_grad and hasattr(buffer, "grad_data_size"):
                            current_storage_size = buffer.grad_data.storage().size()
                            if (
                                current_storage_size == 0
                                or current_storage_size == buffer.grad_data_size
                            ):
                                buffer.grad_data.storage().resize_(
                                    buffer.grad_data_size
                                )
                                buffer.grad_data.zero_()
                            else:
                                # Non-standard layers (e.g. GatedDeltaNet) may have grad
                                # buffers with mismatched storage size; skip resize and
                                # zero in-place with current storage.
                                buffer.grad_data.zero_()

                        if buffer.param_data.storage().size() == 0:
                            buffer.param_data.storage().resize_(buffer.param_data_size)
                            # copy data from cpu to cuda
                            buffer.param_data.copy_(
                                buffer.param_data.cpu_data, non_blocking=True
                            )

                # Load frozen parameters that were offloaded (e.g. base model in LoRA/PEFT)
                if load_frozen_params:
                    for param in model_chunk.module.parameters():
                        if not param.requires_grad and param.device.type == "cpu":
                            param.data = param.data.to(device_id, non_blocking=True)
            else:
                # we need this for ref module
                for _, param in model_chunk.named_parameters():
                    param.data = param.data.to(device_id, non_blocking=True)
                    if param.grad is not None:
                        param.grad = param.grad.to(device_id, non_blocking=True)

        self.logger.info("Resume model weights to GPU")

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

    def clear_all_local_rtensors(self) -> dict[str, int]:
        """Forcibly drain actor-local RTensor storage at step boundary.

        Run after ``clear_batches`` as a defensive sweep for any RTensors
        created by auxiliary RPC calls (stats returns, etc.) that aren't
        in the standard rollout_batch/adv_batch lifecycle. See #1209.
        """
        from areal.infra.rpc.rtensor import clear_all_local

        n_storage, n_buffer = clear_all_local()
        return {"storage_cleared": n_storage, "fetch_buffer_cleared": n_buffer}

    def _normalize_adam_bf16_config(self) -> None:
        if self.optimizer_config is None or self.optimizer_config.type != "adam_bf16":
            return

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
        special_mappings = {"mode": "fp8"}
        # Fields that use the same name in both configs (no prefix needed)
        same_fields = {
            "tp_only_amax_red",
            "first_last_layers_bf16",
            "num_layers_at_start_in_bf16",
            "num_layers_at_end_in_bf16",
        }
        # All other fields get the `fp8_` prefix
        for field in dataclasses.fields(fp8_config):
            fp8_field = field.name
            if fp8_field in special_mappings:
                tf_field = special_mappings[fp8_field]
            elif fp8_field in same_fields:
                tf_field = fp8_field
            else:
                tf_field = f"fp8_{fp8_field}"
            if hasattr(self.tf_config, tf_field):
                setattr(self.tf_config, tf_field, getattr(fp8_config, fp8_field))
            else:
                self.logger.warning(
                    f"Unknown FP8 field in TransformerConfig: {fp8_field}"
                )
        self.logger.info(
            f"FP8 training enabled: mode={fp8_config.mode}, "
            f"recipe={fp8_config.recipe}, "
            f"param={fp8_config.param}"
        )
        # fp8_param_gather is passed from make_mcore_model()

    def _validate_fp8_consistency(self):
        """Validate that FP8 configuration is consistent.

        If either training uses FP8, quantization_config must exist
        and quant_method must be "fp8" (weights must be FP8).
        """
        train_fp8 = self.enable_fp8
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

    def _create_optimizer(self, ft_spec: FinetuneSpec) -> None:
        if self.optimizer_config is None:
            return
        assert self.model is not None and len(self.model) > 0

        use_distributed_optimizer = (
            False if self.lora_mode else self.mcore_config.ddp.use_distributed_optimizer
        )

        assert self.optimizer_config.type in [
            "adam",
            "sgd",
        ], "Only AdamW/sgd optimizer is supported in this engine."
        if self.optimizer_config.type == "sgd":
            self.logger.warning(
                "Using the 'sgd' optimizer with Megatron may be less stable. Consider using the 'adam' (AdamW) optimizer for improved stability."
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
            fp8_recipe=(self.fp8_config.recipe if self.enable_fp8 else None),
            overlap_param_gather_with_optimizer_step=(
                self.mcore_config.overlap_param_gather_with_optimizer_step
            ),
            use_precision_aware_optimizer=(
                self.mcore_config.use_precision_aware_optimizer
            ),
            main_grads_dtype=getattr(torch, self.mcore_config.main_grads_dtype),
            main_params_dtype=getattr(torch, self.mcore_config.main_params_dtype),
            exp_avg_dtype=getattr(torch, self.mcore_config.exp_avg_dtype),
            exp_avg_sq_dtype=getattr(torch, self.mcore_config.exp_avg_sq_dtype),
        )

        self._mtp_absolute_lr: float | None = None
        opt_extra_kwargs: dict[str, Any] = {}
        if self.mcore_config.enable_mtp_training:
            from areal.engine.megatron_utils.mtp_grad_clip import (
                build_mtp_optimizer_kwargs,
            )

            self._mtp_absolute_lr = self.mcore_config.mtp_lr
            if self._mtp_absolute_lr is not None:
                opt_extra_kwargs = build_mtp_optimizer_kwargs(
                    get_megatron_optimizer,
                    mcore_opt_config,
                    self.model,
                    mtp_lr=self._mtp_absolute_lr,
                )

        self.optimizer = get_megatron_optimizer(
            mcore_opt_config, self.model, **opt_extra_kwargs
        )
        if self.mcore_config.enable_mtp_training:
            from areal.engine.megatron_utils.mtp_grad_clip import (
                install_mtp_optimizer_patches,
            )

            install_mtp_optimizer_patches(
                self.optimizer,
                self.model,
                grad_clip_mode=self.mcore_config.mtp_grad_clip_mode,
                mtp_lr=self._mtp_absolute_lr,
            )

        warmup_steps_proportion = self.optimizer_config.warmup_steps_proportion
        warmup_steps = int(warmup_steps_proportion * ft_spec.total_train_steps)
        lr_scheduler = OptimizerParamScheduler(
            self.optimizer,
            init_lr=0.0 if warmup_steps_proportion > 0 else self.optimizer_config.lr,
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
            lr_decay_steps=ft_spec.total_train_steps,
            lr_decay_style=self.optimizer_config.lr_scheduler_type,
            start_wd=self.optimizer_config.weight_decay,
            end_wd=self.optimizer_config.weight_decay,
            wd_incr_steps=ft_spec.total_train_steps,
            wd_incr_style="constant",
        )
        self.lr_scheduler = lr_scheduler
        if self._mtp_absolute_lr is not None:
            from areal.engine.megatron_utils.mtp_grad_clip import (
                apply_mtp_absolute_lr,
            )

            apply_mtp_absolute_lr(
                self.optimizer,
                self._mtp_absolute_lr,
            )

        # MegatronCheckpointManager now only support distributed optimizer which lora does not support
        if not self.lora_mode:
            self.checkpointer = MegatronCheckpointManager(
                model=self.model,
                optimizer=self.optimizer,
                lr_scheduler=self.lr_scheduler,
                use_distributed_optimizer=use_distributed_optimizer,
                use_checkpoint_opt_param_scheduler=self.mcore_config.use_checkpoint_opt_param_scheduler,
                async_save=self.mcore_config.async_save,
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

        # vLLM's LoRA receiver copies every tensor to CPU immediately after a
        # synchronous receive.  Queueing the entire adapter as asynchronous
        # HCCL broadcasts can fill Ascend's work queue while the receiver is
        # blocked on those NPU-to-CPU copies.  Send NPU LoRA tensors in
        # lockstep; keep the existing pipelined path for CUDA/full weights.
        synchronous_lora_broadcast = (
            self.config.use_lora
            and getattr(current_platform, "device_type", None) == "npu"
        )
        handles = []
        for _, param in converted_named_tensors:
            handle = dist.broadcast(
                param.data,
                0,
                group=self.weight_update_group,
                async_op=not synchronous_lora_broadcast,
            )
            if handle is not None:
                handles.append(handle)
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
    ) -> int:
        param, param_size = self._collect_param(name, param)

        if not self.is_pipeline_parallel_head():
            return buffer_size

        if buffer_size + param_size > weight_chunked_mem_size:
            self._update_bucket_weights_from_distributed(meta, converted_named_tensors)
            buffer_size = 0

        converted_named_tensors.extend(
            convert_to_hf(
                self.tf_config,
                self.hf_config.model_type,
                name,
                param,
                quantization_config=self.quantization_config,
                fp8_direct_convert=self.fp8_direct_convert,
                hf_config=self.hf_config,
            )
        )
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
        if self.config.use_lora and (
            self.bridge_cls != "megatron-bridge"
            or not self.mcore_config.use_bridge_for_update_weights
            or self.quantization_config
        ):
            raise RuntimeError(
                "Separate Megatron LoRA XCCL synchronization requires "
                "bridge_type='megatron-bridge', "
                "use_bridge_for_update_weights=True, and unquantized training. "
                "The registry-based LoRA conversion path is no longer supported."
            )

        gen_pp_size = meta.gen_allocation.parallel.pp_size if meta.gen_allocation else 1
        gen_backend = meta.gen_allocation.backend if meta.gen_allocation else None
        bridge_global_sync = (
            self.bridge_cls == "megatron-bridge"
            and self.mcore_config.use_bridge_for_update_weights
            and not self.quantization_config
        )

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
            # Registry conversion sends stage-local tensors from every training
            # PP head. Bridge export instead gathers a complete global stream,
            # so only training PP0 owns the XCCL group and sends it.
            is_global_update_head = self.is_pipeline_parallel_head() and (
                not bridge_global_sync or self.pipeline_parallel_rank == 0
            )
            if is_global_update_head:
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

        # Separate LoRA always uses Bridge's native adapter exporter. Full and
        # merged weights may use either Bridge or the conversion registry.
        use_bridge = (
            self.bridge_cls == "megatron-bridge"
            and self.mcore_config.use_bridge_for_update_weights
            and not self.quantization_config
        )
        if self.config.use_lora:
            assert use_bridge
            self._update_lora_weights_via_bridge(meta)
        elif use_bridge:
            self._update_weights_via_bridge(meta)
        else:
            self._update_weights_via_registry(meta)

        if dist.get_rank() == 0:
            self.rollout_engine.continue_generation()

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

    def _update_weights_via_registry(self, meta: WeightUpdateMeta) -> None:
        """Hand-rolled conversion path via convert_to_hf registry.

        Used for FP8, merged weights, and models with a converter entry. Iterates
        this PP rank's local params, TP-gathers per param, converts to HF layout,
        and bucket-broadcasts to the rollout engine.
        """
        num_moe_experts = self.tf_config.num_moe_experts
        weight_chunked_mem_size = meta.weight_chunked_mem_mb * 1024 * 1024

        buffer_size = 0
        converted_named_tensors = []

        named_parameters = (
            get_named_parameters_lora_merged(self.model, num_moe_experts)
            if self.config.use_merged_lora
            else get_named_parameters(self.model, num_moe_experts)
        )
        for name, param in named_parameters:
            if ".experts." in name:
                continue
            buffer_size = self._impl_update_weight_from_distributed(
                meta,
                name,
                param,
                converted_named_tensors,
                buffer_size,
                weight_chunked_mem_size,
            )

        # Only pipeline parallel heads CAN contain named tensors here
        if converted_named_tensors:
            self._update_bucket_weights_from_distributed(meta, converted_named_tensors)
        dist.barrier(group=self.cpu_group)

        buffer_size = 0
        named_tensors = []

        named_parameters = (
            get_named_parameters_lora_merged(self.model, num_moe_experts)
            if self.config.use_merged_lora
            else get_named_parameters(self.model, num_moe_experts)
        )
        for name, param in named_parameters:
            if ".experts." not in name:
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
        is_update_rank = (
            self.is_pipeline_parallel_head() and self.pipeline_parallel_rank == 0
        )

        for hf_name, hf_tensor in self.bridge.export_hf_weights(
            self.model,
            cpu=False,
            show_progress=False,
        ):
            if not is_update_rank:
                continue
            size = hf_tensor.numel() * hf_tensor.element_size()
            if bucket and bucket_size + size > weight_chunked_mem_size:
                self._update_bucket_weights_from_distributed(meta, bucket)
                bucket = []
                bucket_size = 0
            bucket.append((hf_name, hf_tensor.contiguous()))
            bucket_size += size

        if bucket:
            self._update_bucket_weights_from_distributed(meta, bucket)

        dist.barrier(group=self.cpu_group)

    def _update_lora_weights_via_bridge(self, meta: WeightUpdateMeta) -> None:
        """Stream separate LoRA weights through Megatron-Bridge's PEFT exporter."""
        export_adapter_weights = getattr(self.bridge, "export_adapter_weights", None)
        if export_adapter_weights is None:
            raise RuntimeError(
                "The installed Megatron-Bridge does not provide "
                "export_adapter_weights(); upgrade Megatron-Bridge to a version "
                "that supports native adapter export."
            )

        weight_chunked_mem_size = meta.weight_chunked_mem_mb * 1024 * 1024
        bucket: list[tuple[str, torch.Tensor]] = []
        bucket_size = 0
        is_update_rank = (
            self.is_pipeline_parallel_head() and self.pipeline_parallel_rank == 0
        )

        # Every rank must exhaust this iterator because Bridge performs TP/PP
        # collectives while gathering and converting adapter parameters.
        for hf_name, hf_tensor in export_adapter_weights(
            self.model,
            cpu=False,
            show_progress=False,
        ):
            if not is_update_rank:
                continue
            normalized_name = normalize_bridge_lora_name(hf_name)
            size = hf_tensor.numel() * hf_tensor.element_size()
            if bucket and bucket_size + size > weight_chunked_mem_size:
                self._update_bucket_weights_from_distributed(meta, bucket)
                bucket = []
                bucket_size = 0
            bucket.append((normalized_name, hf_tensor.contiguous()))
            bucket_size += size

        if bucket:
            self._update_bucket_weights_from_distributed(meta, bucket)
        elif is_update_rank:
            self.logger.warning(
                "Megatron-Bridge exported no LoRA tensors at version %s.",
                meta.version,
            )

        dist.barrier(group=self.cpu_group)

    @trace_perf("megatron_engine.update_weights_from_awex", category="comm")
    def _update_weights_from_awex(self, meta: WeightUpdateMeta) -> None:
        if self.awex_writer is None:
            raise RuntimeError("Awex writer is not initialized. Call connect_engine().")

        step_id = self.get_version()
        self.awex_writer.set_global_step(step_id)

        if not meta.enable_colocate_mode:
            if dist.get_rank() == 0:
                self.rollout_engine.pause_generation()

            dist.barrier(group=self.cpu_group)

        comm_backend = meta.comm_backend or "file"
        fut = None
        if comm_backend == "file":
            if not meta.path:
                raise ValueError("meta.path must be set for awex file backend.")
            self.awex_writer.write_weights(path=meta.path)
            if dist.get_rank() == 0:
                fut = self.rollout_engine.update_weights_from_awex(
                    meta, step_id=step_id, kwargs={"path": meta.path}
                )
        else:
            if dist.get_rank() == 0:
                fut = self.rollout_engine.update_weights_from_awex(
                    meta, step_id=step_id, kwargs=None
                )
            # Give the reader a head start before writer sends.
            dist.barrier(group=self.cpu_group)
            self.awex_writer.write_weights()

        dist.barrier(group=self.cpu_group)

        if dist.get_rank() == 0 and fut is not None:
            fut.result()
        if not meta.enable_colocate_mode and dist.get_rank() == 0:
            self.rollout_engine.continue_generation()

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

    @trace_perf("megatron_engine.update_weights_from_disk", category="io")
    def _update_weights_from_disk_stage(self, meta: WeightUpdateMeta) -> None:
        if meta.colocate_stage == 0:
            assert meta.path is not None
            self._save_model_to_hf(meta.path, self.tokenizer, self.processor)
            current_platform.synchronize()
            dist.barrier(group=self.cpu_group)
            self.logger.info(
                f"{dist.get_rank()=} [stage0]-----actor end writing weights to disk."
            )
        else:
            fut = Future()
            if dist.get_rank() == 0:
                fut = self.rollout_engine.update_weights_from_disk(meta)
                update_name = names.update_weights_from_disk(
                    self.config.experiment_name,
                    self.config.trial_name,
                    self.get_version(),
                )
                name_resolve.add(
                    update_name, str(datetime.now().timestamp()), keepalive_ttl=120
                )

                fut.result()
                self.logger.info(
                    f"{dist.get_rank()=} [stage1]-----rollout end reading weights from disk."
                )
            current_platform.synchronize()
            dist.barrier(group=self.cpu_group)

    @trace_perf("megatron_engine.update_weights_from_disk", category="io")
    def _update_weights_from_disk(self, meta: WeightUpdateMeta) -> None:
        fut = Future()

        if dist.get_rank() == 0:
            self.rollout_engine.pause_generation()
            fut = self.rollout_engine.update_weights_from_disk(meta)

        assert meta.path is not None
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

    def _patch_mindspeed(self, parallel_strategy: ParallelStrategy):
        from mindspeed.megatron_adaptor import repatch

        config = self.mindspeed_config.as_dict()
        megatron_config = self.mcore_config
        config_overrides = {
            "moe_token_dispatcher_type": self.moe_token_dispatcher_type,
            "use_fused_moe_token_permute_and_unpermute": self.mindspeed_config.moe_permute_fusion,
            "context_parallel_size": getattr(
                parallel_strategy, "context_parallel_size", 1
            ),
            "expert_model_parallel_size": getattr(
                parallel_strategy, "expert_parallel_size", 1
            ),
            "tensor_model_parallel_size": getattr(
                parallel_strategy, "tensor_parallel_size", 1
            ),
            "recompute_method": megatron_config.recompute_method,
            "recompute_granularity": megatron_config.recompute_granularity,
            "recompute_num_layers": megatron_config.recompute_num_layers,
            # MindSpeed's ``SwapOptimizerFeature.validate_args`` asserts
            # ``args.use_distributed_optimizer`` whenever
            # ``swap_optimizer=True``. Propagate AReaL's DDP setting so the
            # validation sees the same value the engine actually uses.
            "use_distributed_optimizer": megatron_config.ddp.use_distributed_optimizer,
        }

        config.update(config_overrides)
        repatch(config)
        from areal.engine.megatron_utils.mindspeed_pipeline_layout_patch import (
            ensure_mindspeed_pipeline_layout_stage_count,
        )

        ensure_mindspeed_pipeline_layout_stage_count()
        from areal.engine.megatron_utils.mindspeed_gdn_patch import (
            ensure_mindspeed_gdn_native_kkt,
        )

        ensure_mindspeed_gdn_native_kkt()
        if self.bridge_cls == "megatron-bridge":
            from areal.engine.megatron_utils.mindspeed_gdn_patch import (
                ensure_mindspeed_gdn_conv1d,
            )

            ensure_mindspeed_gdn_conv1d()

    def _save_model_to_hf(
        self,
        path: str,
        tokenizer: Any | None = None,
        processor: Any | None = None,
        base_model_path: str | None = None,
    ) -> None:
        assert self.model is not None, "Model is not initialized."
        os.makedirs(path, exist_ok=True)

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
                # Frozen MTP tensors are merged after Bridge writes the backbone.
                # Mixed backbone/MTP shards must be written even when incomplete.
                self.bridge.save_hf_pretrained(
                    self.model,
                    path,
                    source_path=base_model_path,
                    strict=not self._mtp_head_dropped,
                )
        else:
            with patch_torch_all_gather_object():
                if self.config.use_merged_lora:
                    from areal.models.mcore.hf_save import save_lora_adapters_to_hf

                    save_lora_adapters_to_hf(
                        models=self.model,
                        output_dir=path,
                        base_model_name=base_model_path or self.config.path,
                        rank=self.config.lora_rank,
                        lora_alpha=self.config.lora_alpha,
                        target_modules=self.config.target_modules,
                        tf_config=self.tf_config,
                    )
                elif self.mcore_config.use_mbridge_save and not self.config.is_critic:
                    # when loading model using AreaL's fast hf load, the safetensor_io is never set
                    if (
                        not hasattr(self.bridge, "safetensor_io")
                        or self.bridge.safetensor_io is None
                    ):
                        self.bridge.safetensor_io = self.bridge._get_safetensor_io(
                            self.config.path
                        )
                    self.bridge.save_weights(models=self.model, weights_path=path)
                else:
                    if self.mcore_config.use_mbridge_save and dist.get_rank() == 0:
                        self.logger.warning(
                            "Native mbridge save cannot exclude the critic ValueHead. "
                            "Using AReaL's fast HF exporter for the critic instead, "
                            "which may increase peak device memory."
                        )
                    save_weights_to_hf_with_mbridge_fast(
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

        def finish_export():
            if tokenizer is not None:
                tokenizer.save_pretrained(path)
            if processor is not None:
                processor.save_pretrained(path)
            if self._mtp_head_dropped and not self.config.use_lora:
                if self._frozen_mtp_state is None:
                    raise ValueError(
                        "Full HF export requires frozen MTP state from a loaded checkpoint"
                    )
                self._frozen_mtp_state.export(path)

        self._run_hf_rank_zero(finish_export)

        current_platform.synchronize()
        dist.barrier(group=self.cpu_group)

    @property
    def _mtp_head_dropped(self) -> bool:
        """Whether the model preserves its MTP head outside training parameters."""
        if (
            self.bridge_cls != "megatron-bridge"
            or self.mcore_config.enable_mtp_training
        ):
            return False
        text_config = getattr(self.hf_config, "text_config", self.hf_config)
        return any(
            bool(getattr(text_config, key, 0))
            for key in ("mtp_num_hidden_layers", "num_nextn_predict_layers")
        )

    def _run_hf_rank_zero(self, operation: Callable[[], None]) -> None:
        """Propagate checkpoint IO failures before other ranks enter barriers."""
        error = None
        failure = [None]
        try:
            if dist.get_rank(self.cpu_group) == 0:
                operation()
        except BaseException as exc:
            error = exc
            failure[0] = str(exc).strip() or type(exc).__name__
        try:
            dist.broadcast_object_list(failure, group=self.cpu_group, group_src=0)
        finally:
            if error is not None:
                raise error
        if failure[0] is not None:
            raise RuntimeError(f"Operation failed on rank 0: {failure[0]}")

    def _load_model_from_hf(self, path: str) -> None:
        assert self.model is not None, "Model is not initialized."

        if self.bridge_cls == "megatron-bridge":
            if self.config.is_critic:
                raise ValueError(
                    "Loading critic model is not supported with megatron-bridge."
                )
            frozen = None
            if self._mtp_head_dropped:
                from areal.engine.megatron_utils.frozen_mtp import FrozenMTPState

                def capture_mtp():
                    nonlocal frozen
                    frozen = FrozenMTPState.load(path)

                self._run_hf_rank_zero(capture_mtp)
            elif self.mcore_config.enable_mtp_training:
                from areal.engine.megatron_utils.frozen_mtp import (
                    validate_mtp_checkpoint,
                )

                self._run_hf_rank_zero(lambda: validate_mtp_checkpoint(path))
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
            self._frozen_mtp_state = frozen
        else:
            load_weights_from_hf_with_mbridge_fast(
                bridge=self.bridge,
                models=self.model,
                weights_path=path,
                max_workers=None,
                is_critic=self.config.is_critic,
                fp8_direct_convert=self.fp8_direct_convert,
            )

    def _prepare_mb_list(self, input_: dict[str, Any]) -> MicroBatchList:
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
            return mb_list
        # Amend position ids (skip for VLM — model computes mRoPE internally)
        if not self.is_vision_model:
            input_ = amend_position_ids(input_)
        # Split the input into micro-batches
        # NOTE: Here we use 2*pp_size in forward to align logprob precision
        # TODO: Performance check
        min_n_mbs = (
            2 * pp_size if pp_size > 1 else 1
        )  # avoid pipeline bubbles in training
        # NOTE: self.config.mb_spec.max_tokens_per_mb determines
        # the expected **total** number of tokens per micro-batch **in the forward pass**.
        # The micro batch list splitted here will be splitted to each
        # context parallel rank, so the total number of tokens per
        # GPU in a forward pass here will be `max_tokens_per_mb / cp_size`.
        mb_spec = MicroBatchSpec.new(
            self.config.mb_spec,
            n_mbs=max(min_n_mbs, self.config.mb_spec.n_mbs),
            n_mbs_divisor=pp_size,
        )
        mb_list = split_padded_tensor_dict_into_mb_list(
            input_,
            mb_spec,
            group=mpu.get_data_parallel_group(),
        )
        mb_list.mbs = [pack_tensor_dict(mb) for mb in mb_list.mbs]
        # NOTE: Pad micro-batches to:
        # 1. Reduce GPU memory fragmentation, pad actual # tokens per mb to integer multiples
        #  of GPU page size or max_tokens_per_mb
        # 2. Align sequence lengths to integer multiples of `align_to_multiple_of=tp_size*cp_size*2`
        #    to satisfy the requirement of Megatron parallelism.
        align_to_multiple_of = tp_size * cp_size * 2 if cp_size > 1 else tp_size
        align_to_multiple_of = (
            math.lcm(align_to_multiple_of, DEFAULT_VECTORIZED_ALIGNMENT_BYTES)
            if self.enable_fp8
            else align_to_multiple_of
        )
        mb_list = pad_mb_list(
            mb_list,
            pad_value=0.0,
            pad_to_maximum=self.config.pad_to_maximum,
            seq_align_to=align_to_multiple_of,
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

        # Extract vision data from multi_modal_input into top-level keys.
        # Vision tensors are placed only on padded_mb (forward side); mb (loss
        # side) gets multimodal payloads stripped. Also rebind mb_list.data to
        # a filtered copy so multimodal references are released from the
        # MicroBatchList without mutating the caller's input dict (which may
        # be reused across forward calls — see save/load round-trip test).
        if self.is_vision_model:
            for mb, padded_mb in zip(mb_list.mbs, mb_list.padded_mbs):
                extract_vision_from_multi_modal(mb, padded_mb)
            mb_list.data = {
                k: v
                for k, v in mb_list.data.items()
                if not _is_multi_modal_payload_key(k)
            }

        return mb_list

    def _chunked_lm_head_active(self) -> bool:
        return (
            getattr(getattr(self, "mcore_config", None), "chunked_lm_head_size", 0) > 0
            and not getattr(getattr(self, "config", None), "is_critic", False)
            and not getattr(self, "enable_tree_training", False)
        )

    def _last_model_chunk(self):
        return unwrap_to_gpt_model(self.model[-1])

    @staticmethod
    def _project_hidden_chunk(gpt_model, h_c: torch.Tensor) -> torch.Tensor:
        output_layer = gpt_model.output_layer
        if getattr(gpt_model, "share_embeddings_and_output_weights", False):
            output_weight = gpt_model.shared_embedding_or_output_weight()
        else:
            output_weight = output_layer.weight
        logit_scale = (
            gpt_model.config.mup_output_mult
            if getattr(gpt_model.config, "use_mup", False)
            else 1.0
        )
        h_in = (
            h_c.to(dtype=output_weight.dtype)
            if output_weight is not None and h_c.dtype != output_weight.dtype
            else h_c
        )
        # h_c is already gathered across sequence-parallel ranks by
        # _bypass_main_output_layer; disable SP temporarily for this chunk call.
        had_sp = bool(getattr(output_layer, "sequence_parallel", False))
        if had_sp:
            output_layer.sequence_parallel = False
        try:
            logits_c, _ = output_layer(h_in, weight=output_weight)
        finally:
            if had_sp:
                output_layer.sequence_parallel = True
        if logit_scale != 1.0:
            logits_c = logits_c * logit_scale
        return logits_c

    @staticmethod
    def _chunked_slice_inputs(
        inputs: dict[str, Any],
        start: int,
        end: int,
        total_len: int,
    ) -> dict[str, Any]:
        sliced: dict[str, Any] = {}
        for key, value in inputs.items():
            if key == "cu_seqlens":
                continue
            if isinstance(value, torch.Tensor):
                if value.ndim == 1 and value.shape[0] == total_len:
                    sliced[key] = value[start:end]
                elif value.ndim >= 2 and value.shape[0] * value.shape[1] == total_len:
                    flat = value.reshape(total_len, *value.shape[2:])
                    sliced[key] = flat[start:end]
                else:
                    sliced[key] = value
            else:
                sliced[key] = value
        return sliced

    @staticmethod
    def _call_loss_fn_chunked(
        loss_fn: Callable[..., torch.Tensor],
        logprobs: torch.Tensor,
        entropy: torch.Tensor,
        inputs: dict[str, Any],
        *,
        record_stats: bool,
        denominator_override: torch.Tensor | None = None,
        vocab_min_logits: torch.Tensor | None = None,
        vocab_max_logits: torch.Tensor | None = None,
        vocab_mean_logits: torch.Tensor | None = None,
        vocab_norm_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import inspect

        sig = inspect.signature(loss_fn)
        params = sig.parameters
        accepts_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: dict[str, Any] = {}
        if accepts_varkw or "vocab_min_logits" in params:
            kwargs["vocab_min_logits"] = vocab_min_logits
            kwargs["vocab_max_logits"] = vocab_max_logits
            kwargs["vocab_mean_logits"] = vocab_mean_logits
            kwargs["vocab_norm_logits"] = vocab_norm_logits
        if accepts_varkw or "record_stats" in params:
            kwargs["record_stats"] = record_stats
        if denominator_override is not None and (
            accepts_varkw or "denominator_override" in params
        ):
            kwargs["denominator_override"] = denominator_override
        return loss_fn(logprobs, entropy, inputs, **kwargs)

    @torch.no_grad()
    def _chunked_lm_head_gather(
        self,
        hidden: torch.Tensor,
        inputs: dict[str, Any],
        *,
        compute_entropy: bool = False,
    ) -> (
        torch.Tensor
        | tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ):
        """No-grad chunked projection for forward_batch / eval_batch (never materializes [L, V])."""
        chunk_size = self.mcore_config.chunked_lm_head_size
        gpt_model = self._last_model_chunk()
        orig_leading = hidden.shape[:-1]
        hidden_2d = hidden.reshape(-1, hidden.shape[-1])
        total_len = hidden_2d.shape[0]

        cp_local_labels = inputs.get("_cp_local_labels")
        labels = (
            cp_local_labels
            if cp_local_labels is not None
            else torch.roll(inputs["input_ids"], shifts=-1, dims=-1)
        )
        labels_1d = labels.reshape(-1)
        tp_group = (
            mpu.get_tensor_model_parallel_group()
            if mpu.get_tensor_model_parallel_world_size() > 1
            else None
        )

        lp_chunks: list[torch.Tensor] = []
        en_chunks: list[torch.Tensor] = []
        vmin_chunks: list[torch.Tensor] = []
        vmax_chunks: list[torch.Tensor] = []
        vmean_chunks: list[torch.Tensor] = []
        vnorm_chunks: list[torch.Tensor] = []

        for start in range(0, total_len, chunk_size):
            end = min(start + chunk_size, total_len)
            h_c = hidden_2d[start:end]
            logits_c = self._project_hidden_chunk(gpt_model, h_c)
            if compute_entropy:
                vmin_chunks.append(logits_c.detach().min(-1).values.float())
                vmax_chunks.append(logits_c.detach().max(-1).values.float())
                vmean_chunks.append(logits_c.detach().mean(-1, dtype=torch.float32))
                vnorm_chunks.append(
                    torch.linalg.vector_norm(
                        logits_c.detach(), dim=-1, dtype=torch.float32
                    )
                )
                lp_c, en_c = gather_logprobs_entropy(
                    logits_c,
                    labels_1d[start:end],
                    temperature=self.config.temperature,
                    tp_group=tp_group,
                    chunk_size=min(self.config.logprobs_chunk_size, chunk_size),
                )
                lp_chunks.append(lp_c)
                en_chunks.append(en_c)
            else:
                lp_c = gather_logprobs(
                    logits_c,
                    labels_1d[start:end],
                    temperature=self.config.temperature,
                    tp_group=tp_group,
                    chunk_size=min(self.config.logprobs_chunk_size, chunk_size),
                )
                lp_chunks.append(lp_c)
            del logits_c

        logprobs = torch.cat(lp_chunks, dim=0).reshape(orig_leading)
        if not compute_entropy:
            return logprobs
        return (
            logprobs,
            torch.cat(en_chunks, dim=0).reshape(orig_leading),
            torch.cat(vmin_chunks, dim=0).reshape(orig_leading),
            torch.cat(vmax_chunks, dim=0).reshape(orig_leading),
            torch.cat(vmean_chunks, dim=0).reshape(orig_leading),
            torch.cat(vnorm_chunks, dim=0).reshape(orig_leading),
        )

    def _chunked_train_backward(
        self,
        hidden_unpad: torch.Tensor,
        inputs: dict[str, Any],
        loss_fn: Callable[..., torch.Tensor],
        local_weight: torch.Tensor,
        total_loss_weight: torch.Tensor | None,
        loss_multiplier: float | torch.Tensor,
        per_token_loss: bool,
        token_count: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Three-stage manual backward (P1/P2/P3) with dual-root BPTT (policy + MTP).

        P1: Keep ``hidden_unpad`` graph; detach a copy for chunked LM-head loop;
            compute full microbatch ``full_denominator`` once.
        P2: For each 1024-row chunk: project ``[c, V/TP]``, compute logprobs/entropy,
            ``del logits_c`` BEFORE backward (prevents peak OOM), run
            ``(loss_c * loss_scale).backward()``, collect ``h_c.grad``.
        P3: Single dual-root ``torch.autograd.backward([hidden_unpad, mtp_root],
            [hidden_grad, mtp_grads])`` followed by detached full-microbatch stats pass.
        """
        from areal.engine.megatron_utils.mtp_tv import pop_mtp_chunked_bwd

        chunk_size = self.mcore_config.chunked_lm_head_size
        gpt_model = self._last_model_chunk()
        orig_leading = hidden_unpad.shape[:-1]
        hidden_2d = hidden_unpad.reshape(-1, hidden_unpad.shape[-1])
        total_len = hidden_2d.shape[0]
        hidden_det = hidden_2d.detach()

        cp_local_labels = inputs.get("_cp_local_labels")
        labels = (
            cp_local_labels
            if cp_local_labels is not None
            else torch.roll(inputs["input_ids"], shifts=-1, dims=-1)
        )
        labels_1d = labels.reshape(-1)
        mask = inputs["loss_mask"]
        full_denom = mask.bool().count_nonzero().clamp_min(1)

        cp_size = mpu.get_context_parallel_world_size()
        if per_token_loss:
            loss_scale = local_weight.detach().float() * loss_multiplier / cp_size
        else:
            assert total_loss_weight is not None
            loss_scale = local_weight / total_loss_weight * loss_multiplier

        tp_group = (
            mpu.get_tensor_model_parallel_group()
            if mpu.get_tensor_model_parallel_world_size() > 1
            else None
        )

        # If called under eval_batch (no grad enabled), run chunked gather + loss only.
        if not torch.is_grad_enabled() or not hidden_unpad.requires_grad:
            pop_mtp_chunked_bwd()
            (
                logprobs,
                entropy,
                vmin,
                vmax,
                vmean,
                vnorm,
            ) = self._chunked_lm_head_gather(hidden_unpad, inputs, compute_entropy=True)
            loss = self._call_loss_fn_chunked(
                loss_fn,
                logprobs,
                entropy,
                inputs,
                record_stats=True,
                vocab_min_logits=vmin,
                vocab_max_logits=vmax,
                vocab_mean_logits=vmean,
                vocab_norm_logits=vnorm,
            )
            if per_token_loss:
                assert token_count is not None
                return self._build_per_token_loss_output(
                    loss, local_weight, loss_multiplier, token_count=token_count
                )
            return loss * loss_scale

        chunk_grads: list[torch.Tensor] = []
        chunk_losses: list[torch.Tensor] = []
        all_lp: list[torch.Tensor] = []
        all_en: list[torch.Tensor] = []
        all_vmin: list[torch.Tensor] = []
        all_vmax: list[torch.Tensor] = []
        all_vmean: list[torch.Tensor] = []
        all_vnorm: list[torch.Tensor] = []

        # --- P2: per-chunk forward -> del logits -> immediate backward ---
        for start in range(0, total_len, chunk_size):
            end = min(start + chunk_size, total_len)
            h_c = hidden_det[start:end].clone().requires_grad_(True)
            logits_c = self._project_hidden_chunk(gpt_model, h_c)
            all_vmin.append(logits_c.detach().min(-1).values.float())
            all_vmax.append(logits_c.detach().max(-1).values.float())
            all_vmean.append(logits_c.detach().mean(-1, dtype=torch.float32))
            all_vnorm.append(
                torch.linalg.vector_norm(logits_c.detach(), dim=-1, dtype=torch.float32)
            )
            lp_c, en_c = gather_logprobs_entropy(
                logits_c,
                labels_1d[start:end],
                temperature=self.config.temperature,
                tp_group=tp_group,
                chunk_size=min(self.config.logprobs_chunk_size, chunk_size),
            )
            del logits_c  # Release [chunk, V/TP] before backward (OOM fix).

            sliced_inputs = self._chunked_slice_inputs(inputs, start, end, total_len)
            loss_c = self._call_loss_fn_chunked(
                loss_fn,
                lp_c,
                en_c,
                sliced_inputs,
                record_stats=False,
                denominator_override=full_denom,
            )
            scaled_c = loss_c * loss_scale
            if scaled_c.requires_grad:
                scaled_c.backward()
            grad_c = h_c.grad.clone() if h_c.grad is not None else torch.zeros_like(h_c)
            chunk_grads.append(grad_c)
            chunk_losses.append(loss_c.detach())
            all_lp.append(lp_c.detach())
            all_en.append(en_c.detach())
            del h_c

        # --- P3: single dual-root backward (policy trunk + MTP BPTT) ---
        hidden_grad = torch.cat(chunk_grads, dim=0).reshape(hidden_unpad.shape)
        mtp_bwd = pop_mtp_chunked_bwd()
        roots: list[torch.Tensor] = [hidden_unpad]
        grad_tensors: list[torch.Tensor] = [hidden_grad]
        if mtp_bwd is not None:
            mtp_root, mtp_grads = mtp_bwd
            if mtp_root is not None and mtp_root.requires_grad:
                roots.append(mtp_root)
                grad_tensors.append(mtp_grads)
        torch.autograd.backward(roots, grad_tensors)

        # Detached full-microbatch stats pass (preserves exact stats_tracker metrics).
        with torch.no_grad():
            self._call_loss_fn_chunked(
                loss_fn,
                torch.cat(all_lp, dim=0).reshape(orig_leading),
                torch.cat(all_en, dim=0).reshape(orig_leading),
                inputs,
                record_stats=True,
                vocab_min_logits=torch.cat(all_vmin, dim=0).reshape(orig_leading),
                vocab_max_logits=torch.cat(all_vmax, dim=0).reshape(orig_leading),
                vocab_mean_logits=torch.cat(all_vmean, dim=0).reshape(orig_leading),
                vocab_norm_logits=torch.cat(all_vnorm, dim=0).reshape(orig_leading),
            )

        total_loss_val = torch.stack(chunk_losses).sum()
        # Return a detached value attached to a 0-cost dummy leaf so Megatron's
        # outer backward_step completes without double-backwarding the freed graph.
        dummy_leaf = torch.zeros(
            (),
            dtype=total_loss_val.dtype,
            device=total_loss_val.device,
            requires_grad=True,
        )
        safe_loss = total_loss_val.detach() + dummy_leaf * 0.0
        if per_token_loss:
            assert token_count is not None
            return self._build_per_token_loss_output(
                safe_loss, local_weight, loss_multiplier, token_count=token_count
            )
        return safe_loss * loss_scale

    def _compute_logprobs_and_loss(
        self,
        output: torch.Tensor | ChunkedLMHeadOutput,
        inputs: dict[str, Any],
        loss_fn: Callable[..., torch.Tensor],
        loss_weight_fn: Callable[[dict[str, Any]], torch.Tensor],
        total_loss_weight: torch.Tensor | None,
        loss_multiplier: float | torch.Tensor = 1.0,
        per_token_loss: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        chunked_lm_head_active = (
            getattr(getattr(self, "mcore_config", None), "chunked_lm_head_size", 0) > 0
            and not getattr(getattr(self, "config", None), "is_critic", False)
            and not getattr(self, "enable_tree_training", False)
        )
        local_weight = loss_weight_fn(inputs)
        if per_token_loss:
            token_count = self._per_token_count(inputs, local_weight)
        if local_weight == 0:
            if chunked_lm_head_active:
                from areal.engine.megatron_utils.mtp_tv import pop_mtp_chunked_bwd

                pop_mtp_chunked_bwd()
            connected_output = (
                output.logprobs if isinstance(output, ChunkedLMHeadOutput) else output
            )
            loss = connected_output.mean() * 0.0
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
            if self.enable_tree_training:
                # Handle dummy trie (empty tree for DP synchronization)
                # When trie has no sequences, return zero loss with grad connection
                trie_node = inputs.get("trie_node")
                if trie_node is None or not trie_node.all_sequence_ids:
                    # Return zero loss that maintains gradient connection to output
                    # This ensures backward() works correctly for distributed synchronization
                    loss = output.mean() * 0.0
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
                if chunked_lm_head_active and not isinstance(
                    output, ChunkedLMHeadOutput
                ):
                    return self._chunked_train_backward(
                        output,
                        inputs,
                        loss_fn,
                        local_weight,
                        total_loss_weight,
                        loss_multiplier,
                        per_token_loss,
                        token_count=token_count if per_token_loss else None,
                    )
                cp_padded_cu_seqlens = inputs.get("_cp_padded_cu_seqlens")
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
                    cp_local_labels = inputs.get("_cp_local_labels")
                    if cp_local_labels is not None:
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
                if cp_padded_cu_seqlens is not None:
                    logprobs = reassemble_cp_packed_logprobs(
                        logprobs, cp_padded_cu_seqlens
                    )
                    entropy = reassemble_cp_packed_logprobs(
                        entropy, cp_padded_cu_seqlens
                    )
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
                    inputs = {
                        k: v for k, v in inputs.items() if not k.startswith("_cp_")
                    }
            loss = loss_fn(
                logprobs,
                entropy,
                inputs,
                vocab_min_logits=vocab_min_logits,
                vocab_max_logits=vocab_max_logits,
                vocab_mean_logits=vocab_mean_logits,
                vocab_norm_logits=vocab_norm_logits,
            )
        else:
            values = output.squeeze(-1)
            loss = loss_fn(values, inputs)

        if per_token_loss:
            return self._build_per_token_loss_output(
                loss, local_weight, loss_multiplier, token_count=token_count
            )
        assert total_loss_weight is not None
        loss_scale = local_weight / total_loss_weight * loss_multiplier
        return loss * loss_scale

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
            if getattr(
                getattr(self, "mcore_config", None), "chunked_lm_head_size", 0
            ) > 0 and not getattr(self, "enable_tree_training", False):
                logprobs = self._chunked_lm_head_gather(
                    output, inputs, compute_entropy=False
                )
                return self._reassemble_cp_forward_scalars(logprobs, inputs)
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
            cp_local_labels = inputs.get("_cp_local_labels")
            if cp_local_labels is not None:
                labels = cp_local_labels
            else:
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


# =============================================================================
# Algorithm-specific Megatron Engines
# =============================================================================


class MegatronPPOActor(MegatronEngine):
    """PPO Actor implementation using Megatron backend."""

    # Both methods read the rollout's vision tensors without modifying them.
    shared_vision_rpc_methods = frozenset({"compute_logp", "ppo_update"})

    def __init__(self, config: PPOActorConfig):
        from areal.trainer.ppo.actor import PPOActor

        super().__init__(config)
        self.actor = PPOActor(config, self)

    @torch.no_grad()
    def compute_logp(self, *args, **kwargs) -> list[torch.Tensor] | None:
        return self.actor.compute_logp(*args, **kwargs)

    @torch.no_grad()
    def compute_advantages(self, *args, **kwargs) -> list[dict[str, Any]]:
        return self.actor.compute_advantages(*args, **kwargs)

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
