# SPDX-License-Identifier: Apache-2.0
# pyright: reportMissingImports=false
"""Shared AWEX inference adapter for in-process SGLang schedulers."""

from __future__ import annotations

import gc
import math
import os
import time
from collections.abc import Callable
from typing import Any

import httpx
import torch
import torch.distributed as dist

from areal.engine.awex.adapters.weftmoe_fp8 import convert_fp8
from areal.engine.awex.memory_saver import patch_tms_hook_mode
from areal.engine.awex.metadata import serialize_metadata_gc
from areal.engine.awex.parallel import resolve_scheduler_parallel_attr
from areal.utils.environ import weftmoe_enabled, weftmoe_fp8_enabled

# AWEX imports model converters eagerly; preserve the main-branch memory-saver
# hook before importing the registry.
patch_tms_hook_mode()

from awex.meta.infer_meta_resolver import InferParamMetaResolver  # noqa: E402
from awex.meta.meta_resolver import ParamMetaResolver  # noqa: E402
from awex.meta.weight_meta import (  # noqa: E402
    ParameterMeta,
    ParameterReplicaMeta,
    ParameterShardMeta,
)
from awex.models.registry import get_infer_weights_converter  # noqa: E402
from awex.reader.nccl_reader import NCCLWorkerWeightsReader  # noqa: E402
from awex.sharding import get_sharding_strategy_builder  # noqa: E402
from awex.sharding.param_sharding import ShardingType  # noqa: E402
from awex.sharding.rank_info import RankInfo  # noqa: E402
from awex.sharding.sglang_sharding import (  # noqa: E402
    get_sglang_rank_info,
    get_sglang_sharding_strategy,
)
from awex.transfer.nccl_comm import batch_send_recv, nccl_build_recv_ops  # noqa: E402
from awex.transfer.nccl_stream_batch import (  # noqa: E402
    NcclColocateStreamBatchTransport,
)
from awex.transfer.transfer_plan import (  # noqa: E402
    TransferPlan,
    TransferPlanBuilder,
    slice_tensor,
)
from awex.util.common import AttrDict, simple_hf_config  # noqa: E402
from awex.util.tensor_util import (  # noqa: E402
    cuda_ipc_deserialize,
    reconstruct_tensors_from_groups,
)

from areal.engine.awex.adapters.inference_adapter import (  # noqa: E402
    AwexInferenceAdapter,
)
from areal.engine.awex.dte.delta_config import (  # noqa: E402
    DTERuntimeConfig,
    synchronize_wire_dtypes,
    validate_dte_world_size,
)
from areal.engine.awex.transport.metadata import (  # noqa: E402
    awex_wu_use_group,
    fetch_kv_metadata,
)
from areal.engine.awex.transport.nccl_group import (  # noqa: E402
    init_weights_update_group,
    setup_batch_isend_irecv,
)
from areal.infra.platforms import current_platform  # noqa: E402
from areal.utils import logging  # noqa: E402

logger = logging.getLogger("AwexSGLangAdapter")


class _DeviceBoundWeightsReader(NCCLWorkerWeightsReader):
    """Bind colocate communication to the model's logical CUDA device."""

    wire_parameter_provider: Callable[[], dict[str, torch.Tensor]] | None = None

    def __init__(self, *args, model: torch.nn.Module, **kwargs):
        device = next(model.parameters()).device
        if device.type != "cuda" or device.index is None:
            raise RuntimeError("AWEX reader requires model weights resumed on CUDA")
        self._model_device = device
        super().__init__(*args, model=model, **kwargs)

    def create_colocate_transport(self):
        from awex.transfer.nccl_bounded_stream import (
            BoundedMemoryNcclColocateStreamBatchTransport,
        )

        return BoundedMemoryNcclColocateStreamBatchTransport(
            self.transfer_rank, self.infer_world_size
        )

    def initialize(self):
        provider = self.wire_parameter_provider
        if provider is None:
            return super().initialize()
        from areal.engine.awex.adapters.weftmoe_fp8 import WireConverter, WireModel

        original_model, original_converter = self.model, self.weight_converter
        try:
            self.model = WireModel(original_model, provider())
            self.weight_converter = WireConverter()
            return super().initialize()
        finally:
            self.model, self.weight_converter = original_model, original_converter

    def _set_device(self) -> None:
        torch.cuda.set_device(self._model_device)
        self.barrier_device = self._model_device.index
        self.backend = "nccl"
        self.ready_tensor = torch.tensor(
            1, dtype=torch.int64, device=self._model_device
        )


class _PhysicalDeviceMetaServerClient:
    """Use physical GPU ids in AWEX colocate metadata and handshake keys."""

    _DEVICE_KEY_PREFIXES = (
        "training_serialized_weights_",
        "weights_update_finished_",
        "write_finished_",
    )

    def __init__(self, client: Any, physical_gpu_id: int):
        self._client = client
        self._physical_gpu_id = physical_gpu_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def _rewrite_device_key(self, key: str) -> str:
        if not key.startswith(self._DEVICE_KEY_PREFIXES):
            return key
        prefix_and_ip, step = key.rsplit("_", 1)
        prefix_and_ip, _logical_gpu_id = prefix_and_ip.rsplit("_", 1)
        return f"{prefix_and_ip}_{self._physical_gpu_id}_{step}"

    def add_object_to_set(self, key: str, value: Any) -> Any:
        if key == "inference_device_rank_entries":
            ip_address, _logical_gpu_id, transfer_rank = value
            value = (ip_address, self._physical_gpu_id, transfer_rank)
        return self._client.add_object_to_set(key, value)

    def get_object(self, key: str, *args: Any, **kwargs: Any) -> Any:
        return self._client.get_object(self._rewrite_device_key(key), *args, **kwargs)

    def put_object(self, key: str, *args: Any, **kwargs: Any) -> Any:
        return self._client.put_object(self._rewrite_device_key(key), *args, **kwargs)

    def get_object_then_delete(self, key: str, *args: Any, **kwargs: Any) -> Any:
        return self._client.get_object_then_delete(
            self._rewrite_device_key(key), *args, **kwargs
        )


@torch.no_grad()
def _reapply_aiter_moe_layout(model: torch.nn.Module) -> int:
    """Restore aiter's tile layout on unquantized MoE weights after an AWEX receive.

    On ROCm with SGLANG_USE_AITER=1 and the auto MoE runner, SGLang shuffles
    w13_weight/w2_weight once at load (UnquantizedFusedMoEMethod.
    process_weights_after_loading). AWEX receives checkpoint-layout rows straight
    into views of those buffers, so every expert must be shuffled again in place
    (keeping CUDA-graph addresses). Assumes the update covered all experts.
    """
    try:
        from sglang.srt.layers.moe import get_moe_runner_backend
        from sglang.srt.layers.quantization import unquant
    except ImportError:
        return 0
    if not getattr(unquant, "_use_aiter", False):
        return 0
    if not get_moe_runner_backend().is_auto():
        return 0
    from aiter.ops.shuffle import shuffle_weight

    count = 0
    for module in model.modules():
        if not isinstance(
            getattr(module, "quant_method", None), unquant.UnquantizedFusedMoEMethod
        ):
            continue
        for name in ("w13_weight", "w2_weight"):
            param = getattr(module, name, None)
            if param is not None:
                param.data.copy_(shuffle_weight(param.data, (16, 16)))
        count += 1
    return count


@torch.no_grad()
def _refresh_gemma_norm_weights(model: torch.nn.Module) -> int:
    """Refresh fused RMSNorm buffers after AWEX bypasses SGLang weight loaders."""
    try:
        from sglang.srt.layers.layernorm import GemmaRMSNorm
    except ImportError:
        return 0

    count = 0
    for module in model.modules():
        if not isinstance(module, GemmaRMSNorm):
            continue
        gemma_weight = getattr(module, "gemma_weight", None)
        if gemma_weight is None:
            continue
        # Match GemmaRMSNorm._weight_loader, retaining captured graph addresses.
        torch.add(module.weight, 1.0, out=gemma_weight)
        count += 1
    return count


def _to_awex_attr_dict(value: Any) -> Any:
    """Restore recursive attribute access missing from AWEX 0.8.1 configs."""
    if isinstance(value, dict):
        return AttrDict({key: _to_awex_attr_dict(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_to_awex_attr_dict(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_awex_attr_dict(item) for item in value)
    return value


def _get_router_dtype(config: Any) -> Any:
    """Read router dtype from a flat or multimodal Hugging Face config."""
    router_dtype = getattr(config, "router_dtype", None)
    if router_dtype is not None:
        return router_dtype
    text_config = getattr(config, "text_config", config)
    return getattr(text_config, "router_dtype", "bf16")


def _normalize_router_dtype(dtype: Any) -> str:
    normalized = str(dtype).lower().replace("torch.", "")
    aliases = {
        "bf16": "bf16",
        "bfloat16": "bf16",
        "fp16": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "fp32": "fp32",
        "float32": "fp32",
        "float": "fp32",
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported AWEX router dtype: {dtype}")
    return aliases[normalized]


def _get_legacy_awex_hf_config(model, model_runner=None):
    """Serialize the complete SGLang runtime config for legacy AWEX."""
    model_config = getattr(model_runner, "model_config", None)
    config = getattr(model_config, "hf_config", None)
    if config is None:
        config = model.config
    serialized_config = _to_awex_attr_dict(simple_hf_config(config))
    if not getattr(serialized_config, "architectures", None):
        serialized_config.architectures = [type(model).__name__]
    return serialized_config


def _ensure_awex_models_registered() -> None:
    """Rebuild AWEX's registry if an earlier eager model import failed."""
    try:
        from awex.models import registry

        registry.import_model_configs.cache_clear()
        registry.ModelRegistry.models = registry.import_model_configs()
    except Exception as exc:  # pragma: no cover - diagnostics only
        logger.warning("Failed to rebuild AWEX model registry: %s", exc)


_ensure_awex_models_registered()


class _SingleInstanceMetaResolver(ParamMetaResolver):
    """Aggregate one SGLang instance's raw metadata with AWEX primitives."""

    def __init__(self, hf_config, engine_name, infer_engine_config, raw_meta_list):
        super().__init__(hf_config)
        self._raw_meta_list = raw_meta_list
        rank0 = next(
            (info for info in raw_meta_list if info["rank_info"].global_rank == 0),
            raw_meta_list[0],
        )
        self._model_arch_name = rank0["model_arch_name"]
        self._sharding_strategy = get_sharding_strategy_builder(engine_name)(
            self._model_arch_name,
            infer_engine_config,
            rank0["rank_info"],
        )

    def get_model_arch_name(self) -> str:
        return self._model_arch_name

    @serialize_metadata_gc
    def get_parameters_meta(self):
        return self._build_params_meta()

    def _get_params_raw_meta(self):
        return self._raw_meta_list

    def _get_sharding_info(self, name, rank_info, param_meta):
        return self._sharding_strategy.get_sharding_strategy(
            name, rank_info=rank_info, param_meta=param_meta
        )


class AwexSGLangAdapter(AwexInferenceAdapter):
    """Shared SGLang adapter for v1 colocate and v2 separated transfer."""

    def __init__(self, scheduler: Any):
        self._scheduler = scheduler
        self._transfer_plan: TransferPlan | None = None
        self._weights_update_group = None
        self._weights_update_group_gloo = None
        self._world_size: int | None = None
        self._separation_delta_transport: NcclColocateStreamBatchTransport | None = None
        self._separation_wire_dtypes: tuple[torch.dtype, ...] | None = None
        self._transfer_rank: int | None = None
        self._rank_info: RankInfo | None = None
        self._weight_converter = None
        self._parameter_layout: str | None = None
        self._weftmoe_fp8_meta: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = (
            None
        )
        self._parameters: dict[str, torch.Tensor] | None = None
        self._released_tags: set[str] = set()
        self._colocate_admin_api_key: str = "areal-admin-key"
        self._colocate_http_client: httpx.Client | None = None
        self._colocate_timeout_s: float = 120.0
        self._colocate_transport = None
        self._train_to_infer_device_mapping: dict | None = None
        self._infer_to_train_device_mapping: dict | None = None
        self._dte_config = DTERuntimeConfig.from_env()
        self._legacy_meta_server_client = None
        self._legacy_reader: _DeviceBoundWeightsReader | None = None
        self._legacy_transfer_rank: int | None = None
        self._legacy_local_gpu_id: int | None = None
        self._legacy_infer_world_size: int | None = None
        self._legacy_train_world_size: int | None = None
        self._legacy_meta_server_addr: str | None = None
        self._legacy_instance_world_size: int | None = None
        self._legacy_num_infer_engines: int | None = None
        self._legacy_engine_rank: int | None = None
        self._legacy_instance_local_rank: int | None = None
        self._legacy_infer_params_meta = None
        self._legacy_infer_conf: dict | None = None
        self._qwen35_fp8_receiver = None
        self._qwen4_frozen_contract = None
        self._qwen4_frozen_binder = None
        self._qwen4_parameter_identity = None
        self._initialized = False

    def _get_model(self) -> torch.nn.Module:
        return self._scheduler.tp_worker.model_runner.model

    def _get_awex_hf_config(self):
        """Return the complete runtime HF config retained by SGLang."""
        model_runner = self._scheduler.tp_worker.model_runner
        model_config = getattr(model_runner, "model_config", None)
        hf_config = getattr(model_config, "hf_config", None)
        if hf_config is None:
            hf_config = self._get_model().config
        return hf_config

    def _serialize_awex_hf_config(self) -> dict[str, Any]:
        config = self._get_awex_hf_config().to_dict()
        if not config.get("architectures"):
            config["architectures"] = [self._get_model_arch_name()]
        return config

    def _get_model_arch_name(self) -> str:
        return type(self._get_model()).__name__

    def _get_model_context(self) -> dict[str, Any]:
        server_args = self._scheduler.server_args
        tp_size = int(getattr(server_args, "tp_size", 1))
        pp_size = int(getattr(server_args, "pp_size", 1))
        dp_size = int(getattr(server_args, "dp_size", 1))

        def rank_attr(name: str) -> int | None:
            return resolve_scheduler_parallel_attr(self._scheduler, name)

        tp_rank = rank_attr("tp_rank")
        if tp_rank is None and self._legacy_instance_local_rank is not None:
            tp_rank = self._legacy_instance_local_rank % tp_size
        if tp_rank is None and tp_size == 1:
            tp_rank = 0
        if tp_rank is None or not 0 <= tp_rank < tp_size:
            raise RuntimeError("Cannot resolve a valid AWEX inference TP rank")
        pp_rank = rank_attr("pp_rank")
        if pp_rank is None:
            pp_rank = (
                self._legacy_instance_local_rank // tp_size
                if self._legacy_instance_local_rank is not None
                else (0 if pp_size == 1 else None)
            )
        if pp_rank is None or not 0 <= pp_rank < pp_size:
            raise RuntimeError("Cannot resolve a valid AWEX inference PP rank")
        attn_tp_rank = rank_attr("attn_tp_rank")
        attn_tp_size = rank_attr("attn_tp_size")
        attn_dp_rank = rank_attr("attn_dp_rank")

        if self._legacy_instance_world_size is not None:
            world_size = self._legacy_instance_world_size
            global_rank = self._legacy_instance_local_rank
        elif dist.is_available() and dist.is_initialized():
            world_size = int(dist.get_world_size())
            global_rank = int(dist.get_rank())
        else:
            world_size = int(tp_size * pp_size)
            global_rank = pp_rank * tp_size + tp_rank

        if self._legacy_instance_world_size is not None:
            local_rank = tp_rank
        else:
            # SGLang 0.5.20 selects the model device from scheduler.ps.gpu_id.
            # LOCAL_RANK can still refer to the parent launcher.
            gpu_id = rank_attr("gpu_id")
            if gpu_id is not None:
                local_rank = gpu_id
            else:
                local_rank = int(
                    getattr(
                        self._scheduler,
                        "local_rank",
                        os.environ.get("LOCAL_RANK", 0),
                    )
                )

        return {
            "scheduler": self._scheduler,
            "infer_engine_config": server_args,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "pp_rank": pp_rank,
            "pp_size": pp_size,
            "dp_size": dp_size,
            "world_size": world_size,
            "global_rank": global_rank,
            "local_rank": local_rank,
            "attn_tp_rank": tp_rank if attn_tp_rank is None else attn_tp_rank,
            "attn_tp_size": tp_size if attn_tp_size is None else attn_tp_size,
            "attn_dp_rank": 0 if attn_dp_rank is None else attn_dp_rank,
        }

    @property
    def parallelism_strategy(self) -> dict:
        model_context = self._get_model_context()
        server_args = self._scheduler.server_args
        tp_size = int(getattr(server_args, "tp_size", model_context["tp_size"]))
        pp_size = int(getattr(server_args, "pp_size", model_context["pp_size"]))
        dp_size = int(getattr(server_args, "dp_size", model_context["dp_size"]))
        ep_size = int(getattr(server_args, "ep_size", 1))

        return {
            "world_size": int(model_context["world_size"]),
            "tp_size": tp_size,
            "pp_size": pp_size,
            "dp_size": dp_size,
            "ep_size": ep_size,
            "num_engines": self._legacy_num_infer_engines or 1,
            "converter_context": {
                "engine_name": "sglang",
                "infer_atten_tp_size": int(model_context["attn_tp_size"]),
                "hf_config": self._serialize_awex_hf_config(),
                "router_dtype": _normalize_router_dtype(
                    _get_router_dtype(self._get_model().config)
                ),
                "device_backend": current_platform.device_type,
            },
        }

    def get_parallelism(self) -> dict:
        """Compatibility method used by the v1 SGLang scheduler plugin."""
        model_context = self._get_model_context()
        server_args = self._scheduler.server_args
        return {
            "world_size": model_context["world_size"],
            "tp_size": int(getattr(server_args, "tp_size", model_context["tp_size"])),
            "pp_size": int(getattr(server_args, "pp_size", model_context["pp_size"])),
            "dp_size": int(getattr(server_args, "dp_size", model_context["dp_size"])),
            "ep_size": int(getattr(server_args, "ep_size", 1)),
            "num_engines": self._legacy_num_infer_engines or 1,
        }

    def _build_rank_info(self) -> RankInfo:
        model_context = self._get_model_context()
        return get_sglang_rank_info(model_context, engine_rank=0)

    def _unfuse_params(
        self, name: str, tensor: torch.Tensor
    ) -> list[tuple[str, torch.Tensor]]:
        """Expose fused SGLang tensors as the HF layout used by FSDP."""
        if "qkv_proj" in name:
            cfg = self._get_model().config
            num_heads = cfg.num_attention_heads
            num_kv_heads = getattr(cfg, "num_key_value_heads", num_heads)
            total_head_units = num_heads + 2 * num_kv_heads
            dim0 = tensor.shape[0]
            q_size = dim0 * num_heads // total_head_units
            kv_size = dim0 * num_kv_heads // total_head_units
            return [
                (name.replace("qkv_proj", "q_proj"), tensor.narrow(0, 0, q_size)),
                (
                    name.replace("qkv_proj", "k_proj"),
                    tensor.narrow(0, q_size, kv_size),
                ),
                (
                    name.replace("qkv_proj", "v_proj"),
                    tensor.narrow(0, q_size + kv_size, kv_size),
                ),
            ]
        if "gate_up_proj" in name:
            half = tensor.shape[0] // 2
            return [
                (name.replace("gate_up_proj", "gate_proj"), tensor.narrow(0, 0, half)),
                (name.replace("gate_up_proj", "up_proj"), tensor.narrow(0, half, half)),
            ]
        if "shared_experts" in name and "gate_up_weight" in name:
            half = tensor.shape[0] // 2
            return [
                (
                    name.replace("gate_up_weight", "gate_proj.weight"),
                    tensor.narrow(0, 0, half),
                ),
                (
                    name.replace("gate_up_weight", "up_proj.weight"),
                    tensor.narrow(0, half, half),
                ),
            ]
        if "shared_experts" in name and name.endswith("down_weight"):
            return [(name.replace("down_weight", "down_proj.weight"), tensor)]
        if ".experts.w13_weight" in name:
            cfg = self._get_model().config
            num_routed = getattr(cfg, "num_experts", None) or cfg.n_routed_experts
            prefix = name.replace(".w13_weight", "")
            result = []
            ffn_hidden = tensor.shape[1] // 2
            for i in range(tensor.shape[0]):
                expert_tensor = tensor[i]
                if i < num_routed:
                    expert_prefix = f"{prefix}.{i}"
                else:
                    shared_idx = i - num_routed
                    num_shared = tensor.shape[0] - num_routed
                    if num_shared > 1:
                        expert_prefix = prefix.replace(
                            "experts", f"shared_experts.{shared_idx}"
                        )
                    else:
                        expert_prefix = prefix.replace("experts", "shared_experts")
                result.append(
                    (f"{expert_prefix}.gate_proj.weight", expert_tensor[:ffn_hidden])
                )
                result.append(
                    (f"{expert_prefix}.up_proj.weight", expert_tensor[ffn_hidden:])
                )
            return result
        if ".experts.w2_weight" in name:
            cfg = self._get_model().config
            num_routed = getattr(cfg, "num_experts", None) or cfg.n_routed_experts
            prefix = name.replace(".w2_weight", "")
            result = []
            for i in range(tensor.shape[0]):
                if i < num_routed:
                    expert_prefix = f"{prefix}.{i}"
                else:
                    shared_idx = i - num_routed
                    num_shared = tensor.shape[0] - num_routed
                    if num_shared > 1:
                        expert_prefix = prefix.replace(
                            "experts", f"shared_experts.{shared_idx}"
                        )
                    else:
                        expert_prefix = prefix.replace("experts", "shared_experts")
                result.append((f"{expert_prefix}.down_proj.weight", tensor[i]))
            return result
        return [(name, tensor)]

    def _build_sharding_strategy(self, rank_info: RankInfo):
        model_name = self._get_model_arch_name()
        if self._parameter_layout == "hf":
            architectures = getattr(self._get_model().config, "architectures", None)
            if architectures:
                model_name = architectures[0]
        infer_engine_config = self._scheduler.server_args
        return get_sglang_sharding_strategy(model_name, infer_engine_config, rank_info)

    def _get_weight_converter(self, rank_info: RankInfo):
        if self._weight_converter is None:
            self._weight_converter = get_infer_weights_converter(
                "sglang",
                self._get_model_arch_name(),
                self._get_model().config,
                rank_info,
                self._scheduler.server_args,
            )
        return self._weight_converter

    def prepare_weftmoe_fp8_metadata(self) -> None:
        """Describe WeftMoE's wire layout on the scheduler thread before startup."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE

        # Match WeftMoE prepare_fp8_weights without packing or resizing the model.
        block = 32 if torch.cuda.get_device_capability() == (10, 3) else 128
        self._weftmoe_fp8_meta = {}
        for layer in self._get_model().modules():
            if isinstance(layer, FusedMoE):
                for param in (layer.w13_weight, layer.w2_weight):
                    experts, rows, cols = param.shape
                    self._weftmoe_fp8_meta[id(param)] = (
                        torch.empty(param.shape, dtype=torch.uint8, device="meta"),
                        torch.empty(
                            (experts, rows // block, cols // block),
                            dtype=torch.float32,
                            device="meta",
                        ),
                    )

    def _iter_hf_params(
        self,
        rank_info: RankInfo,
        *,
        metadata_only: bool = False,
        for_export: bool = False,
    ):
        """Yield parameters in the canonical layout selected by training."""
        fp8_parameters = {}
        if weftmoe_fp8_enabled():
            if self._parameter_layout == "hf":
                raise ValueError(
                    "WeftMoE FP8 requires the AWEX canonical converter layout"
                )
            if metadata_only:
                if self._weftmoe_fp8_meta is None:
                    raise RuntimeError(
                        "Prepare WeftMoE FP8 metadata before starting AWEX"
                    )
                fp8_parameters = self._weftmoe_fp8_meta
            else:
                from weftmoe.sglang import fp8_parameter_map

                fp8_parameters = fp8_parameter_map(self._get_model())
        if self._parameter_layout == "hf":
            for name, param in self._get_model().named_parameters():
                yield from self._unfuse_params(name, param.data)
            return

        converter = self._get_weight_converter(rank_info)
        converted_names: set[str] = set()
        embed_tensor: torch.Tensor | None = None

        parameters = self._get_model().named_parameters()
        if self._qwen35_fp8_receiver is not None:
            self._qwen35_fp8_receiver.validate_storage(self._get_model())
            parameters = (
                self._qwen35_fp8_receiver.export_parameters()
                if for_export
                else self._qwen35_fp8_receiver.named_parameters(
                    metadata_only=metadata_only
                )
            )
        for name, param in parameters:
            if id(param) in fp8_parameters:
                yield from convert_fp8(converter, name, *fp8_parameters[id(param)])
                continue
            data = (
                torch.empty_like(param, device="meta")
                if metadata_only and fp8_parameters
                else param.data
            )
            for hf_name, hf_tensor in converter.convert_param(name, data):
                converted_names.add(hf_name)
                if hf_name == "model.embed_tokens.weight":
                    embed_tensor = hf_tensor
                yield hf_name, hf_tensor

        model_context = self._get_model_context()
        if (
            getattr(self._get_model().config, "tie_word_embeddings", False)
            and model_context["pp_rank"] == model_context["pp_size"] - 1
            and "lm_head.weight" not in converted_names
            and embed_tensor is not None
        ):
            yield "lm_head.weight", embed_tensor

    def _compute_legacy_local_raw_meta(self) -> dict:
        if weftmoe_fp8_enabled() or self._qwen35_fp8_receiver is not None:
            # AWEX's resolver discovers parameters from the runtime model. WeftMoE and
            # DeepGEMM expose distinct weight and scale buffers on the wire.
            rank_info = get_sglang_rank_info(
                self._get_model_context(), engine_rank=self._legacy_engine_rank or 0
            )
            return {
                "rank_info": rank_info,
                "model_arch_name": self._get_model_arch_name(),
                "params_meta": [
                    {
                        "name": name,
                        "numel": param.numel(),
                        "shape": tuple(param.shape),
                        "dtype": str(param.dtype).removeprefix("torch."),
                    }
                    for name, param in self._iter_hf_params(
                        rank_info, metadata_only=True
                    )
                ],
            }
        return InferParamMetaResolver._get_model_param_info(
            "sglang",
            self._scheduler.server_args,
            convert_params=True,
            engine_rank=self._legacy_engine_rank or 0,
            model=self._get_model(),
            model_context=self._get_model_context(),
        )

    def _build_legacy_instance_params_meta(self):
        local_raw = self._compute_legacy_local_raw_meta()
        instance_world = self._legacy_instance_world_size or 1
        if instance_world > 1:
            client = self._legacy_meta_server_client
            prefix = f"infer_instance_raw_meta_{self._legacy_engine_rank}"
            client.put_object(f"{prefix}_{self._legacy_instance_local_rank}", local_raw)
            raw_meta_list = [
                client.get_object(f"{prefix}_{rank}", timeout=300.0)
                for rank in range(instance_world)
            ]
        else:
            raw_meta_list = [local_raw]

        for info in raw_meta_list:
            rank_info = info.get("rank_info")
            if isinstance(rank_info, dict):
                info["rank_info"] = RankInfo(**rank_info)

        resolver = _SingleInstanceMetaResolver(
            self._get_model().config,
            "sglang",
            self._scheduler.server_args,
            raw_meta_list,
        )
        return resolver.get_parameters_meta()

    def prepare_frozen_weights(self, meta_server_addr: str) -> None:
        """Verify frozen Qwen4 weights before the scheduler accepts requests."""
        from awex.meta.meta_server import MetaServerClient

        from areal.engine.awex.utils import awex_colocate_timeout_s

        host, port = meta_server_addr.rsplit(":", 1)
        self._legacy_meta_server_client = MetaServerClient(host, int(port))
        info = self._legacy_meta_server_client.get_object(
            "awex_train_info", timeout=awex_colocate_timeout_s()
        )
        self._legacy_train_world_size = info["train_world_size"]
        self._bind_qwen4_frozen_contract(awex_colocate_timeout_s())

    def _bind_qwen4_frozen_contract(self, timeout_s: float) -> None:
        from pathlib import Path

        from awex.models.qwen4_exp import register_qwen4_exp_awex
        from sglang.srt.managers.scheduler_components import weight_updater

        from areal.models.mcore.qwen4_exp_awex_binding import SglangFrozenBinder
        from areal.models.mcore.qwen4_exp_awex_contract import FrozenCheckpoint

        train_info = self._legacy_meta_server_client.get_object(
            "awex_train_info", timeout=timeout_s
        )
        description = train_info["qwen4_exp_frozen_contract"]
        checkpoint = FrozenCheckpoint(
            Path(self._scheduler.server_args.model_path),
            description["language_model_only"],
        )
        contract = checkpoint.contract
        if (
            train_info.get("train_world_size") != self._legacy_train_world_size
            or train_info.get("qwen4_exp_frozen_contract") != contract.to_dict()
        ):
            raise ValueError("Training and inference frozen contracts differ")
        proof = train_info["qwen4_exp_frozen_proof"]
        if proof.keys() != checkpoint.source_names:
            raise ValueError("Incomplete training frozen-weight proof")
        if self._qwen4_frozen_binder is not None:
            if (
                self._qwen4_frozen_contract != contract
                or self._qwen4_frozen_binder.expected_proof != proof
            ):
                raise ValueError("Frozen initialization evidence changed")
            return
        binder = SglangFrozenBinder(
            self._get_model, contract, weight_updater, checkpoint, proof
        )
        binder.verify_loaded()
        register_qwen4_exp_awex(sglang_binder=binder)
        self._qwen4_frozen_contract = contract
        self._qwen4_frozen_binder = binder

    def _get_legacy_weight_metadata(self):
        if self._legacy_engine_rank is None:
            raise RuntimeError("Legacy SGLang AWEX adapter is not initialized")
        if (
            type(self._get_model()).__name__ == "Qwen4ExpForConditionalGeneration"
            and self._qwen4_frozen_binder is None
        ):
            raise RuntimeError("Qwen4Exp metadata requires matching frozen contracts")
        if self._legacy_infer_params_meta is None:
            fp8_policy = self._configure_qwen35_fp8()
            self._legacy_infer_params_meta = self._build_legacy_instance_params_meta()
            if fp8_policy is not None:
                fp8_policy.validate_metadata(self._legacy_infer_params_meta)
        return self._legacy_infer_params_meta

    def _configure_qwen35_fp8(self):
        from areal.engine.awex.qwen3_5_fp8 import Qwen35FP8Policy, Qwen35FP8Receiver

        if self._get_model_arch_name() not in Qwen35FP8Policy.architectures:
            return None
        policy = Qwen35FP8Policy.from_config(self._get_awex_hf_config())
        if policy is not None:
            if self._dte_config.enabled:
                raise ValueError(
                    "Qwen3.5 FP8 AWEX requires full weight transfer; disable DTE delta transfer"
                )
            policy.validate_runtime(self._get_model(), self._scheduler.server_args)
            policy.register_awex()
            converter = self._get_weight_converter(self._build_rank_info())
            weight_names: set[str] = set()
            for name, parameter in self._get_model().named_parameters():
                if name.endswith("_scale_inv"):
                    continue
                for canonical, tensor in converter.convert_param(name, parameter.data):
                    if canonical.endswith("_scale_inv"):
                        continue
                    expected_fp8 = policy.quantizes(canonical)
                    if expected_fp8 != (tensor.dtype == torch.float8_e4m3fn):
                        raise ValueError(
                            f"Qwen3.5 AWEX precision mismatch for {canonical}: got {tensor.dtype}, FP8 expected={expected_fp8}"
                        )
                    if expected_fp8:
                        weight_names.add(name)
            if self._qwen35_fp8_receiver is None:
                self._qwen35_fp8_receiver = Qwen35FP8Receiver(
                    self._get_model(), weight_names
                )
            self._qwen35_fp8_receiver.validate_storage(self._get_model())
        return policy

    def get_weight_metadata(self, parameter_layout: str = "hf") -> list[ParameterMeta]:
        if self._legacy_engine_rank is not None:
            return self._get_legacy_weight_metadata()
        if parameter_layout not in {"awex", "hf"}:
            raise ValueError(f"Unsupported parameter layout: {parameter_layout}")
        if self._parameter_layout not in (None, parameter_layout):
            raise RuntimeError(
                "AWEX SGLang adapter is already configured for parameter layout "
                f"{self._parameter_layout}, got {parameter_layout}"
            )
        self._parameter_layout = parameter_layout
        fp8_policy = self._configure_qwen35_fp8()
        if fp8_policy is not None and parameter_layout != "awex":
            raise ValueError("Qwen3.5 FP8 requires the native AWEX parameter layout")
        rank_info = self._build_rank_info()
        strategy = self._build_sharding_strategy(rank_info)
        self._rank_info = rank_info

        metadata: list[ParameterMeta] = []

        for hf_name, local_tensor in self._iter_hf_params(
            rank_info, metadata_only=True
        ):
            local_shape = tuple(local_tensor.shape)
            sharding_type, sharding_dim, num_shards = strategy.get_sharding_strategy(
                hf_name
            )

            global_offset = [0] * len(local_shape)
            if sharding_type == ShardingType.TP_SHARDING:
                rank_pos = rank_info.tp_rank
            elif sharding_type == ShardingType.DP_TP_SHARDING:
                rank_pos = rank_info.attn_tp_rank
            elif sharding_type == ShardingType.EP_SHARDING:
                rank_pos = rank_info.ep_rank
            elif sharding_type == ShardingType.EP_TP_SHARDING:
                rank_pos = rank_info.ep_tp_rank
            else:
                rank_pos = 0

            if sharding_type != ShardingType.NO_SHARDING and 0 <= sharding_dim < len(
                local_shape
            ):
                global_offset[sharding_dim] = int(rank_pos) * int(
                    local_shape[sharding_dim]
                )

            global_shape = list(local_shape)
            if sharding_type != ShardingType.NO_SHARDING and 0 <= sharding_dim < len(
                global_shape
            ):
                global_shape[sharding_dim] = int(local_shape[sharding_dim]) * int(
                    num_shards
                )

            shard_meta = ParameterShardMeta(
                tp_rank=rank_info.tp_rank,
                attn_tp_rank=rank_info.attn_tp_rank,
                pp_rank=rank_info.pp_rank,
                ep_rank=rank_info.ep_rank,
                ep_tp_rank=rank_info.ep_tp_rank,
                global_rank=rank_info.global_rank,
                world_size=rank_info.world_size,
                engine_rank=rank_info.engine_rank,
                cp_rank=rank_info.cp_rank,
                cp_size=rank_info.cp_size,
                cp_mode=rank_info.cp_mode,
                name=hf_name,
                shape=local_shape,
                numel=int(local_tensor.numel()),
                dtype=local_tensor.dtype,
                global_offset=tuple(global_offset),
                sharding_type=sharding_type,
                num_shards=int(num_shards),
                sharding_dim=int(sharding_dim),
            )

            replica = ParameterReplicaMeta(shards=[shard_meta])
            metadata.append(
                ParameterMeta(
                    name=hf_name,
                    global_numel=math.prod(global_shape) if global_shape else 1,
                    global_shape=tuple(global_shape),
                    dtype=local_tensor.dtype,
                    shards=[shard_meta],
                    replicas=[replica],
                )
            )

        if fp8_policy is not None:
            fp8_policy.validate_metadata(metadata)
        return metadata

    def get_local_shard_parameters(
        self, required_names: list[str] | None = None
    ) -> dict[str, torch.Tensor]:
        required = set(required_names) if required_names else None
        local_params: dict[str, torch.Tensor] = {}

        rank_info = self._rank_info or self._build_rank_info()
        for hf_name, hf_tensor in self._iter_hf_params(rank_info):
            if required is None or hf_name in required:
                local_params[hf_name] = hf_tensor

        self._parameters = local_params
        return local_params

    def save_parameters(self, save_path: str, names: list[str] | None = None) -> None:
        required = set(names) if names else None
        rank_info = self._rank_info or self._build_rank_info()
        cpu_params = {
            name: tensor.detach().cpu().clone()
            for name, tensor in self._iter_hf_params(rank_info, for_export=True)
            if required is None or name in required
        }
        torch.save(cpu_params, save_path)

    def randomize_parameters(self) -> None:
        for _, param in self._get_model().named_parameters():
            param.data.normal_()

    def init_weight_update_group(
        self,
        pair_name: str,
        master_addr: str,
        master_port: int,
        transfer_rank: int,
        world_size: int,
        kv_store_url: str,
        infer_world_size: int,
        train_world_size: int,
        num_engines: int,
        timeout_s: float = 300.0,
    ) -> None:
        if weftmoe_enabled():
            raise NotImplementedError(
                "WeftMoE requires the v1 PPOTrainer colocated AWEX path"
            )
        if self._dte_config.enabled:
            validate_dte_world_size(world_size, infer_world_size, train_world_size)

        per_engine_world = infer_world_size // num_engines
        ctx = self._get_model_context()
        tp_size = int(ctx["tp_size"])
        tp_rank = int(ctx["tp_rank"])
        pp_size = int(ctx["pp_size"])
        pp_rank = int(ctx["pp_rank"])
        if per_engine_world != tp_size * pp_size:
            raise RuntimeError(
                "awex per-engine world mismatch: gateway reports "
                f"infer_world_size={infer_world_size} / num_engines={num_engines} "
                f"= {per_engine_world}, but local engine has "
                f"tp_size*pp_size={tp_size * pp_size}"
            )

        engine_local_rank = pp_rank * tp_size + tp_rank
        global_rank = transfer_rank * per_engine_world + engine_local_rank
        self._transfer_rank = global_rank
        self._world_size = world_size

        infer_meta, train_meta = fetch_kv_metadata(kv_store_url, pair_name, timeout_s)

        builder = TransferPlanBuilder(
            infer_world_size=infer_world_size,
            train_world_size=train_world_size,
            num_infer_engines=num_engines,
        )
        self._transfer_plan = builder.build_local_transfer_plan(
            infer_meta, train_meta, global_transfer_rank=global_rank
        )

        os.environ["TORCHELASTIC_USE_AGENT_STORE"] = str(False)
        self._weights_update_group = init_weights_update_group(
            master_address=master_addr,
            master_port=master_port,
            rank=global_rank,
            world_size=world_size,
            group_name=f"awex_{pair_name}",
            role="inference",
        )
        self._weights_update_group_gloo = init_weights_update_group(
            master_address=master_addr,
            master_port=master_port,
            rank=global_rank,
            world_size=world_size,
            group_name=f"awex_{pair_name}_gloo",
            backend="gloo",
            role="inference",
        )
        if self._dte_config.enabled:
            self._separation_wire_dtypes = synchronize_wire_dtypes(
                self._transfer_plan,
                self._weights_update_group_gloo,
            )
        logger.info(
            "Initialized AWEX weight update groups for pair=%s role=inference "
            "rank=%s world_size=%s nccl=awex_%s gloo=awex_%s_gloo",
            pair_name,
            global_rank,
            world_size,
            pair_name,
            pair_name,
        )

    def execute_weight_update(self, version: int) -> None:
        if self._dte_config.enabled:
            self._execute_separation_weight_update(version)
            return

        if self._transfer_plan is None:
            raise RuntimeError("Transfer plan is not initialized")
        if self._weights_update_group is None:
            raise RuntimeError("Weight update group is not initialized")
        if self._weights_update_group_gloo is None:
            raise RuntimeError("Gloo weight update group is not initialized")

        if self._qwen35_fp8_receiver is not None:
            self._qwen35_fp8_receiver.validate_storage(self._get_model())
        params = self.get_local_shard_parameters()
        recv_ops, non_contiguous_pairs, _ = nccl_build_recv_ops(
            params,
            self._transfer_plan,
            self._weights_update_group,
        )
        batch_send_recv(
            send_ops=[],
            recv_ops=recv_ops,
            blocking=True,
            use_group=awex_wu_use_group(),
        )

        for original, contiguous in non_contiguous_pairs:
            original.copy_(contiguous)

        self._finish_qwen35_fp8_update(version)
        current_platform.synchronize()
        dist.barrier(group=self._weights_update_group_gloo)

    def _execute_separation_weight_update(self, version: int) -> None:
        """Receive either a sparse AdamW update or its dense fallback."""
        if self._transfer_plan is None:
            raise RuntimeError("Transfer plan is not initialized")
        if self._weights_update_group is None:
            raise RuntimeError("Weight update group is not initialized")
        if self._weights_update_group_gloo is None:
            raise RuntimeError("Gloo weight update group is not initialized")

        decision = torch.tensor([1], dtype=torch.int64)
        dist.all_reduce(
            decision, op=dist.ReduceOp.MIN, group=self._weights_update_group_gloo
        )
        use_delta = bool(decision.item())
        params = self.get_local_shard_parameters()

        if use_delta:
            self._execute_separation_delta_recv(params, version)
        else:
            recv_ops, non_contiguous_pairs, _ = nccl_build_recv_ops(
                params,
                self._transfer_plan,
                self._weights_update_group,
            )
            batch_send_recv(
                send_ops=[],
                recv_ops=recv_ops,
                blocking=True,
                use_group=awex_wu_use_group(),
            )
            for original, contiguous in non_contiguous_pairs:
                original.copy_(contiguous)

        current_platform.synchronize()
        dist.barrier(group=self._weights_update_group_gloo)

    def _execute_separation_delta_recv(
        self,
        recv_params: dict[str, torch.Tensor],
        version: int,
    ) -> None:
        from dte.core.colocate_protocol import (
            _filter_plan_by_dtype,
            _ops_by_recv_dtype,
            _PlanView,
            two_round_delta_exchange,
        )

        if self._transfer_plan is None:
            raise RuntimeError("Transfer plan is not initialized")
        if self._weights_update_group is None:
            raise RuntimeError("Weight update group is not initialized")
        if self._transfer_rank is None or self._world_size is None:
            raise RuntimeError("Transfer rank/world size is not initialized")
        if self._separation_wire_dtypes is None:
            raise RuntimeError("Separation DTE wire dtypes are not initialized")

        operations = [
            op for ops in self._transfer_plan.operations.values() for op in ops
        ]
        operations_by_dtype = _ops_by_recv_dtype(operations)
        identity_mapping = {rank: rank for rank in range(self._world_size)}
        empty_plan = _PlanView({})
        device = torch.device(f"cuda:{torch.cuda.current_device()}")

        if self._separation_delta_transport is None:
            self._separation_delta_transport = NcclColocateStreamBatchTransport(
                self._transfer_rank, self._world_size
            )
        schedule_fn = (
            self._separation_delta_transport.execute_recursive_partition_stream_transfer
        )

        operation_count = 0
        for dtype in self._separation_wire_dtypes:
            ops = operations_by_dtype.get(dtype, [])
            recv_plan = _filter_plan_by_dtype(self._transfer_plan, dtype, is_send=False)
            two_round_delta_exchange(
                transfer_rank=self._transfer_rank,
                world_size=self._world_size,
                send_plan=empty_plan,
                recv_plan=recv_plan,
                train_to_infer_device_mapping=identity_mapping,
                weights_update_group=self._weights_update_group,
                send_payloads_by_op={},
                recv_params=recv_params,
                value_dtype=dtype,
                device=device,
                schedule_fn=schedule_fn,
                slice_fn=slice_tensor,
                rank_coordinate=f"infer-{self._transfer_rank}",
                step_id=version,
            )
            operation_count += len(ops)

        logger.info(
            "separation delta v%d received %d ops across %d dtypes",
            version,
            operation_count,
            len(self._separation_wire_dtypes),
        )

    def batch_isend_irecv(self, **kwargs) -> None:
        if self._weights_update_group_gloo is None:
            raise RuntimeError("Gloo weight update group is not initialized")
        setup_kwargs = {
            k: v for k, v in kwargs.items() if k not in ("world_size", "barrier_group")
        }
        setup_batch_isend_irecv(
            self._weights_update_group,
            self._transfer_rank,
            kwargs.get("world_size", 0),
            barrier_group=self._weights_update_group_gloo,
            **setup_kwargs,
        )

    def teardown_weight_update_group(self) -> None:
        if self._weights_update_group is not None and dist.is_initialized():
            dist.destroy_process_group(self._weights_update_group)
        if self._weights_update_group_gloo is not None and dist.is_initialized():
            dist.destroy_process_group(self._weights_update_group_gloo)
        self._weights_update_group = None
        self._weights_update_group_gloo = None
        self._transfer_plan = None
        self._transfer_rank = None
        self._world_size = None
        self._separation_delta_transport = None
        self._separation_wire_dtypes = None
        self._rank_info = None
        self._weight_converter = None
        self._parameter_layout = None
        self._parameters = None
        if self._colocate_http_client is not None:
            self._colocate_http_client.close()
            self._colocate_http_client = None
        self._colocate_transport = None
        self._train_to_infer_device_mapping = None
        self._infer_to_train_device_mapping = None

    def initialize(
        self,
        meta_server_addr: str,
        transfer_rank: int,
        infer_world_size: int,
        train_world_size: int,
        local_gpu_id: int,
        timeout_s: float = 300.0,
    ) -> None:
        """Initialize the v1 MetaServer-based SGLang reader."""
        from awex.meta.meta_server import MetaServerClient

        if infer_world_size != train_world_size:
            raise ValueError(
                "Colocate mode requires equal total rank counts, got "
                f"infer={infer_world_size} vs train={train_world_size}"
            )

        self._legacy_transfer_rank = transfer_rank
        self._legacy_local_gpu_id = local_gpu_id
        self._legacy_infer_world_size = infer_world_size
        self._legacy_train_world_size = train_world_size
        self._legacy_meta_server_addr = meta_server_addr

        server_args = self._scheduler.server_args
        tp_size = int(getattr(server_args, "tp_size", 1))
        pp_size = int(getattr(server_args, "pp_size", 1))
        instance_world = max(1, tp_size * pp_size)
        if infer_world_size % instance_world != 0:
            raise ValueError(
                f"infer_world_size ({infer_world_size}) must be divisible by "
                f"tp_size * pp_size ({instance_world})"
            )
        self._legacy_instance_world_size = instance_world
        self._legacy_num_infer_engines = infer_world_size // instance_world
        self._legacy_engine_rank = transfer_rank // instance_world
        self._legacy_instance_local_rank = transfer_rank % instance_world

        host, port = meta_server_addr.rsplit(":", 1)
        self._legacy_meta_server_client = MetaServerClient(host, int(port))
        if type(self._get_model()).__name__ == "Qwen4ExpForConditionalGeneration":
            self._bind_qwen4_frozen_contract(timeout_s)
        self._get_legacy_weight_metadata()

        model_runner = self._scheduler.tp_worker.model_runner
        awex_hf_config = _get_legacy_awex_hf_config(self._get_model(), model_runner)
        infer_conf = {
            "engine_name": "sglang",
            "infer_atten_tp_size": self._get_model_context()["attn_tp_size"],
            "infer_world_size": infer_world_size,
            "hf_config": awex_hf_config,
            "router_dtype": _get_router_dtype(awex_hf_config),
            "weftmoe_fp8_primary": weftmoe_fp8_enabled(),
        }
        if self._qwen4_frozen_contract is not None:
            infer_conf["qwen4_exp_frozen_contract"] = (
                self._qwen4_frozen_contract.to_dict()
            )
        self._legacy_infer_conf = infer_conf
        if transfer_rank == 0:
            self._legacy_meta_server_client.put_object("infer_conf", infer_conf)
            self._legacy_meta_server_client.put_object(
                "num_infer_engines", self._legacy_num_infer_engines
            )

        self._initialized = True
        logger.info(
            "Legacy SGLang AWEX initialized: transfer_rank=%d, "
            "engine_rank=%d, instance_world=%d, num_engines=%d, timeout=%s",
            transfer_rank,
            self._legacy_engine_rank,
            instance_world,
            self._legacy_num_infer_engines,
            timeout_s,
        )

    def _ensure_reader(self) -> _DeviceBoundWeightsReader:
        if self._legacy_reader is not None:
            return self._legacy_reader
        if self._legacy_meta_server_client is None:
            raise RuntimeError("Legacy SGLang AWEX adapter is not initialized")

        training_params_meta = self._legacy_meta_server_client.get_object(
            "training_params_meta", timeout=10000.0
        )
        reader = _DeviceBoundWeightsReader(
            engine_name="sglang",
            model=self._qwen35_fp8_receiver or self._get_model(),
            model_context=self._get_model_context(),
            infer_conf=self._legacy_infer_conf,
            engine_rank=self._legacy_engine_rank,
            num_engines=self._legacy_num_infer_engines,
            meta_server_addr=self._legacy_meta_server_addr,
            parameters_meta=self._legacy_infer_params_meta,
            training_params_meta=training_params_meta,
            enable_colocate_mode=True,
            ipc_backend="cuda",
            enable_debug_mode=False,
        )
        reader.meta_server_client = _PhysicalDeviceMetaServerClient(
            reader.meta_server_client, self._legacy_local_gpu_id
        )
        if weftmoe_fp8_enabled():
            reader.wire_parameter_provider = self.get_local_shard_parameters
        reader.initialize()
        if self._qwen4_frozen_contract is not None:
            self._qwen4_parameter_identity = tuple(
                (name, id(parameter))
                for name, parameter in self._get_model().named_parameters()
            )
        self._legacy_reader = reader
        return reader

    def release_fp8_bindings(self) -> None:
        """Drop receive views before FP8 allocations are moved to host."""
        if weftmoe_fp8_enabled():
            if self._legacy_reader is not None:
                self._legacy_reader.parameters.clear()
            if self._parameters is not None:
                self._parameters.clear()

    @torch.no_grad()
    def update_weights(self, version: int) -> None:
        """Execute one v1 native AWEX colocate reader update."""
        if not self._initialized:
            raise RuntimeError("Legacy SGLang AWEX adapter is not initialized")
        if self._qwen35_fp8_receiver is not None:
            self._qwen35_fp8_receiver.validate_storage(self._get_model())
        try:
            reader = self._ensure_reader()
            wire_provider = reader.wire_parameter_provider
            if wire_provider is not None:
                # Offload/onload replaces FP8 allocations. Rebind every weight and
                # scale view before transport uses them; plans contain only metadata.
                reader.parameters = wire_provider()
            if self._qwen4_frozen_contract is not None:
                identity = tuple(
                    (name, id(parameter))
                    for name, parameter in self._get_model().named_parameters()
                )
                if identity != self._qwen4_parameter_identity:
                    raise RuntimeError(
                        "Qwen4Exp Parameters changed; reconstruct the AWEX reader after recovery"
                    )
                reader.weight_converter.refresh_frozen_contract()
            reader.update_weights(step_id=version)
            if weftmoe_fp8_enabled() and wire_provider is not None:
                from weftmoe.sglang import commit_fp8_weights

                commit_fp8_weights(version)
        finally:
            # The temporary canonical FP8 views must not survive into graph capture.
            self.release_fp8_bindings()
        self._finish_qwen35_fp8_update(version)
        self._rebuild_derived_weights()
        logger.info("Legacy SGLang weight update completed: version=%d", version)

    def _finish_qwen35_fp8_update(self, version: int) -> None:
        if self._qwen35_fp8_receiver is None:
            return
        self._qwen35_fp8_receiver.finish_update()
        logger.info(
            "Qwen3.5 FP8 runtime ready: version=%d backend=%s",
            version,
            self._scheduler.server_args.fp8_gemm_runner_backend,
        )

    def _rebuild_derived_weights(self) -> None:
        model = self._get_model()
        reshuffled = _reapply_aiter_moe_layout(model)
        if reshuffled:
            logger.info(
                "Re-applied aiter MoE weight shuffle to %d FusedMoE layers", reshuffled
            )
        post_load_weights = getattr(model, "post_load_weights", None)
        if post_load_weights is not None:
            post_load_weights()
            logger.info("post_load_weights() re-derived SGLang weights")
        refreshed = _refresh_gemma_norm_weights(model)
        if refreshed:
            logger.info("Refreshed %d Gemma RMSNorm derived weight buffers", refreshed)
        if post_load_weights is not None or refreshed:
            torch.cuda.synchronize()

    def wait_for_training_offloaded(self, version: int) -> None:
        del version
        from areal.engine.awex.utils import awex_colocate_timeout_s

        if self._legacy_meta_server_client is None:
            raise RuntimeError("Legacy SGLang AWEX adapter is not initialized")
        self._legacy_meta_server_client.wait_set_until_size(
            "all_training_offloaded_weights",
            self._legacy_train_world_size,
            timeout=awex_colocate_timeout_s(),
        )

    def wait_for_weights_ready(
        self, version: int, timeout_s: float | None = None
    ) -> None:
        from awex.util.common import get_ip_address

        from areal.engine.awex.utils import awex_colocate_timeout_s

        if self._legacy_meta_server_client is None:
            raise RuntimeError("Legacy SGLang AWEX adapter is not initialized")
        key = (
            f"training_serialized_weights_{get_ip_address()}_"
            f"{self._legacy_local_gpu_id}_{version}"
        )
        self._legacy_meta_server_client.wait_key(
            key,
            timeout=awex_colocate_timeout_s() if timeout_s is None else timeout_s,
        )

    def signal_finished_weights_update(self) -> None:
        if self._legacy_instance_local_rank != 0:
            return
        if self._legacy_meta_server_client is None:
            raise RuntimeError("Legacy SGLang AWEX adapter is not initialized")
        self._legacy_meta_server_client.add_object_to_set(
            "finished_weights_update_engines", self._legacy_engine_rank
        )

    def teardown(self) -> None:
        self._legacy_reader = None

    # ── Colocated weight transfer methods ─────────────────────────────────

    def init_colocate_weight_update(
        self,
        pair_name: str,
        kv_store_url: str,
        transfer_rank: int,
        infer_world_size: int,
        train_world_size: int,
        num_engines: int,
        master_port: int,
        admin_api_key: str = "areal-admin-key",
        timeout_s: float = 120.0,
    ) -> None:
        if weftmoe_enabled():
            raise NotImplementedError(
                "WeftMoE requires the v1 PPOTrainer colocated AWEX path"
            )
        if infer_world_size != train_world_size:
            raise ValueError(
                f"Colocate mode requires infer_world_size == train_world_size. "
                f"Got infer_world_size={infer_world_size}, "
                f"train_world_size={train_world_size}"
            )
        self._colocate_pair_name = pair_name
        self._colocate_kv_store_url = kv_store_url
        self._transfer_rank = transfer_rank
        self._colocate_infer_world_size = infer_world_size
        self._colocate_train_world_size = train_world_size
        self._colocate_admin_api_key = admin_api_key
        self._colocate_timeout_s = timeout_s
        if self._colocate_http_client is None:
            self._colocate_http_client = httpx.Client()

        infer_meta, train_meta = fetch_kv_metadata(kv_store_url, pair_name)

        builder = TransferPlanBuilder(
            infer_world_size=infer_world_size,
            train_world_size=train_world_size,
            num_infer_engines=num_engines,
        )

        train_to_infer = {}
        infer_to_train = {}
        for i in range(min(infer_world_size, train_world_size)):
            train_rank = infer_world_size + i
            train_to_infer[train_rank] = i
            infer_to_train[i] = train_rank
        self._train_to_infer_device_mapping = train_to_infer
        self._infer_to_train_device_mapping = infer_to_train

        self._send_transfer_plan = builder.build_local_transfer_plan(
            infer_meta,
            train_meta,
            global_transfer_rank=infer_to_train[transfer_rank],
        )
        self._recv_transfer_plan = builder.build_local_transfer_plan(
            infer_meta,
            train_meta,
            global_transfer_rank=transfer_rank,
        )

        os.environ["TORCHELASTIC_USE_AGENT_STORE"] = str(False)
        self._weights_update_group = init_weights_update_group(
            master_address="127.0.0.1",
            master_port=master_port,
            rank=transfer_rank,
            world_size=infer_world_size,
            group_name=f"awex_colocate_{pair_name}",
            role="inference",
        )

        self._colocate_transport = NcclColocateStreamBatchTransport(
            transfer_rank, infer_world_size
        )

        logger.info(
            "Initialized colocate weight update for pair '%s', "
            "transfer_rank=%d, infer_world_size=%d",
            pair_name,
            transfer_rank,
            infer_world_size,
        )

    def execute_colocate_weight_update(self, version: int) -> None:
        kv_store_url = self._colocate_kv_store_url
        pair_name = self._colocate_pair_name
        transfer_rank = self._transfer_rank
        assert self._colocate_http_client is not None, (
            "init_colocate_weight_update must be called first"
        )
        assert self._infer_to_train_device_mapping is not None
        client = self._colocate_http_client
        auth_headers = {"Authorization": f"Bearer {self._colocate_admin_api_key}"}
        timeout_s = self._colocate_timeout_s

        paired_train_rank = self._infer_to_train_device_mapping[transfer_rank]
        kv_key = f"colocate_weights_rank{paired_train_rank}_{version}"

        deadline = time.monotonic() + timeout_s
        serialized_hex = None
        poll_count = 0
        last_status = -1
        while time.monotonic() < deadline:
            resp = client.get(
                f"{kv_store_url}/weight_meta/{pair_name}/{kv_key}",
                timeout=5.0,
            )
            last_status = resp.status_code
            if resp.status_code == 200:
                serialized_hex = resp.json()["value"]
                break
            poll_count += 1
            time.sleep(0.1)
        if serialized_hex is None:
            raise TimeoutError(
                f"Training did not put colocate weights within {timeout_s}s "
                f"(waiting_key={kv_key}, polls={poll_count}, "
                f"last_status={last_status})"
            )

        serialized_weights = bytes.fromhex(serialized_hex)
        group_shared, metadata, names = cuda_ipc_deserialize(serialized_weights)
        torch.cuda.synchronize()
        tensors = reconstruct_tensors_from_groups(group_shared, metadata)
        torch.cuda.synchronize()
        deserialized_weights = dict(zip(names, tensors))

        if self._qwen35_fp8_receiver is not None:
            self._qwen35_fp8_receiver.validate_storage(self._get_model())
        recv_parameters = self.get_local_shard_parameters()

        rank_info = self._build_rank_info()
        rank_coordinate = f"infer_{rank_info.global_rank}"

        assert self._colocate_transport is not None
        self._colocate_transport.update_weights_in_colocate_mode(
            self._train_to_infer_device_mapping,
            self._infer_to_train_device_mapping,
            transfer_rank,
            rank_coordinate,
            self._colocate_infer_world_size,
            self._send_transfer_plan,
            self._recv_transfer_plan,
            self._weights_update_group,
            deserialized_weights,
            recv_parameters,
            step_id=version,
        )

        self._finish_qwen35_fp8_update(version)
        done_key = f"colocate_done_rank{paired_train_rank}_{version}"
        client.put(
            f"{kv_store_url}/weight_meta/{pair_name}/{done_key}",
            json={"value": True},
            headers=auth_headers,
            timeout=10.0,
        )

        del deserialized_weights, group_shared, tensors, serialized_weights
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()

        logger.info(
            "Colocate weight update completed for v%d, rank %d",
            version,
            transfer_rank,
        )

    def _resolve_memory_method(self, name: str):
        # Prefer patched hooks installed on the scheduler (e.g. AwexSchedulerPlugin)
        # before falling back to SGLang 0.5.20's scheduler.weight_updater component.
        for owner in (
            self._scheduler,
            getattr(self._scheduler, "weight_updater", None),
        ):
            if owner is None:
                continue
            method = getattr(owner, name, None)
            if callable(method):
                return method
        raise AttributeError(f"Scheduler has no callable {name!r}")

    def release_memory(self, tags: list[str] | None = None) -> None:
        from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqInput

        tags = tags or ["kv_cache"]
        tags_to_release = [tag for tag in tags if tag not in self._released_tags]
        if tags_to_release:
            req = ReleaseMemoryOccupationReqInput(tags=tags_to_release)
            self._resolve_memory_method("release_memory_occupation")(req)
            self._released_tags.update(tags_to_release)
        logger.info("release_memory: tags=%s", tags)

    def resume_memory(self, tags: list[str] | None = None) -> None:
        from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqInput

        tags = tags or ["kv_cache"]
        tags_to_resume = [tag for tag in tags if tag in self._released_tags]
        if tags_to_resume:
            req = ResumeMemoryOccupationReqInput(tags=tags_to_resume)
            self._resolve_memory_method("resume_memory_occupation")(req)
            self._released_tags.difference_update(tags_to_resume)
        logger.info("resume_memory: tags=%s", tags)


__all__ = ["AwexSGLangAdapter"]
