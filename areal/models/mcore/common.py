# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import TypeVar

import megatron.core as mcore
import torch
import torch.nn.functional as F
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.moe.moe_logging import get_moe_metrics_tracker
from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler, z_loss_func
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.transformer_layer import TransformerLayer
from packaging.version import Version
from transformers import PretrainedConfig

from areal.utils import logging

logger = logging.getLogger("MCoreCommon")


T = TypeVar("T", bound=TransformerConfig)


# Modified from verl:
# https://github.com/volcengine/verl/blob/ea885f32f04d86c3a81de18083db7eef0d781421/verl/models/mcore/config_converter.py
def hf_to_mcore_base_args(
    hf_config: PretrainedConfig,
    dtype: torch.dtype,
    **override_transformer_config_kwargs,
) -> dict:
    # TODO: add parallel configs for transformer configs
    # Common parallel state parameters
    # overlap_p2p_comm = (
    #     mpu.get_virtual_pipeline_model_parallel_world_size() is not None
    #     and mpu.get_virtual_pipeline_model_parallel_world_size() > 1
    # )
    # batch_p2p_comm = False

    # Base configuration with common parameters
    base_config = {
        # Model architecture parameters
        "num_layers": hf_config.num_hidden_layers,
        "hidden_size": hf_config.hidden_size,
        "num_attention_heads": hf_config.num_attention_heads,
        "num_query_groups": hf_config.num_key_value_heads,
        "ffn_hidden_size": hf_config.intermediate_size,
        "attention_dropout": hf_config.attention_dropout,
        "hidden_dropout": getattr(hf_config, "hidden_dropout", 0.0),
        "kv_channels": getattr(hf_config, "head_dim", None),
        "layernorm_epsilon": hf_config.rms_norm_eps,
        "add_bias_linear": True,
        # Activation and normalization
        "activation_func": F.silu,
        "normalization": "RMSNorm",
        "gated_linear_unit": True,
        # Data types
        "pipeline_dtype": dtype,
        "params_dtype": dtype,
        "bf16": dtype is torch.bfloat16,
        # Parallel configuration
        "tensor_model_parallel_size": 1,  # mpu.get_tensor_model_parallel_world_size(),
        "pipeline_model_parallel_size": 1,  # mpu.get_pipeline_model_parallel_world_size(),
        "expert_model_parallel_size": 1,  # mpu.get_expert_model_parallel_world_size(),
        "expert_tensor_parallel_size": 1,  # mpu.get_experget_virtual_pipeline_model_parallel_world_size(),
        "context_parallel_size": 1,  # mpu.get_context_part_tensor_parallel_world_size(),
        "virtual_pipeline_model_parallel_size": 1,
        "overlap_p2p_comm": False,
        "batch_p2p_comm": False,
        "sequence_parallel": False,  # mpu.get_tensor_model_parallel_world_size() > 1,
        # Common settings
        "variable_seq_lengths": True,
        "masked_softmax_fusion": True,
        "moe_token_dispatcher_type": "alltoall",
    }

    # Update with any provided overrides
    # override_transformer_config_kwargs as kwargs shall never be none
    base_config.update(override_transformer_config_kwargs)
    return base_config


# Modified from verl:
# https://github.com/volcengine/verl/blob/ea885f32f04d86c3a81de18083db7eef0d781421/verl/models/mcore/config_converter.py
def check_and_construct_configs(original_config: dict, cls: type[T]) -> T:
    """
    Check and disable incompatible configurations for older Megatron version.

    Args:
        original_config (dict): The original model configuration.

    Returns:
        dict: The updated model configuration with incompatible settings disabled.
    """
    removed_keys = []
    for key in original_config.keys():
        if not hasattr(cls, key):
            removed_keys.append(key)
    if removed_keys:
        logger.warning(
            f"The following keys are not supported in the current Megatron version and will be removed: {removed_keys}"
        )
        for key in removed_keys:
            original_config.pop(key)

    print(f"Overridden {cls.__name__} init config: {original_config}")
    return cls(**original_config)


def configure_packed_router(layer, config: TransformerConfig) -> None:
    """Configure the layer and router in place.

    Reusing a whole layer spec is safe. Distinct specs must not share MoE
    submodules, or one can inherit the router without its packed-token scope.
    """
    if layer.module is not TransformerLayer:
        return
    mlp = layer.submodules.mlp
    # MCore builds the MLP with either a ModuleSpec or a partial factory.
    submodules = (
        mlp.keywords.get("submodules") if isinstance(mlp, partial) else mlp.submodules
    )
    if getattr(submodules, "router", None) is not TopKRouter:
        return
    sharded = config.context_parallel_size > 1 or (
        config.sequence_parallel and config.tensor_model_parallel_size > 1
    )
    if config.moe_z_loss_coeff and sharded:
        # Selective MoE replay bypasses the layer's packed-token scope.
        if config.recompute_granularity == "selective" and "moe" in (
            config.recompute_modules or ()
        ):
            raise ValueError(
                "Sharded router z-loss cannot replay the MoE alone. "
                "Use full recomputation or remove 'moe' from recompute_modules."
            )
        layer.module = PackedTransformerLayer
        submodules.router = ShardedZLossRouter
    if Version(mcore.__version__) < Version("0.20.0"):
        submodules.router = PaddingAwareTopKRouter


# MCore passes PackedSeqParams to each layer, but only the local mask to the
# router. Scope the count to this call, including nested/replayed forwards.
_packed_tokens: ContextVar[torch.Tensor | None] = ContextVar(
    "packed_tokens", default=None
)


@contextmanager
def _packed_token_scope(count):
    token = _packed_tokens.set(count)
    try:
        yield
    finally:
        _packed_tokens.reset(token)


class PackedTransformerLayer(TransformerLayer):
    def forward(self, *args, **kwargs):
        count = getattr(kwargs.get("packed_seq_params"), "valid_tokens", None)
        with _packed_token_scope(count):
            return super().forward(*args, **kwargs)


class ShardedZLossRouter(TopKRouter):
    """Weight packed router z-loss by valid tokens across TP/CP shards."""

    def apply_z_loss(self, logits, padding_mask=None):
        coeff = self.config.moe_z_loss_coeff
        # MCore 0.19 divides by the coefficient when logging z-loss.
        if not coeff:
            return logits
        if (
            padding_mask is None
            or not self.training
            or not torch.is_grad_enabled()
            or self.tp_cp_group.size() == 1
        ):
            return super().apply_z_loss(logits, padding_mask)

        global_count = _packed_tokens.get()
        if global_count is None:
            raise RuntimeError("Sharded router z-loss requires the packed token count")
        local_mean = z_loss_func(logits, 1.0, padding_mask=padding_mask)
        local_sum = local_mean * (~padding_mask).sum(dtype=torch.float32)
        contribution = local_sum / global_count.clamp_min(1)

        # Per-token training already divides the summed gradients downstream.
        aux = local_sum if self.calculate_per_token_loss else contribution
        # The metrics tracker averages ranks, whereas gradients sum over TP/CP.
        metric = contribution.detach() * self.tp_cp_group.size()
        if self.is_mtp_layer and self.config.mtp_use_repeated_layer:
            metric = metric / self.config.mtp_num_layers
        get_moe_metrics_tracker().record(
            "z_loss",
            metric,
            self.layer_number + (self.config.num_layers if self.is_mtp_layer else 0),
            self.config.num_layers + (self.config.mtp_num_layers or 0),
            avg_group=self.tp_dp_cp_group,
        )
        return MoEAuxLossAutoScaler.apply(logits, aux * coeff)


# NVIDIA/Megatron-LM#6114 fixed expert-bias mask broadcasting in MCore 0.20.0.
# Remove this subclass and the version check once we require >=0.20.0.
class PaddingAwareTopKRouter(ShardedZLossRouter):
    def _apply_expert_bias(self, routing_map, padding_mask=None):
        # MCore 0.19 flattens the mask for z-loss, but the expert counter
        # combines it with a [tokens, experts] routing map.
        if padding_mask is not None:
            padding_mask = padding_mask.view(-1, 1)
        super()._apply_expert_bias(routing_map, padding_mask)
