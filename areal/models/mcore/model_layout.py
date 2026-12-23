# SPDX-License-Identifier: Apache-2.0
"""Token layout and validated execution modes for a bridge/model pair."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from areal.engine.core.model import (
    SequencePackingMode,
    is_qwen3_5_model,
    is_valid_vision_model,
    requires_padded_seq,
    resolve_sequence_packing_mode,
)
from areal.engine.r3.config import resolve_moe_layer_indices

if TYPE_CHECKING:
    from megatron.core.transformer import TransformerConfig
    from transformers import PretrainedConfig


R3_PACKING_ERROR = (
    "R3 requires packed text, supported Qwen4Exp WRAPPER_THD or LingVL MODEL_THD"
)


@dataclass(frozen=True)
class ModelLayout:
    """A bridge may provide this directly when it owns its token layout.

    Chunked output needs a hidden state row for every aligned label.
    Router replay additionally requires a known contiguous suffix of MoE
    layers. An all-MoE model has a dense prefix of zero.
    """

    packing: SequencePackingMode
    vision: bool = False
    padded_text: bool = False
    chunked_vision_head: bool = False
    replay_dense_prefix: int | None = None

    @property
    def use_padded_seq(self) -> bool:
        """Padded text needs a dense mask. Padded vision alone does not."""
        return self.padded_text or (
            not self.vision and self.packing == SequencePackingMode.PADDED
        )

    def supports_replay(
        self, config: TransformerConfig, packing: SequencePackingMode
    ) -> bool:
        if (
            self.replay_dense_prefix is None
            or packing != self.packing
            or getattr(config, "cp_partition_mode", "zigzag") != "zigzag"
            or not getattr(config, "moe_enable_routing_replay", False)
            or getattr(config, "mtp_num_layers", None)
        ):
            return False
        # Check the effective layer spec, including any post-build overrides.
        return resolve_moe_layer_indices(config) == tuple(
            range(self.replay_dense_prefix, config.num_layers)
        )


def resolve_model_layout(
    hf_config: PretrainedConfig, bridge_type: str, bridge: object | None = None
) -> ModelLayout:
    declared = getattr(bridge, "model_layout", None)
    if isinstance(declared, ModelLayout):
        return declared

    model_type = getattr(hf_config, "model_type", "")
    architectures = getattr(hf_config, "architectures", None)
    packing = resolve_sequence_packing_mode(model_type, bridge_type)
    chunked = packing == SequencePackingMode.MODEL_THD and is_qwen3_5_model(model_type)
    dense_prefix = None
    if (
        bridge_type == "mcore-bridge"
        and model_type == "qwen4_exp"
        and architectures == ["Qwen4ExpForConditionalGeneration"]
        and packing == SequencePackingMode.WRAPPER_THD
    ):
        chunked = True
        dense_prefix = 0
    elif (
        bridge_type == "mbridge"
        and model_type == "bailing_moe_v3_vl"
        and architectures == ["BailingMoeV3VLForConditionalGeneration"]
        and packing == SequencePackingMode.MODEL_THD
    ):
        text = getattr(hf_config, "text_config", hf_config)
        dense_prefix = getattr(text, "first_k_dense_replace", 0)
    return ModelLayout(
        packing=packing,
        vision=is_valid_vision_model(model_type),
        padded_text=requires_padded_seq(model_type, bridge_type),
        chunked_vision_head=chunked,
        replay_dense_prefix=dense_prefix,
    )
