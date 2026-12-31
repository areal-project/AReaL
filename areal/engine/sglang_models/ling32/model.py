# SPDX-License-Identifier: Apache-2.0
"""Opt-in SGLang external models for the Ling 3.2 routed FP8 policy."""

import copy
from unittest.mock import patch

from sglang.srt.models import bailing_mm_v3, bailing_moe_nextn, bailing_moe_v3

from areal.engine.ling32_precision import routed_fp8_end, routed_weights


class BailingMoeV3VLForConditionalGeneration(
    bailing_mm_v3.BailingMoeV3VLForConditionalGeneration
):
    def __init__(self, config, quant_config=None, prefix=""):
        text = config.text_config
        end = routed_fp8_end(text.num_hidden_layers)
        if not quant_config or list(quant_config.weight_block_size or []) != [128, 128]:
            raise ValueError("Ling routed FP8 requires a 128x128 block FP8 checkpoint")
        policy = copy.copy(quant_config)
        # Passing None here would also move beta into the fused KDA
        # projection and remove MLA scale buffers expected by AWEX.
        ignored = [
            "attention",
            "self_attn",
            "shared_experts",
            "gate",
            "shared_head",
            "eh_proj",
            *(f"layers.{i}" for i in range(text.first_k_dense_replace)),
            *(f"layers.{i}" for i in range(end, text.num_hidden_layers + 1)),
        ]
        policy.ignored_layers = [
            *policy.ignored_layers,
            *ignored,
            *("model." + n for n in ignored),
        ]

        class RoutedMoE(bailing_moe_v3.BailingMoE):
            # Shared projections are BF16, so neither FP8 padding nor TP
            # boundary requantization applies to their intermediate dimension.
            @staticmethod
            def _allow_shared_fp8_blockwise_tail(**kwargs):
                return False

            def _compute_padded_intermediate_size(self, *args, **kwargs):
                return None

            def __init__(self, config, quant_config=None, layer_id=0, **kwargs):
                super().__init__(
                    config, policy if layer_id < end else None, layer_id, **kwargs
                )

        # SGLang constructs BailingMoE directly. Drop this scoped override when
        # its native constructor honors BF16 shared experts on partial TP blocks.
        with patch.object(bailing_moe_v3, "BailingMoE", RoutedMoE):
            super().__init__(config, quant_config=policy, prefix=prefix)
        self.ling_fp8_end = end
        if self.model.num_fused_shared_experts:
            raise ValueError("Ling routed FP8 requires --disable-shared-experts-fusion")

    def load_weights(self, weights):
        return super().load_weights(routed_weights(weights, self.ling_fp8_end))


class BailingMoeForCausalLMNextN(bailing_moe_nextn.BailingMoeForCausalLMNextN):
    def __init__(self, config, quant_config=None, prefix=""):
        # Text-only Bailing models share the NextN registry entry.
        end = None
        if getattr(config, "is_vl_nextn", False):
            end = routed_fp8_end(config.num_hidden_layers)
            quant_config = None
        super().__init__(config, quant_config=quant_config, prefix=prefix)
        self.ling_fp8_end = end

    def load_weights(self, weights):
        if self.ling_fp8_end is not None:
            weights = routed_weights(weights, self.ling_fp8_end)
        return super().load_weights(weights)


EntryClass = [BailingMoeV3VLForConditionalGeneration, BailingMoeForCausalLMNextN]
