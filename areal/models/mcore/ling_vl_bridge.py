# SPDX-License-Identifier: Apache-2.0

"""Ling 3.2 vision tower and gated KDA/MLA decoder for AReaL's Megatron actor."""

import copy
import math
import os
from functools import cached_property

import torch
from megatron.core import tensor_parallel
from megatron.core.extensions.transformer_engine import TEColumnParallelLinear
from megatron.core.models.gpt import GPTModel
from megatron.core.transformer.attention import Attention
from torch import nn
from torch.utils.checkpoint import checkpoint

from areal.engine.megatron_utils.packed_context_parallel import (
    split_packed_seqs_for_context_parallel,
)
from areal.models.mcore.bailing_v3_bridge import BailingV3Bridge
from areal.models.mcore.bailing_v3_mla import BailingV3MLASelfAttention
from areal.models.mcore.common import configure_packed_router
from areal.models.mcore.ling_vl_rope import ling_mrope_angles, ling_mrope_positions
from areal.models.transformers.ling3_2 import load_vision_class


class LingClippedSwiGLU(nn.Module):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def forward(self, hidden):
        gate, up = hidden.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate).clamp(max=self.limit) * up.clamp(
            min=-self.limit, max=self.limit
        )


class LingGateLinear(TEColumnParallelLinear):
    """The published model excludes KDA beta and MLA gate projections from FP8."""

    def __init__(self, *args, **kwargs):
        import transformer_engine.pytorch as te

        # The surrounding transformer block may initialize FP8 parameters.
        with te.fp8_model_init(enabled=False):
            super().__init__(*args, **kwargs)

    def forward(self, *args, **kwargs):
        import transformer_engine.pytorch as te

        with te.autocast(enabled=False):
            return super().forward(*args, **kwargs)


class LingVLMLASelfAttention(BailingV3MLASelfAttention):
    gate_linear_type = LingGateLinear

    def _run_core_attention(
        self,
        query,
        key,
        value,
        attention_mask,
        packed_seq_params=None,
        attn_mask_type=None,
        **kwargs,
    ):
        # cuDNN supports Ling's Q/K=192, V=128 THD attention directly.
        # MCore's generic MLA workaround pads V to 192, which cuDNN rejects.
        return Attention._run_core_attention(
            self,
            query,
            key,
            value,
            attention_mask,
            packed_seq_params=packed_seq_params,
            attn_mask_type=self.attn_mask_type
            if attn_mask_type is None
            else attn_mask_type,
            **kwargs,
        )

    def forward(self, hidden_states, *args, rotary_pos_emb=None, **kwargs):
        # MCore 0.19 MLA rejects caller-supplied rotary_pos_emb and invokes
        # self.rotary_pos_emb internally. Scope the override to this call so a
        # checkpoint recomputation uses its own phases, never a later batch's.
        if rotary_pos_emb is None:
            raise ValueError("Ling MLA requires the microbatch's multimodal RoPE")
        hook = self.rotary_pos_emb.register_forward_hook(
            lambda _module, _args, _result: rotary_pos_emb
        )
        try:
            return super().forward(hidden_states, *args, **kwargs)
        finally:
            hook.remove()


def _packed_layout(input_ids, positions, cu):
    """Drop row padding but keep global angles until MLA selects the CP slice."""
    valid = (
        torch.arange(input_ids.size(1), device=input_ids.device) < cu.diff()[:, None]
    )
    return valid, input_ids[valid], positions.permute(1, 2, 0)[valid].T.unsqueeze(1)


class LingVLGPTModel(GPTModel):
    supports_packed_padding_mask = True
    supports_grid_only_vision = True

    def __init__(
        self,
        *args,
        vl_config,
        freeze_vision_model: bool = False,
        freeze_vision_projection: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._vl_config = vl_config
        text = vl_config.text_config
        for layer in self.decoder.layers:
            index = layer.layer_number - 1
            for module_name, field in (
                ("experts", "expert_swiglu_limit_list"),
                ("shared_experts", "share_expert_swiglu_limit_list"),
            ):
                experts = getattr(layer.mlp, module_name, None)
                limits = getattr(text, field, None)
                if experts is None or not limits:
                    continue
                if index >= len(limits):
                    raise ValueError(f"{field} does not cover layer {index}")
                if not limits[index]:
                    continue
                sequential = (
                    module_name == "experts" and not self.config.moe_grouped_gemm
                )
                if sequential or getattr(experts, "_with_fused_impl", False):
                    raise ValueError(
                        "Ling clipped SwiGLU needs the grouped GEMM activation path"
                    )
                # MCore's callable GLU path preserves routing weights, expert
                # padding and FP8 GEMMs on either side of the activation.
                experts.config = copy.copy(experts.config)
                experts.config.use_te_activation_func = True
                experts.activation_func = LingClippedSwiGLU(limits[index])
        if self.pre_process:
            vision = vl_config.vision_config
            self.visual = load_vision_class(vl_config)._from_config(vision)
            # The checkpoint's ViT implements SDPA for each frame, but its HF
            # wrapper defaults to eager attention and materializes H x S x S.
            if self.visual.config._attn_implementation == "eager":
                self.visual.config._attn_implementation = "sdpa"
            width = (
                vision.hidden_size * vision.spatial_merge_size**2
                if getattr(vision, "disable_merger_proj", False)
                else vision.out_hidden_size
            )
            self.linear_proj = nn.Sequential(
                nn.Linear(width, text.hidden_size),
                nn.GELU(),
                nn.Linear(text.hidden_size, text.hidden_size),
            )
            if freeze_vision_model:
                self.visual.requires_grad_(False)
            if freeze_vision_projection:
                self.linear_proj.requires_grad_(False)
            self._freeze_vision_model = freeze_vision_model

    def _project_vision(self, pixels, grid):
        # Keep the projector in the outer grad context. Even a frozen projector
        # must pass gradients back to a trainable encoder.
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self._freeze_vision_model
        ):
            encoded = self.visual(pixels.to(self.visual.dtype), grid_thw=grid)
        return self.linear_proj(encoded)

    def _vision_features(self, pixels, grid):
        if not torch.is_grad_enabled() or self.config.recompute_granularity != "full":
            return self._project_vision(pixels, grid)
        # Vision attention is independent across images. Recompute each image
        # separately so a long rollout does not retain every ViT activation.
        sizes = grid.prod(dim=1).tolist()
        features = []
        for patches, image_grid in zip(pixels.split(sizes), grid.split(1), strict=True):
            if self._freeze_vision_model:
                features.append(self._project_vision(patches, image_grid))
            else:
                features.append(
                    checkpoint(
                        self._project_vision, patches, image_grid, use_reentrant=False
                    )
                )
        return torch.cat(features)

    def _preprocess(self, input_ids, position_ids, *args, **kwargs):
        prepared = super()._preprocess(input_ids, position_ids[0], *args, **kwargs)
        # Derive angles in FP32 even when the enclosing module has been cast to BF16.
        width = self._vl_config.text_config.qk_rope_head_dim
        inv_freq = 1.0 / (
            self._vl_config.text_config.rope_theta
            ** (torch.arange(0, width, 2, device=position_ids.device).float() / width)
        )
        # Training checkpoints store M-RoPE sections on the VL config.
        sections = getattr(self._vl_config.text_config, "mrope_section", None)
        if sections is None:
            sections = self._vl_config.mrope_section
        angles = ling_mrope_angles(position_ids, inv_freq, sections)
        return (prepared[0], angles, *prepared[2:])

    def forward(
        self,
        input_ids,
        position_ids,
        attention_mask,
        *,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        packed_seq_params=None,
        **kwargs,
    ):
        if mm_token_type_ids is None:
            image_mask = input_ids == self._vl_config.image_token_id
            video_mask = input_ids == self._vl_config.video_token_id
            types = image_mask.int() + 2 * video_mask.int()
        else:
            if mm_token_type_ids.shape != input_ids.shape:
                raise ValueError(
                    "mm_token_type_ids must match input_ids before packing"
                )
            types = mm_token_type_ids
            image_mask = types == 1
            video_mask = types == 2
        # Later PP stages need grids for mRoPE but do not run the vision tower.
        if self.pre_process and (
            (pixel_values is None) != (image_grid_thw is None)
            or (pixel_values_videos is None) != (video_grid_thw is None)
        ):
            raise ValueError("Ling visual inputs require matching pixels and grids")
        positions = ling_mrope_positions(
            types,
            image_grid_thw,
            video_grid_thw,
            self._vl_config.vision_config.spatial_merge_size,
            interleaved_frames=getattr(
                self._vl_config.text_config, "use_interleaved_frame_timestamp", False
            ),
        )
        if packed_seq_params is not None:
            # Build global positions before CP can bisect an image. Pack IDs
            # before embedding so mixed lengths cost sum(lengths), not rows * max.
            cu = packed_seq_params.cu_seqlens_q
            valid, packed, positions = _packed_layout(input_ids, positions, cu)
            local = split_packed_seqs_for_context_parallel(
                torch.arange(packed.numel(), device=packed.device), cu
            )
            input_ids_local = packed[local].unsqueeze(0)
            # With decoder_input supplied, GPTModel skips its embedding-side
            # SP split. Every PP stage needs the same local [1, tokens] mask.
            if kwargs.get("padding_mask") is not None:
                padding = kwargs["padding_mask"][local]
                if self.config.sequence_parallel:
                    padding = tensor_parallel.scatter_to_sequence_parallel_region(
                        padding
                    )
                kwargs["padding_mask"] = padding.unsqueeze(0)

        if (
            packed_seq_params is not None
            and video_grid_thw is None
            and getattr(self.config, "context_parallel_size", 1) > 1
            and getattr(self.config, "tensor_model_parallel_size", 1) == 1
        ):
            from areal.models.mcore.ling_vision import local_image_features

            # Avoid materializing a [rows, max_row_length, hidden] activation
            # for a 256K pack. mRoPE angles still use global positions.
            hidden = None
            if self.pre_process:
                hidden = self.embedding(input_ids_local, positions[0][:, local])
                if pixel_values is not None:
                    where, features = local_image_features(
                        self._vision_features,
                        pixel_values,
                        image_grid_thw,
                        self._vl_config.vision_config.spatial_merge_size,
                        image_mask[valid],
                        local,
                    )
                    if features is not None:
                        hidden = hidden.index_copy(
                            0, where, features.to(hidden.dtype).unsqueeze(1)
                        )
            return super().forward(
                input_ids_local,
                positions,
                None,
                decoder_input=hidden,
                packed_seq_params=packed_seq_params,
                **kwargs,
            )
        if packed_seq_params is not None:
            input_ids = packed.unsqueeze(0)
            image_mask = image_mask[valid].unsqueeze(0)
            video_mask = video_mask[valid].unsqueeze(0)
        decoder_input = None
        if self.pre_process:
            hidden = self.embedding(input_ids, positions[0])
            if self.config.sequence_parallel:
                hidden = tensor_parallel.gather_from_sequence_parallel_region(
                    hidden, tensor_parallel_output_grad=False
                )
            for pixels, grid, mask in (
                (pixel_values, image_grid_thw, image_mask),
                (pixel_values_videos, video_grid_thw, video_mask),
            ):
                if pixels is None:
                    continue
                features = self._vision_features(pixels, grid)
                if features.shape[0] != mask.sum().item():
                    raise ValueError(
                        "Ling vision feature count differs from placeholder count"
                    )
                hidden = (
                    hidden.transpose(0, 1)
                    .masked_scatter(mask.unsqueeze(-1), features.to(hidden.dtype))
                    .transpose(0, 1)
                    .contiguous()
                )
            decoder_input = hidden

        if packed_seq_params is not None:
            input_ids = input_ids_local
            if decoder_input is not None:
                decoder_input = split_packed_seqs_for_context_parallel(
                    decoder_input.squeeze(1), cu
                ).unsqueeze(1)
        if decoder_input is not None and self.config.sequence_parallel:
            decoder_input = tensor_parallel.scatter_to_sequence_parallel_region(
                decoder_input
            )
        return super().forward(
            input_ids,
            positions,
            None,
            decoder_input=decoder_input,
            packed_seq_params=packed_seq_params,
            **kwargs,
        )


class LingVLBridge(BailingV3Bridge):
    @classmethod
    def from_config(cls, path, config):
        from areal.utils.hf_utils import load_hf_config

        if config.enable_mtp or config.enable_mtp_training:
            raise ValueError(
                "Ling VL mbridge cannot train an MTP head. Set enable_mtp=False and "
                "enable_mtp_training=False. Inference can still use the frozen draft."
            )
        freeze_vision = bool(config.freeze_vision_model)
        freeze_projection = bool(config.freeze_vision_projection)
        if config.use_mbridge_save:
            raise ValueError(
                "Ling VL requires the fast HF exporter (use_mbridge_save=False)"
            )
        if not (freeze_vision and freeze_projection) and (
            config.ddp.overlap_grad_reduce or config.ddp.overlap_param_gather
        ):
            raise ValueError(
                "Set overlap_grad_reduce=False and overlap_param_gather=False for "
                "trainable Ling vision modules. Image-free ranks can skip DDP hooks."
            )
        return cls(
            load_hf_config(path),
            freeze_vision_model=freeze_vision,
            freeze_vision_projection=freeze_projection,
        )

    def prepare_hf_export(self, path, base_model_path):
        source = self.hf_source_path
        if os.path.realpath(path) == os.path.realpath(source):
            raise ValueError(
                "HF export must not overwrite the frozen MTP source directory"
            )
        if not base_model_path or not os.path.isdir(base_model_path):
            base_model_path = source
        return base_model_path, source

    def restore_draft(self, path, required):
        from areal.utils.mtp_checkpoint import restore_frozen_mtp_weights

        # NEXTN tensors can exist even if the config omits the draft count.
        layer = self.vl_config.text_config.num_hidden_layers
        restore_frozen_mtp_weights(
            self.hf_source_path,
            path,
            prefix=f"model.layers.{layer}.",
            required=required,
        )

    @property
    def full_hf_config(self):
        """The complete VL checkpoint config. KDA still uses the text-only hf_config."""
        return self.vl_config

    def __init__(
        self,
        config,
        *,
        freeze_vision_model: bool = False,
        freeze_vision_projection: bool = False,
    ):
        if (getattr(config.text_config, "num_nextn_predict_layers", 0) or 0) > 1:
            raise ValueError("Ling VL supports at most one NEXTN draft layer")
        self.vl_config = config
        self.freeze_vision_model = freeze_vision_model
        self.freeze_vision_projection = freeze_vision_projection
        text_config = copy.copy(config.text_config)
        # Reuse the text bridge's KDA component order and expert TP slicing.
        text_config.architectures = ["BailingMoeV3ForCausalLM"]
        if getattr(config, "quantization_config", None):
            text_config.quantization_config = config.quantization_config
        super().__init__(text_config)

    def _weight_name_mapping_mcore_to_hf(self, name):
        if name.startswith("visual."):
            return ["model." + name]
        if name.startswith("linear_proj."):
            return [name]
        return super()._weight_name_mapping_mcore_to_hf(name)

    def bind_hf_source(self, path, index, *, direct_convert=False):
        # Reuse the loader's resolved local directory and exact mixed-precision map.
        self.hf_source_path = path
        self._fp8_weight_names = self._quantized_names(index)
        if not (
            direct_convert
            and self._fp8_weight_names
            and self.config.fp8_param
            and self.config.fp8_recipe == "blockwise"
        ):
            return

        from areal.engine.megatron_utils.fp8 import get_block_size_from_config

        cfg = self.config
        block = get_block_size_from_config(
            self.hf_config.quantization_config, strict=True
        )
        # A partial gate/up block cannot retain the original scale after TP slicing.
        for expert, width, axis, size in (
            (
                "shared_experts",
                cfg.moe_shared_expert_intermediate_size,
                "TP",
                cfg.tensor_model_parallel_size,
            ),
            (
                "experts",
                cfg.moe_ffn_hidden_size,
                "ETP",
                cfg.expert_tensor_parallel_size,
            ),
        ):
            if (
                width
                and width % (block * size)
                and any(f".mlp.{expert}." in name for name in self._fp8_weight_names)
            ):
                raise ValueError(
                    f"Ling {expert} width {width} with {axis}={size} splits FP8 blocks "
                    f"of {block}. Set fp8_config.direct_convert=false."
                )

    @staticmethod
    def _quantized_names(index):
        return {
            name.removesuffix("_scale_inv")
            for name in index
            if name.endswith(".weight_scale_inv")
        }

    @cached_property
    def hf_source_path(self):
        # Resolve Hub IDs even when restoring training state directly from DCP.
        return self._get_actual_hf_path(self.vl_config.name_or_path)

    @cached_property
    def _fp8_weight_names(self):
        from areal.models.mcore.hf_load import hf_weight_map

        return self._quantized_names(hf_weight_map(self.hf_source_path))

    def quantize_hf_weights(self, names, tensors, *, fp8_names=None):
        from areal.engine.megatron_utils.fp8 import (
            FP8BlockwiseTensorHelper,
            weight_dequant,
        )
        from areal.engine.megatron_utils.fp8.kernels import blockwise_cast_to_fp8_triton

        # AWEX may select a strict subset for the rollout precision policy.
        if fp8_names is None:
            fp8_names = self._fp8_weight_names
        result = []
        for name, tensor in zip(names, tensors, strict=True):
            if isinstance(tensor, FP8BlockwiseTensorHelper):
                weight, scale = tensor.to_pytorch_fp8(scale_inv_dtype=torch.float32)
                if name not in fp8_names:
                    value = weight_dequant(
                        weight.contiguous(), scale.contiguous(), tensor._block_size
                    )
                    result.append((name, value))
                    continue
            elif name in fp8_names:
                weight, scale = blockwise_cast_to_fp8_triton(
                    tensor.contiguous(),
                    self.vl_config.quantization_config["weight_block_size"],
                )
            else:
                if name.endswith((".attention.A_log", ".attention.dt_bias")):
                    tensor = tensor.float()
                result.append((name, tensor))
                continue
            result.extend(((name, weight), (name + "_scale_inv", scale.float())))
        return [n for n, _ in result], [t for _, t in result]

    def _model_provider(self, post_model_creation_callbacks):
        def provide(pre_process, post_process, vp_stage=None):
            spec = self._get_transformer_layer_spec(vp_stage)
            for layer in spec.layer_specs:
                configure_packed_router(layer, self.config)
                attention = layer.submodules.self_attention
                if hasattr(attention.submodules, "beta_proj"):
                    attention.submodules.beta_proj = LingGateLinear
                if attention.module in (
                    BailingV3MLASelfAttention,
                    LingVLMLASelfAttention,
                ):
                    attention.module = LingVLMLASelfAttention
            args = self._get_gptmodel_args()
            self.vocab_size = args["vocab_size"]
            multiple = self.make_vocab_size_divisible_by or 1
            self.padded_vocab_size = math.ceil(self.vocab_size / multiple) * multiple
            args["vocab_size"] = self.padded_vocab_size
            model = LingVLGPTModel(
                config=self.config,
                vl_config=self.vl_config,
                freeze_vision_model=self.freeze_vision_model,
                freeze_vision_projection=self.freeze_vision_projection,
                transformer_layer_spec=spec,
                pre_process=pre_process,
                post_process=post_process,
                share_embeddings_and_output_weights=False,
                **args,
            )
            for callback in post_model_creation_callbacks:
                callback(
                    model,
                    pre_process=pre_process,
                    post_process=post_process,
                    config=self.config,
                    hf_config=self.hf_config,
                )
            return model

        return provide
