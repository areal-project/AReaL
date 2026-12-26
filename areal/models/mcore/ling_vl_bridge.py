# SPDX-License-Identifier: Apache-2.0

"""Ling 3.2 vision tower and gated KDA/MLA decoder for AReaL's Megatron actor."""

import copy
import json
import math
import sys
from functools import cached_property, partial
from pathlib import Path
from types import MethodType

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
from areal.models.mcore.ling_moe import PlacedLingMoELayer, configure_ling_moe
from areal.models.mcore.ling_placement import ExpertPlacement, placement_metadata
from areal.models.mcore.ling_sft import LingPackedSFT
from areal.models.mcore.ling_vl_rope import ling_mrope_angles, packed_ling_positions
from areal.models.transformers.ling3_2 import load_model_class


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
        # MCore's MLA constructs its own 1D RoPE internally. Supply the phases
        # that the pipeline stage computed for this microbatch instead.
        if rotary_pos_emb is None:
            raise ValueError("Ling MLA requires the microbatch's multimodal RoPE")
        hook = self.rotary_pos_emb.register_forward_hook(
            lambda _module, _args, _result: rotary_pos_emb
        )
        try:
            return super().forward(hidden_states, *args, **kwargs)
        finally:
            hook.remove()


class LingVLGPTModel(GPTModel):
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
        for layer in self.decoder.layers:
            index = layer.layer_number - 1
            for module_name, limits in (
                ("experts", vl_config.text_config.expert_swiglu_limit_list),
                (
                    "shared_experts",
                    vl_config.text_config.share_expert_swiglu_limit_list,
                ),
            ):
                if not limits[index]:
                    continue
                experts = getattr(layer.mlp, module_name)
                if getattr(experts, "_with_fused_impl", False):
                    raise ValueError(
                        "Ling clipped SwiGLU needs the grouped GEMM activation path"
                    )
                # MCore's callable GLU path preserves routing weights, expert
                # padding and FP8 GEMMs on either side of the activation.
                experts.config = copy.copy(experts.config)
                experts.config.use_te_activation_func = True
                experts.activation_func = LingClippedSwiGLU(limits[index])
        remote = sys.modules[
            load_model_class(vl_config.name_or_path, vl_config).__module__
        ]
        self.get_vision_position_ids = MethodType(
            remote.BailingMoeV3VLModel.get_vision_position_ids, self
        )
        self.get_rope_index = MethodType(
            remote.BailingMoeV3VLModel.get_rope_index, self
        )
        text = vl_config.text_config
        if self.pre_process:
            vision = vl_config.vision_config
            self.visual = remote.BailingMoeV3VLVisionModel._from_config(vision)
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

    def enable_packed_vision(self):
        """Configure image sharding once, after DDP wraps the first PP stage."""
        from areal.models.mcore.ling_vision import plan_packed_images

        tp, cp = self.pg_collection.tp, self.pg_collection.cp
        group = getattr(self.pg_collection, "tp_cp", None)
        if (
            group is None
            or group.size() == 1
            or group.size() != tp.size() * cp.size()
            or (tp.size() > 1 and not self.config.sequence_parallel)
        ):
            return None
        if group.rank() != cp.rank() * tp.size() + tp.rank():
            raise ValueError("Packed Ling vision requires TP-fastest group ordering")
        self._trainable_vision = any(
            param.requires_grad
            for module in (self.visual, self.linear_proj)
            for param in module.parameters()
        )
        if tp.size() > 1:
            # DDP covers DP x CP. Let MCore sum disjoint image gradients
            # across TP once per step in finalize_model_grads, just like SP.
            for module in (self.visual, self.linear_proj):
                for param in module.parameters():
                    if param.requires_grad:
                        param.sequence_parallel = True
            self._vision_tp_size = tp.size()
        return partial(
            plan_packed_images,
            image_token_id=self._vl_config.image_token_id,
            merge_size=self._vl_config.vision_config.spatial_merge_size,
            rank=group.rank(),
            tp_size=tp.size(),
            cp_size=cp.size(),
        )

    def _replicated_vision_features(self, pixels, grid):
        features = self._vision_features(pixels, grid)
        # A non-sharded forward (e.g. video) already gives every TP peer
        # identical feature gradients. Compensate for the new TP sum.
        size = getattr(self, "_vision_tp_size", 1)
        if size > 1 and features.requires_grad:
            features.register_hook(lambda grad: grad / size)
        return features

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
        packed_image_plan=None,
        flat_packed_positions: bool = False,
        pack_nonpad_token_count: int | None = None,
        pack_z_loss_scale: float = 1.0,
        packed_seq_params=None,
        **kwargs,
    ):
        if pack_nonpad_token_count is not None:
            # Keep the denominator with this microbatch across layer replay.
            packed_seq_params.pack_nonpad_token_count = pack_nonpad_token_count
        if pack_z_loss_scale != 1.0:
            packed_seq_params.pack_z_loss_scale = pack_z_loss_scale
        image_mask = input_ids == self._vl_config.image_token_id
        video_mask = input_ids == self._vl_config.video_token_id
        if flat_packed_positions:
            # Videos still use the rectangular embedding path. Offsets for
            # these rows include the right padding, stripped after embedding.
            cu = packed_seq_params.cu_seqlens_q
            if input_ids.ndim == 2:
                cu = torch.arange(
                    input_ids.size(0) + 1, device=input_ids.device
                ) * input_ids.size(1)
            positions = packed_ling_positions(
                input_ids.flatten(),
                cu,
                image_id=self._vl_config.image_token_id,
                video_id=self._vl_config.video_token_id,
                merge=self._vl_config.vision_config.spatial_merge_size,
                images=image_grid_thw,
                videos=video_grid_thw,
            )
            if input_ids.ndim == 2:
                positions = positions.view(3, *input_ids.shape)
        else:
            types = image_mask.int() + 2 * video_mask.int()
            positions, _ = self.get_rope_index(
                input_ids, types, image_grid_thw, video_grid_thw
            )
        if (
            packed_seq_params is not None
            and video_grid_thw is None
            and pixel_values_videos is None
        ):
            from areal.models.mcore.ling_vision import (
                insert_local_image_features,
                insert_sharded_image_features,
                local_image_features,
            )

            # Avoid materializing a [rows, max_row_length, hidden] activation
            # for a 256K pack. mRoPE angles still use global positions.
            cu = packed_seq_params.cu_seqlens_q
            if input_ids.ndim == 1:
                packed = input_ids
            else:
                valid = (
                    torch.arange(input_ids.size(1), device=input_ids.device)
                    < cu.diff()[:, None]
                )
                packed = input_ids[valid]
                image_mask = image_mask[valid]
                positions = positions.permute(1, 2, 0)[valid].T.unsqueeze(1)
            local = split_packed_seqs_for_context_parallel(
                torch.arange(packed.numel(), device=packed.device), cu
            )
            ids = packed[local].unsqueeze(0)
            hidden = None
            if self.pre_process:
                # Embedding already reduce-scatters the CP-local tokens under SP.
                # Keep each slice in place, including image-free microbatches.
                hidden = self.embedding(ids, positions[0][:, local])
                sp_group = (
                    self.pg_collection.tp if self.config.sequence_parallel else None
                )
                sp_size = sp_group.size() if sp_group is not None else 1
                if hidden.size(0) * sp_size != local.numel():
                    raise ValueError(
                        "Ling packed embedding does not match CP/SP layout"
                    )
                if packed_image_plan is not None:
                    hidden = insert_sharded_image_features(
                        hidden,
                        self._vision_features,
                        pixel_values,
                        image_grid_thw,
                        packed_image_plan,
                        self.pg_collection.tp_cp,
                        trainable=self._trainable_vision,
                    )
                elif pixel_values is not None:
                    where, features = local_image_features(
                        self._replicated_vision_features,
                        pixel_values,
                        image_grid_thw,
                        self._vl_config.vision_config.spatial_merge_size,
                        image_mask,
                        local,
                    )
                    if features is not None:
                        hidden = insert_local_image_features(
                            hidden,
                            where,
                            features,
                            tp_group=sp_group,
                        )
            return super().forward(
                ids,
                positions,
                None,
                decoder_input=hidden,
                packed_seq_params=packed_seq_params,
                **kwargs,
            )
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
                features = self._replicated_vision_features(pixels, grid)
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
            # Every PP/CP rank receives full image grids and token rows. Compute
            # visual positions before slicing, so a CP boundary can bisect images.
            cu_seqlens = packed_seq_params.cu_seqlens_q
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            valid = torch.arange(input_ids.size(1), device=input_ids.device)[None, :]
            valid = valid < lengths[:, None]
            packed_ids = input_ids[valid]
            input_ids = split_packed_seqs_for_context_parallel(
                packed_ids, cu_seqlens
            ).unsqueeze(0)
            # MLA's THD RoPE selects per-sample CP slices from global angles.
            positions = positions.permute(1, 2, 0)[valid].T.unsqueeze(1)
            if decoder_input is not None:
                packed_hidden = decoder_input.transpose(0, 1)[valid]
                decoder_input = split_packed_seqs_for_context_parallel(
                    packed_hidden, cu_seqlens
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
    def __init__(
        self,
        config,
        *,
        freeze_vision_model: bool = False,
        freeze_vision_projection: bool = False,
        packed_sft: bool = False,
    ):
        self.packed_sft_adapter = (
            LingPackedSFT(
                first_moe=getattr(config.text_config, "first_k_dense_replace", 0)
            )
            if packed_sft
            else None
        )
        self.vl_config = config
        self.freeze_vision_model = freeze_vision_model
        self.freeze_vision_projection = freeze_vision_projection
        text_config = copy.copy(config.text_config)
        # Reuse the text bridge's KDA component order and expert TP slicing.
        text_config.architectures = ["BailingMoeV3ForCausalLM"]
        if getattr(config, "quantization_config", None):
            text_config.quantization_config = config.quantization_config
        super().__init__(text_config)

    @property
    def expert_placement(self) -> ExpertPlacement | None:
        return self.packed_sft_adapter.placement if self.packed_sft_adapter else None

    def checkpoint_metadata(self, parallel):
        return placement_metadata(self.expert_placement, parallel)

    def _weight_name_mapping_mcore_to_hf(self, name):
        if name.startswith("visual."):
            return ["model." + name]
        if name.startswith("linear_proj."):
            return [name]
        if self.expert_placement is not None:
            name = self.expert_placement.logical_name(name)
        return super()._weight_name_mapping_mcore_to_hf(name)

    @cached_property
    def _fp8_weight_names(self):
        index = Path(self.vl_config.name_or_path) / "model.safetensors.index.json"
        return {
            name.removesuffix("_scale_inv")
            for name in json.loads(index.read_text())["weight_map"]
            if name.endswith(".weight_scale_inv")
        }

    def quantize_hf_weights(self, names, tensors, *, fp8_names=None):
        from areal.engine.megatron_utils.fp8.kernels import blockwise_cast_to_fp8_triton

        if fp8_names is None:
            fp8_names = self._fp8_weight_names
        result = []
        for name, tensor in zip(names, tensors, strict=True):
            if name in fp8_names:
                weight, scale = blockwise_cast_to_fp8_triton(
                    tensor.contiguous(),
                    self.vl_config.quantization_config["weight_block_size"],
                )
                result.extend(((name, weight), (name + "_scale_inv", scale.float())))
            elif name.endswith((".attention.A_log", ".attention.dt_bias")):
                result.append((name, tensor.float()))
            else:
                result.append((name, tensor))
        return [n for n, _ in result], [t for _, t in result]

    def _model_provider(self, post_model_creation_callbacks):
        def provide(pre_process, post_process, vp_stage=None):
            spec = self._get_transformer_layer_spec(vp_stage)
            for layer in spec.layer_specs:
                if self.packed_sft_adapter is not None:
                    configure_ling_moe(layer, placed=self.expert_placement is not None)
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
            keep = (
                self.packed_sft_adapter.options.keep_layers
                if self.packed_sft_adapter
                else ()
            )
            if keep:
                from areal.models.mcore.ling_kda_tuning import configure_stage_recompute

                pp = model.pg_collection.pp
                configure_stage_recompute(model.decoder, pp.rank(), pp.size(), keep)
            placement = self.expert_placement
            if placement is not None:
                for layer in model.decoder.layers:
                    index = layer.layer_number - 1
                    if index < placement.first_moe:
                        continue
                    if not isinstance(layer.mlp, PlacedLingMoELayer):
                        raise ValueError(
                            f"Missing Ling expert placement at layer {index}"
                        )
                    layer.mlp.register_buffer(
                        "physical_to_logical",
                        torch.tensor(
                            placement.physical_to_logical[index], dtype=torch.long
                        ),
                        persistent=False,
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
