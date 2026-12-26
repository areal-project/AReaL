# SPDX-License-Identifier: Apache-2.0
"""Ling's SFT policy for model-owned THD, one instance per worker."""

from __future__ import annotations

import os
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from megatron.core import parallel_state as mpu

from areal.engine.megatron_utils.packed_context_parallel import PackedForwardPlan
from areal.models.mcore.ling_placement import ExpertPlacement
from areal.models.mcore.ling_vision import vision_ddp_policy
from areal.models.mcore.packed_sft import PackedSFTAdapter
from areal.utils import logging

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

    from areal.api import FinetuneSpec, MegatronParallelStrategy
    from areal.api.cli_args import MegatronEngineConfig, TrainEngineConfig
    from areal.utils.data import MicroBatchItem, MicroBatchList

logger = logging.getLogger("MegatronEngine")


@dataclass(frozen=True)
class LingSFTOptions:
    """Snapshot legacy worker options once, before constructing DDP."""

    packed_rope: bool = False
    keep_layers: tuple[int, ...] = ()
    l2norm_reuse: bool = False
    kda_prune: bool = False
    kda_replay: bool = False
    warmup_tokens: int = 0

    @classmethod
    def from_env(cls) -> LingSFTOptions:
        def enabled(name: str) -> bool:
            value = os.environ.get(name, "0").lower()
            if value not in ("0", "1", "true", "false"):
                raise ValueError(f"{name} expects 0 or 1")
            return value in ("1", "true")

        tokens = int(os.environ.get("AREAL_LING_KDA_WARMUP_TOKENS", "0"))
        if tokens and (tokens < 128 or tokens % 64):
            raise ValueError(
                "AREAL_LING_KDA_WARMUP_TOKENS must be zero or a multiple of 64 >= 128"
            )
        keep = os.environ.get("AREAL_LING_KEEP_LAYERS")
        return cls(
            packed_rope=enabled("AREAL_LING_PACKED_ROPE"),
            keep_layers=tuple(map(int, keep.split(","))) if keep else (),
            l2norm_reuse=enabled("AREAL_LING_L2NORM_REUSE"),
            kda_prune=enabled("AREAL_LING_KDA_PRUNE"),
            kda_replay=enabled("AREAL_LING_KDA_REPLAY"),
            warmup_tokens=tokens,
        )


class LingPackedSFT(PackedSFTAdapter):
    """Plan Ling microbatches from either trajectories or prepacked rows."""

    preferred_fp8_rows_per_shard = 128

    def __init__(self, *, first_moe: int = 0) -> None:
        super().__init__()
        self._first_moe_layer = first_moe
        self.options = LingSFTOptions.from_env()
        self.placement: ExpertPlacement | None = None
        self._disable_grad_overlap_after_wrap = False
        self._fla_kernel_updates = None
        self._can_mask_transport = False

    def prepare_training(
        self, models: list[torch.nn.Module], device: torch.device, dtype: torch.dtype
    ) -> None:
        if self._fla_kernel_updates is None:
            from areal.models.mcore.ling_kda_tuning import prepare_ling_kda

            self._fla_kernel_updates = prepare_ling_kda(
                models, device, dtype, self.options
            )

    def schedule_context(
        self,
        models: list[torch.nn.Module],
        device: torch.device,
        dtype: torch.dtype,
        *,
        forward_only: bool = False,
    ) -> AbstractContextManager[None]:
        """Guard the entire pipeline schedule, including unpatched evaluation."""
        from areal.models.mcore.ling_fla_compat import use_kernels

        if forward_only:
            return use_kernels([])
        self.prepare_training(models, device, dtype)
        return use_kernels(self._fla_kernel_updates)

    training_context = schedule_context

    def configure(
        self,
        spec: FinetuneSpec,
        config: TrainEngineConfig,
        tf: TransformerConfig,
        parallel: MegatronParallelStrategy,
    ) -> MegatronEngineConfig:
        mcore = config.megatron
        self.configure_projection(spec, config, tf, parallel)
        self._can_mask_transport = (
            getattr(tf, "moe_router_load_balancing_type", None) == "none"
            and getattr(tf, "moe_expert_capacity_factor", None) is None
            and not getattr(tf, "mtp_num_layers", None)
            # Selective MLP replay may run outside the packed layer scope.
            and getattr(tf, "recompute_granularity", None) != "selective"
            and not getattr(tf, "overlap_moe_expert_parallel_comm", False)
            and not getattr(tf, "moe_enable_routing_replay", False)
        )
        if spec.expert_placement_csv is not None:
            if not tf.moe_grouped_gemm:
                raise ValueError("expert_placement requires grouped experts")
            self.placement = ExpertPlacement.from_csv(
                spec.expert_placement_csv,
                layers=tf.num_layers,
                first_moe=self._first_moe_layer,
                experts=tf.num_moe_experts,
                ep=parallel.expert_parallel_size,
            )
        policy = vision_ddp_policy(mcore)
        effective = policy.build_config
        self._disable_grad_overlap_after_wrap = policy.disable_grad_overlap_after_wrap
        if (
            policy.disable_grad_overlap_after_wrap
            or mcore.ddp != effective.ddp
            or (
                mcore.overlap_param_gather_with_optimizer_step
                != effective.overlap_param_gather_with_optimizer_step
            )
        ):
            logger.warning(
                "Disabling DDP communication overlap for trainable packed vision. A rank can receive no images."
            )
        logger.info(
            "Ling SFT %s, supervised_lm_head=%s, static_placement=%s, overlap_grad_reduce=%s",
            self.options,
            self.supervised_only,
            self.placement is not None,
            effective.ddp.overlap_grad_reduce
            and not self._disable_grad_overlap_after_wrap,
        )
        return effective

    def on_model_built(
        self,
        model: torch.nn.Module,
        files: tuple[str, ...],
        config: MegatronEngineConfig,
    ) -> None:
        from megatron.core.distributed import DistributedDataParallel

        from areal.dataset.packed_sft import packed_sft_has_images
        from areal.models.mcore.registry import unwrap_to_gpt_model

        if self._disable_grad_overlap_after_wrap:
            # dp_reshardable Adam needs the original bucket boundaries. After
            # construction both DDP hooks and finish_grad_sync read this same
            # flag, so no parameter hook is needed on image-free ranks.
            if not isinstance(model, DistributedDataParallel) or any(
                group.ddp_config is not model.ddp_config
                for group in (
                    *model.bucket_groups,
                    *model.expert_parallel_bucket_groups,
                )
            ):
                raise RuntimeError(
                    "Packed vision requires the shared MCore DDP bucket configuration"
                )
            model.ddp_config.overlap_grad_reduce = False
            config.ddp.overlap_grad_reduce = False

        if (
            isinstance(model, DistributedDataParallel)
            and not config.ddp.overlap_grad_reduce
            and not config.ddp.overlap_param_gather
            and not config.overlap_param_gather_with_optimizer_step
            and mpu.is_pipeline_first_stage()
            and (not files or packed_sft_has_images(files))
        ):
            self.image_planner = unwrap_to_gpt_model(model).enable_packed_vision()
            if self.image_planner is not None:
                logger.info("Sharding packed Ling images across TP and CP")

    setup_vision = on_model_built

    @staticmethod
    def prepare_padding(batches: MicroBatchList, sequence_parallel: bool) -> None:
        from areal.models.mcore.ling_moe import prepare_ling_padding

        real, scheduled = batches.data.get("sft_pack_counts", (1, 1))
        for item in batches:
            prepare_ling_padding(
                item, sequence_parallel=sequence_parallel, z_loss_scale=scheduled / real
            )

    def masks_transport_padding(self, batches: MicroBatchList) -> bool:
        return self._can_mask_transport and "sft_pack_counts" in batches.data

    @staticmethod
    def routing_counts(output) -> torch.Tensor:
        from areal.models.mcore.ling_moe import routing_counts

        return routing_counts(output)

    def _prepare_images(self, batch: dict) -> None:
        """Select local CPU patches unless the loader already did so."""
        grid = batch.get("image_grid_thw")
        if grid is None or not grid.numel() or "packed_image_plan" in batch:
            return
        if not mpu.is_pipeline_first_stage():
            # Later stages still need the global grid for multimodal RoPE.
            batch.pop("pixel_values", None)
            return
        planner = self.plan_images(batch)
        if planner is not None:
            pixels = batch["pixel_values"]
            if pixels.size(0) != grid.prod(1).sum():
                raise ValueError("SFT patch count differs from image grids")
            image_plan = planner(grid)
            batch["packed_image_plan"] = image_plan
            batch["pixel_values"] = pixels[image_plan.patches]

    def plan_forward(
        self, item: MicroBatchItem, *, training: bool, gather_cp_output: bool
    ) -> PackedForwardPlan:
        """Consume Ling-specific CPU metadata before transferring a microbatch."""
        batch = item.padded_mb
        video = any(
            batch.get(name) is not None
            for name in ("video_grid_thw", "pixel_values_videos")
        )
        if not video:
            self._prepare_images(batch)
        plan = super().plan_forward(
            item, training=training, gather_cp_output=gather_cp_output
        )
        kwargs = plan.model_kwargs
        if "router_padding_mask" in batch:
            kwargs["padding_mask"] = batch.pop("router_padding_mask")
            kwargs["pack_nonpad_token_count"] = batch.pop("pack_nonpad_token_count")
        if "pack_z_loss_scale" in batch:
            kwargs["pack_z_loss_scale"] = batch.pop("pack_z_loss_scale")
        if not self.options.packed_rope:
            return plan
        kwargs["flat_packed_positions"] = True
        flat_input_ids = batch.get("max_seqlen") is not None and not video
        if flat_input_ids:
            # Ling derives modalities from token IDs. The JSONL loader also
            # supplies types, which would trigger a redundant 2-D reconstruction.
            batch.pop("mm_token_type_ids", None)
        return plan._replace(flat_input_ids=flat_input_ids)
