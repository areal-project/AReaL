# SPDX-License-Identifier: Apache-2.0
"""Packed SFT policy owned by the Ling bridge, one instance per worker."""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import torch
from megatron.core import parallel_state as mpu

from areal.models.mcore.ling_placement import ExpertPlacement
from areal.models.mcore.ling_vision import packed_vision_ddp_config
from areal.utils import logging

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

    from areal.api import FinetuneSpec, MegatronParallelStrategy
    from areal.api.cli_args import MegatronEngineConfig, TrainEngineConfig
    from areal.models.mcore.ling_sft_head import DenseRows, SupervisedRows
    from areal.models.mcore.ling_vision import PackedImagePlan
    from areal.models.mcore.vocab_parallel_head import ChunkedLMHeadOutput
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


class LingPackedSFT:
    """Build the model-specific parts of the existing packed training schedule."""

    def __init__(self, *, first_moe: int = 0) -> None:
        self._first_moe = first_moe
        self.options = LingSFTOptions.from_env()
        self.supervised_only = False
        self._can_plan_dense = True
        self.placement: ExpertPlacement | None = None
        self._sync_vision = False
        self._plan_vision = None
        self._kernels = None

    def prepare_training(
        self, models: list[torch.nn.Module], device: torch.device, dtype: torch.dtype
    ) -> None:
        if self._kernels is None:
            from areal.models.mcore.ling_kda_tuning import prepare_ling_kda

            self._kernels = prepare_ling_kda(models, device, dtype, self.options)

    def training_context(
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
        return use_kernels(self._kernels)

    def configure(
        self,
        spec: FinetuneSpec,
        config: TrainEngineConfig,
        tf: TransformerConfig,
        parallel: MegatronParallelStrategy,
    ) -> MegatronEngineConfig:
        mcore = config.megatron
        self.supervised_only = spec.supervised_lm_head
        self._can_plan_dense = not (
            config.is_critic
            or getattr(config, "use_score_centering", False)
            or mcore.lm_head_loss_chunk_size
        )
        if self.supervised_only and (
            not self._can_plan_dense
            or (parallel.tensor_parallel_size > 1 and not tf.sequence_parallel)
        ):
            raise ValueError(
                "supervised_lm_head requires SP for TP>1 and no score centering or chunked LM Head loss"
            )
        if spec.expert_placement_csv is not None:
            if not tf.moe_grouped_gemm:
                raise ValueError("expert_placement requires grouped experts")
            self.placement = ExpertPlacement.from_csv(
                spec.expert_placement_csv,
                layers=tf.num_layers,
                first_moe=self._first_moe,
                experts=tf.num_moe_experts,
                ep=parallel.expert_parallel_size,
            )
        effective = packed_vision_ddp_config(mcore)
        self._sync_vision = effective is not mcore
        if self._sync_vision:
            logger.warning(
                "Disabling DDP communication overlap for trainable packed vision. A rank can receive no images."
            )
        logger.info(
            "Packed Ling SFT %s, supervised_lm_head=%s, static_placement=%s, overlap_grad_reduce=%s",
            self.options,
            self.supervised_only,
            self.placement is not None,
            effective.ddp.overlap_grad_reduce and not self._sync_vision,
        )
        return effective

    def setup_vision(
        self,
        model: torch.nn.Module,
        files: tuple[str, ...],
        config: MegatronEngineConfig,
    ) -> None:
        from megatron.core.distributed import DistributedDataParallel

        from areal.dataset.packed_sft import packed_sft_has_images
        from areal.models.mcore.registry import unwrap_to_gpt_model

        if self._sync_vision and config.ddp.overlap_grad_reduce:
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
            and packed_sft_has_images(files)
        ):
            self._plan_vision = unwrap_to_gpt_model(model).enable_packed_vision()
            if self._plan_vision is not None:
                logger.info("Sharding packed Ling images across TP and CP")

    @staticmethod
    def restore_output(
        output: ChunkedLMHeadOutput, rows: DenseRows | SupervisedRows | None
    ) -> ChunkedLMHeadOutput:
        if rows is not None:
            return rows.restore(output)
        # Evaluation uses native dense projection without a training row plan.
        from areal.models.mcore.ling_sft_head import dense_vocab_output

        return dense_vocab_output(output)

    @staticmethod
    def prepare_padding(batches: MicroBatchList, sequence_parallel: bool) -> None:
        from areal.models.mcore.ling_moe import prepare_ling_padding

        for item in batches:
            prepare_ling_padding(item, sequence_parallel=sequence_parallel)

    def prepare_inputs(
        self, item: MicroBatchItem, *, training: bool, gather_cp_output: bool
    ) -> Callable[[torch.Tensor], PackedImagePlan] | None:
        """Plan on CPU before transferring the microbatch, only on owning PP stages."""
        from areal.models.mcore.ling_sft_head import (
            plan_dense_rows,
            plan_supervised_rows,
        )

        batch = item.padded_mb
        if self.options.packed_rope:
            batch["flat_packed_positions"] = True
        if training and mpu.is_pipeline_last_stage():
            cp = mpu.get_context_parallel_world_size()
            if self.supervised_only:
                tp = mpu.get_tensor_model_parallel_world_size()
                rank = mpu.get_tensor_and_context_parallel_rank()
                if (
                    rank
                    != mpu.get_context_parallel_rank() * tp
                    + mpu.get_tensor_model_parallel_rank()
                ):
                    raise ValueError(
                        "Ling supervised head requires TP-fastest group order"
                    )
                batch["sft_rows"] = plan_supervised_rows(item, tp=tp, cp=cp, rank=rank)
            elif self._can_plan_dense and (cp == 1 or not gather_cp_output):
                batch["sft_rows"] = plan_dense_rows(
                    item, cp=cp, rank=mpu.get_context_parallel_rank()
                )
        if self._plan_vision is not None:
            return partial(
                self._plan_vision,
                input_ids=batch["input_ids"],
                cu_seqlens=batch["cu_seqlens"],
            )
        return None
