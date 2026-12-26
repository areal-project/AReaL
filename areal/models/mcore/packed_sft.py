# SPDX-License-Identifier: Apache-2.0
"""Model-owned THD for SFT with ordinary or prepacked inputs."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from functools import partial
from typing import TYPE_CHECKING

from megatron.core import parallel_state as mpu

from areal.engine.megatron_utils.packed_context_parallel import PackedForwardPlan
from areal.models.mcore.packed_sft_head import (
    DenseRows,
    SupervisedRows,
    dense_vocab_output,
    plan_dense_rows,
    plan_supervised_rows,
)

if TYPE_CHECKING:
    import torch
    from megatron.core.transformer.transformer_config import TransformerConfig

    from areal.api import FinetuneSpec, MegatronParallelStrategy
    from areal.api.cli_args import MegatronEngineConfig, TrainEngineConfig
    from areal.models.mcore.vocab_parallel_head import TokenLogprobsAndStats
    from areal.utils.data import MicroBatchItem, MicroBatchList


def use_sft_adapter(
    spec: FinetuneSpec, config: TrainEngineConfig, *, tree_training: bool
) -> bool:
    """Select SFT actors, including callers that predate the objective flag."""
    return (
        (spec.is_sft or bool(spec.packed_sft_files))
        and not config.is_critic
        and not tree_training
        and not config.megatron.enable_mtp
        and not config.megatron.enable_mtp_training
    )


def configure_packed_sft(
    bridge: object,
    spec: FinetuneSpec,
    config: TrainEngineConfig,
    tf: TransformerConfig,
    parallel: MegatronParallelStrategy,
    *,
    model_owned_thd: bool,
    tree_training: bool,
) -> tuple[PackedSFTAdapter | None, MegatronEngineConfig]:
    """Activate only a bridge's declared packed SFT capabilities."""
    mcore = config.megatron
    adapter = (
        getattr(bridge, "packed_sft_adapter", None)
        if use_sft_adapter(spec, config, tree_training=tree_training)
        else None
    )
    if adapter is not None and not model_owned_thd:
        raise ValueError("SFT adapters require model-owned THD")
    if adapter is None and (
        spec.expert_placement_csv is not None or spec.supervised_lm_head
    ):
        raise ValueError(
            "These SFT options require an SFT actor adapter and model-owned THD "
            "without MTP or tree training"
        )
    if adapter is not None:
        mcore = adapter.configure(spec, config, tf, parallel)
    return adapter, mcore


class PackedSFTAdapter:
    """Native SP-aware output projection for models with model-owned THD.

    The default supports dense and supervision-only projection. It does
    not change padding, expert order, kernel settings or vision placement.
    """

    preferred_fp8_rows_per_shard: int | None = None

    def __init__(self) -> None:
        self.image_planner = None
        self.supervised_only = False
        self._can_plan_dense = True

    def masks_transport_padding(self, batches: MicroBatchList) -> bool:
        """Whether router state, auxiliary losses and metrics ignore empty slots."""
        return False

    @staticmethod
    def routing_counts(output) -> torch.Tensor:
        return output[1].sum(dim=0)

    def configure(
        self,
        spec: FinetuneSpec,
        config: TrainEngineConfig,
        tf: TransformerConfig,
        parallel: MegatronParallelStrategy,
    ) -> MegatronEngineConfig:
        if spec.expert_placement_csv is not None:
            raise ValueError(
                "This packed SFT adapter does not support expert_placement"
            )
        self.configure_projection(spec, config, tf, parallel)
        return config.megatron

    def configure_projection(
        self,
        spec: FinetuneSpec,
        config: TrainEngineConfig,
        tf: TransformerConfig,
        parallel: MegatronParallelStrategy,
    ) -> None:
        mcore = config.megatron
        if (
            getattr(parallel, "context_parallel_size", 1) > 1
            and getattr(tf, "cp_partition_mode", "zigzag") != "zigzag"
        ):
            raise ValueError(
                "Packed SFT projection requires zigzag context parallelism"
            )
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

    def on_model_built(
        self,
        model: torch.nn.Module,
        files: tuple[str, ...],
        config: MegatronEngineConfig,
    ) -> None:
        """Apply adjustments after DDP wrapping and before optimizer creation."""

    def prepare_training(
        self, models: list[torch.nn.Module], device: torch.device, dtype: torch.dtype
    ) -> None:
        """Perform optional warmup before tracking activations."""

    def schedule_context(
        self,
        models: list[torch.nn.Module],
        device: torch.device,
        dtype: torch.dtype,
        *,
        forward_only: bool,
    ) -> AbstractContextManager[None]:
        return nullcontext()

    @staticmethod
    def prepare_padding(batches: MicroBatchList, sequence_parallel: bool) -> None:
        """Attach optional model-specific padding information on CPU."""

    def plan_images(self, batch: dict):
        if self.image_planner is None:
            return None
        return partial(
            self.image_planner,
            input_ids=batch["input_ids"],
            cu_seqlens=batch["cu_seqlens"],
        )

    def plan_projection(
        self, item: MicroBatchItem, *, training: bool, gather_cp_output: bool
    ) -> DenseRows | SupervisedRows | None:
        if not training or not mpu.is_pipeline_last_stage():
            return None
        cp = mpu.get_context_parallel_world_size()
        if self.supervised_only:
            tp = mpu.get_tensor_model_parallel_world_size()
            rank = mpu.get_tensor_and_context_parallel_rank()
            if (
                rank
                != mpu.get_context_parallel_rank() * tp
                + mpu.get_tensor_model_parallel_rank()
            ):
                raise ValueError("Supervised head requires TP-fastest group order")
            return plan_supervised_rows(item, tp=tp, cp=cp, rank=rank)
        if self._can_plan_dense and (cp == 1 or not gather_cp_output):
            return plan_dense_rows(item, cp=cp, rank=mpu.get_context_parallel_rank())
        return None

    def plan_forward(
        self, item: MicroBatchItem, *, training: bool, gather_cp_output: bool
    ) -> PackedForwardPlan:
        # The loader pairs local pixels with a global grid. Even a rank with
        # no pixels needs its routing plan to receive features from peers.
        kwargs = {}
        if "packed_image_plan" in item.padded_mb:
            kwargs["packed_image_plan"] = item.padded_mb.pop("packed_image_plan")
        return PackedForwardPlan(
            model_kwargs=kwargs,
            projection_plan=self.plan_projection(
                item, training=training, gather_cp_output=gather_cp_output
            ),
        )

    @staticmethod
    def restore_output(
        output: TokenLogprobsAndStats,
        projection_plan: DenseRows | SupervisedRows | None,
    ) -> TokenLogprobsAndStats:
        if projection_plan is not None:
            return projection_plan.restore(output)
        return dense_vocab_output(output)
