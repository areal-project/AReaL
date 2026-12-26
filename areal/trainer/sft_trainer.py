# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch.distributed as dist
from torch.utils.data import DistributedSampler
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api import FinetuneSpec, Scheduler, StepInfo
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import (
    SFTConfig,
    TrainDatasetConfig,
    TrainEngineConfig,
    ValidDatasetConfig,
)
from areal.infra import (
    LocalScheduler,
    RayScheduler,
    SlurmScheduler,
    current_platform,
)
from areal.infra.data_service import DataController
from areal.infra.data_service.controller.config import DataServiceConfig
from areal.infra.data_service.rdataset import RDataset
from areal.utils import logging, perf_tracer, seeding, stats_tracker
from areal.utils.cleanup import run_batch_cleanups
from areal.utils.data import (
    blockwise_fp8_pack_alignment,
    broadcast_tensor_container,
    collate_samples_to_list,
    cycle_dataloader,
    tensor_container_to,
    validate_pack_count,
)
from areal.utils.dataloader import create_dataloader
from areal.utils.environ import envs, is_single_controller
from areal.utils.evaluator import Evaluator
from areal.utils.hf_utils import load_hf_processor_and_tokenizer
from areal.utils.perf_tracer import Category
from areal.utils.recover import RecoverHandler, RecoverInfo
from areal.utils.saver import Saver
from areal.utils.stats_logger import StatsLogger

if TYPE_CHECKING:
    from datasets import Dataset

    from areal.dataset.packed_sft import PackIndexDataset
    from areal.dataset.sft_planner import GlobalSFTDataset
    from areal.engine import FSDPLMEngine, MegatronLMEngine
    from areal.experimental.engine.archon_engine import ArchonLMEngine
    from areal.trainer.sft.lm_engine import LMController

logger = logging.getLogger("SFTTrainer")


def _placement_snapshot(
    path: str | None, group: dist.ProcessGroup | None
) -> str | None:
    """Read one CSV per job. A failed read must also reach every SPMD worker."""
    if group is None:
        return Path(path).read_text() if path is not None else None

    payload: list[str | None] = [None, None]
    if dist.get_rank(group) == 0 and path is not None:
        try:
            payload[0] = Path(path).read_text()
        except (OSError, ValueError) as exc:
            payload[1] = str(exc)
    dist.broadcast_object_list(payload, src=dist.get_global_rank(group, 0), group=group)
    csv, error = payload
    if error is not None:
        raise ValueError(f"Cannot read expert placement on rank 0: {error}")
    return csv


def _restore_sampler_epoch_for_recovery(
    dataloader: StatefulDataLoader, recover_info: RecoverInfo | None
) -> None:
    """Restore the epoch whose iterator state was saved in the checkpoint."""
    if recover_info is not None and isinstance(dataloader.sampler, DistributedSampler):
        dataloader.sampler.set_epoch(recover_info.last_step_info.epoch)


def _prepare_train_dataset(
    dataset: Dataset, config: SFTConfig, allocation: ModelAllocation
) -> tuple[Dataset | PackIndexDataset | GlobalSFTDataset, tuple[str, ...]]:
    """Choose the batch unit before creating workers or a distributed sampler."""
    data = config.train_dataset
    if getattr(data, "microbatch_planner", "local") == "global":
        from areal.dataset.packed_sft import shared_arrow_files
        from areal.dataset.sft_planner import GlobalSFTDataset

        if allocation.backend != "megatron" or config.actor.pad_to_maximum:
            raise ValueError("Global SFT requires Megatron without pad_to_maximum")
        parallel = allocation.parallel
        mcore = config.actor.megatron
        replica_size = parallel.tp_size * parallel.cp_size
        required = blockwise_fp8_pack_alignment(mcore.fp8_config, replica_size)
        budget = config.actor.mb_spec.max_tokens_per_mb
        if required and budget and budget % required:
            raise ValueError(f"Packed SFT token budget must be divisible by {required}")
        # With TP-CP-EP-DP-PP rank order, an expert group stays within one
        # attention replica only when it tiles that replica exactly.
        expert_group_size = parallel.ep_size * parallel.etp_size
        if (
            parallel.dp_size > 1
            and replica_size % expert_group_size
            and mcore.moe_token_dispatcher_type == "allgather"
            and mcore.bridge_type != "megatron-bridge"  # Provider forces alltoall.
        ):
            raise ValueError(
                "Global SFT requires variable-size MoE dispatch across DP. "
                "Set actor.megatron.moe_token_dispatcher_type=alltoall"
            )
        files = shared_arrow_files(dataset, strict=True)
        return GlobalSFTDataset(
            dataset,
            data,
            config.actor.mb_spec,
            parallel,
            vpp_size=mcore.virtual_pipeline_parallel_size,
            epochs=config.total_train_epochs,
            seed=config.seed,
        ), files

    options = data.dataset_kwargs or {}
    window = options.get("pack_window_size")
    steps = options.get("pack_batches_per_epoch")
    fixed_budget = options.get("fixed_pack_token_budget")
    if (
        not options.get("packing")
        and window is None
        and steps is None
        and fixed_budget is None
    ):
        return dataset, ()

    from areal.dataset.packed_sft import (
        PackIndexDataset,
        pack_alignment,
        shared_arrow_files,
    )

    budget = config.actor.mb_spec.max_tokens_per_mb
    if allocation.backend != "megatron" or not budget:
        raise ValueError("Packed SFT requires Megatron and max_tokens_per_mb")
    if window is not None and data.num_workers:
        raise ValueError("Windowed packing requires num_workers=0")
    # Single controllers load a global batch with sampler world size one.
    # Validate against attention DP before launching workers.
    parallel = allocation.parallel
    validate_pack_count(data.batch_size, parallel.dp_size)
    files = shared_arrow_files(dataset)
    index = PackIndexDataset(
        files,
        budget,
        pack_alignment(parallel.tp_size, parallel.cp_size),
        data.batch_size,
        window_size=window,
        batches_per_epoch=steps,
        fixed_pack_token_budget=fixed_budget,
        seed=config.seed,
        shuffle_epochs=config.total_train_epochs
        if window is not None and data.shuffle
        else None,
    )
    return index, files


class SFTTrainer:
    def __init__(
        self,
        config: SFTConfig,
        train_dataset: Dataset,
        valid_dataset: Dataset | None = None,
    ):
        rank = int(os.getenv("RANK", "0"))
        if is_single_controller():
            logging.setup_file_logging(StatsLogger.get_log_path(config.stats_logger))

        self.config = config
        self.processor, self.tokenizer = load_hf_processor_and_tokenizer(
            config.tokenizer_path
        )
        self.scheduler = None
        if is_single_controller():
            self.scheduler = self._init_scheduler()
        self.data_controller: DataController | None = None
        self._train_rdataset: RDataset | None = None
        self._valid_rdataset: RDataset | None = None

        seeding.set_random_seed(config.seed, key=f"trainer{rank}")

        self.actor_alloc = ModelAllocation.from_str(config.actor.backend, name="actor")

        train_dataset, packed_files = _prepare_train_dataset(
            train_dataset, config, self.actor_alloc
        )
        eval_files = ()
        if (
            getattr(config.train_dataset, "microbatch_planner", "local") == "global"
            and config.valid_dataset is not None
            and valid_dataset is not None
        ):
            from areal.dataset.packed_sft import shared_arrow_files
            from areal.dataset.sft_planner import GlobalSFTDataset

            eval_files = shared_arrow_files(valid_dataset, strict=True)
            valid_dataset = GlobalSFTDataset(
                valid_dataset,
                config.valid_dataset,
                config.actor.mb_spec,
                self.actor_alloc.parallel,
                vpp_size=config.actor.megatron.virtual_pipeline_parallel_size,
                epochs=1,
                seed=config.seed,
            )
        options = config.train_dataset.dataset_kwargs or {}
        supervised_lm_head = options.get("supervised_lm_head", False)
        if not isinstance(supervised_lm_head, bool):
            raise ValueError("supervised_lm_head must be a boolean")
        placement_csv_path = options.get("expert_placement")
        if placement_csv_path is not None and (
            not isinstance(placement_csv_path, str) or not placement_csv_path.strip()
        ):
            raise ValueError("expert_placement requires a non-empty CSV path")
        if self.actor_alloc.backend != "megatron" and (
            supervised_lm_head or placement_csv_path is not None
        ):
            raise ValueError("supervised_lm_head and expert_placement require Megatron")
        # A controller can validate the path before allocating workers. SPMD
        # needs the actor CPU group so every rank uses rank zero's snapshot.
        single_controller = is_single_controller()
        placement_csv_text = (
            _placement_snapshot(placement_csv_path, None) if single_controller else None
        )
        self.actor = self._create_actor(config.actor)
        if placement_csv_path is not None and not single_controller:
            placement_csv_text = _placement_snapshot(
                placement_csv_path, self.actor.cpu_group
            )

        if is_single_controller() and isinstance(train_dataset, RDataset):
            ds_cfg = DataServiceConfig.from_dataset_config(
                config.train_dataset, seed=config.seed
            )
            controller = DataController(ds_cfg, self.scheduler)
            controller.initialize(role="data", num_dataset_workers=ds_cfg.num_workers)
            self.data_controller = controller

            train_dataset.connect(
                controller,
                dataset_id=f"{config.experiment_name}_{config.trial_name}_train",
                tokenizer_or_processor_path=config.tokenizer_path,
                shuffle=config.train_dataset.shuffle,
                drop_last=config.train_dataset.drop_last,
            )
            self._train_rdataset = train_dataset

        self.train_dataloader: StatefulDataLoader = self._create_dataloader(
            train_dataset,
            dataset_config=config.train_dataset,
            rank=self.actor.data_parallel_rank,
            world_size=self.actor.data_parallel_world_size,
        )

        ft_spec = FinetuneSpec(
            total_train_epochs=config.total_train_epochs,
            dataset_size=len(self.train_dataloader) * config.train_dataset.batch_size,
            train_batch_size=config.train_dataset.batch_size,
            packed_sft_files=packed_files,
            packed_sft_eval_files=eval_files,
            supervised_lm_head=supervised_lm_head,
            expert_placement_csv=placement_csv_text,
            is_sft=True,
            epoch_steps=train_dataset.epoch_steps if packed_files else (),
        )
        self.ft_spec = ft_spec
        self.actor.initialize(addr=None, ft_spec=ft_spec, role="actor")

        self.valid_dataloader: StatefulDataLoader | None = None
        if config.valid_dataset is not None and valid_dataset is not None:
            assert config.valid_dataset is not None
            if is_single_controller() and isinstance(valid_dataset, RDataset):
                assert self.data_controller is not None
                valid_dataset.connect(
                    self.data_controller,
                    dataset_id=f"{config.experiment_name}_{config.trial_name}_valid",
                    tokenizer_or_processor_path=config.tokenizer_path,
                    shuffle=config.valid_dataset.shuffle,
                    drop_last=config.valid_dataset.drop_last,
                )
                self._valid_rdataset = valid_dataset

            self.valid_dataloader = self._create_dataloader(
                valid_dataset,
                dataset_config=config.valid_dataset,
                rank=self.actor.data_parallel_rank,
                world_size=self.actor.data_parallel_world_size,
            )

        self.evaluator = Evaluator(config.evaluator, ft_spec)
        self.saver = Saver(config.saver, ft_spec)
        self.recover_handler = RecoverHandler(config.recover, ft_spec)
        self.stats_logger = StatsLogger(config, ft_spec)
        self.recover_info = self.recover_handler.load(
            self.actor,
            self.saver,
            self.evaluator,
            self.stats_logger,
            self.train_dataloader,
        )
        self._config_perf_tracer()

    def train(self):
        config = self.config
        rank = int(os.getenv("RANK", "0"))
        memory_profile_this_rank = envs.AREAL_MEMORY_PROFILER_RANKS.matches(rank)
        torch_profiler_profile_memory = envs.AREAL_TORCH_PROFILER_PROFILE_MEMORY.get()
        start_step = (
            self.recover_info.last_step_info.next().global_step
            if self.recover_info is not None
            else 0
        )

        _restore_sampler_epoch_for_recovery(
            self.train_dataloader,
            self.recover_info,
        )
        data_generator = cycle_dataloader(self.train_dataloader)
        if self.recover_info is None and self._evaluate_before_train():
            self._export_and_commit_stats(
                epoch=-1,
                epoch_step=-1,
                global_step=-1,
            )
        epoch = 0
        epoch_start = 0
        epoch_end = self.ft_spec.steps_in_epoch(0)
        for global_step in range(start_step, self.ft_spec.total_train_steps):
            if (
                config.total_train_steps is not None
                and global_step >= config.total_train_steps
            ):
                break
            # Resume may skip several complete epochs with different lengths.
            while global_step >= epoch_end:
                epoch += 1
                epoch_start = epoch_end
                epoch_end += self.ft_spec.steps_in_epoch(epoch)
            step = global_step - epoch_start

            with (
                stats_tracker.record_timing("load_bcast"),
                perf_tracer.trace_scope(
                    "train.load_bcast",
                    category=Category.IO,
                    args={"global_step": global_step},
                ),
            ):
                batch = self._load_bcast_from(data_generator)

            self.saver.maybe_wait_for_staging()

            if (
                config.memory_profiler is not None
                and global_step in config.memory_profiler.profile_steps
                and memory_profile_this_rank
            ):
                self.actor.start_memory_profile(config.memory_profiler.max_entries)

            with (
                stats_tracker.record_timing("train_step"),
                perf_tracer.trace_scope(
                    "train.sft_step",
                    category=Category.COMPUTE,
                    enable_profiler=True,
                    profiler_args={
                        "record_shapes": True,
                        "with_stack": False,
                        "profile_memory": torch_profiler_profile_memory,
                    },
                    args={"global_step": global_step},
                ),
            ):
                self.actor.train_lm(batch)
                self.actor.step_lr_scheduler()
                self.actor.get_device_stats().log("after train step")

            if (
                config.memory_profiler is not None
                and global_step in config.memory_profiler.profile_steps
                and memory_profile_this_rank
            ):
                log_dir = StatsLogger.get_log_path(config.stats_logger)
                snapshot_dir = os.path.join(
                    log_dir, "memory_snapshots", f"step_{global_step}"
                )
                os.makedirs(snapshot_dir, exist_ok=True)
                self.actor.stop_memory_profile(snapshot_dir)
                logger.info(f"Memory snapshots saved to {snapshot_dir}")

            self.actor.set_version(global_step + 1)

            with (
                stats_tracker.record_timing("save"),
                perf_tracer.trace_scope(
                    "train.save",
                    category=Category.IO,
                    args={"global_step": global_step},
                ),
            ):
                self._save_hf(epoch=epoch, epoch_step=step, global_step=global_step)

            with (
                stats_tracker.record_timing("checkpoint_for_recover"),
                perf_tracer.trace_scope(
                    "train.checkpoint",
                    category=Category.IO,
                    args={"global_step": global_step},
                ),
            ):
                self._save_recover_checkpoint(
                    epoch=epoch, epoch_step=step, global_step=global_step
                )

            with (
                stats_tracker.record_timing("eval"),
                perf_tracer.trace_scope(
                    "train.eval",
                    category=Category.COMPUTE,
                    args={"global_step": global_step},
                ),
            ):
                self._evaluate(
                    epoch=epoch,
                    epoch_step=step,
                    global_step=global_step,
                )

            with (
                stats_tracker.record_timing("clear_batches"),
                perf_tracer.trace_scope(
                    "train.clear_batches",
                    category=Category.INSTR,
                    args={"global_step": global_step},
                ),
            ):
                # SPMD mode never populates ``_fetch_buffer`` (no RTensor
                # round-trip), so the fan-out is single-controller only.
                if is_single_controller():
                    cleanups = [("actor", lambda: self.actor.clear_batches(batch))]
                    if self.data_controller is not None:
                        cleanups.append(
                            ("data", lambda: self.data_controller.clear_batches())
                        )
                    run_batch_cleanups(cleanups)

            with perf_tracer.trace_scope(
                "train.log_stats",
                category=Category.INSTR,
                args={"global_step": global_step},
            ):
                self._export_and_commit_stats(
                    epoch=epoch, epoch_step=step, global_step=global_step
                )

            self._save_perf_tracer(step=global_step)

    def close(self):
        self.saver.finalize()
        if self._train_rdataset is not None:
            self._train_rdataset.close()
        if self._valid_rdataset is not None:
            self._valid_rdataset.close()
        if hasattr(self, "data_controller") and self.data_controller is not None:
            self.data_controller.destroy()
        self.stats_logger.close()
        self.actor.destroy()
        perf_tracer.save(force=True)

    def _config_perf_tracer(self):
        rank = int(os.getenv("RANK", "0"))
        if self.config.perf_tracer is None:
            return
        perf_tracer.configure(self.config.perf_tracer, rank=rank, role="master")
        if not is_single_controller():
            return
        self.actor.config_perf_tracer(self.config.perf_tracer, role="actor")

    def _save_perf_tracer(self, step: int):
        if self.config.perf_tracer is None:
            return
        self.actor.save_perf_tracer(step=step)
        perf_tracer.save(step=step)

    def _init_scheduler(self) -> Scheduler:
        cfg = self.config.scheduler
        if cfg.type == "local":
            return LocalScheduler(exp_config=self.config)
        elif cfg.type == "ray":
            return RayScheduler(exp_config=self.config)
        elif cfg.type == "slurm":
            return SlurmScheduler(exp_config=self.config)
        raise NotImplementedError(f"Unknown scheduler type: {cfg.type}")

    def _create_dataloader(
        self,
        dataset,
        dataset_config: TrainDatasetConfig | ValidDatasetConfig,
        rank: int,
        world_size: int,
    ) -> StatefulDataLoader:
        return create_dataloader(
            dataset,
            rank=rank,
            world_size=world_size,
            dataset_config=dataset_config,
            collate_fn=collate_samples_to_list,
        )

    def _create_actor(
        self, actor_config: TrainEngineConfig
    ) -> FSDPLMEngine | MegatronLMEngine | ArchonLMEngine | LMController:
        if self.actor_alloc.backend == "fsdp":
            from areal.engine import FSDPLMEngine

            actor_cls = FSDPLMEngine
        elif self.actor_alloc.backend == "megatron":
            from areal.engine import MegatronLMEngine

            actor_cls = MegatronLMEngine
        elif self.actor_alloc.backend == "archon":
            from areal.experimental.engine.archon_engine import ArchonLMEngine

            actor_cls = ArchonLMEngine
        else:
            raise ValueError(
                f"Invalid backend: {self.actor_alloc.backend}, "
                f"expected fsdp, megatron, or archon"
            )
        if is_single_controller():
            actor = actor_cls.as_controller(actor_config, self.scheduler)
        else:
            actor = actor_cls(config=actor_config)
        actor.create_process_group(parallel_strategy=self.actor_alloc.parallel)
        return actor

    def _load_bcast_from(self, data_generator):
        batch = next(data_generator)

        if is_single_controller():
            return batch

        batch = tensor_container_to(batch, current_platform.current_device())
        batch = broadcast_tensor_container(
            batch,
            src_rank=self.actor.current_data_parallel_head(),
            group=self.actor.context_and_model_parallel_group,
        )
        return batch

    def _save_hf(self, epoch: int, epoch_step: int, global_step: int):
        self.saver.save(
            self.actor,
            epoch,
            epoch_step,
            global_step,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )

        if not self.saver.is_async:
            dist.barrier(group=self.actor.cpu_group)
            current_platform.synchronize()

    def _save_recover_checkpoint(self, epoch: int, epoch_step: int, global_step: int):
        to_save: dict = dict(default=self.actor)
        step_info = StepInfo(
            global_step=global_step,
            epoch=epoch,
            epoch_step=epoch_step,
            steps_per_epoch=len(self.train_dataloader),
        )
        self.recover_handler.dump(
            to_save,
            step_info,
            self.saver,
            self.evaluator,
            self.stats_logger,
            self.train_dataloader,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )

        dist.barrier(group=self.actor.cpu_group)
        current_platform.synchronize()

    def _evaluate_fn(self):
        data_generator = cycle_dataloader(self.valid_dataloader, num_cycles=1)
        for _ in range(len(self.valid_dataloader)):
            data = self._load_bcast_from(data_generator)
            self.actor.evaluate_lm(data)

        dist.barrier(group=self.actor.cpu_group)
        current_platform.synchronize()

    def _evaluate_before_train(self) -> bool:
        if self.valid_dataloader is None:
            return self.evaluator.evaluate_before_train(None)

        def evaluate_fn() -> None:
            with (
                stats_tracker.record_timing("eval"),
                perf_tracer.trace_scope(
                    "train.eval",
                    category=Category.COMPUTE,
                    args={"global_step": -1},
                ),
            ):
                self._evaluate_fn()

        evaluated = self.evaluator.evaluate_before_train(evaluate_fn)
        if evaluated:
            dist.barrier(group=self.actor.cpu_group)
            current_platform.synchronize()
        return evaluated

    def _evaluate(
        self,
        epoch: int,
        epoch_step: int,
        global_step: int,
    ):
        if self.valid_dataloader is None:
            return
        self.evaluator.evaluate(
            self._evaluate_fn,
            epoch,
            epoch_step,
            global_step,
        )
        dist.barrier(group=self.actor.cpu_group)
        current_platform.synchronize()

    def _export_and_commit_stats(self, epoch: int, epoch_step: int, global_step: int):
        stats = self.actor.export_stats()
        self.stats_logger.commit(epoch, epoch_step, global_step, stats)

        dist.barrier(group=self.actor.cpu_group)
        current_platform.synchronize()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            logger.error(f"Training failed with exception: {exc_value}", exc_info=True)
        self.close()
        return False
