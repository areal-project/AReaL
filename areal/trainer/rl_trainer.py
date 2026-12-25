# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import os
import time
from collections.abc import Callable
from contextlib import ExitStack
from copy import deepcopy
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.distributed as dist
from torchdata.stateful_dataloader import StatefulDataLoader

from areal.api import (
    FinetuneSpec,
    InferenceEngine,
    RolloutWorkflow,
    SaveLoadMeta,
    Scheduler,
    StepInfo,
    WeightUpdateMeta,
    WorkflowLike,
)
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import (
    InferenceEngineConfig,
    PPOActorConfig,
    PPOConfig,
    PPOCriticConfig,
    SchedulingStrategy,
    SchedulingStrategyType,
    SGLangConfig,
    TrainDatasetConfig,
    ValidDatasetConfig,
    vLLMConfig,
)
from areal.dataset.mopd import RoutedDataset, is_remote_dataset
from areal.engine import RemoteSGLangEngine, RemotevLLMEngine
from areal.engine.r3.config import R3MoEConfig, resolve_r3_moe_config
from areal.engine.r3.transport import without_r3_tensors
from areal.infra import (
    LocalScheduler,
    RayScheduler,
    RolloutController,
    SlurmScheduler,
    current_platform,
)
from areal.infra.data_service import DataController
from areal.infra.data_service.controller.config import DataServiceConfig
from areal.infra.data_service.rdataset import RDataset
from areal.infra.group_recovery import enter_workflow_scope
from areal.infra.utils.concurrent import call_maybe_async
from areal.infra.workflow_executor import (
    MAX_CONSECUTIVE_EMPTY_ROLLOUT_ROUNDS,
    ROLLOUT_COLLECTION_STALL_TIMEOUT_SECONDS,
)
from areal.trainer.mopd.compatibility import validate_mopd_model_compatibility
from areal.trainer.mopd.execution import MOPDExecutionPlan
from areal.trainer.mopd.teacher_manager import (
    PersistentTeacherManager,
)
from areal.trainer.mopd.teacher_phase import MOPDTeacherPhase
from areal.utils import logging, perf_tracer, seeding, stats_tracker
from areal.utils.cleanup import run_batch_cleanups
from areal.utils.dataloader import create_dataloader
from areal.utils.dte import apply_dte_config_envvars
from areal.utils.environ import is_single_controller
from areal.utils.evaluator import Evaluator
from areal.utils.hf_utils import load_hf_processor_and_tokenizer
from areal.utils.perf_tracer import Category
from areal.utils.recover import RecoverHandler
from areal.utils.rollout_timeperf import RolloutTraceObserver
from areal.utils.saver import Saver
from areal.utils.stats_logger import StatsLogger
from areal.v2.inference_service.controller.controller import (
    RolloutControllerV2,
)

if TYPE_CHECKING:
    from datasets import Dataset

    from areal.engine import (
        FSDPPPOActor,
        FSDPPPOCritic,
        MegatronPPOActor,
        MegatronPPOCritic,
    )
    from areal.experimental.engine.archon_engine import ArchonPPOActor, ArchonPPOCritic
    from areal.trainer.ppo.actor import PPOActorController
    from areal.trainer.ppo.critic import PPOCriticController

logger = logging.getLogger("RLTrainer")


def _requires_reference_model(config: PPOConfig) -> bool:
    """Return whether training needs to construct and score a reference model."""
    return config.ref is not None and (
        config.actor.kl_ctl > 0 or config.actor.uses_explicit_kl_loss()
    )


def _collect_trainable_rollout_batch(
    prepare_batch: Callable[[], list[dict[str, Any]]],
    *,
    dynamic_bs: bool,
    min_batch_size: int = 1,
    max_empty_rounds: int = MAX_CONSECUTIVE_EMPTY_ROLLOUT_ROUNDS,
    stall_timeout: float = ROLLOUT_COLLECTION_STALL_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Collect until every local DP consumer can receive a trajectory group.

    ``None`` results are objective-level rejections, so dynamic collection keeps
    polling the ready queue. A streak of at least ``max_empty_rounds`` rounds
    that add no trainable group AND lasts at least ``stall_timeout`` seconds
    aborts the run instead of letting it spin silently; fast legitimate
    all-reject bursts (e.g. a staleness flush after a weight update) stay
    alive. Non-retryable workflow contract errors propagate through
    ``prepare_batch`` without reaching this loop.
    """
    if min_batch_size < 1:
        raise ValueError(f"min_batch_size must be positive, got {min_batch_size}")

    batch: list[dict[str, Any]] = []
    empty_rounds = 0
    stall_started_at: float | None = None
    last_warned_at = float("-inf")
    while len(batch) < min_batch_size:
        prepared = prepare_batch()
        batch.extend(prepared)
        if len(batch) >= min_batch_size:
            break
        if not dynamic_bs:
            raise RuntimeError(
                "Fixed rollout preparation produced only "
                f"{len(batch)} trainable groups; at least {min_batch_size} are required"
            )
        now = time.monotonic()
        if prepared:
            empty_rounds = 0
            stall_started_at = None
        else:
            empty_rounds += 1
            if stall_started_at is None:
                stall_started_at = now
            if (
                empty_rounds >= max_empty_rounds
                and now - stall_started_at >= stall_timeout
            ):
                raise RuntimeError(
                    f"Dynamic rollout collection added no trainable group for "
                    f"{empty_rounds} consecutive rounds over "
                    f"{now - stall_started_at:.0f}s "
                    f"({len(batch)}/{min_batch_size} collected). Every group "
                    "was rejected or masked; check the reward function and "
                    "should_accept_fn, and the usable_slot_count / "
                    "fully_masked_group rollout statistics."
                )
        if now - last_warned_at >= 60.0:
            last_warned_at = now
            logger.warning(
                "Dynamic rollout batch has %d/%d trainable groups; collecting "
                "from the ready queue again",
                len(batch),
                min_batch_size,
            )
    return batch


def _minimum_consumer_batch_size(*consumers: Any | None) -> int:
    """Return the largest DP degree among train engines consuming a rollout."""
    return max(
        (
            consumer.parallel_strategy.dp_size
            for consumer in consumers
            if consumer is not None
        ),
        default=1,
    )


class _EmptyDataLoader:
    """Minimal dataloader for online mode that yields empty dicts.

    Compatible with ``cycle_dataloader()`` and ``len()`` expectations.
    ``steps_per_epoch`` controls how many steps constitute one epoch,
    derived from ``total_train_steps // total_train_epochs`` to ensure
    epoch-frequency-gated components (Saver, RecoverHandler) behave correctly.
    """

    def __init__(self, batch_size: int = 1, steps_per_epoch: int = 1):
        self.batch_size = batch_size
        self._steps_per_epoch = steps_per_epoch

    def __len__(self) -> int:
        return self._steps_per_epoch

    def __iter__(self):
        while True:
            yield [{} for _ in range(self.batch_size)]

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state_dict: dict) -> None:  # noqa: ARG002
        pass


class PPOTrainer:
    def __init__(
        self,
        config: PPOConfig,
        train_dataset: Dataset | None = None,
        valid_dataset: Dataset | None = None,
    ):
        self._workflow_scopes = ExitStack()
        try:
            self._init_impl(config, train_dataset, valid_dataset)
        except Exception:
            logger.error(
                "PPOTrainer construction failed; tearing down partially "
                "created workers",
                exc_info=True,
            )
            try:
                self.close()
            except Exception:
                logger.warning(
                    "Cleanup failed after trainer construction error", exc_info=True
                )
            raise

    def _init_impl(
        self,
        config: PPOConfig,
        train_dataset: Dataset | None = None,
        valid_dataset: Dataset | None = None,
    ):
        if config.rollout.backend_routing.enabled and (
            config.rollout._version != "v1" or not is_single_controller()
        ):
            raise ValueError("Backend routing requires v1 single-controller mode")
        rank = int(os.getenv("RANK", "0"))
        if is_single_controller():
            # Set up file logging for controller process
            logging.setup_file_logging(StatsLogger.get_log_path(config.stats_logger))

        self.config = config
        self._r3_moe_config: R3MoEConfig | None = None
        self.mopd_execution_plan = MOPDExecutionPlan.from_config(config)
        self._apply_dte_config_envvars()
        self.processor, self.tokenizer = load_hf_processor_and_tokenizer(
            config.tokenizer_path
        )
        self.scheduler = None
        if is_single_controller():
            self.scheduler = self._init_scheduler()
        self.data_controller: DataController | None = None
        self._train_rdataset: RDataset | RoutedDataset | None = None
        self._valid_rdataset: RDataset | RoutedDataset | None = None

        # Set seed.
        seeding.set_random_seed(config.seed, key=f"trainer{rank}")

        # Parse per-engine allocations from config.
        self.actor_alloc = ModelAllocation.from_str(config.actor.backend, name="actor")
        self.rollout_alloc = ModelAllocation.from_str(
            config.rollout.backend, name="rollout"
        )
        self._should_offload_rollout = self._is_actor_rollout_colocated(config)
        self._should_offload_actor = (
            self._should_offload_rollout or config.actor.offload
        )
        requires_critic = (
            self.mopd_execution_plan.requires_critic
            if self.mopd_execution_plan is not None
            else config.critic is not None
        )
        requires_ref = (
            self.mopd_execution_plan.requires_ref
            if self.mopd_execution_plan is not None
            else _requires_reference_model(config)
        )
        self._should_offload_critic = bool(
            requires_critic and config.critic is not None and config.critic.offload
        )
        self._should_offload_ref = bool(
            requires_ref and config.ref is not None and config.ref.offload
        )
        self._should_offload_teacher = (
            config.teacher is not None and config.teacher.offload
        )
        # In colocate (awex) mode the GPU switch between rollout and training
        # is managed by the AWEX adapter (manual offload/onload + tagged SGLang
        # release), not by the TMS-based offload machinery below.
        if self._is_v1_awex_colocate(config):
            self._should_offload_rollout = False
            self._should_offload_actor = False

        # Validate config before proceeding with weight initialization
        self._validate_cfg()

        self._amend_xccl_weight_update_envvar()
        self._amend_deterministic_envvar()

        agent_cfg = config.rollout.agent
        self._online_mode = agent_cfg is not None and agent_cfg.mode == "online"

        if self._online_mode and config.valid_dataset is not None:
            raise ValueError(
                "valid_dataset must not be set when using online RL mode "
                "(agent.mode='online'). Online mode does not support "
                "validation datasets."
            )

        # -- Dataset loading --------------------------------------------------
        if not self._online_mode and train_dataset is None:
            raise ValueError(
                "train_dataset must be provided unless using online RL mode "
                "(agent.mode='online')."
            )

        # Create models: actor, critic, ref — each with its own allocation.
        self.actor = self._create_train_engine(config.actor, self.actor_alloc)
        self.critic = None
        if requires_critic and config.critic is not None:
            critic_alloc = ModelAllocation.from_str(
                config.critic.backend, name="critic"
            )
            self.critic = self._create_critic(config.critic, critic_alloc)
        self.ref = None
        if requires_ref and config.ref is not None:
            ref_alloc = ModelAllocation.from_str(config.ref.backend, name="ref")
            self.ref = self._create_train_engine(config.ref, ref_alloc)

        self.teacher = None
        self.teacher_alloc = None
        if config.teacher is not None:
            if config.teacher.engine_type == "rollout":
                self.teacher_alloc = ModelAllocation.from_str(
                    config.teacher.rollout.backend, name="teacher"
                )
            else:
                assert config.teacher.train is not None
                self.teacher_alloc = ModelAllocation.from_str(
                    self.config.teacher.train.backend, name="teacher"
                )
                logger.warning(
                    "teacher.engine_type='train' uses legacy train-engine teacher path "
                    "and is deprecated; please migrate to engine_type='rollout'."
                )

        steps_per_epoch: int | None = None
        self.rollpacker_stream = None
        self.train_dataloader: StatefulDataLoader | _EmptyDataLoader
        if self._online_mode:
            if config.total_train_steps is None:
                raise ValueError(
                    "total_train_steps must be set for online mode. "
                    "Both total_train_epochs and total_train_steps are needed "
                    "to compute steps_per_epoch."
                )
            steps_per_epoch = config.total_train_steps // config.total_train_epochs
            if steps_per_epoch < 1:
                raise ValueError(
                    f"total_train_steps ({config.total_train_steps}) must be >= "
                    f"total_train_epochs ({config.total_train_epochs}) so that "
                    f"steps_per_epoch >= 1."
                )
            self.train_dataloader = _EmptyDataLoader(
                batch_size=config.train_dataset.batch_size,
                steps_per_epoch=steps_per_epoch,
            )
        else:
            assert train_dataset is not None
            if is_single_controller() and is_remote_dataset(train_dataset):
                ds_cfg = DataServiceConfig.from_dataset_config(
                    config.train_dataset, seed=config.seed
                )
                assert self.scheduler is not None
                controller = DataController(ds_cfg, self.scheduler)
                controller.initialize(
                    role="data", num_dataset_workers=ds_cfg.num_workers
                )
                self.data_controller = controller
                train_dataset.connect(
                    controller,
                    dataset_id=f"{config.experiment_name}_{config.trial_name}_train",
                    tokenizer_or_processor_path=config.tokenizer_path,
                    shuffle=config.train_dataset.shuffle,
                    drop_last=config.train_dataset.drop_last,
                )
                self._train_rdataset = train_dataset

            self.train_dataloader = self._create_dataloader(
                train_dataset,
                dataset_config=self.config.train_dataset,
                rank=self.actor.data_parallel_rank,
                world_size=self.actor.data_parallel_world_size,
            )

        rollpacker_config = getattr(config, "rollpacker", None)
        if rollpacker_config is not None and rollpacker_config.enable:
            if self._online_mode:
                raise ValueError(
                    "rollpacker.enable is not supported in online mode because "
                    "online mode has no train dataloader to schedule."
                )
            from areal.rollpacker import PromptStream, RollPackerDataLoaderAdapter

            # Wrap the dataloader so recover checkpoints persist/restore the
            # PromptStream scheduling state (deferred queue, unread buffer and
            # source cursor) through the existing RecoverHandler path.
            source_dataloader = self.train_dataloader
            source_batch_size = getattr(source_dataloader, "batch_size", None)
            if (
                isinstance(source_batch_size, bool)
                or not isinstance(source_batch_size, int)
                or source_batch_size < 1
            ):
                # Fallback when a wrapper does not expose batch_size: the
                # distributed dataloader yields global_bs // dp_world_size.
                dp_world_size = max(1, int(self.actor.data_parallel_world_size))
                source_batch_size = max(
                    1, int(config.train_dataset.batch_size) // dp_world_size
                )
            self.rollpacker_stream = PromptStream(
                source=source_dataloader,
                batch_size=source_batch_size,
                extra_prompts=rollpacker_config.extra_prompts,
                extra_samples=rollpacker_config.extra_samples,
            )
            self.train_dataloader = RollPackerDataLoaderAdapter(
                source_dataloader, self.rollpacker_stream
            )

        self.valid_dataloader: StatefulDataLoader | None = None
        if self.config.valid_dataset is not None and valid_dataset is not None:
            assert self.config.valid_dataset is not None
            if is_single_controller() and is_remote_dataset(valid_dataset):
                assert self.data_controller is not None
                valid_dataset.connect(
                    self.data_controller,
                    dataset_id=f"{config.experiment_name}_{config.trial_name}_valid",
                    tokenizer_or_processor_path=config.tokenizer_path,
                    shuffle=self.config.valid_dataset.shuffle,
                    drop_last=self.config.valid_dataset.drop_last,
                )
                self._valid_rdataset = valid_dataset

            self.valid_dataloader = self._create_dataloader(
                valid_dataset,
                dataset_config=self.config.valid_dataset,
                rank=self.actor.data_parallel_rank,
                world_size=self.actor.data_parallel_world_size,
            )

        # -- FinetuneSpec -----------------------------------------------------
        if self._online_mode:
            assert steps_per_epoch is not None
            ft_spec = FinetuneSpec(
                total_train_epochs=config.total_train_epochs,
                dataset_size=steps_per_epoch * config.train_dataset.batch_size,
                train_batch_size=config.train_dataset.batch_size,
            )
        else:
            ft_spec = FinetuneSpec(
                total_train_epochs=config.total_train_epochs,
                dataset_size=len(self.train_dataloader)
                * config.train_dataset.batch_size,
                train_batch_size=config.train_dataset.batch_size,
            )
        self._ft_spec = ft_spec

        # Initialize engines first — the scheduler must know about roles
        # before the data controller can colocate with them.
        engine_init_kwargs = {"addr": None, "ft_spec": ft_spec}
        self.actor.initialize(**engine_init_kwargs, role="actor")
        if self.config.mopd is not None:
            self.actor.configure_mopd_loss(self.config.mopd.loss)
        if self.critic is not None:
            self.critic.initialize(**engine_init_kwargs, role="critic")
        if self.ref is not None:
            self.ref.initialize(**engine_init_kwargs, role="ref")

        if (
            self.config.teacher is not None
            and self.config.teacher.engine_type == "train"
        ):
            assert self.config.teacher.train is not None
            self.teacher = self._create_train_engine(
                self.config.teacher.train, self.teacher_alloc
            )
            self.teacher.initialize(**engine_init_kwargs, role="teacher")

        # Save initial LoRA weights if enabled (for inference server pre-loading)
        initial_lora_path = self._save_initial_lora_weights()

        # Offload actor before rollout init so sglang can use the GPU memory
        if self._should_offload_actor:
            self._offload_model(self.actor, role="actor")

        # In colocate (awex) mode, offload training weights before SGLang starts
        # so that GPU memory is available for inference engine allocation.
        # Uses adapter-based manual offload (not TMS), so enable_offload is not required.
        self._awex_meta_server_addr: str | None = None
        if self._is_v1_awex_colocate(config):
            from awex.meta.meta_server import start_meta_server

            from areal.utils.network import gethostip

            host, port = start_meta_server()
            if host in ("0.0.0.0", ""):
                host = gethostip()
            self._awex_meta_server_addr = f"{host}:{port}"
            logger.info(
                "Started MetaServer on controller at %s",
                self._awex_meta_server_addr,
            )
            self.actor.init_awex_adapter(meta_server_addr=self._awex_meta_server_addr)
            self.actor.offload()

        # Initialize inference with LoRA path
        self.rollout = self._init_rollout(
            config.rollout, is_eval=False, lora_path=initial_lora_path
        )

        self.eval_rollout = None
        if self._should_initialize_eval_rollout():
            self.eval_rollout = self._init_rollout(
                config.rollout, is_eval=True, lora_path=initial_lora_path
            )
        if (
            self.config.teacher is not None
            and self.config.teacher.engine_type == "rollout"
        ):
            self.teacher = self._init_teacher_rollout(self.config.teacher.rollout)

        self.mopd_teacher_manager: PersistentTeacherManager | None = None
        self.mopd_teacher_phase: MOPDTeacherPhase | None = None
        if (
            self.config.mopd is not None
            and self.mopd_execution_plan is not None
            and self.mopd_execution_plan.requires_teacher_scoring
        ):
            if self.config.mopd.manager.type == "local_memory" and not isinstance(
                self.scheduler, LocalScheduler
            ):
                raise RuntimeError(
                    "MOPD local_memory staging requires a same-host LocalScheduler"
                )
            self.mopd_teacher_manager = PersistentTeacherManager(
                self.config.mopd, self._create_mopd_teacher_controller
            )
            self.mopd_teacher_phase = MOPDTeacherPhase(
                config=self.config.mopd,
                manager=self.mopd_teacher_manager,
                actor=self.actor,
                critic=self.critic,
                ref=self.ref,
            )

        # Proxy worker initialization (lazy, for AgentWorkflow support)
        self._proxy_started = False

        # Prepare weight update meta and connect to inference engine.
        # v2 controllers pick transport from use_lora: LoRA must go through
        # disk (P2P transports cannot carry PEFT-wrapped tensors); non-LoRA
        # uses awex. v1 keeps the legacy weight_update_mode dispatch.
        if self.config.actor._version == "v2":
            if config.actor.use_lora:
                disk_kwargs: dict[str, Any] = {
                    "experiment_name": config.experiment_name,
                    "trial_name": config.trial_name,
                    "file_root": config.cluster.fileroot,
                    "name": "default",
                    "clear_checkpoint_after_load": True,
                    "use_lora": config.actor.use_lora,
                    "lora_name": config.gconfig.lora_name,
                    "base_model_name": config.actor.path,
                    # Keep enough recent adapter versions for off-policy
                    # rollouts (max_head_offpolicyness) plus a safety margin;
                    # older versions are unloaded to bound sglang VRAM and
                    # avoid the adapter-accumulation hang.
                    "lora_keep_versions": config.rollout.max_head_offpolicyness + 2,
                }
                self.weight_update_meta = WeightUpdateMeta.from_disk(**disk_kwargs)
            else:
                self.weight_update_meta = WeightUpdateMeta.from_awex()
        elif self.config.actor.weight_update_mode == "disk":
            disk_kwargs = {
                "experiment_name": config.experiment_name,
                "trial_name": config.trial_name,
                "file_root": config.cluster.fileroot,
                "name": "default",
                "clear_checkpoint_after_load": True,
            }
            if config.actor.use_lora:
                disk_kwargs.update(
                    {
                        "use_lora": config.actor.use_lora,
                        "lora_name": config.gconfig.lora_name,
                        "base_model_name": config.actor.path,
                        # Keep enough recent adapter versions for off-policy
                        # rollouts (max_head_offpolicyness) plus a safety margin;
                        # older versions are unloaded to bound sglang VRAM and
                        # avoid the adapter-accumulation hang.
                        "lora_keep_versions": config.rollout.max_head_offpolicyness + 2,
                    }
                )
            self.weight_update_meta = WeightUpdateMeta.from_disk(**disk_kwargs)
        elif self.config.actor.weight_update_mode == "xccl":
            # NCCL/XCCL weight update (v1 only)
            xccl_kwargs: dict[str, Any] = {
                "gen_allocation": self.rollout_alloc,
            }

            if config.actor.use_lora:
                xccl_kwargs.update(
                    {
                        "use_lora": config.actor.use_lora,
                        "lora_name": config.gconfig.lora_name,
                        "base_model_name": config.actor.path,
                    }
                )

            if self.actor_alloc.backend == "megatron":
                self.weight_update_meta = WeightUpdateMeta.from_megatron_xccl(
                    **xccl_kwargs
                )
            else:
                self.weight_update_meta = WeightUpdateMeta.from_fsdp_xccl(**xccl_kwargs)
        elif self.config.actor.weight_update_mode == "awex":
            self.weight_update_meta = WeightUpdateMeta.from_awex(
                meta_server_addr=self._awex_meta_server_addr,
            )
        else:
            raise ValueError(
                f"Invalid weight update mode: {self.config.actor.weight_update_mode}"
            )

        self.actor.connect_engine(self.rollout, self.weight_update_meta)

        # Set up evaluation (skip in online mode)
        self.evaluator = Evaluator(config.evaluator, ft_spec)

        # Set up save as HF model
        self.saver = Saver(config.saver, ft_spec)
        self.recover_handler = RecoverHandler(config.recover, ft_spec)

        # Set up statistics logging (wandb, tensoboard, etc.)
        self.stats_logger = StatsLogger(config, ft_spec)

        # Set up checkpointing for recover
        self.recover_info = self.recover_handler.load(
            self._recover_engines(),
            self.saver,
            self.evaluator,
            self.stats_logger,
            self.train_dataloader,
            inference_engine=self.rollout,
            weight_update_meta=self.weight_update_meta,
            # Recompute placement instead of reusing _should_offload_rollout:
            # AWEX clears that flag because it drives the handover itself.
            colocated_rollout=self._is_actor_rollout_colocated(config),
        )

        # After recovery, sync the staleness manager so its capacity formula
        # stays bounded despite the version jumping from 0 to recovery_version.
        if self.recover_info is not None:
            recovery_version = self.recover_info.last_step_info.global_step + 1
            if is_single_controller():
                sm = self.rollout.staleness_manager
            else:
                sm = self.rollout.workflow_executor.staleness_manager
            if sm is not None:
                sm.on_version_recovered(recovery_version)

        self._config_perf_tracer()
        self._apply_initial_offload_policy()

    def _should_initialize_eval_rollout(self) -> bool:
        """Return whether this trainer has evaluation data to serve."""
        return not self._online_mode and self.valid_dataloader is not None

    @staticmethod
    def _is_colocation(strategy: SchedulingStrategy | None) -> bool:
        if strategy is None:
            return False
        return strategy.type in (
            SchedulingStrategyType.colocation,
            SchedulingStrategyType.colocation.value,
            "colocation",
        )

    def _is_actor_rollout_colocated(self, config: PPOConfig) -> bool:
        actor_s = config.actor.scheduling_strategy
        rollout_s = config.rollout.scheduling_strategy
        return (self._is_colocation(actor_s) and actor_s.target == "rollout") or (
            self._is_colocation(rollout_s) and rollout_s.target == "actor"
        )

    def _is_v1_awex_colocate(self, config: PPOConfig) -> bool:
        """Whether this run is the v1 AWEX colocated actor-rollout setup.

        ``weight_update_mode`` alone is not enough: controller v2 selects AWEX
        from ``use_lora`` and never reads that field, so a v2 separation run may
        legitimately carry ``weight_update_mode="awex"`` and would otherwise
        take the v1 colocation handover.

        The scheduling strategy is deliberately not part of this check. v1 AWEX
        only exists colocated and runs opt in through ``weight_update_mode``
        while leaving actor and rollout on the default (separation) strategy;
        requiring colocation here skips the meta-server handoff, every training
        worker then starts its own server, and the run waits on ``infer_conf``
        forever.
        """
        return (
            config.actor._version == "v1" and config.actor.weight_update_mode == "awex"
        )

    def _onload_model(self, engine, role: str) -> None:
        with (
            stats_tracker.record_timing(f"{role}_onload"),
            perf_tracer.trace_scope(
                f"train.{role}_onload",
                category=Category.IO,
            ),
        ):
            engine.onload()

    def _offload_model(self, engine, role: str) -> None:
        with (
            stats_tracker.record_timing(f"{role}_offload"),
            perf_tracer.trace_scope(
                f"train.{role}_offload",
                category=Category.IO,
            ),
        ):
            engine.offload()

    def _update_weights_and_publish_version(
        self, meta: WeightUpdateMeta, new_version: int
    ) -> None:
        """Update weights, publish their version, and discard stale AWEX requests."""
        self.actor.update_weights(meta)

        self.actor.set_version(new_version)
        if self.critic is not None:
            self.critic.set_version(new_version)
        self.rollout.set_version(new_version)
        if self.eval_rollout is not None:
            self.eval_rollout.set_version(new_version)

        if not self._is_v1_awex_colocate(self.config):
            return

        # The AWEX reader flushes all old cache entries while installing the
        # new weights. Discard paused requests before restoring the KV pool so
        # none can continue with a mixture of old request state and new weights.
        self.rollout.abort_all_requests()

    def _restore_awex_rollout_after_stats(self) -> None:
        """Restore AWEX KV memory after GPU-backed training stats are exported."""
        if not self._is_v1_awex_colocate(self.config):
            return
        # Stats reductions still need GPU memory while the KV pool is offloaded.
        self.rollout.onload(tags=["cuda_graph"])
        self.rollout.onload(tags=["kv_cache"])
        call_maybe_async(self.rollout.continue_generation)

    def _prepare_awex_evaluation(self) -> dict[str, Any] | None:
        """Reduce GPU training stats before restoring shared evaluation servers."""
        if not self._is_v1_awex_colocate(self.config):
            return None
        stats = self.actor.export_stats()
        stats.update(self.rollout.export_stats())
        self._restore_awex_rollout_after_stats()
        return stats

    def _export_stats_then_restore_awex_rollout(
        self,
        epoch: int,
        epoch_step: int,
        global_step: int,
        actor_stats_before_exchange: dict[str, float] | None = None,
        prepared_stats: dict[str, Any] | None = None,
    ) -> None:
        """Commit prepared evaluation stats, or export then restore AWEX KV."""
        if prepared_stats is not None:
            stats = dict(actor_stats_before_exchange or {})
            stats.update(prepared_stats)
            if self.eval_rollout is not None:
                stats.update(self.eval_rollout.export_stats())
            # Eval and clear-batch timings were recorded after the early actor
            # export. Drain only local CPU statistics, not another GPU RPC.
            stats.update(stats_tracker.export_all())
            self._commit_stats(epoch, epoch_step, global_step, stats)
            return
        self._export_and_commit_stats(
            epoch=epoch,
            epoch_step=epoch_step,
            global_step=global_step,
            actor_stats_before_exchange=actor_stats_before_exchange,
        )
        if self.eval_rollout is None:
            self._restore_awex_rollout_after_stats()

    def _offload_rollout(self, is_eval: bool = False):
        rollout = self.rollout if not is_eval else self.eval_rollout
        if rollout is None:
            return

        with (
            stats_tracker.record_timing("rollout_pause"),
            perf_tracer.trace_scope(
                "train.rollout_pause",
                category=Category.INSTR,
            ),
        ):
            rollout.pause()

        with (
            stats_tracker.record_timing("rollout_pause_generation"),
            perf_tracer.trace_scope(
                "train.rollout_pause_generation",
                category=Category.INSTR,
            ),
        ):
            call_maybe_async(rollout.pause_generation)

        with (
            stats_tracker.record_timing("rollout_offload"),
            perf_tracer.trace_scope(
                "train.rollout_offload",
                category=Category.IO,
            ),
        ):
            rollout.offload()

    def _onload_rollout(self, is_eval: bool = False) -> None:
        cleanup_error: Exception | None = None

        rollout = self.rollout if not is_eval else self.eval_rollout
        if rollout is None:
            return

        try:
            with (
                stats_tracker.record_timing("rollout_onload"),
                perf_tracer.trace_scope(
                    "train.rollout_onload",
                    category=Category.IO,
                ),
            ):
                rollout.onload()
        except Exception as exc:  # noqa: BLE001
            cleanup_error = exc

        try:
            with (
                stats_tracker.record_timing("rollout_continue_generation"),
                perf_tracer.trace_scope(
                    "train.rollout_continue_generation",
                    category=Category.INSTR,
                ),
            ):
                call_maybe_async(rollout.continue_generation)
        except Exception as exc:  # noqa: BLE001
            if cleanup_error is None:
                cleanup_error = exc

        if cleanup_error is not None:
            raise cleanup_error

        try:
            with (
                stats_tracker.record_timing("rollout_resume"),
                perf_tracer.trace_scope(
                    "train.rollout_resume",
                    category=Category.INSTR,
                ),
            ):
                rollout.resume()
        except Exception as exc:  # noqa: BLE001
            if cleanup_error is None:
                cleanup_error = exc

        if cleanup_error is not None:
            raise cleanup_error

    def _apply_initial_offload_policy(self) -> None:
        if self._should_offload_rollout:
            self._offload_rollout()
        if self._should_offload_ref:
            self._offload_model(self.ref, role="ref")
        if self._should_offload_critic:
            self._offload_model(self.critic, role="critic")
        if self._should_offload_teacher:
            self._offload_model(self.teacher, role="teacher")
        if self._should_offload_actor:
            self._offload_model(self.actor, role="actor")

    def train(
        self,
        workflow: WorkflowLike | None = None,
        eval_workflow: WorkflowLike | None = None,
        workflow_kwargs: dict[str, Any] | None = None,
        eval_workflow_kwargs: dict[str, Any] | None = None,
        dynamic_filter_fn: Callable[[dict[str, Any]], bool] | str | None = None,
        total_epochs: int | None = None,
        dynamic_filter_kwargs: dict[str, Any] | None = None,
    ):
        """Run synchronous RL training until ``total_epochs`` are consumed.

        With the RollPacker plugin enabled, the prompts reserved by a training
        step are only committed once its batch completed advantage computation
        and post-processing. A step that fails before that point (rollout
        collection, reward filtering, advantage computation) rolls the
        reservation back, so a failed step neither consumes nor duplicates
        prompts.
        """
        run = functools.partial(
            self._train_impl,
            workflow=workflow,
            eval_workflow=eval_workflow,
            workflow_kwargs=workflow_kwargs,
            eval_workflow_kwargs=eval_workflow_kwargs,
            dynamic_filter_fn=dynamic_filter_fn,
            total_epochs=total_epochs,
            dynamic_filter_kwargs=dynamic_filter_kwargs,
        )
        stream = getattr(self, "rollpacker_stream", None)
        if stream is None:
            return run()
        return stream.rollback_on_error(run)

    def _train_impl(
        self,
        workflow: WorkflowLike | None = None,
        eval_workflow: WorkflowLike | None = None,
        workflow_kwargs: dict[str, Any] | None = None,
        eval_workflow_kwargs: dict[str, Any] | None = None,
        dynamic_filter_fn: Callable[[dict[str, Any]], bool] | str | None = None,
        total_epochs: int | None = None,
        dynamic_filter_kwargs: dict[str, Any] | None = None,
    ):
        if dynamic_filter_kwargs and dynamic_filter_fn is None:
            raise ValueError("dynamic_filter_kwargs requires dynamic_filter_fn")
        config = self.config
        is_v1_rollout = config.rollout._version == "v1"
        if (
            not is_v1_rollout
            and config.gconfig.reward_normalization
            and not config.gconfig.reward_normalization_use_std
        ):
            raise ValueError(
                "Mean-only rollout reward normalization requires a v1 rollout backend."
            )
        min_usable_group_size = (
            config.actor.resolve_min_usable_group_size(config.gconfig.n_samples)
            if (
                self.mopd_execution_plan is None
                or self.mopd_execution_plan.requires_rl
                or config.actor.min_usable_group_size is not None
            )
            else 1
        )
        train_teacher = (
            self.teacher
            if config.teacher is not None and config.teacher.engine_type == "train"
            else None
        )
        min_consumer_batch_size = (
            _minimum_consumer_batch_size(
                self.actor, self.critic, self.ref, train_teacher
            )
            if is_single_controller()
            else 1
        )
        start_step = (
            self.recover_info.last_step_info.next().global_step
            if self.recover_info is not None
            else 0
        )

        if total_epochs is None:
            total_epochs = config.total_train_epochs
        if total_epochs <= 0:
            raise ValueError(f"Total epochs must be positive: {total_epochs}")
        steps_per_epoch = len(self.train_dataloader)
        max_steps = total_epochs * steps_per_epoch
        if is_v1_rollout and config.scheduler.type == "ray" and is_single_controller():
            workflow_kwargs = enter_workflow_scope(
                self._workflow_scopes,
                workflow,
                config.cluster.fileroot,
                workflow_kwargs,
            )
            eval_workflow_kwargs = enter_workflow_scope(
                self._workflow_scopes,
                eval_workflow,
                config.cluster.fileroot,
                eval_workflow_kwargs,
            )
        workflow_kwargs = self._maybe_inject_r3_workflow_kwargs(
            workflow, workflow_kwargs
        )
        eval_workflow_kwargs = self._maybe_inject_r3_workflow_kwargs(
            eval_workflow, eval_workflow_kwargs
        )

        # Initialize proxy workers if not using RolloutWorkflow
        if workflow is None:
            agent_cfg = self.config.rollout.agent
            if agent_cfg is not None and agent_cfg.mode == "online":
                self._ensure_proxy_started()
            else:
                raise ValueError(
                    "workflow must be specified for train() unless "
                    "agent.mode='online' is configured. "
                    "Pass a RolloutWorkflow, AgentWorkflow, or callable."
                )
        elif self._requires_proxy_workflow(workflow):
            self._ensure_proxy_started()

        # RollPacker plugin: when disabled (default), the native synchronous
        # rollout path below runs byte-for-byte unchanged.
        rollpacker_config = getattr(config, "rollpacker", None)
        rollpacker_enabled = bool(
            rollpacker_config is not None and rollpacker_config.enable
        )
        packed_workflow_spec = None
        packed_workflow_kwargs = None
        if rollpacker_enabled:
            if workflow is None:
                raise ValueError(
                    "rollpacker.enable requires a workflow; online agent mode "
                    "(workflow=None) is not supported."
                )
            if isinstance(self.rollout, RolloutControllerV2):
                raise ValueError(
                    "rollpacker.enable is not supported with the v2 single-controller "
                    "rollout backend: RolloutControllerV2 only runs agent objects and "
                    "cannot execute packed RolloutWorkflow groups. Use "
                    "rollout._version=v1 or the multi-controller launcher."
                )
            if self.rollpacker_stream is None:
                raise RuntimeError(
                    "RollPacker stream was not initialized during trainer init."
                )
            from areal.rollpacker import build_packed_workflow_spec

            packed_workflow_spec, packed_workflow_kwargs = build_packed_workflow_spec(
                workflow,
                workflow_kwargs,
                group_size=config.gconfig.n_samples,
                extra_samples=rollpacker_config.extra_samples,
                # v1 controllers serialize the workflow spec across RPC to
                # remote workers, which cannot ship in-process instances.
                require_serializable=(isinstance(self.rollout, RolloutController)),
                reward_normalization=config.gconfig.reward_normalization,
                reward_normalization_use_std=(
                    config.gconfig.reward_normalization_use_std
                ),
            )
            step_limit = (
                min(max_steps, config.total_train_steps)
                if config.total_train_steps is not None
                else max_steps
            )
            self.rollpacker_stream.max_steps = step_limit
            # A resumed run restarts at ``start_step``; its committed step
            # count must agree (also covers checkpoints written without the
            # plugin).
            self.rollpacker_stream.completed_steps = start_step

        trace_config = (
            config.rollout.agent.rollout_trace
            if config.rollout.agent is not None
            else None
        )
        if (
            is_v1_rollout
            and isinstance(self.rollout, RolloutController)
            and self.rollout.proxy_addrs
            and trace_config is not None
            and trace_config.enabled
        ):
            self._rollout_trace_observer = RolloutTraceObserver(
                self.rollout.proxy_addrs,
                config.rollout.agent.admin_api_key
                if config.rollout.agent is not None
                else "",
                logger,
                use_sglang_server_timing=config.rollout.backend.startswith("sglang:"),
            )
            self._rollout_trace_observer.start()

        if self.recover_info is None and self._evaluate_before_train(
            eval_workflow=eval_workflow,
            eval_workflow_kwargs=eval_workflow_kwargs,
        ):
            self._export_and_commit_stats(
                epoch=-1,
                epoch_step=-1,
                global_step=-1,
            )

        for global_step in range(start_step, max_steps):
            if (
                config.total_train_steps is not None
                and global_step >= config.total_train_steps
            ):
                break
            epoch = global_step // steps_per_epoch
            step = global_step % steps_per_epoch

            if self._should_offload_rollout:
                self._onload_rollout()
            rollout_started_at = time.time()
            trace_observer = getattr(self, "_rollout_trace_observer", None)
            with (
                stats_tracker.record_timing("rollout"),
                perf_tracer.trace_scope(
                    "train.rollout",
                    category=Category.COMPUTE,
                    args={
                        "global_step": global_step,
                        "epoch_step": step,
                    },
                ),
            ):
                if rollpacker_enabled:
                    from areal.rollpacker import sample_packed_round

                    stream = self.rollpacker_stream
                    # Rounds stay reserved until the batch completed advantage
                    # computation (commit_pending below), so a failing step
                    # rolls them back instead of consuming their prompts.
                    rollout_batch = _collect_trainable_rollout_batch(
                        functools.partial(
                            lambda: sample_packed_round(
                                self.rollout,
                                stream,
                                packed_workflow_spec,
                                workflow_kwargs=packed_workflow_kwargs,
                                should_accept_fn=dynamic_filter_fn,
                                should_accept_kwargs=dynamic_filter_kwargs,
                                commit=False,
                            )[0]
                        ),
                        dynamic_bs=config.dynamic_bs,
                        min_batch_size=min_consumer_batch_size,
                    )
                else:
                    prepare_kwargs = dict(
                        workflow=workflow,
                        workflow_kwargs=workflow_kwargs,
                        should_accept_fn=dynamic_filter_fn,
                        group_size=config.gconfig.n_samples,
                        dynamic_bs=config.dynamic_bs,
                        reward_normalization=config.gconfig.reward_normalization,
                        drop_incomplete_group=config.gconfig.drop_incomplete_group,
                        min_usable_group_size=min_usable_group_size,
                    )
                    if dynamic_filter_kwargs:
                        prepare_kwargs["should_accept_kwargs"] = dynamic_filter_kwargs
                    if is_v1_rollout:
                        prepare_kwargs["reward_normalization_use_std"] = (
                            config.gconfig.reward_normalization_use_std
                        )
                    rollout_batch = _collect_trainable_rollout_batch(
                        functools.partial(
                            self.actor.prepare_batch,
                            self.train_dataloader,
                            **prepare_kwargs,
                        ),
                        dynamic_bs=config.dynamic_bs,
                        min_batch_size=min_consumer_batch_size,
                    )
            rollout_ended_at = time.time()
            if trace_observer is not None:
                tracker = stats_tracker.get()
                with tracker.lock:
                    rollout_seconds = tracker.stats["timeperf/rollout"][-1]
                trace_observer.request_poll()
            if self._should_offload_rollout:
                self._offload_rollout()
            elif self._is_v1_awex_colocate(self.config):
                # Auxiliary models may share the rollout GPUs too.
                logger.info("[AWEX] colocate: pausing rollout...")
                self.rollout.pause()
                logger.info("[AWEX] colocate: pause_generation_sync...")
                self.rollout.pause_generation_sync()
                logger.info("[AWEX] colocate: offload kv_cache...")
                self.rollout.offload(tags=["kv_cache"])
                logger.info("[AWEX] colocate: offload weights...")
                self.rollout.offload(tags=["weights"])
                logger.info("[AWEX] colocate: offload cuda_graph...")
                self.rollout.offload(tags=["cuda_graph"])

            if self.critic is not None:
                if self._should_offload_critic:
                    self._onload_model(self.critic, role="critic")
                with (
                    stats_tracker.record_timing("critic_values"),
                    perf_tracer.trace_scope(
                        "train.compute_values",
                        category=Category.COMPUTE,
                        args={"global_step": global_step},
                    ),
                ):
                    values = self.critic.compute_values(
                        [without_r3_tensors(traj) for traj in rollout_batch]
                    )
                    for traj, v in zip(rollout_batch, values):
                        traj["values"] = v
                    self.critic.get_device_stats().log("critic values")
                # Critic stays onloaded — offloaded after ppo_update below

            if self.ref is not None:
                if self._should_offload_ref:
                    self._onload_model(self.ref, role="ref")
                with (
                    stats_tracker.record_timing("ref_logp"),
                    perf_tracer.trace_scope(
                        "train.ref_logp",
                        category=Category.COMPUTE,
                        args={"global_step": global_step},
                    ),
                ):
                    ref_logps = self.ref.compute_logp(
                        [without_r3_tensors(traj) for traj in rollout_batch]
                    )
                    for traj, logp in zip(rollout_batch, ref_logps):
                        traj["ref_logp"] = logp
                    self.ref.get_device_stats().log("ref logp")
                if self._should_offload_ref:
                    self._offload_model(self.ref, role="ref")

            if self.teacher is not None:
                if self._should_offload_teacher:
                    self._onload_model(self.teacher, role="teacher")
                with (
                    stats_tracker.record_timing("teacher_logp"),
                    perf_tracer.trace_scope(
                        "train.teacher_logp",
                        category=Category.COMPUTE,
                        args={"global_step": global_step},
                    ),
                ):
                    teacher_logps = self.teacher.compute_logp(
                        [without_r3_tensors(traj) for traj in rollout_batch]
                    )
                    for traj, logp in zip(rollout_batch, teacher_logps):
                        traj["teacher_logp"] = logp
                        traj["rl_loss_weight"] = self.config.teacher.rl_loss_weight
                        traj["distill_loss_weight"] = (
                            self.config.teacher.distill_loss_weight
                        )
                if self._should_offload_teacher:
                    self._offload_model(self.teacher, role="teacher")

            # TODO(agent): Keep actor onload after auxiliary scoring on shared GPUs.
            if self._is_v1_awex_colocate(self.config):
                try:
                    if self.mopd_teacher_phase is not None:
                        rollout_batch = self.mopd_teacher_phase.materialize(
                            rollout_batch
                        )
                    logger.info("[AWEX] colocate: offload done, onloading actor...")
                    self.actor.onload()
                except BaseException:
                    logger.error(
                        "AWEX teacher/train ownership transition failed; "
                        "restoring rollout owner",
                        exc_info=True,
                    )
                    try:
                        self.actor.offload()
                    except Exception:
                        logger.error(
                            "Failed to re-offload actor during rollback", exc_info=True
                        )
                    try:
                        self.rollout.onload(tags=["cuda_graph"])
                        self.rollout.onload(tags=["weights"])
                        self.rollout.onload(tags=["kv_cache"])
                        call_maybe_async(self.rollout.continue_generation)
                        self.rollout.resume()
                    except Exception:
                        logger.error(
                            "Failed to restore rollout during AWEX rollback; "
                            "leaving large owners offloaded",
                            exc_info=True,
                        )
                    raise

            if self._should_offload_actor:
                self._onload_model(self.actor, role="actor")
            should_compute_prox_logp = (
                self.mopd_execution_plan.requires_prox_logp
                if self.mopd_execution_plan is not None
                else config.actor.should_compute_prox_logp()
            )
            if should_compute_prox_logp:
                with (
                    stats_tracker.record_timing("recompute_logp"),
                    perf_tracer.trace_scope(
                        "train.recompute_logp",
                        category=Category.COMPUTE,
                        args={"global_step": global_step},
                    ),
                ):
                    prox_logps = self.actor.compute_logp(rollout_batch)
                    for traj, logp in zip(rollout_batch, prox_logps):
                        traj["prox_logp"] = logp
                    self.actor.get_device_stats().log("recompute logp")

            with (
                stats_tracker.record_timing("compute_advantage"),
                perf_tracer.trace_scope(
                    "train.compute_advantage",
                    category=Category.COMPUTE,
                    args={"global_step": global_step},
                ),
            ):
                if (
                    self.mopd_execution_plan is not None
                    and not self.mopd_execution_plan.requires_rl
                ):
                    adv_batch = self.actor.prepare_mopd_batch(rollout_batch)
                    self.actor.get_device_stats().log("prepare MOPD batch")
                else:
                    advantage_kwargs: dict[str, Any] = {}
                    agent_config = config.rollout.agent
                    prm_config = agent_config.prm if agent_config is not None else None
                    if prm_config is not None and prm_config.enabled:
                        shaping = prm_config.advantage_shaping
                        advantage_kwargs.update(
                            advantage_shaping_mode=shaping.mode,
                            gvpo_negative_scale=shaping.negative_scale,
                            gvpo_zero_penalty=shaping.zero_penalty,
                            gvpo_zero_eps=shaping.zero_eps,
                        )
                    adv_batch = self.actor.compute_advantages(
                        rollout_batch, **advantage_kwargs
                    )
                    self.actor.get_device_stats().log("compute advantages")

            if rollpacker_enabled:
                # The batch legitimately completed advantage computation and
                # post-processing: commit the rounds reserved by this step and
                # defer losing prompts (FIFO) to later rounds.
                self.rollpacker_stream.commit_pending()

            # Wait for async checkpoint staging to complete before modifying parameters
            self.saver.maybe_wait_for_staging()

            if (
                config.memory_profiler is not None
                and global_step in config.memory_profiler.profile_steps
            ):
                self.actor.start_memory_profile(config.memory_profiler.max_entries)

            with (
                stats_tracker.record_timing("train_step"),
                perf_tracer.trace_scope(
                    "train.ppo_update",
                    category=Category.COMPUTE,
                    args={"global_step": global_step},
                ),
            ):
                update_kwargs = (
                    {"max_head_offpolicyness": config.rollout.max_head_offpolicyness}
                    if config.rollout.mask_stale_tokens
                    else {}
                )
                self.actor.ppo_update(adv_batch, **update_kwargs)
                self.actor.step_lr_scheduler()
                self.actor.get_device_stats().log("ppo update")

            if (
                config.memory_profiler is not None
                and global_step in config.memory_profiler.profile_steps
            ):
                log_dir = StatsLogger.get_log_path(config.stats_logger)
                snapshot_dir = os.path.join(
                    log_dir, "memory_snapshots", f"step_{global_step}"
                )
                os.makedirs(snapshot_dir, exist_ok=True)
                self.actor.stop_memory_profile(snapshot_dir)
                logger.info(f"Memory snapshots saved to {snapshot_dir}")

            if self.critic is not None:
                with (
                    stats_tracker.record_timing("critic_train_step"),
                    perf_tracer.trace_scope(
                        "train.critic_ppo_update",
                        category=Category.COMPUTE,
                        args={"global_step": global_step},
                    ),
                ):
                    self.critic.ppo_update(
                        [without_r3_tensors(traj) for traj in adv_batch]
                    )
                    self.critic.step_lr_scheduler()
                    self.critic.get_device_stats().log("ppo critic update")
                if self._should_offload_critic:
                    self._offload_model(self.critic, role="critic")

            # Save BEFORE update_weights. In AWEX colocate mode the
            # transfer ends with actor weights offloaded, so saving afterwards
            # would resume weights onto a card already crowded by the
            # fully-resumed rollout plus transfer staging leftovers and the HF
            # saver's TP coalesced all-gather transient can OOM. Here the
            # actor weights are still onloaded from ppo_update (no resume
            # needed) and MegatronEngine.save() drops the dead fp32 grad
            # buffers to fund the transient. Weights are identical on both
            # sides of the transfer, so the checkpoint content is unchanged.
            if self._is_v1_awex_colocate(config):
                self._save_training_state(
                    epoch=epoch,
                    epoch_step=step,
                    global_step=global_step,
                )

            # Actor statistics contain detached per-token CUDA clones until
            # export(reset=True).  In AWEX colocation those clones otherwise
            # survive through weight exchange and overlap SGLang's resumed
            # weights by several GiB.  Aggregate them to Python scalars before
            # the ownership handoff, then carry the scalars to the normal
            # end-of-step commit point.  A post-exchange export still collects
            # controller/update timing recorded after this boundary.
            actor_stats_before_exchange = None
            if self._is_v1_awex_colocate(config):
                actor_stats_before_exchange = self.actor.export_stats()

            # pause inference for updating weights, save, and evaluation
            self.rollout.pause()

            # Actor already onloaded; engine-internal _offload_aware_context
            # calls in update_weights/save are no-ops.

            with (
                stats_tracker.record_timing("update_weights"),
                perf_tracer.trace_scope(
                    "train.update_weights",
                    category=Category.COMM,
                    args={"global_step": global_step},
                ),
            ):
                # Use versioned path for weight updates
                new_version = global_step + 1
                versioned_meta = self.weight_update_meta.with_version(new_version)
                self._update_weights_and_publish_version(versioned_meta, new_version)

            if not self._is_v1_awex_colocate(config):
                self._save_training_state(
                    epoch=epoch,
                    epoch_step=step,
                    global_step=global_step,
                )

            # Offload actor before eval
            if self._should_offload_actor:
                self._offload_model(self.actor, role="actor")

            with (
                stats_tracker.record_timing("clear_batches"),
                perf_tracer.trace_scope(
                    "train.clear_batches",
                    category=Category.INSTR,
                    args={"global_step": global_step},
                ),
            ):
                # Each role runs in its own Python process with a
                # process-local ``_fetch_buffer``; one HTTP DELETE to the
                # storage owner clears ``_storage`` but not per-consumer
                # caches. Fan out ``clear_batches`` to every role that
                # localized the batch — see areal-project/AReaL#1209.
                # SPMD mode never populates ``_fetch_buffer`` (no RTensor
                # round-trip), so the fan-out is single-controller only.
                if is_single_controller():
                    cleanups = [
                        (
                            "actor",
                            lambda: self.actor.clear_batches(rollout_batch, adv_batch),
                        )
                    ]
                    if self.critic is not None:
                        cleanups.append(
                            (
                                "critic",
                                lambda: self.critic.clear_batches(
                                    rollout_batch, adv_batch
                                ),
                            )
                        )
                    if self.ref is not None:
                        cleanups.append(
                            ("ref", lambda: self.ref.clear_batches(rollout_batch))
                        )
                    if self.teacher is not None:
                        cleanups.append(
                            (
                                "teacher",
                                lambda: self.teacher.clear_batches(rollout_batch),
                            )
                        )
                    if self.data_controller is not None:
                        cleanups.append(
                            ("data", lambda: self.data_controller.clear_batches())
                        )
                    run_batch_cleanups(cleanups)

            # Evaluation shares the paused AWEX inference servers. Reduce GPU
            # stats before restoring their KV pool, but commit only after eval.
            prepared_stats = self._prepare_awex_evaluation()
            if self._should_offload_rollout:
                self._onload_rollout(is_eval=True)
            with (
                stats_tracker.record_timing("eval"),
                perf_tracer.trace_scope(
                    "train.eval",
                    category=Category.COMPUTE,
                    args={"global_step": global_step},
                ),
            ):
                self._evaluate(
                    eval_workflow=eval_workflow,
                    eval_workflow_kwargs=eval_workflow_kwargs,
                    epoch=epoch,
                    epoch_step=step,
                    global_step=global_step,
                )
            if self._should_offload_rollout:
                self._offload_rollout(is_eval=True)

            with perf_tracer.trace_scope(
                "train.log_stats",
                category=Category.INSTR,
                args={"global_step": global_step},
            ):
                if trace_observer is not None:
                    try:
                        target_gen = trace_observer.request_poll()
                        trace_observer.wait_for_poll(target_gen, timeout=0.5)
                        attributed = trace_observer.attribute_step(
                            rollout_started_at, rollout_ended_at, rollout_seconds
                        )
                    except Exception:
                        logger.exception("Rollout trace attribution failed")
                        attributed = {
                            name: rollout_seconds if name == "other" else 0.0
                            for name in trace_observer.PHASES
                        }
                    stats_tracker.get().scalar(
                        **{
                            f"timeperf/rollout/{phase}": seconds
                            for phase, seconds in attributed.items()
                            if phase != "generate_pending"
                            or trace_observer.use_sglang_server_timing
                        }
                    )
                    trace_observer.prune_completed(rollout_ended_at)
                self._export_stats_then_restore_awex_rollout(
                    epoch=epoch,
                    epoch_step=step,
                    global_step=global_step,
                    actor_stats_before_exchange=actor_stats_before_exchange,
                    prepared_stats=prepared_stats,
                )

            # Resume rollout only when another train step will consume it.
            #
            # The dispatcher may have queued overlap rollouts while producing
            # the current batch. Resuming it after the final step lets those
            # stale tasks hit the inference server while close() is already
            # tearing workers down, producing noisy ConnectionRefused errors.
            if not self._is_final_train_step(
                global_step=global_step, max_steps=max_steps
            ):
                self.rollout.resume()
            else:
                logger.info(
                    "Skipping rollout resume after final training step "
                    "(global_step=%s)",
                    global_step,
                )

            self._save_perf_tracer(step=global_step)

    def _save_training_state(
        self,
        *,
        epoch: int,
        epoch_step: int,
        global_step: int,
    ) -> None:
        with (
            stats_tracker.record_timing("save"),
            perf_tracer.trace_scope(
                "train.save",
                category=Category.IO,
                args={"global_step": global_step},
            ),
        ):
            self._save_hf(epoch=epoch, epoch_step=epoch_step, global_step=global_step)

        with (
            stats_tracker.record_timing("checkpoint_for_recover"),
            perf_tracer.trace_scope(
                "train.checkpoint",
                category=Category.IO,
                args={"global_step": global_step},
            ),
        ):
            self._save_recover_checkpoint(
                epoch=epoch,
                epoch_step=epoch_step,
                global_step=global_step,
            )

    def _is_final_train_step(self, *, global_step: int, max_steps: int) -> bool:
        next_step = global_step + 1
        if next_step >= max_steps:
            return True
        return (
            self.config.total_train_steps is not None
            and next_step >= self.config.total_train_steps
        )

    def close(self):
        # P87: must tolerate a partially-constructed trainer (called from
        # __init__'s failure path), and one engine's destroy() failure must
        # not keep the remaining workers alive.
        trace_observer = getattr(self, "_rollout_trace_observer", None)
        if trace_observer is not None:
            trace_observer.close()
        saver = getattr(self, "saver", None)
        if saver is not None:
            try:
                saver.finalize()
            except Exception:
                logger.warning("saver.finalize() failed during close", exc_info=True)
        for attr in ("_train_rdataset", "_valid_rdataset"):
            rdataset = getattr(self, attr, None)
            if rdataset is not None:
                try:
                    rdataset.close()
                except Exception:
                    logger.warning(f"{attr}.close() failed during close", exc_info=True)
        data_controller = getattr(self, "data_controller", None)
        if data_controller is not None:
            try:
                data_controller.destroy()
            except Exception:
                logger.warning(
                    "data_controller.destroy() failed during close", exc_info=True
                )
        stats_logger = getattr(self, "stats_logger", None)
        if stats_logger is not None:
            try:
                stats_logger.close()
            except Exception:
                logger.warning(
                    "stats_logger.close() failed during close", exc_info=True
                )
        mopd_phase = getattr(self, "mopd_teacher_phase", None)
        if mopd_phase is not None:
            try:
                mopd_phase.close()
            except Exception:
                logger.warning(
                    "mopd_teacher_phase.close() failed during close", exc_info=True
                )
        for attr in ("eval_rollout", "rollout", "teacher", "ref", "critic", "actor"):
            engine = getattr(self, attr, None)
            if engine is not None:
                try:
                    engine.destroy()
                except Exception:
                    logger.warning(
                        f"{attr}.destroy() failed during close", exc_info=True
                    )
        scopes = getattr(self, "_workflow_scopes", None)
        try:
            if scopes is not None:
                scopes.close()
        finally:
            try:
                perf_tracer.save(force=True)
            except Exception:
                logger.warning("perf_tracer.save() failed during close", exc_info=True)

    def _config_perf_tracer(self):
        rank = int(os.getenv("RANK", "0"))
        if self.config.perf_tracer is None:
            return
        perf_tracer.configure(self.config.perf_tracer, rank=rank, role="master")

        if not is_single_controller():
            return

        self.actor.config_perf_tracer(self.config.perf_tracer, role="actor")
        if self.critic is not None:
            self.critic.config_perf_tracer(self.config.perf_tracer, role="critic")
        if self.ref is not None:
            self.ref.config_perf_tracer(self.config.perf_tracer, role="ref")
        self.rollout.config_perf_tracer(self.config.perf_tracer, role="rollout")
        if self.eval_rollout is not None:
            self.eval_rollout.config_perf_tracer(
                self.config.perf_tracer, role="eval-rollout"
            )

    def _save_perf_tracer(self, step: int):
        self.actor.save_perf_tracer(step=step)
        if self.ref is not None:
            self.ref.save_perf_tracer(step=step)
        if self.critic is not None:
            self.critic.save_perf_tracer(step=step)
        if self.eval_rollout is not None:
            self.eval_rollout.save_perf_tracer(step=step)
        self.rollout.save_perf_tracer(step=step)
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

    def _apply_dte_config_envvars(self) -> None:
        """Export delta weight-transfer config to worker runtime switches."""
        apply_dte_config_envvars(self.config)

    def _create_dataloader(
        self,
        dataset: Dataset,
        dataset_config: TrainDatasetConfig | ValidDatasetConfig,
        rank: int,
        world_size: int,
    ) -> StatefulDataLoader:
        return create_dataloader(
            dataset,
            rank=rank,
            world_size=world_size,
            dataset_config=dataset_config,
        )

    def _amend_xccl_weight_update_envvar(self):
        if not is_single_controller():
            # These environs are set by the launcher in the SPMD mode.
            return
        if self.rollout_alloc.backend != "sglang":
            return

        if torch.version.hip is not None:
            # RCCL fails the separated weight broadcast with hipErrorInvalidValue in
            # ncclP2pImportShareableBuffer when actor and rollout see different device
            # sets (actor 1 GPU, rollout TP4) and NCCL_CUMEM_ENABLE=0. Graph and local
            # buffer registration stay off so HIP graph capture remains valid.
            def set_default(spec, name: str, value: str) -> None:
                # RayScheduler merges ray_runtime_env["env_vars"] under env_vars, so a
                # value in either source is the user's and must not be overridden.
                runtime_vars = (spec.ray_runtime_env or {}).get("env_vars") or {}
                if name not in spec.env_vars and name not in runtime_vars:
                    spec.env_vars[name] = value
                    return
                user_value = spec.env_vars.get(name, runtime_vars.get(name))
                if name == "NCCL_CUMEM_ENABLE" and str(user_value) == "0":
                    logger.warning(
                        "NCCL_CUMEM_ENABLE=0 is set explicitly. On AMD ROCm, "
                        "NCCL_CUMEM_ENABLE=1 is recommended: with 0, RCCL may fail the "
                        "separated weight broadcast with hipErrorInvalidValue when the "
                        "actor and the rollout see different device sets, e.g. one GPU "
                        "per actor worker and SGLang with TP4."
                    )

            for spec in self.config.actor.scheduling_spec:
                set_default(spec, "NCCL_CUMEM_ENABLE", "1")
            for spec in getattr(self.config.rollout, "scheduling_spec", ()) or ():
                set_default(spec, "NCCL_CUMEM_ENABLE", "1")
                set_default(spec, "NCCL_GRAPH_REGISTER", "0")
                set_default(spec, "NCCL_LOCAL_REGISTER", "0")
            return

        # Disable some environ for NCCL weight update.
        for spec in self.config.actor.scheduling_spec:
            spec.env_vars["NCCL_CUMEM_ENABLE"] = "0"
            spec.env_vars["NCCL_NVLS_ENABLE"] = "0"

    def _amend_deterministic_envvar(self):
        if not is_single_controller():
            # This environ is set by the launcher in the SPMD mode.
            return

        engine_cfgs = [(self.config.actor, self.actor_alloc)]
        if self.config.critic is not None:
            engine_cfgs.append(
                (
                    self.config.critic,
                    ModelAllocation.from_str(self.config.critic.backend, name="critic"),
                )
            )
        requires_ref = (
            self.mopd_execution_plan.requires_ref
            if self.mopd_execution_plan is not None
            else _requires_reference_model(self.config)
        )
        if requires_ref and self.config.ref is not None:
            engine_cfgs.append(
                (
                    self.config.ref,
                    ModelAllocation.from_str(self.config.ref.backend, name="ref"),
                )
            )

        for engine_cfg, alloc in engine_cfgs:
            if alloc.backend != "megatron":
                continue
            if not engine_cfg.megatron.use_deterministic_algorithms:
                continue
            # TransformerEngine snapshots this env var at import or attention
            # module construction depending on version; exporting it at worker
            # launch is the only ordering safe for all of them.
            for spec in engine_cfg.scheduling_spec:
                spec.env_vars["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] = "0"

    def _create_train_engine(
        self, actor_config: PPOActorConfig, alloc: ModelAllocation
    ) -> FSDPPPOActor | MegatronPPOActor | ArchonPPOActor | PPOActorController:
        """Create a training engine (actor or ref) based on the allocation backend."""
        if alloc.backend == "fsdp":
            from areal.engine import FSDPPPOActor

            actor_cls = FSDPPPOActor
        elif alloc.backend == "megatron":
            from areal.engine import MegatronPPOActor

            actor_cls = MegatronPPOActor
        elif alloc.backend == "archon":
            from areal.experimental.engine.archon_engine import ArchonPPOActor

            actor_cls = ArchonPPOActor
        else:
            raise ValueError(
                f"Invalid backend: {alloc.backend}, expected fsdp, megatron or archon"
            )
        if is_single_controller():
            actor = actor_cls.as_controller(actor_config, self.scheduler)
        else:
            actor = actor_cls(config=actor_config)
        actor.create_process_group(parallel_strategy=alloc.parallel)
        return actor

    def _create_mopd_teacher_controller(self, checkpoint_path: str):
        """Create one persistent fork teacher from its first checkpoint."""
        from areal.engine import MegatronScoringEngine

        assert self.config.mopd is not None
        teacher_config = deepcopy(self.config.mopd.teacher_engine)
        teacher_config.path = checkpoint_path
        teacher_config.experiment_name = self.config.experiment_name
        teacher_config.trial_name = self.config.trial_name
        if teacher_config.optimizer is None and teacher_config.backend.startswith(
            "megatron:"
        ):
            teacher_config.megatron.disable_grad_buffers_cpu_backup = True
        teacher_alloc = ModelAllocation.from_str(
            teacher_config.backend, name="mopd-teacher"
        )
        if is_single_controller():
            controller = MegatronScoringEngine.as_controller(
                teacher_config, self.scheduler
            )
        else:
            controller = MegatronScoringEngine(config=teacher_config)
        controller.create_process_group(parallel_strategy=teacher_alloc.parallel)
        try:
            controller.initialize(
                addr=None,
                ft_spec=self._ft_spec,
                role="mopd-teacher",
            )
            # The scoring-only teacher needs DDP-flat-buffer CPU residency,
            # without enabling TMS in the AWEX actor processes.
            if teacher_config.backend.startswith("megatron:"):
                controller.init_weight_residency_adapter()
        except BaseException:
            controller.destroy()
            raise
        return controller

    def _create_critic(
        self, critic_config: PPOCriticConfig, alloc: ModelAllocation
    ) -> FSDPPPOCritic | MegatronPPOCritic | ArchonPPOCritic | PPOCriticController:
        """Create a critic engine based on the allocation backend."""
        if alloc.backend == "fsdp":
            from areal.engine import FSDPPPOCritic

            critic_cls = FSDPPPOCritic
        elif alloc.backend == "megatron":
            from areal.engine import MegatronPPOCritic

            critic_cls = MegatronPPOCritic
        elif alloc.backend == "archon":
            from areal.experimental.engine.archon_engine import ArchonPPOCritic

            critic_cls = ArchonPPOCritic
        else:
            raise ValueError(
                f"Invalid backend: {alloc.backend}, expected fsdp, megatron or archon"
            )
        if is_single_controller():
            critic = critic_cls.as_controller(critic_config, self.scheduler)
        else:
            critic = critic_cls(config=critic_config)
        critic.create_process_group(parallel_strategy=alloc.parallel)
        return critic

    def _apply_rollpacker_flow_control(self, config: InferenceEngineConfig) -> None:
        """Let all prompts of a packed round race when RollPacker is enabled.

        The native rollout flow control admits one training batch per weight
        version and per dispatcher, which would queue RollPacker's
        speculative prompts until a regular prompt finishes instead of racing
        them. Packed rounds are synchronous (0-staleness by construction), so
        the limits are relaxed on the engine's config copy only; see
        ``areal/rollpacker/flow_control.py``. Without the plugin this is a
        no-op.
        """
        stream = getattr(self, "rollpacker_stream", None)
        if stream is None:
            return
        from areal.rollpacker.flow_control import apply_rollpacker_flow_control

        decision = apply_rollpacker_flow_control(
            config,
            batch_size=stream.batch_size,
            extra_prompts=stream.extra_prompts,
            data_parallel_world_size=max(1, int(self.actor.data_parallel_world_size)),
        )
        logger.info(
            "RollPacker rollout flow control: per-version staleness quota "
            "disabled for rollouts; max_concurrent_rollouts=%d (a packed round "
            "needs %d)%s.",
            decision.max_concurrent_rollouts,
            decision.required_concurrency,
            " (raised from the configured value)"
            if decision.raised_concurrency
            else "",
        )

    def _init_rollout(
        self,
        rollout_config: InferenceEngineConfig,
        is_eval: bool = False,
        lora_path: str | None = None,
    ) -> InferenceEngine | RolloutController:
        if lora_path is not None and not is_single_controller():
            raise ValueError(
                "LoRA is only supported in single-controller mode. "
                "Use `python3 train.py scheduler.type=local` instead of "
                "`python3 -m areal.infra.launcher.local`."
            )
        # Create a working copy of config
        config = deepcopy(rollout_config)
        if is_eval:
            # NOTE: eval does not have any offpolicyness control
            config.max_head_offpolicyness = int(1e12)
            # eval-rollout uses the same inference servers as rollout
            config.scheduling_strategy = SchedulingStrategy(
                type=SchedulingStrategyType.colocation, target="rollout"
            )
            for spec in config.scheduling_spec:
                spec.gpu = 0
        else:
            self._apply_rollpacker_flow_control(config)

        # Determine engine class and server args based on backend
        rollout_backend = self.rollout_alloc.backend
        if rollout_backend == "sglang":
            if self.config.rollout.return_routed_experts:
                self.config.sglang.enable_return_routed_experts = True
                self.config.actor.megatron.enable_router_replay = True
            if lora_path is not None and self.config.actor.use_lora:
                self.config.sglang.lora_paths = [
                    f"{self.config.gconfig.lora_name}-v0={lora_path}"
                ]
            engine_cls = RemoteSGLangEngine
            server_args = SGLangConfig.build_args(
                sglang_config=self.config.sglang,
                tp_size=self.rollout_alloc.parallel.tp_size,
                pp_size=self.rollout_alloc.parallel.pp_size,
                base_gpu_id=0,
            )
            if self._is_v1_awex_colocate(self.config):
                server_args["awex_colocate_mode"] = True
                server_args["awex_meta_server_addr"] = self._awex_meta_server_addr
                # SGLang's release/resume endpoints are no-ops unless its
                # torch-memory-saver regions were enabled at server startup.
                # AWEX relies on those endpoints to hand the colocated GPU to
                # teachers and the actor, so this is a correctness requirement
                # rather than an optional inference tuning flag.
                server_args["enable_memory_saver"] = True
        elif rollout_backend == "vllm":
            if self.config.rollout.return_routed_experts:
                raise ValueError(
                    "return_routed_experts is not supported with vLLM backend. Please disable return_routed_experts or switch to SGLang backend."
                )
            if lora_path is not None and self.config.actor.use_lora:
                self.config.vllm.lora_modules = [
                    f"{self.config.gconfig.lora_name}-v0={lora_path}"
                ]
            engine_cls = RemotevLLMEngine
            server_args = vLLMConfig.build_args(
                vllm_config=self.config.vllm,
                tp_size=self.rollout_alloc.parallel.tp_size,
                pp_size=self.rollout_alloc.parallel.pp_size,
            )
            # vLLM does not require LoRA paths during initialization.
            # LoRA is attached to generation requests.
        else:
            raise ValueError(
                f"Invalid backend: {rollout_backend}, expected sglang or vllm"
            )

        if not is_single_controller():
            engine = engine_cls(config.with_server_context(server_args))
            engine.initialize(
                train_data_parallel_size=self.actor_alloc.parallel.dp_size
            )
            return engine

        # Single-controller mode - no engine instantiation needed
        if config._version == "v2":
            controller = RolloutControllerV2(
                config=config, scheduler=cast(Scheduler, self.scheduler)
            )
        else:
            controller = engine_cls.as_controller(config, self.scheduler)
        if (
            self.mopd_execution_plan is not None
            and self.mopd_execution_plan.requires_teacher_scoring
            and not is_eval
        ):
            controller.enable_mopd_routing()
        init_kwargs = dict(
            role="rollout",
            server_args=server_args,
        )
        if config._version == "v2" and self.config.rollout.return_routed_experts:
            r3_config = self._resolve_actor_r3_moe_config()
            init_kwargs["r3_num_moe_layers"] = r3_config.num_moe_layers
            init_kwargs["r3_topk"] = r3_config.topk
        if is_eval:
            assert len(self.rollout.server_infos) > 0
            init_kwargs["server_infos"] = self.rollout.server_infos
            init_kwargs["role"] = "eval-rollout"
            if config._version == "v1" and config.backend_routing.enabled:
                init_kwargs["backend_router_owner"] = self.rollout
        controller.initialize(**init_kwargs)
        return controller

    def _init_teacher_rollout(
        self, rollout_config: InferenceEngineConfig
    ) -> InferenceEngine | RolloutController:
        if self.teacher_alloc is None:
            raise RuntimeError("teacher_alloc is not initialized")
        rollout_alloc = self.teacher_alloc
        config = deepcopy(rollout_config)
        if rollout_alloc.backend == "sglang":
            engine_cls = RemoteSGLangEngine
            teacher_sglang_cfg = deepcopy(self.config.sglang)
            if self.config.teacher is not None and self.config.teacher.path:
                teacher_sglang_cfg.model_path = self.config.teacher.path
            server_args = SGLangConfig.build_args(
                sglang_config=teacher_sglang_cfg,
                tp_size=rollout_alloc.parallel.tp_size,
                pp_size=rollout_alloc.parallel.pp_size,
                base_gpu_id=0,
            )
        elif rollout_alloc.backend == "vllm":
            engine_cls = RemotevLLMEngine
            teacher_vllm_cfg = deepcopy(self.config.vllm)
            if self.config.teacher is not None and self.config.teacher.path:
                teacher_vllm_cfg.model = self.config.teacher.path
                if not rollout_config.tokenizer_path:
                    config.tokenizer_path = self.config.teacher.path
            server_args = vLLMConfig.build_args(
                vllm_config=teacher_vllm_cfg,
                tp_size=rollout_alloc.parallel.tp_size,
                pp_size=rollout_alloc.parallel.pp_size,
            )
        else:
            raise ValueError(
                f"Invalid teacher rollout backend: {rollout_alloc.backend}, expected sglang or vllm"
            )
        if not is_single_controller():
            engine = engine_cls(config.with_server_context(server_args))
            engine.initialize(
                train_data_parallel_size=self.actor_alloc.parallel.dp_size
            )
            return engine
        controller = engine_cls.as_controller(config, self.scheduler)
        controller.initialize(role="teacher", server_args=server_args)
        return controller

    def _save_initial_lora_weights(self) -> str | None:
        """Save initial LoRA weights for inference server pre-loading.

        Returns path to saved LoRA weights, or None if LoRA is disabled.
        """
        if not self.config.actor.use_lora:
            return None

        path = os.path.join(
            Saver.get_model_save_root(
                self.config.experiment_name,
                self.config.trial_name,
                self.config.cluster.fileroot,
                name="actor",
            ),
            "initial_lora",
        )

        if os.path.exists(path) and os.path.isfile(
            os.path.join(path, "adapter_config.json")
        ):
            logger.info(f"Initial LoRA already exists at {path}, skipping save.")
            return path

        meta = SaveLoadMeta(
            path=path,
            weight_format="hf",
            with_optim=False,
            tokenizer=self.tokenizer,
            processor=self.processor,
            base_model_path=self.config.actor.path,
        )
        logger.info(f"Saving initial LoRA weights to {path}...")
        self.actor.save(meta=meta)
        logger.info(f"Initial LoRA saved: {os.listdir(path)}")

        return path

    def _save_hf(self, epoch: int, epoch_step: int, global_step: int):
        # Save as HF models for evaluation
        self.saver.save(
            self.actor,
            epoch,
            epoch_step,
            global_step,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )
        if self.critic is not None:
            self.saver.save(
                self.critic,
                epoch,
                epoch_step,
                global_step,
                tokenizer=self.tokenizer,
                processor=self.processor,
                name="critic",
            )
        # Async mode: synchronization handled by AsyncCheckpointManager
        if not self.saver.is_async and not is_single_controller():
            dist.barrier(group=self.actor.cpu_group)
            current_platform.synchronize()

    def _save_recover_checkpoint(self, epoch: int, epoch_step: int, global_step: int):
        # Save recoverable checkpoints
        step_info = StepInfo(
            global_step=global_step,
            epoch=epoch,
            epoch_step=epoch_step,
            steps_per_epoch=len(self.train_dataloader),
        )
        self.recover_handler.dump(
            self._recover_engines(),
            step_info,
            self.saver,
            self.evaluator,
            self.stats_logger,
            self.train_dataloader,
            tokenizer=self.tokenizer,
            processor=self.processor,
        )

        if not is_single_controller():
            dist.barrier(group=self.actor.cpu_group)
            current_platform.synchronize()

    def _recover_engines(self) -> dict[str, Any]:
        engines = {"default": self.actor}
        if self.critic is not None:
            engines["critic"] = self.critic
        return engines

    def _evaluate_fn(
        self,
        eval_workflow: WorkflowLike,
        eval_workflow_kwargs,
    ):
        routed = self.config.rollout.backend_routing.enabled
        if routed:
            # Both controllers own the same physical pool. Evaluation is an
            # exclusive sender phase even without memory offloading (including
            # evaluate-before-train); restore only the eval member here.
            self.eval_rollout.pause()
            self.eval_rollout.resume()
        try:
            self._collect_eval_results(eval_workflow, eval_workflow_kwargs)
        finally:
            if routed:
                self.eval_rollout.pause()

    def _collect_eval_results(
        self,
        eval_workflow: WorkflowLike,
        eval_workflow_kwargs,
    ):
        if self.actor.is_data_parallel_head():
            cnt = 0
            for data in self.valid_dataloader:
                for item in data:
                    self.eval_rollout.submit(
                        item,
                        eval_workflow,
                        eval_workflow_kwargs,
                        group_size=self.config.eval_gconfig.n_samples,
                        is_eval=True,
                        reward_normalization=False,
                        drop_incomplete_group=False,
                    )
                    cnt += 1
            if cnt:
                results = self.eval_rollout.wait(cnt, timeout=None)
                if is_single_controller():
                    # Evaluation has no training step to release the rollout RTensors.
                    self.actor.clear_batches(results)

        if not is_single_controller():
            dist.barrier(group=self.actor.cpu_group)
            current_platform.synchronize()

    def _evaluate_before_train(
        self,
        eval_workflow: WorkflowLike | None,
        eval_workflow_kwargs,
    ) -> bool:
        if (
            self.eval_rollout is None
            or self.valid_dataloader is None
            or eval_workflow is None
        ):
            return self.evaluator.evaluate_before_train(None)

        def evaluate_fn() -> None:
            if self._should_offload_rollout:
                self._onload_rollout(is_eval=True)
            try:
                with (
                    stats_tracker.record_timing("eval"),
                    perf_tracer.trace_scope(
                        "train.eval",
                        category=Category.COMPUTE,
                        args={"global_step": -1},
                    ),
                ):
                    self._evaluate_fn(
                        eval_workflow=eval_workflow,
                        eval_workflow_kwargs=eval_workflow_kwargs,
                    )
            finally:
                if self._should_offload_rollout:
                    self._offload_rollout(is_eval=True)

        evaluated = self.evaluator.evaluate_before_train(evaluate_fn)
        if (
            evaluated
            and self.config.rollout.backend_routing.enabled
            and not self._should_offload_rollout
        ):
            self.rollout.resume()
        if evaluated and not is_single_controller():
            dist.barrier(group=self.actor.cpu_group)
            current_platform.synchronize()
        return evaluated

    def _evaluate(
        self,
        eval_workflow: WorkflowLike | None,
        eval_workflow_kwargs,
        epoch: int,
        epoch_step: int,
        global_step: int,
    ):
        if (
            self.eval_rollout is None
            or self.valid_dataloader is None
            or eval_workflow is None
        ):
            return
        self.evaluator.evaluate(
            functools.partial(
                self._evaluate_fn,
                eval_workflow=eval_workflow,
                eval_workflow_kwargs=eval_workflow_kwargs,
            ),
            epoch,
            epoch_step,
            global_step,
        )
        if not is_single_controller():
            dist.barrier(group=self.actor.cpu_group)
            current_platform.synchronize()

    def _export_and_commit_stats(
        self,
        epoch: int,
        epoch_step: int,
        global_step: int,
        actor_stats_before_exchange: dict[str, float] | None = None,
    ):
        # Upload statistics to the logger (e.g., wandb)
        stats = dict(actor_stats_before_exchange or {})
        stats.update(self.actor.export_stats())
        stats.update(self.rollout.export_stats())
        if self.eval_rollout is not None:
            stats.update(self.eval_rollout.export_stats())
        self._commit_stats(epoch, epoch_step, global_step, stats)

    def _commit_stats(
        self, epoch: int, epoch_step: int, global_step: int, stats: dict[str, Any]
    ) -> None:
        self.stats_logger.commit(epoch, epoch_step, global_step, stats)

        if not is_single_controller():
            dist.barrier(group=self.actor.cpu_group)
            current_platform.synchronize()

    def _validate_weight_update_model(self) -> None:
        """Reject Qwen2/Qwen2.5 text models on the Megatron AWEX path."""
        actor = self.config.actor
        # Controller v2 selects disk for LoRA and AWEX otherwise, regardless
        # of weight_update_mode. FSDP uses HF parameter layout and bypasses
        # the Megatron model converter. Controller v1 dispatches on the field.
        if actor._version == "v2" and (
            actor.use_lora or self.actor_alloc.backend != "megatron"
        ):
            return
        if actor._version == "v1" and actor.weight_update_mode in ("disk", "xccl"):
            return

        from transformers import PretrainedConfig

        # Read the checkpoint metadata, not its directory/repository name. Qwen2.5
        # text models also identify as Qwen2ForCausalLM, unlike Qwen2.5-VL.
        model_config, _ = PretrainedConfig.get_config_dict(actor.path)
        if model_config.get("model_type") == "qwen2" or "Qwen2ForCausalLM" in (
            model_config.get("architectures") or []
        ):
            raise ValueError(
                "Qwen2/Qwen2.5 text models do not support Megatron AWEX weight updates. "
                "For v1, set actor.weight_update_mode=disk or xccl. "
                "For v2, set actor.use_lora=True to select disk adapter updates."
            )

    def _resolve_actor_r3_moe_config(self) -> R3MoEConfig:
        if self._r3_moe_config is None:
            from transformers import AutoConfig

            hf_config = AutoConfig.from_pretrained(
                self.config.actor.path,
                trust_remote_code=True,
            )
            self._r3_moe_config = resolve_r3_moe_config(hf_config)
        return self._r3_moe_config

    def _supports_r3_workflow_shape(self, workflow: WorkflowLike | None) -> bool:
        if workflow is None:
            return False
        if self._is_unsupported_r3_vision_workflow(workflow):
            return False
        if isinstance(workflow, str):
            return workflow in {
                "areal.workflow.rlvr.RLVRWorkflow",
                "areal.experimental.openai.proxy.workflow.OpenAIProxyWorkflow",
            }

        from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
        from areal.workflow.rlvr import RLVRWorkflow

        supported_types = (RLVRWorkflow, OpenAIProxyWorkflow)
        if isinstance(workflow, type):
            return issubclass(workflow, supported_types)
        return isinstance(workflow, supported_types)

    def _is_unsupported_r3_vision_workflow(self, workflow: WorkflowLike | None) -> bool:
        if isinstance(workflow, str):
            return workflow == "areal.workflow.vision_rlvr.VisionRLVRWorkflow"
        if workflow is None:
            return False

        from areal.workflow.vision_rlvr import VisionRLVRWorkflow

        if isinstance(workflow, type):
            return issubclass(workflow, VisionRLVRWorkflow)
        return isinstance(workflow, VisionRLVRWorkflow)

    def _maybe_inject_r3_workflow_kwargs(
        self,
        workflow: WorkflowLike | None,
        workflow_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        if not self.config.rollout.return_routed_experts:
            return workflow_kwargs
        if self._is_unsupported_r3_vision_workflow(workflow):
            raise ValueError(
                "return_routed_experts/R3 router replay currently supports packed "
                "text RLVR and OpenAI proxy workflows only; VisionRLVRWorkflow is "
                "not supported."
            )
        if not self._supports_r3_workflow_shape(workflow):
            return workflow_kwargs

        r3_config = self._resolve_actor_r3_moe_config()
        if not isinstance(workflow, (str, type)):
            setattr(workflow, "r3_num_moe_layers", r3_config.num_moe_layers)
            setattr(workflow, "r3_topk", r3_config.topk)
            return workflow_kwargs

        updated = dict(workflow_kwargs or {})
        updated.setdefault("r3_num_moe_layers", r3_config.num_moe_layers)
        updated.setdefault("r3_topk", r3_config.topk)
        return updated

    def _validate_cfg(self):
        """validate config for incompatible settings before weight initialization, to avoid wasted resources on spawning workers and loading models."""
        rollout_backend = self.rollout_alloc.backend
        actor_backend = self.actor_alloc.backend
        requires_train_engine_offload = any(
            (
                self._should_offload_rollout,
                self._should_offload_actor,
                self._should_offload_critic,
                self._should_offload_ref,
                self._should_offload_teacher,
            )
        )

        if requires_train_engine_offload and not self.config.enable_offload:
            raise ValueError(
                "enable_offload must be True when colocation scheduling or train-engine "
                "offload is enabled. Please set enable_offload=True."
            )

        if self._is_actor_rollout_colocated(
            self.config
        ) and self.config.actor.weight_update_mode not in ("disk", "awex"):
            raise ValueError(
                "weight_update_mode must be 'disk' or 'awex' when colocation "
                "scheduling is enabled. Please set actor.weight_update_mode "
                "to one of them."
            )

        if self._is_v1_awex_colocate(self.config):
            if actor_backend != "megatron":
                raise ValueError(
                    "weight_update_mode='awex' requires Megatron actor training "
                    f"backend, got {actor_backend!r}."
                )
            if rollout_backend != "sglang":
                raise ValueError(
                    "weight_update_mode='awex' requires SGLang rollout backend, "
                    f"got {rollout_backend!r}."
                )

        if rollout_backend == "vllm" and self.config.rollout.return_routed_experts:
            raise ValueError(
                "return_routed_experts is only supported with SGLang backend. "
                "Please disable return_routed_experts or switch to SGLang backend."
            )
        if self.config.rollout.return_routed_experts and actor_backend != "megatron":
            raise ValueError(
                "return_routed_experts requires actor.backend='megatron' because "
                "R3 training replay is only supported by Megatron actors."
            )
        if (
            actor_backend == "megatron"
            and self.config.actor.use_lora
            and rollout_backend == "sglang"
        ):
            raise ValueError(
                "Megatron actor with LoRA is not supported with SGLang rollout in "
                "RL trainer. Please use vLLM rollout backend, or disable LoRA, or "
                "switch actor backend from Megatron."
            )

        # Ensure actor and rollout controller versions match.
        actor_version = self.config.actor._version
        rollout_version = self.config.rollout._version
        if actor_version != rollout_version:
            raise ValueError(
                f"actor._version ('{actor_version}') and rollout._version "
                f"('{rollout_version}') must match. Both must be 'v1' or both 'v2'."
            )
        self._validate_weight_update_model()
        if self.config.mopd is not None:
            requires_teacher_scoring = (
                self.mopd_execution_plan is not None
                and self.mopd_execution_plan.requires_teacher_scoring
            )
            if requires_teacher_scoring and not is_single_controller():
                raise ValueError("MOPD currently requires single-controller mode")
            if actor_version != "v1":
                raise ValueError(
                    "MOPD objective configuration currently requires the v1 actor "
                    "and rollout controller API"
                )
            if requires_teacher_scoring:
                validate_mopd_model_compatibility(
                    self.config.actor.path,
                    {
                        teacher_id: teacher.path
                        for teacher_id, teacher in self.config.mopd.teachers.items()
                    },
                    actor_tokenizer_path=(
                        self.config.tokenizer_path or self.config.actor.path
                    ),
                )

    def _requires_proxy_workflow(self, workflow: WorkflowLike | None) -> bool:
        """Check if workflow requires proxy workers (i.e., not a RolloutWorkflow).

        Returns True if:
        - Workflow is NOT a RolloutWorkflow instance
        - Workflow is NOT a RolloutWorkflow class
        - Workflow is a string that does NOT import to a RolloutWorkflow

        This enables any callable object with a compatible signature to work
        without requiring inheritance from AgentWorkflow.
        """
        # None workflow is handled separately in train()
        if workflow is None:
            return False

        # Direct RolloutWorkflow instances
        if isinstance(workflow, RolloutWorkflow):
            return False

        # RolloutWorkflow classes
        if isinstance(workflow, type) and issubclass(workflow, RolloutWorkflow):
            return False

        # String import paths
        if isinstance(workflow, str):
            from areal.utils.dynamic_import import import_from_string

            try:
                imported_obj = import_from_string(workflow)
            except (ValueError, ImportError, AttributeError):
                # If import fails, assume it needs proxy (fail-safe)
                return True

            # Check if imported object is RolloutWorkflow
            if isinstance(imported_obj, RolloutWorkflow):
                return False
            if isinstance(imported_obj, type) and issubclass(
                imported_obj, RolloutWorkflow
            ):
                return False

        # Everything else requires proxy workers
        return True

    def _ensure_proxy_started(self) -> None:
        """Lazily initialize proxy workers when agent workflows are used.

        This method is called before training when a non-RolloutWorkflow is detected
        or when online mode is configured. It creates proxy workers colocated with
        rollout workers to handle OpenAI-compatible API requests.

        In online mode, also starts the proxy gateway for external access.
        """
        if self._proxy_started:
            return

        # Only initialize proxy in single-controller mode with RolloutController
        if not is_single_controller():
            raise NotImplementedError("Proxy workers not supported in SPMD mode")

        if not isinstance(self.rollout, RolloutController):
            self._proxy_started = True
            return

        # v1 controller needs an explicit proxy launch call
        logger.info("Initializing proxy workers for AgentWorkflow support")
        self.rollout.start_proxy()
        if self.eval_rollout is not None:
            self.eval_rollout.start_proxy()

        # Start proxy gateway for online mode.
        agent_cfg = self.config.rollout.agent
        if agent_cfg is not None and agent_cfg.mode == "online":
            self.rollout.start_proxy_gateway()
            logger.info(
                "Proxy gateway available at %s",
                self.rollout.proxy_gateway_addr,
            )

        self._proxy_started = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is not None:
            logger.error(f"Training failed with exception: {exc_value}", exc_info=True)
        try:
            self.close()
        except Exception:
            if exc_type is None:
                raise
            logger.warning("Cleanup failed after training error", exc_info=True)
        return False
