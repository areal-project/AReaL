# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import getpass
import os
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from transformers import PreTrainedTokenizerFast

if TYPE_CHECKING:
    from transformers import AutoProcessor

from areal.api import FinetuneSpec, SaveLoadMeta, TrainEngine
from areal.api.cli_args import SaverConfig
from areal.infra import TrainController
from areal.utils import timeutil
from areal.utils.async_checkpoint import AsyncCheckpointManager, AsyncMode
from areal.utils.environ import is_single_controller
from areal.utils.logging import getLogger

logger = getLogger("Saver")


def _stage_archon_export(engine) -> bool:
    return (
        is_single_controller()
        and getattr(getattr(engine, "train_alloc", None), "backend", None) == "archon"
    )


@contextmanager
def _hf_export_path(engine, path):
    """Keep Archon's worker rename private until trainer-owned assets are ready."""
    if not _stage_archon_export(engine):
        yield path
        return
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with TemporaryDirectory(dir=parent, prefix=".archon-") as staging:
        pending = os.path.join(staging, "model")
        yield pending
        if not os.path.exists(path):
            os.rename(pending, path)
            return
        previous = os.path.join(staging, "previous")
        os.rename(path, previous)
        try:
            os.rename(pending, path)
        except OSError:
            os.rename(previous, path)
            raise


class Saver:
    def __init__(self, config: SaverConfig, ft_spec: FinetuneSpec):
        self.config = config
        self.ft_spec = ft_spec
        self.freq_ctl = timeutil.EpochStepTimeFreqCtl(
            freq_epoch=config.freq_epochs,
            freq_step=config.freq_steps,
            freq_sec=config.freq_secs,
        )
        self._async_mode = AsyncMode(config.mode)
        self._managers: dict[str, AsyncCheckpointManager] = {}
        # Trainers call ``save`` once per model (e.g. actor and critic) in the
        # same training step. The first call of a step makes the frequency
        # decision and later calls of that step reuse it, so every model is
        # saved on the same steps and the frequency counter advances once.
        self._last_freq_check: tuple[int, bool] | None = None

    @staticmethod
    def get_save_root(
        experiment_name: str,
        trial_name: str,
        fileroot: str,
        *,
        create: bool = True,
    ):
        path = os.path.join(
            f"{fileroot}/checkpoints/{getpass.getuser()}/{experiment_name}/{trial_name}",
        )
        if create:
            os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def get_model_save_root(
        experiment_name: str,
        trial_name: str,
        fileroot: str,
        name: str = "default",
        *,
        create: bool = True,
    ):
        path = os.path.join(
            Saver.get_save_root(experiment_name, trial_name, fileroot, create=create),
            name,
        )
        if create:
            os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def get_model_save_path(
        experiment_name: str,
        trial_name: str,
        fileroot: str,
        epoch: int,
        step: int,
        globalstep: int,
        name: str = "default",
        *,
        create: bool = True,
    ):
        path = os.path.join(
            Saver.get_model_save_root(
                experiment_name, trial_name, fileroot, name, create=create
            ),
            f"epoch{epoch}epochstep{step}globalstep{globalstep}",
        )
        if create:
            os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def get_recover_checkpoint_path(
        experiment_name: str,
        trial_name: str,
        fileroot: str,
        name: str = "default",
    ):
        path = os.path.join(
            Saver.get_model_save_root(experiment_name, trial_name, fileroot, name),
            "recover_checkpoint",
        )
        os.makedirs(path, exist_ok=True)
        return path

    def state_dict(self):
        return self.freq_ctl.state_dict()

    def load_state_dict(self, state_dict):
        self.freq_ctl.load_state_dict(state_dict)

    @property
    def is_async(self) -> bool:
        if self._async_mode in (AsyncMode.ASYNC, AsyncMode.AUTO):
            # True if any manager is configured for async saves.
            return any(mgr.is_async for mgr in self._managers.values())
        return False

    def _should_use_async(self, engine: TrainEngine | TrainController) -> bool:
        """Decide whether to use async save for this engine."""
        from areal.experimental.engine.archon_engine import ArchonEngine

        if self._async_mode == AsyncMode.ASYNC:
            if not isinstance(engine, ArchonEngine):
                logger.warning(
                    "Async checkpoint only supports ArchonEngine, "
                    "got %s; falling back to sync",
                    type(engine).__name__,
                )
                return False
            return True
        if self._async_mode == AsyncMode.AUTO:
            return isinstance(engine, ArchonEngine)
        return False

    def save(
        self,
        engine: TrainEngine | TrainController,
        epoch: int,
        step: int,
        global_step: int,
        name: str = "default",
        tokenizer: PreTrainedTokenizerFast | None = None,
        processor: AutoProcessor | None = None,
        base_model_path: str | None = None,
    ):
        if (
            self.config.freq_epochs is None
            and self.config.freq_steps is None
            and self.config.freq_secs is None
        ):
            return
        if not self._should_save(step, global_step):
            return
        # MCore workers must validate a trusted Qwen4 source before any mkdir.
        # Ray may set the override only in the actor workers' environment.
        engine_config = getattr(engine, "config", None)
        megatron = getattr(engine_config, "megatron", None)
        root_key = "AREAL_QWEN4_HF_WEIGHTS_ROOT"
        defer_mkdir = getattr(megatron, "bridge_type", None) == "mcore-bridge" and (
            root_key in os.environ
            or any(
                root_key in spec.env_vars
                or root_key in getattr(spec, "ray_runtime_env", {}).get("env_vars", {})
                for spec in getattr(engine_config, "scheduling_spec", ())
            )
        )
        path = Saver.get_model_save_path(
            self.config.experiment_name,
            self.config.trial_name,
            self.config.fileroot,
            epoch,
            step,
            global_step,
            name,
            create=not (defer_mkdir or _stage_archon_export(engine)),
        )

        if self._should_use_async(engine):
            self._async_save(engine, path, name, tokenizer, processor)
        else:
            if not base_model_path:
                # Megatron's HF exporter needs the source directory to retain
                # remote model code and patch critical config fields. Infer it
                # here so every periodic trainer save gets the same behavior.
                configured_model_path = getattr(engine_config, "path", None)
                if configured_model_path and os.path.isdir(configured_model_path):
                    base_model_path = os.fspath(configured_model_path)
                elif configured_model_path:
                    logger.warning(
                        "Cannot copy source HuggingFace assets for checkpoint save: "
                        "engine model path is not a local directory: %s",
                        configured_model_path,
                    )
            self.save_hf(engine, path, tokenizer, processor, base_model_path)

    @staticmethod
    def save_hf(
        engine: TrainEngine | TrainController,
        path: str,
        tokenizer: PreTrainedTokenizerFast | None,
        processor: AutoProcessor | None,
        base_model_path: str | None = None,
    ) -> None:
        """Synchronously export weights and preprocessing assets to a shared path."""
        # In single-controller mode only the trainer needs the live HF objects.
        # SPMD engines already handle rank-zero writes and synchronization locally.
        trainer_writes = is_single_controller()
        with _hf_export_path(engine, path) as export_path:
            meta = SaveLoadMeta(
                path=export_path,
                weight_format="hf",
                with_optim=False,
                tokenizer=None if trainer_writes else tokenizer,
                processor=None if trainer_writes else processor,
                base_model_path=base_model_path,
            )
            engine.save(meta)
            if trainer_writes:
                # Write last so exported defaults cannot overwrite runtime changes.
                if tokenizer is not None:
                    tokenizer.save_pretrained(export_path)
                if processor is not None:
                    processor.save_pretrained(export_path)

    def _should_save(self, step: int, global_step: int) -> bool:
        if self._last_freq_check is not None:
            last_global_step, should_save = self._last_freq_check
            if last_global_step == global_step:
                return should_save
        should_save = self.freq_ctl.check(
            epochs=int(step == self.ft_spec.steps_per_epoch - 1), steps=1
        )
        self._last_freq_check = (global_step, should_save)
        return should_save

    def _async_save(
        self,
        engine: TrainEngine | TrainController,
        path: str,
        name: str,
        tokenizer: PreTrainedTokenizerFast | None,
        processor: AutoProcessor | None,
    ):
        """Archon async save."""
        from areal.experimental.engine.archon_engine import ArchonEngine

        assert isinstance(engine, ArchonEngine)

        mgr = self._managers.get(name)
        if mgr is None:
            mgr = AsyncCheckpointManager(AsyncMode.ASYNC)
            self._managers[name] = mgr

        from areal.experimental.engine.archon_checkpoint import save_model_to_hf

        save_model_to_hf(engine, path, tokenizer, processor, async_mgr=mgr)

    def maybe_wait_for_staging(self):
        """Wait for all engines' staging to complete. Call before ppo_update."""
        for mgr in self._managers.values():
            mgr.maybe_wait_for_staging()

    def finalize(self):
        """Training end: wait for last upload + cleanup."""
        for mgr in self._managers.values():
            mgr.finalize()
        self._managers.clear()
