# SPDX-License-Identifier: Apache-2.0

"""Train an AReaL agent on Harbor tasks (CodeContests / Terminal-Bench 2 / SWE-bench)."""

from __future__ import annotations

import math
import os
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datasets import Dataset

from areal.api.cli_args import PPOConfig, load_expr_config
from areal.dataset import get_custom_dataset
from areal.experimental.env.harbor import HarborBackend

TB1_BACKEND = "examples.harbor.tbench_backend.TerminalBenchBackend"


@dataclass
class HarborTrainConfig(PPOConfig):
    """Configure Harbor backend and trial execution for an RL training run."""

    workflow: str = "areal.experimental.env.harbor.HarborBackend"
    agent_name: str = "terminus-2"
    harbor_model: str = "openai/default"
    environment_type: str = "docker"
    trials_dir: str = "${cluster.fileroot}/harbor_trials"
    timeout_multiplier: float = 1.0
    override_timeout_sec: float | None = 600.0
    override_cpus: int | None = 1
    override_memory_mb: int | None = 2048
    override_storage_mb: int | None = None
    delete_environment: bool = True
    max_turns: int = 32
    trial_config_path: str | None = None
    agent_kwargs: dict[str, Any] = field(default_factory=dict)
    environment_kwargs: dict[str, Any] = field(default_factory=dict)

    reward_key: str = "reward"
    reward_weights: dict[str, float] = field(default_factory=dict)
    verifier_kwargs: dict[str, Any] = field(default_factory=dict)
    registry_cache_dir: str | None = None
    manifest: str | None = None
    require_tb1_split: bool = False
    filter_mixed_rewards: bool = False
    max_consecutive_rejections: int = 64
    max_consecutive_unusable_groups: int = 32
    max_collection_stall_seconds: float = 0
    trial_timeout_sec: float = 600

    def build_workflow_kwargs(
        self, *, evaluation: bool = False, run_key: str | None = None
    ) -> dict[str, Any]:
        """Keep evaluation generation, trial outputs and collection state separate."""
        gen = (self.eval_gconfig or self.gconfig) if evaluation else self.gconfig
        temperature = 0.0 if gen.greedy else gen.temperature
        agent_kwargs = dict(self.agent_kwargs or {})
        extra = {}
        if self.workflow == TB1_BACKEND:
            agent_kwargs.update(
                temperature=temperature,
                top_p=gen.top_p,
                max_tokens_per_turn=gen.max_new_tokens,
            )
            extra.update(
                verifier_kwargs=dict(self.verifier_kwargs),
                trial_timeout_sec=self.trial_timeout_sec,
                max_consecutive_unusable_groups=(
                    0 if evaluation else self.max_consecutive_unusable_groups
                ),
                run_key=run_key,
            )
        elif self.verifier_kwargs:
            raise ValueError("verifier_kwargs requires TerminalBenchBackend")
        if self.reward_weights or self.reward_key != "reward":
            extra.update(
                reward_weights=dict(self.reward_weights), reward_key=self.reward_key
            )
        terminus_kwargs: dict[str, Any] = {}
        if HarborBackend.is_terminus_agent(self.agent_name):
            terminus_kwargs = {
                "max_turns": self.max_turns,
                "temperature": temperature,
                "enable_summarize": False,
                "llm_call_kwargs": {
                    "max_tokens": gen.max_new_tokens,
                    "top_p": gen.top_p,
                },
            }

        return {
            "agent_name": self.agent_name,
            "model": self.harbor_model,
            "environment_type": self.environment_type,
            "trials_dir": os.path.join(self.trials_dir, "eval")
            if evaluation
            else self.trials_dir,
            "timeout_multiplier": self.timeout_multiplier,
            "override_timeout_sec": self.override_timeout_sec,
            "override_cpus": self.override_cpus,
            "override_memory_mb": self.override_memory_mb,
            "override_storage_mb": self.override_storage_mb,
            "delete_environment": self.delete_environment,
            "trial_config_path": self.trial_config_path,
            "terminus_kwargs": terminus_kwargs,
            "agent_kwargs": agent_kwargs,
            **extra,
            "environment_kwargs": dict(self.environment_kwargs or {}),
        }

    def validate_dataset_size(self, dataset_size: int) -> None:
        """Reject datasets too small to produce a single full training batch."""
        batch_size = int(self.train_dataset.batch_size)
        drop_last = bool(getattr(self.train_dataset, "drop_last", True))
        if drop_last and dataset_size < batch_size:
            raise ValueError(
                f"Discovered {dataset_size} Harbor task(s) from "
                f"{self.train_dataset.path!r}, which is smaller than "
                f"train_dataset.batch_size={batch_size} with drop_last=True and "
                "would produce zero training steps. Add more tasks, increase "
                "train_dataset.dataset_kwargs.limit, or lower train_dataset.batch_size."
            )


def prepare_datasets(config: HarborTrainConfig):
    """Use the upstream loader for plain training directories and routed sources."""
    source = config.train_dataset.path
    if not source and not config.train_dataset.sources:
        raise ValueError(
            "Set train_dataset.path, HARBOR_TASKS_DIR or train_dataset.sources"
        )
    if config.filter_mixed_rewards and config.gconfig.n_samples < 2:
        raise ValueError(
            "Mixed-reward filtering requires at least two samples per task"
        )
    if (
        not math.isfinite(config.max_collection_stall_seconds)
        or config.max_collection_stall_seconds < 0
        or config.max_consecutive_rejections < 0
    ):
        raise ValueError("Collection limits must be finite and nonnegative")
    extended = (
        config.require_tb1_split
        or config.manifest
        or config.valid_dataset is not None
        or (source is not None and "@" in source and not Path(source).exists())
    )
    if not extended:
        train = get_custom_dataset(
            split=config.train_dataset.split, dataset_config=config.train_dataset
        )
        if isinstance(train, Dataset):
            config.validate_dataset_size(len(train))
        return train, None

    if config.train_dataset.sources:
        raise ValueError(
            "train_dataset.sources cannot be combined with manifest, valid_dataset "
            "or require_tb1_split. Set train_dataset.path for these options."
        )

    from examples.harbor.tasks import load_tasks, validate_splits

    def load(dataset, manifest=None):
        if dataset.scheduling_spec is not None:
            raise ValueError(
                "Use scheduling_spec: null for registry, manifest or held-out tasks"
            )
        if not dataset.path:
            raise ValueError("Missing Harbor task source")
        return load_tasks(
            dataset.path,
            manifest=manifest,
            registry_cache_dir=config.registry_cache_dir,
            **dataset.dataset_kwargs,
        )

    train = load(config.train_dataset, config.manifest)
    valid = load(config.valid_dataset) if config.valid_dataset is not None else None
    config.validate_dataset_size(len(train))
    validate_splits(train, valid, require_tb1_split=config.require_tb1_split)
    if (
        valid is not None
        and config.valid_dataset.drop_last
        and len(valid) % config.valid_dataset.batch_size
    ):
        raise ValueError(
            "Evaluation would discard tasks. Use valid_dataset.drop_last=false"
        )
    return train, valid


def main(args: list[str]) -> None:
    config, _ = load_expr_config(args, HarborTrainConfig)
    if config.cluster.fileroot:
        os.makedirs(config.cluster.fileroot, exist_ok=True)
    if (
        config.cluster.name_resolve.type == "nfs"
        and config.cluster.name_resolve.nfs_record_root
    ):
        os.makedirs(config.cluster.name_resolve.nfs_record_root, exist_ok=True)

    from examples.harbor.collection import watch_collection

    train_dataset, valid_dataset = prepare_datasets(config)
    run_key = secrets.token_hex(12)
    options = {}
    if valid_dataset is not None:
        options.update(
            eval_workflow=config.workflow,
            eval_workflow_kwargs=config.build_workflow_kwargs(evaluation=True),
        )
    if config.filter_mixed_rewards:
        options.update(
            dynamic_filter_fn="examples.harbor.collection.filter_mixed_reward_group",
            dynamic_filter_kwargs={
                "run_key": run_key,
                "max_consecutive_rejections": config.max_consecutive_rejections,
            },
        )
    workflow_kwargs = config.build_workflow_kwargs(run_key=run_key)

    # Defer distributed imports until task and collection checks have passed.
    from areal.trainer import PPOTrainer

    with PPOTrainer(
        config, train_dataset=train_dataset, valid_dataset=valid_dataset
    ) as trainer:
        if not isinstance(train_dataset, Dataset) and hasattr(train_dataset, "__len__"):
            config.validate_dataset_size(len(train_dataset))
        with watch_collection(trainer, config.max_collection_stall_seconds):
            trainer.train(
                workflow=config.workflow, workflow_kwargs=workflow_kwargs, **options
            )


if __name__ == "__main__":
    # Ensure the repo root is importable when invoked as `python3 examples/harbor/train.py`
    # and route through the canonical module name so RPC workers deserialize HarborTrainConfig.
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from examples.harbor.train import main as canonical_main

    canonical_main(sys.argv[1:])
