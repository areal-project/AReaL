# SPDX-License-Identifier: Apache-2.0
"""Train the host-side CAMEL agent on Terminal-Bench 1.0 with Harbor."""

from __future__ import annotations

import math
import os
import secrets
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from examples.harbor.train import HarborTrainConfig
from examples.terminal_bench.harbor.collection import watch_collection
from examples.terminal_bench.harbor.tasks import load_tasks, validate_splits

from areal.api.cli_args import load_expr_config

_BACKEND = "examples.terminal_bench.harbor.tbench_backend.TerminalBenchBackend"


@dataclass
class TerminalBenchTrainConfig(HarborTrainConfig):
    """Configure TB1 grading, held-out evaluation and mixed-reward collection."""

    workflow: str = _BACKEND
    agent_name: str = "camel-harbor-agent"
    reward_key: str = "all_passed"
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
        kwargs = super().build_workflow_kwargs()
        gen = (self.eval_gconfig or self.gconfig) if evaluation else self.gconfig
        kwargs["agent_kwargs"].update(
            temperature=0.0 if gen.greedy else gen.temperature,
            top_p=gen.top_p,
            max_tokens_per_turn=gen.max_new_tokens,
        )
        if evaluation:
            kwargs["trials_dir"] = os.path.join(self.trials_dir, "eval")
        kwargs.update(
            verifier_kwargs=dict(self.verifier_kwargs),
            trial_timeout_sec=self.trial_timeout_sec,
            max_consecutive_unusable_groups=(
                0 if evaluation else self.max_consecutive_unusable_groups
            ),
            run_key=run_key,
        )
        return kwargs


def prepare_datasets(config: TerminalBenchTrainConfig):
    """Load local or registry tasks and verify the split before starting workers."""
    if config.workflow != _BACKEND:
        raise ValueError("Use examples/harbor/train.py for the native Harbor workflow")
    if config.filter_mixed_rewards and config.gconfig.n_samples < 2:
        raise ValueError(
            "Mixed-reward filtering requires at least two samples per task"
        )
    if (
        not math.isfinite(config.max_collection_stall_seconds)
        or config.max_collection_stall_seconds < 0
        or config.max_consecutive_rejections < 0
        or config.max_consecutive_unusable_groups < 0
    ):
        raise ValueError("Collection limits must be finite and nonnegative")

    def load(dataset, manifest=None):
        if dataset.scheduling_spec is not None:
            raise ValueError("Use scheduling_spec: null for Terminal-Bench tasks")
        if not dataset.path:
            raise ValueError(
                "Terminal-Bench requires an explicit task path or registry ID"
            )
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
    config, _ = load_expr_config(args, TerminalBenchTrainConfig)
    train, valid = prepare_datasets(config)
    if config.cluster.fileroot:
        os.makedirs(config.cluster.fileroot, exist_ok=True)
    resolver = config.cluster.name_resolve
    if resolver.type == "nfs" and resolver.nfs_record_root:
        os.makedirs(resolver.nfs_record_root, exist_ok=True)

    run_key = secrets.token_hex(12)
    options = {}
    if valid is not None:
        options.update(
            eval_workflow=config.workflow,
            eval_workflow_kwargs=config.build_workflow_kwargs(evaluation=True),
        )
    if config.filter_mixed_rewards:
        options.update(
            dynamic_filter_fn="examples.terminal_bench.harbor.collection.filter_mixed_reward_group",
            dynamic_filter_kwargs={
                "run_key": run_key,
                "max_consecutive_rejections": config.max_consecutive_rejections,
            },
        )

    from areal.trainer import PPOTrainer

    with PPOTrainer(config, train_dataset=train, valid_dataset=valid) as trainer:
        with watch_collection(trainer, config.max_collection_stall_seconds):
            trainer.train(
                workflow=config.workflow,
                workflow_kwargs=config.build_workflow_kwargs(run_key=run_key),
                **options,
            )


if __name__ == "__main__":
    # RPC workers need the canonical import path of the config dataclass.
    from examples.terminal_bench.harbor.train import main as canonical_main

    canonical_main(sys.argv[1:])
