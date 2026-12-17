# SPDX-License-Identifier: Apache-2.0

"""Train an AReaL agent on Harbor tasks (CodeContests / Terminal-Bench 2 / SWE-bench)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datasets import Dataset
from omegaconf import MISSING

from areal.api.cli_args import PPOConfig, load_expr_config
from areal.experimental.env.harbor import is_terminus_agent


@dataclass
class HarborTrainConfig(PPOConfig):
    """Configure Harbor task discovery and trial execution for an RL training run."""

    workflow: str = "areal.experimental.env.harbor.HarborBackend"
    tasks_dir: str = MISSING
    task_limit: int | None = None
    eval_task_limit: int | None = None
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


def build_workflow_kwargs(config: HarborTrainConfig) -> dict[str, Any]:
    """Build ``HarborBackend`` constructor kwargs from *config*.

    Terminus-specific options (``max_turns``, ``temperature``,
    ``enable_summarize``, and ``llm_call_kwargs`` generation budget) are
    attached via ``terminus_kwargs`` only when ``config.agent_name`` is a
    Terminus harness so switching to ``codex`` or ``claude-code`` does not
    pass unsupported options to Harbor's ``AgentFactory``.
    """
    terminus_kwargs: dict[str, Any] = {}
    if is_terminus_agent(config.agent_name):
        llm_call_kwargs: dict[str, Any] = {
            "max_tokens": config.gconfig.max_new_tokens,
            "top_p": config.gconfig.top_p,
        }
        terminus_kwargs = {
            "max_turns": config.max_turns,
            "temperature": config.gconfig.temperature,
            "enable_summarize": False,
            "llm_call_kwargs": llm_call_kwargs,
        }

    return {
        "agent_name": config.agent_name,
        "model": config.harbor_model,
        "environment_type": config.environment_type,
        "trials_dir": config.trials_dir,
        "timeout_multiplier": config.timeout_multiplier,
        "override_timeout_sec": config.override_timeout_sec,
        "override_cpus": config.override_cpus,
        "override_memory_mb": config.override_memory_mb,
        "override_storage_mb": config.override_storage_mb,
        "delete_environment": config.delete_environment,
        "trial_config_path": config.trial_config_path,
        "terminus_kwargs": terminus_kwargs,
        "agent_kwargs": dict(config.agent_kwargs or {}),
        "environment_kwargs": dict(config.environment_kwargs or {}),
    }


def validate_train_dataset_size(
    train_rows: list[dict[str, Any]], config: HarborTrainConfig
) -> None:
    """Reject datasets too small to produce a single full training batch."""
    batch_size = int(config.train_dataset.batch_size)
    drop_last = bool(getattr(config.train_dataset, "drop_last", True))
    if drop_last and len(train_rows) < batch_size:
        raise ValueError(
            f"Discovered {len(train_rows)} Harbor task(s) from {config.tasks_dir!r}, "
            f"which is smaller than train_dataset.batch_size={batch_size} with "
            "drop_last=True and would produce zero training steps. Add more tasks, "
            "increase task_limit, or lower train_dataset.batch_size."
        )


def main(args: list[str]) -> None:
    config, _ = load_expr_config(args, HarborTrainConfig)
    if config.cluster.fileroot:
        os.makedirs(config.cluster.fileroot, exist_ok=True)
    if (
        config.cluster.name_resolve.type == "nfs"
        and config.cluster.name_resolve.nfs_record_root
    ):
        os.makedirs(config.cluster.name_resolve.nfs_record_root, exist_ok=True)

    from examples.harbor.dataset import load_harbor_tasks

    train_rows = load_harbor_tasks(config.tasks_dir, limit=config.task_limit)
    validate_train_dataset_size(train_rows, config)
    train_dataset = Dataset.from_list(train_rows)
    workflow_kwargs = build_workflow_kwargs(config)

    # Defer trainer import so `python3 examples/harbor/train.py --help` works
    # cleanly in a fresh process without pulling heavy trainer dependencies first.
    from areal.trainer import PPOTrainer

    with PPOTrainer(config, train_dataset=train_dataset, valid_dataset=None) as trainer:
        trainer.train(
            workflow=config.workflow,
            workflow_kwargs=workflow_kwargs,
        )


if __name__ == "__main__":
    # Ensure the repo root is importable when invoked as `python3 examples/harbor/train.py`
    # and route through the canonical module name so RPC workers deserialize HarborTrainConfig.
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from examples.harbor.train import main as canonical_main

    canonical_main(sys.argv[1:])
