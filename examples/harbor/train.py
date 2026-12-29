# SPDX-License-Identifier: Apache-2.0

"""Train an AReaL agent on Harbor tasks (CodeContests / Terminal-Bench 2 / SWE-bench)."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datasets import Dataset

from areal.api.cli_args import PPOConfig, load_expr_config
from areal.dataset import get_custom_dataset
from areal.experimental.env.harbor import HarborBackend


@dataclass
class HarborTrainConfig(PPOConfig):
    """Configure Harbor backend and trial execution for an RL training run."""

    workflow: str = "areal.experimental.env.harbor.HarborBackend"
    agent_name: str | None = "terminus-2"
    agent_import_path: str | None = None
    harbor_model: str = "openai/default"
    environment_type: str | None = "docker"
    environment_import_path: str | None = None
    proxy_bridge_import_path: str | None = None
    proxy_bridge_kwargs: dict[str, Any] = field(default_factory=dict)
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
    agent_env: dict[str, str] = field(default_factory=dict)
    environment_kwargs: dict[str, Any] = field(default_factory=dict)
    environment_env: dict[str, str] = field(default_factory=dict)
    reward_key: str = "reward"
    reward_weights: dict[str, float] = field(default_factory=dict)
    inject_proxy_env: bool = True
    inject_extra_allowed_hosts: bool = True

    def build_workflow_kwargs(self) -> dict[str, Any]:
        """Build ``HarborBackend`` constructor kwargs from this config."""
        terminus_kwargs: dict[str, Any] = {}
        if self.agent_import_path is None and HarborBackend.is_terminus_agent(
            self.agent_name
        ):
            terminus_kwargs = {
                "max_turns": self.max_turns,
                "temperature": self.gconfig.temperature,
                "enable_summarize": False,
                "llm_call_kwargs": {
                    "max_tokens": self.gconfig.max_new_tokens,
                    "top_p": self.gconfig.top_p,
                },
            }

        kwargs: dict[str, Any] = {
            "agent_name": self.agent_name,
            "agent_import_path": self.agent_import_path,
            "model": self.harbor_model,
            "environment_type": self.environment_type,
            "environment_import_path": self.environment_import_path,
            "proxy_bridge_import_path": self.proxy_bridge_import_path,
            "proxy_bridge_kwargs": dict(self.proxy_bridge_kwargs or {}),
            "trials_dir": self.trials_dir,
            "timeout_multiplier": self.timeout_multiplier,
            "override_timeout_sec": self.override_timeout_sec,
            "override_cpus": self.override_cpus,
            "override_memory_mb": self.override_memory_mb,
            "override_storage_mb": self.override_storage_mb,
            "delete_environment": self.delete_environment,
            "trial_config_path": self.trial_config_path,
            "terminus_kwargs": terminus_kwargs,
            "agent_kwargs": dict(self.agent_kwargs or {}),
            "agent_env": dict(self.agent_env or {}),
            "environment_kwargs": dict(self.environment_kwargs or {}),
            "environment_env": dict(self.environment_env or {}),
            "inject_proxy_env": self.inject_proxy_env,
            "inject_extra_allowed_hosts": self.inject_extra_allowed_hosts,
        }
        if self.reward_key != "reward":
            kwargs["reward_key"] = self.reward_key
        if self.reward_weights:
            kwargs["reward_weights"] = dict(self.reward_weights)
        return kwargs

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


def main(args: list[str]) -> None:
    config, _ = load_expr_config(args, HarborTrainConfig)
    if config.cluster.fileroot:
        os.makedirs(config.cluster.fileroot, exist_ok=True)
    if (
        config.cluster.name_resolve.type == "nfs"
        and config.cluster.name_resolve.nfs_record_root
    ):
        os.makedirs(config.cluster.name_resolve.nfs_record_root, exist_ok=True)

    train_dataset = get_custom_dataset(
        split=config.train_dataset.split,
        dataset_config=config.train_dataset,
    )
    validated_locally = isinstance(train_dataset, Dataset)
    if validated_locally:
        config.validate_dataset_size(len(train_dataset))

    # Defer trainer import so `python3 examples/harbor/train.py --help` works
    # cleanly in a fresh process without pulling heavy trainer dependencies first.
    from areal.trainer import PPOTrainer

    with PPOTrainer(config, train_dataset=train_dataset, valid_dataset=None) as trainer:
        if not validated_locally and hasattr(train_dataset, "__len__"):
            config.validate_dataset_size(len(train_dataset))
        trainer.train(
            workflow=config.workflow,
            workflow_kwargs=config.build_workflow_kwargs(),
        )


if __name__ == "__main__":
    # Ensure the repo root is importable when invoked as `python3 examples/harbor/train.py`
    # and route through the canonical module name so RPC workers deserialize HarborTrainConfig.
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from examples.harbor.train import main as canonical_main

    canonical_main(sys.argv[1:])
