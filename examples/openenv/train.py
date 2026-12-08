# SPDX-License-Identifier: Apache-2.0

"""Train an AReaL agent against a running OpenEnv server."""

import os
import sys
from dataclasses import dataclass

from datasets import Dataset
from omegaconf import MISSING

from areal import PPOTrainer
from areal.api.cli_args import PPOConfig, load_expr_config


@dataclass
class OpenEnvTrainConfig(PPOConfig):
    """Configure the agent, task dataset, and rollout settings for an OpenEnv run."""

    workflow: str = MISSING
    task_kind: str = "gridworld"
    num_tasks: int = 64
    max_turns: int = 10
    reward_mode: str = "dense"
    missing_reward_policy: str = "reject"
    truncation_policy: str = "retain_terminal"


def build_openenv_dataset(task_kind: str, num_tasks: int) -> Dataset:
    if task_kind == "echo":
        role = "user"
        prompts = [f"Reply with a short greeting #{i}." for i in range(num_tasks)]
    elif task_kind == "gridworld":
        role = "system"
        prompt = (
            "You are navigating a 5x5 grid from (0,0) to (4,4). "
            "DOWN increases x by 1; RIGHT increases y by 1. "
            "Reply with exactly one direction word: UP, DOWN, LEFT, or RIGHT."
        )
        prompts = [prompt] * num_tasks
    else:
        raise ValueError(f"Unknown OpenEnv task kind: {task_kind!r}")

    return Dataset.from_list(
        [{"messages": [{"role": role, "content": prompt}]} for prompt in prompts]
    )


def main(args: list[str]) -> None:
    config, _ = load_expr_config(args, OpenEnvTrainConfig)
    if config.cluster.fileroot:
        os.makedirs(config.cluster.fileroot, exist_ok=True)
    if (
        config.cluster.name_resolve.type == "nfs"
        and config.cluster.name_resolve.nfs_record_root
    ):
        os.makedirs(config.cluster.name_resolve.nfs_record_root, exist_ok=True)
    dataset = build_openenv_dataset(config.task_kind, config.num_tasks)
    with PPOTrainer(config, train_dataset=dataset, valid_dataset=None) as trainer:
        trainer.train(
            workflow=config.workflow,
            workflow_kwargs=dict(
                max_turns=config.max_turns,
                reward_mode=config.reward_mode,
                missing_reward_policy=config.missing_reward_policy,
                truncation_policy=config.truncation_policy,
                temperature=config.gconfig.temperature,
                top_p=config.gconfig.top_p,
                max_tokens=config.gconfig.max_tokens,
                max_completion_tokens=config.gconfig.max_new_tokens,
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1:])
