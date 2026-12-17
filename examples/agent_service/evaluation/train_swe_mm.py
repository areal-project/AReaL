# SPDX-License-Identifier: Apache-2.0

"""Train an AReaL agent on SWE-bench Multimodal via SWEAgentOpenSandboxBackend."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset

from examples.agent_service.evaluation.swe_mm_config import SWEMMTrainConfig

from areal.api.cli_args import load_expr_config
from areal.utils import logging

logger = logging.getLogger("SWEMMTrain")


def load_swe_mm_dataset(dataset_path: str, *, min_items: int = 16) -> Dataset:
    """Load an offline SWE-MM JSONL manifest into a HuggingFace Dataset."""
    path = Path(dataset_path)
    if not path.is_file():
        raise FileNotFoundError(f"SWE-MM dataset JSONL not found: {dataset_path}")

    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "instance_id" not in row or "problem_statement" not in row:
                logger.warning(
                    "Skipping invalid SWE-MM row missing instance_id/problem_statement"
                )
                continue
            items.append(row)

    if not items:
        raise ValueError(f"No valid SWE-MM instances found in {dataset_path}")

    if len(items) < min_items:
        base = list(items)
        while len(items) < min_items:
            items.extend(base)

    # Materialize the union schema so optional columns present on later rows
    # are preserved across Arrow conversion.
    all_keys = sorted(set().union(*(row.keys() for row in items)))
    normalized = [{key: row.get(key) for key in all_keys} for row in items]
    dataset = Dataset.from_list(normalized)
    logger.info("Loaded %d SWE-MM task(s) from %s", len(dataset), dataset_path)
    return dataset


def build_workflow_kwargs(config: SWEMMTrainConfig) -> dict[str, Any]:
    """Build ``SWEAgentOpenSandboxBackend`` constructor kwargs from *config*."""
    return {
        "model": config.swemm_model,
        "sweagent_root": config.sweagent_root,
        "trajectories_dir": config.trajectories_dir,
        "opensandbox_domain": config.opensandbox_domain,
        "opensandbox_protocol": config.opensandbox_protocol,
        "max_steps": config.max_steps,
        "tool_execution_timeout": config.tool_execution_timeout,
        "enable_web_browser": config.enable_web_browser,
        "trust_env_for_swerex": config.trust_env_for_swerex,
        "min_alive_timeout": config.min_alive_timeout,
        "ready_timeout": config.ready_timeout,
        "sandbox_timeout": config.sandbox_timeout,
        "verifier_timeout": config.verifier_timeout,
        "sandbox_cpu": config.sandbox_cpu,
        "sandbox_memory": config.sandbox_memory,
        "max_output_tokens": config.max_output_tokens,
        "llm_timeout": config.llm_timeout,
        "llm_retries": config.llm_retries,
        "temperature": config.gconfig.temperature,
    }


def main(args: list[str]) -> None:
    config, _ = load_expr_config(args, SWEMMTrainConfig)
    if config.cluster.fileroot:
        os.makedirs(config.cluster.fileroot, exist_ok=True)
    if (
        config.cluster.name_resolve.type == "nfs"
        and config.cluster.name_resolve.nfs_record_root
    ):
        os.makedirs(config.cluster.name_resolve.nfs_record_root, exist_ok=True)

    min_items = max(int(config.min_dataset_items), int(config.train_dataset.batch_size))
    train_dataset = load_swe_mm_dataset(config.dataset_path, min_items=min_items)
    workflow_kwargs = build_workflow_kwargs(config)

    # Defer trainer import so `python -m ...train_swe_mm --help` stays lightweight.
    from areal.trainer import PPOTrainer

    with PPOTrainer(config, train_dataset=train_dataset, valid_dataset=None) as trainer:
        trainer.train(
            workflow=config.workflow,
            workflow_kwargs=workflow_kwargs,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
