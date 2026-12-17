# SPDX-License-Identifier: Apache-2.0

"""Dataclass config for SWE-MM RL training via SWEAgentOpenSandboxBackend."""

from __future__ import annotations

from dataclasses import dataclass

from omegaconf import MISSING

from areal.api.cli_args import PPOConfig


@dataclass
class SWEMMTrainConfig(PPOConfig):
    """Configure SWE-MM JSONL dataset loading and OpenSandbox rollout execution."""

    workflow: str = (
        "examples.agent_service.evaluation.swe_mm_backend.SWEAgentOpenSandboxBackend"
    )
    dataset_path: str = MISSING
    sweagent_root: str | None = None
    trajectories_dir: str = (
        "${cluster.fileroot}/trajectories/${experiment_name}/${trial_name}"
    )
    opensandbox_domain: str | None = None
    opensandbox_protocol: str = "http"
    swemm_model: str = "default"
    max_steps: int = 40
    tool_execution_timeout: int = 50
    enable_web_browser: bool = False
    trust_env_for_swerex: bool = True
    min_alive_timeout: float = 10.0
    ready_timeout: float = 120.0
    sandbox_timeout: int = 3600
    verifier_timeout: int = 600
    sandbox_cpu: str = "2"
    sandbox_memory: str = "4Gi"
    max_output_tokens: int | None = 16384
    llm_timeout: float | None = 600.0
    llm_retries: int = 2
    min_dataset_items: int = 16
