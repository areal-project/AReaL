# SPDX-License-Identifier: Apache-2.0

"""Minimal GPU smoke script for EnvBackend + OpenAIProxyWorkflow.

NOT RUN LOCALLY. Execute on a GPU node after installing AReaL with CUDA extras.

Example command::

    uv run python examples/env_backend/minimal_smoke.py \
        --config examples/agent_workflow/config.yaml \
        experiment_name=env-api-smoke \
        trial_name=smoke-0 \
        scheduler.type=local \
        actor.path=Qwen/Qwen3-0.6B \
        rollout.backend=sglang:d1 \
        actor.backend=fsdp:d1 \
        total_train_epochs=1 \
        train_dataset.batch_size=2 \
        gconfig.n_samples=2
"""

from __future__ import annotations

import sys
from typing import Any

from datasets import Dataset

from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.api.env_api import EpisodeOutcome, ProxyEndpoint


class MinimalMathEnvBackend:
    """Minimal plain class satisfying EnvBackend Protocol without inheritance."""

    name = "minimal_math"

    def __init__(self, temperature: float = 0.7, max_tokens: int = 128) -> None:
        self.temperature = temperature
        self.max_tokens = max_tokens

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            base_url=proxy.base_url,
            api_key=proxy.api_key,
            http_client=proxy.http_client,
            max_retries=0,
        )
        resp = await client.chat.completions.create(
            model="default",
            messages=[{"role": "user", "content": task["prompt"]}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        content = (resp.choices[0].message.content or "").strip()
        if not content:
            return EpisodeOutcome(status="model_error", reason="empty_completion")
        correct = float(task["answer"] in content)
        return EpisodeOutcome(
            reward=correct,
            reason="solved" if correct >= 1.0 else "wrong_answer",
            metrics={"turns": 1.0, "solved": correct},
        )

    async def aclose(self) -> None:
        return None


def _build_smoke_dataset() -> Dataset:
    rows = [
        {
            "task_id": f"math-{idx}",
            "prompt": f"Compute {idx + 2} + {idx + 3}. Reply with the number only.",
            "answer": str((idx + 2) + (idx + 3)),
        }
        for idx in range(8)
    ]
    return Dataset.from_list(rows)


def main(args: list[str]) -> None:
    config, _ = load_expr_config(args, GRPOConfig)
    train_dataset = _build_smoke_dataset()

    with PPOTrainer(config, train_dataset=train_dataset) as trainer:
        trainer.train(
            workflow="examples.env_backend.minimal_smoke.MinimalMathEnvBackend",
        )


if __name__ == "__main__":
    main(sys.argv[1:])
