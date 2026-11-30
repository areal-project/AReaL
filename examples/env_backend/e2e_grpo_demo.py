# SPDX-License-Identifier: Apache-2.0

"""End-to-end GPU GRPO demo for EnvBackend + ENV_REGISTRY + OpenAIProxyWorkflow.

NOT RUN LOCALLY. Execute on a GPU node to exercise the full Phase 1 chain:
1. Register a plain multi-turn ``EnvBackend`` in ``ENV_REGISTRY``;
2. Run ``PPOTrainer`` with ``OpenAIProxyWorkflow`` handling ``EpisodeOutcome``
   (``ok`` and ``model_error``) and custom scalar metrics.

Example command::

    uv run python examples/env_backend/e2e_grpo_demo.py \
        --config examples/agent_workflow/config.yaml \
        experiment_name=env-api-e2e \
        trial_name=e2e-0 \
        scheduler.type=local \
        actor.path=Qwen/Qwen3-1.7B \
        rollout.backend=sglang:d1 \
        actor.backend=fsdp:d1 \
        train_dataset.batch_size=4 \
        gconfig.n_samples=4 \
        total_train_epochs=1
"""

from __future__ import annotations

import sys
from typing import Any

from datasets import Dataset

from areal import PPOTrainer
from areal.api.cli_args import GRPOConfig, load_expr_config
from areal.api.env_api import ENV_REGISTRY, EpisodeOutcome, ProxyEndpoint


class MultiTurnMathEnvBackend:
    """Multi-turn plain EnvBackend exercising ok and model_error outcomes."""

    name = "multi_turn_math"

    def __init__(
        self,
        *,
        max_turns: int = 2,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> None:
        self.max_turns = max_turns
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
        messages: list[dict[str, str]] = [{"role": "user", "content": task["prompt"]}]
        for turn in range(1, self.max_turns + 1):
            resp = await client.chat.completions.create(
                model="default",
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            reply = (resp.choices[0].message.content or "").strip()
            if task["answer"] in reply:
                return EpisodeOutcome(
                    reward=1.0,
                    reason="solved",
                    metrics={"turns": float(turn), "solved": 1.0},
                )
            messages.append({"role": "assistant", "content": reply})
            messages.append(
                {
                    "role": "user",
                    "content": "Double-check your arithmetic and reply with the exact integer.",
                }
            )

        return EpisodeOutcome(
            status="model_error",
            reason="max_turns",
            metrics={"turns": float(self.max_turns), "solved": 0.0},
            metadata={"env_truncated": True},
        )

    async def aclose(self) -> None:
        return None


ENV_REGISTRY.register(
    "multi_turn_math",
    "examples.env_backend.e2e_grpo_demo:MultiTurnMathEnvBackend",
    overwrite=True,
)


def _build_e2e_dataset() -> Dataset:
    rows: list[dict[str, Any]] = []
    for idx in range(16):
        rows.append(
            {
                "task_id": f"add-{idx}",
                "prompt": f"What is {idx + 10} + {idx + 5}? Give the final integer.",
                "answer": str((idx + 10) + (idx + 5)),
            }
        )
        rows.append(
            {
                "task_id": f"mul-{idx}",
                "prompt": f"What is {idx + 2} * 3? Give the final integer.",
                "answer": str((idx + 2) * 3),
            }
        )
    return Dataset.from_list(rows)


def main(args: list[str]) -> None:
    config, _ = load_expr_config(args, GRPOConfig)
    _ = ENV_REGISTRY.get("multi_turn_math")

    dataset = _build_e2e_dataset()
    with PPOTrainer(
        config,
        train_dataset=dataset,
        valid_dataset=dataset,
    ) as trainer:
        trainer.train(
            workflow="examples.env_backend.e2e_grpo_demo.MultiTurnMathEnvBackend",
        )


if __name__ == "__main__":
    main(sys.argv[1:])
