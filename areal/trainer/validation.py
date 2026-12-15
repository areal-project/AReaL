# SPDX-License-Identifier: Apache-2.0

"""Prepare evaluation prompts and sampling arguments and count logical rollouts."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

import torch
import torch.distributed as dist

from areal.api import WorkflowLike
from areal.api.cli_args import GenerationHyperparameters, ValidationSuiteConfig
from areal.infra.rpc.rtensor import RTensor, clear_fetch_buffer
from areal.utils.data import RolloutGroup


def suite_input(suite: ValidationSuiteConfig, item: dict[str, Any]) -> dict[str, Any]:
    """Expose selected columns to evaluation workflows without mutating the dataset."""
    if suite.input_key is None and suite.label_key is None:
        return item
    data = item.copy()
    if suite.input_key is not None:
        prompt = item[suite.input_key]
        data.pop("messages_chat", None)  # MathAgent prefers it over messages.
        data["messages"] = (
            [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        )
    if suite.label_key is not None:
        data["answer"] = item[suite.label_key]
    return data


def suite_workflow_kwargs(
    name: str,
    suite: ValidationSuiteConfig,
    workflow: WorkflowLike,
    defaults: dict[str, Any] | None,
) -> dict[str, Any]:
    """Apply suite sampling overrides without changing the shared evaluation workflow."""
    kwargs = dict(defaults or {}) if suite.workflow is None else {}
    sampling = {
        key: value
        for key in ("temperature", "top_p", "top_k", "max_new_tokens", "stop")
        if (value := getattr(suite, key)) is not None
    }
    if not sampling:
        return kwargs
    if not isinstance(workflow, (str, type)):
        raise ValueError(
            f"Validation suite {name!r} requires a workflow class or import path "
            "to override sampling settings"
        )

    # Native workflows consume a generation config. OpenAI agents forward
    # completion arguments and put backend-specific parameters in extra_body.
    if isinstance(gconfig := kwargs.get("gconfig"), GenerationHyperparameters):
        if suite.temperature is not None:
            sampling["greedy"] = suite.temperature == 0
        kwargs["gconfig"] = gconfig.new(**sampling)
        return kwargs

    kwargs.update(sampling)
    if suite.max_new_tokens is not None:
        kwargs.pop("max_tokens", None)
        kwargs["max_completion_tokens"] = kwargs.pop("max_new_tokens")
    if suite.top_k is not None:
        kwargs["extra_body"] = {
            **(kwargs.get("extra_body") or {}),
            "top_k": kwargs.pop("top_k"),
        }
    return kwargs


@dataclass
class ValidationTotals:
    k: int
    log_passrate: bool
    prompts: int = 0
    samples: int = 0
    reward_sum: float = 0.0
    passed: int = 0
    incomplete: int = 0

    def add(self, results: list[dict[str, Any] | None]) -> None:
        self.prompts += len(results)
        # Only tensor workflows without interaction scores need row rewards.
        rows = [
            result.get("rewards") if result and "eval_scores" not in result else None
            for result in results
        ]
        try:
            local_rows = RTensor.localize(rows)
            for result, rewards in zip(results, local_rows, strict=True):
                scores = [
                    score
                    for score in self._scores(result, rewards)
                    if score is not None and math.isfinite(score)
                ]
                self.incomplete += int(len(scores) != self.k)
                self.samples += len(scores)
                self.reward_sum += sum(scores)
                if self.log_passrate:
                    self.passed += int(1.0 in scores)
        finally:
            clear_fetch_buffer(r.shard.shard_id for r in rows if isinstance(r, RTensor))

    @staticmethod
    def _scores(
        result: dict[str, Any] | None, rewards: torch.Tensor | None
    ) -> Sequence[float | None]:
        if not result:
            return ()
        if "eval_scores" in result:
            return result["eval_scores"]
        group: RolloutGroup | None = result.get("rollout_group")
        if group is None:
            return ()
        if rewards is None:
            return group.rewards
        group = group.validate_rows(len(rewards))
        # A logical multi-turn answer can occupy several training rows.
        row_scores = rewards.detach().cpu().tolist()
        ends = accumulate(group.row_counts)
        return [
            ref if ref is not None else row_scores[end - 1]
            for ref, end in zip(group.rewards, ends, strict=True)
        ]

    def metrics(
        self, *, reduce_group: dist.ProcessGroup | None = None
    ) -> dict[str, float]:
        values = torch.tensor(
            [self.prompts, self.samples, self.reward_sum, self.passed, self.incomplete],
            dtype=torch.float64,
            device="cpu",
        )
        if reduce_group is not None:
            dist.all_reduce(values, group=reduce_group)
        prompts, samples, reward, passed, incomplete = values.tolist()
        metrics = {
            "prompt_count": prompts,
            "sample_count": samples,
            "incomplete_prompt_count": incomplete,
        }
        if samples:
            metrics["mean_reward"] = reward / samples
        if self.log_passrate and prompts and not incomplete:
            metrics[f"pass@{self.k}"] = passed / prompts
        return metrics
