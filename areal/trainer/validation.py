# SPDX-License-Identifier: Apache-2.0

"""Prepare evaluation prompts and sampling arguments and count logical rollouts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from areal.api import WorkflowLike
from areal.api.cli_args import (
    GenerationHyperparameters,
    InferenceEngineConfig,
    RLValidDatasetConfig,
    TrainDatasetConfig,
    ValidationSuiteConfig,
    ValidDatasetConfig,
)
from areal.dataset.mopd import is_remote_dataset
from areal.infra.rpc.rtensor import RTensor
from areal.utils.data import RolloutGroup

if TYPE_CHECKING:
    from datasets import Dataset
    from torchdata.stateful_dataloader import StatefulDataLoader


@dataclass
class EvaluationSuite:
    """All inputs to one evaluation loop. Single-dataset evaluation has no name."""

    name: str | None
    loader: StatefulDataLoader
    n_samples: int
    config: ValidationSuiteConfig | None = None
    workflow: WorkflowLike | None = None
    kwargs: dict[str, Any] | None = None


def validation_datasets(
    config: ValidDatasetConfig | None,
    supplied: Dataset | Mapping[str, Dataset] | None,
) -> list[tuple[str | None, ValidDatasetConfig, Dataset | None]]:
    """Match datasets to their configs. Only named suites allow automatic loading."""
    if not isinstance(config, RLValidDatasetConfig) or not config.suites:
        if isinstance(supplied, Mapping):
            raise ValueError("A dataset mapping requires valid_dataset.suites")
        return [] if config is None or supplied is None else [(None, config, supplied)]

    if supplied is None:
        supplied = {}
    if not isinstance(supplied, Mapping):
        raise ValueError("valid_dataset.suites requires a mapping of names to datasets")
    unknown = supplied.keys() - config.suites.keys()
    if unknown:
        raise ValueError(f"Unknown validation suite names: {sorted(unknown)}")
    for name, suite in config.suites.items():
        if name in supplied:
            if supplied[name] is None:
                raise ValueError(f"Expected a dataset for validation suite {name!r}")
        elif not suite.sources and not (suite.path and suite.type):
            raise ValueError(
                f"Validation suite {name!r} needs a supplied dataset, path and type, or sources"
            )
    return [(name, suite, supplied.get(name)) for name, suite in config.suites.items()]


def validate_shared_data_service(
    datasets: list[tuple[str | None, ValidDatasetConfig, Dataset | None]],
    remote_train: TrainDatasetConfig | None,
) -> None:
    """Check worker and gateway settings before starting the shared data service."""
    shared: TrainDatasetConfig | ValidDatasetConfig | None = remote_train
    owner = "train_dataset"
    for name, suite, dataset in datasets:
        if name is None:
            continue  # Preserve single-dataset registration behavior.
        if dataset is not None:
            if not is_remote_dataset(dataset):
                continue
            if suite.scheduling_spec is None:
                raise ValueError(
                    f"Remote validation suite {name!r} needs a scheduling_spec"
                )
        elif suite.scheduling_spec is None:
            continue
        if shared is None:
            shared = suite
            owner = f"validation suite {name!r}"
            continue
        conflicts = [
            key
            for key in (
                "scheduling_spec",
                "num_dataset_workers",
                "num_workers",
                "setup_timeout",
            )
            if getattr(suite, key) != getattr(shared, key)
        ]
        if conflicts:
            raise ValueError(
                f"Validation suite {name!r} shares the data service with {owner}. "
                f"Use matching values for {', '.join(conflicts)} or set "
                "scheduling_spec=null for local loading."
            )


def suite_input(
    suite: ValidationSuiteConfig | None, item: dict[str, Any]
) -> dict[str, Any]:
    """Expose selected columns to evaluation workflows without mutating the dataset."""
    if suite is None or (suite.input_key is None and suite.label_key is None):
        return item
    data = item.copy()
    if suite.input_key is not None:
        if "messages_chat" in item:
            # Agents prefer messages_chat, and it may carry multimodal content,
            # so replacing only messages would be ignored or drop the images.
            raise ValueError(
                f"input_key={suite.input_key!r} cannot replace a dataset prompt that "
                "also provides 'messages_chat'. Build the prompt in the dataset "
                "or use a custom workflow."
            )
        prompt = item[suite.input_key]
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

    # Native workflows consume a generation config. Proxy agents translate
    # completion arguments to the conventions of their client.
    if isinstance(gconfig := kwargs.get("gconfig"), GenerationHyperparameters):
        if suite.temperature is not None:
            sampling["greedy"] = suite.temperature == 0
        kwargs["gconfig"] = gconfig.new(**sampling)
        return kwargs

    return kwargs | sampling


def validate_suite_sampling(
    name: str,
    workflow: WorkflowLike,
    kwargs: dict[str, Any],
    *,
    samples: int,
    rollout: InferenceEngineConfig,
    needs_proxy: bool,
) -> None:
    """Check the parameters actually used by the workflow at evaluation time."""
    if isinstance(workflow, (str, type)):
        gconfig = kwargs.get("gconfig")
    else:
        # The executor reuses instances and ignores constructor arguments.
        gconfig = getattr(workflow, "gconfig", None)
        kwargs = getattr(workflow, "kwargs", None) or {}

    if rollout.deterministic_sampling and samples > 1:
        if getattr(gconfig, "seed", None) is not None or (
            needs_proxy and kwargs.get("seed") is not None
        ):
            raise ValueError(
                f"Validation suite {name!r} cannot share a seed across deterministic samples. "
                "Set seed to null or n_samples to 1."
            )
    if (
        needs_proxy
        and rollout.agent is not None
        and rollout.agent.chat_template_type == "concat"
        and kwargs.get("stop", kwargs.get("stop_sequences"))
    ):
        raise ValueError(
            f"Validation suite {name!r} cannot use stop strings with "
            "rollout.agent.chat_template_type='concat'."
        )


def evaluation_scores(
    results: list[dict[str, Any] | None],
) -> list[Sequence[float | None]]:
    """Fetch native rewards together while the collection loop owns the batches."""
    rows = RTensor.localize(
        [
            result.get("rewards") if result and "eval_scores" not in result else None
            for result in results
        ]
    )
    return [
        _prompt_scores(result, rewards)
        for result, rewards in zip(results, rows, strict=True)
    ]


def _prompt_scores(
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
    # One multi-turn answer can occupy multiple training rows.
    row_scores = rewards.detach().cpu().tolist()
    return [
        ref if ref is not None else row_scores[end - 1]
        for ref, end in zip(group.rewards, accumulate(group.row_counts), strict=True)
    ]


@dataclass
class ValidationTotals:
    k: int
    log_passrate: bool
    prompts: int = 0
    samples: int = 0
    reward_sum: float = 0.0
    passed: int = 0
    incomplete: int = 0

    def add(self, prompts: Sequence[Sequence[float | None]]) -> None:
        """Count each prompt once, keeping missing scores distinct from zero."""
        for prompt in prompts:
            scores = [s for s in prompt if s is not None and math.isfinite(s)]
            self.prompts += 1
            self.incomplete += int(len(scores) != self.k)
            self.samples += len(scores)
            self.reward_sum += sum(scores)
            if self.log_passrate:
                self.passed += int(1.0 in scores)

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
