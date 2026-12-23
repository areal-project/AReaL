# SPDX-License-Identifier: Apache-2.0
"""Train Qwen4 on a fixed pair of Arena 3D streams."""

import sys
from dataclasses import asdict
from pathlib import Path


def prepare_training(config):
    """Keep the original pinned dataset and final-response acceptance policy."""
    from examples.swe.train_swe_rl import (
        get_arena_mixture_dataset,
        wrap_arena_training_dataset,
    )

    from areal.dataset.arena_stream import ArenaStreamDataset

    econfig = config.econfig
    streams = econfig.arena_streams
    if (
        econfig.dataset_source != "arena"
        or len(streams) != 2
        or len({s.stream_id for s in streams if s.stream_id}) != 2
    ):
        raise ValueError("Two different pinned Arena streams are required")
    for stream in streams:
        for path in (stream.dataset_snapshot_file, stream.reward_mapping_file):
            if not path or not Path(path).is_file():
                raise FileNotFoundError("Missing pinned 3D snapshot or reward mapping")
    dataset, streams = get_arena_mixture_dataset(
        econfig, size_multiple=config.train_dataset.batch_size
    )
    dataset = wrap_arena_training_dataset(dataset, streams, config)
    if not isinstance(dataset, ArenaStreamDataset):
        raise ValueError("3D source replacement requires v1 single-controller rollout")
    econfig.arena_streams = streams
    workflow_config = asdict(econfig)
    workflow_config["arena_response_validation_policy"] = "final_response"
    generation = config.gconfig
    return dataset, dict(
        experiment_name=f"{config.experiment_name}-{config.trial_name}",
        econfig=workflow_config,
        gen_args=dict(
            temperature=generation.temperature,
            top_p=generation.top_p,
            top_k=generation.top_k,
            max_completion_tokens=generation.max_new_tokens,
        ),
        timeout=econfig.timeout,
        reject_terminal_task_failures=True,
    )


def main(args: list[str]) -> None:
    from examples.swe.utils import SWEPPOConfig

    from areal import PPOTrainer
    from areal.api.cli_args import load_expr_config

    config, _ = load_expr_config(args, SWEPPOConfig)
    dataset, kwargs = prepare_training(config)
    with PPOTrainer(config, train_dataset=dataset, valid_dataset=None) as trainer:
        trainer.train(
            workflow="examples.swe.arena_agent.ArenaStreamAgentWorkflow",
            workflow_kwargs=kwargs,
            dynamic_filter_fn=config.should_accept_fn,
            dynamic_filter_kwargs=config.should_accept_kwargs,
            eval_workflow=None,
            eval_workflow_kwargs=None,
        )


if __name__ == "__main__":
    main(sys.argv[1:])
