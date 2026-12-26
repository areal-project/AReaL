# SPDX-License-Identifier: Apache-2.0
"""Launch the standard Arena workflow with Qwen runtime options."""

import json
import os
import sys
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datasets import Dataset

    from examples.swe.utils import ArenaStreamConfig, SWEPPOConfig

    from areal.dataset.arena_stream import ArenaStreamDataset
    from areal.infra import RolloutController


def decorate_controller(controller):
    initialize = controller.initialize

    def initialize_model(**kwargs):
        server_args = dict(kwargs["server_args"])
        server_args.update(
            linear_attn_prefill_backend="flashinfer",
            linear_attn_decode_backend="flashinfer",
            ple_offload_embedding=True,
        )
        return initialize(**{**kwargs, "server_args": server_args})

    controller.initialize = initialize_model
    return decorate_proxy(controller)


def decorate_proxy(controller):
    start_proxy = controller.start_proxy

    def start():
        scheduler = controller.scheduler
        fork_workers = scheduler.fork_workers

        def fork(*args, **kwargs):
            if (
                kwargs.get("command")
                == "areal.experimental.openai.proxy.proxy_rollout_server"
            ):
                kwargs["command"] = "examples.swe.qwen38_flash_next.proxy"
            return fork_workers(*args, **kwargs)

        scheduler.fork_workers = fork
        try:
            return start_proxy()
        finally:
            scheduler.fork_workers = fork_workers

    controller.start_proxy = start
    return controller


def select_task_indices(data_ids, selected):
    """Select an explicit single-stream subset, preserving the requested order."""
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(x, str) or not x for x in selected)
    ):
        raise ValueError("Task selection must be a nonempty JSON list of data IDs")
    if len(set(selected)) != len(selected):
        raise ValueError("Task selection contains duplicate data IDs")
    if len(set(data_ids)) != len(data_ids):
        raise ValueError("Task selection requires unique data IDs in one stream")
    positions = {key: index for index, key in enumerate(data_ids)}
    if any(key not in positions for key in selected):
        raise ValueError(
            "Task selection contains IDs absent from the configured stream"
        )
    return [positions[key] for key in selected]


def select_evaluation_rows(rows: list[dict], selected: list[str]) -> list[dict]:
    """Pin explicit versions while retaining stream routing for the same env keys."""
    select_task_indices(selected, selected)

    def env_key(data_id: str) -> str:
        if not isinstance(data_id, str) or not data_id.startswith("env:"):
            raise ValueError(
                "Evaluation task IDs must be explicit env:key@version refs"
            )
        parts = data_id[4:].split("@")
        if len(parts) != 2 or not all(parts):
            raise ValueError(
                "Evaluation task IDs must be explicit env:key@version refs"
            )
        return parts[0]

    source = {}
    for row in rows:
        key = env_key(row["data_id"])
        if key in source:
            raise ValueError("Evaluation source must contain unique environment keys")
        source[key] = row
    selected_keys = [env_key(data_id) for data_id in selected]
    if len(set(selected_keys)) != len(selected_keys):
        raise ValueError("Evaluation selection must contain unique environment keys")
    if any(key not in source for key in selected_keys):
        raise ValueError(
            "Evaluation selection contains environments absent from stream"
        )
    return [
        {**source[key], "data_id": data_id}
        for key, data_id in zip(selected_keys, selected, strict=True)
    ]


def configure_training_rpc(scheduler):
    """Allow cold 256K steps without replaying a timed-out optimizer update."""
    original = scheduler.async_call_engine

    async def call_engine(worker_id, method, engine_name=None, *args, **kwargs):
        if method == "ppo_update":
            kwargs["http_timeout"] = 8 * 3600
            kwargs["max_retries"] = 1
        return await original(worker_id, method, engine_name, *args, **kwargs)

    scheduler.async_call_engine = call_engine
    return scheduler


def validate_required_recovery(recover_info: object | None) -> None:
    """Refuse fresh training when the launcher explicitly requires recovery."""
    if os.environ.get("QWEN_REQUIRE_RECOVER") == "1" and recover_info is None:
        raise RuntimeError(
            "QWEN_REQUIRE_RECOVER=1 but no checkpoint was loaded; "
            "refusing to start from step 0"
        )


def select_arena_dataset(dataset, selected: list[str]):
    """Use explicit Env versions for both training and evaluation selections."""
    from datasets import Dataset

    return Dataset.from_list(select_evaluation_rows(list(dataset), selected))


def validate_evaluation_only(config, dataset):
    """Reject settings that can train, recover weights, or omit evaluation tasks."""
    if config.total_train_steps != 0 or not config.evaluator.eval_before_train:
        raise ValueError("swe-eval requires zero training steps and eval_before_train")
    if config.recover.mode not in ("off", "disabled"):
        raise ValueError("swe-eval requires recovery to be disabled")
    if config.eval_gconfig.n_samples != 1:
        raise ValueError("swe-eval requires eval_gconfig.n_samples=1")
    valid = config.valid_dataset
    if valid is None or valid.shuffle or valid.drop_last:
        raise ValueError(
            "swe-eval requires an unshuffled validation set without drop_last"
        )
    if not len(dataset) or valid.batch_size != len(dataset):
        raise ValueError(
            "swe-eval validation batch size must equal the selected task count"
        )


def configure_evaluation_only(config, task_count):
    """Reuse the MM recipe for one complete, fixed-weight benchmark pass."""
    from areal.api.cli_args import ValidDatasetConfig

    if task_count < 1:
        raise ValueError("swe-eval requires a nonempty task selection")
    config.total_train_epochs = 1
    config.total_train_steps = 0
    config.recover.mode = "disabled"
    config.evaluator.eval_before_train = True
    config.gconfig.n_samples = config.eval_gconfig.n_samples = 1
    config.gconfig.reward_normalization = False
    config.gconfig.max_new_tokens = config.eval_gconfig.max_new_tokens = 32768
    config.rollout.max_concurrent_rollouts = 64
    config.rollout.queue_size = config.rollout.consumer_batch_size = task_count
    config.rollout.max_head_offpolicyness = 0
    config.actor.min_usable_group_size = 1
    config.actor.mb_spec.n_mbs = ((task_count + 7) // 8) * 8
    config.actor.mb_spec.n_mbs_divisor = 8
    config.actor.optimizer.lr = 0.0
    config.train_dataset.batch_size = task_count
    # Copy shared settings without converting nested dataclasses to dicts.
    # Validation owns the shuffle and drop_last defaults.
    shared = {
        field.name: getattr(config.train_dataset, field.name)
        for field in fields(ValidDatasetConfig)
        if field.init
        and field.name not in ("shuffle", "drop_last")
        and hasattr(config.train_dataset, field.name)
    }
    config.valid_dataset = ValidDatasetConfig(**deepcopy(shared))


def prepare_arena_training_dataset(
    dataset: "Dataset", streams: list["ArenaStreamConfig"], config: "SWEPPOConfig"
) -> "Dataset | ArenaStreamDataset":
    """Use native stream feedback and optionally equalize base source draws.

    Equal sampling changes the source schedule, not the source rows. Independent
    cursors still visit every row, and accepted batches remain completion-ordered.
    """
    from examples.swe.train_swe_rl import logger, wrap_arena_training_dataset

    from areal.dataset.arena_stream import ArenaStreamDataset

    dataset = wrap_arena_training_dataset(dataset, streams, config)
    if os.environ.get("QWEN_EQUAL_STREAM_SAMPLING") == "1":
        if not isinstance(dataset, ArenaStreamDataset):
            raise ValueError("Equal stream sampling requires multi-stream v1 training")
        batch_size = config.train_dataset.batch_size
        largest = max(len(indices) for indices in dataset.indices.values())
        draws_per_stream = ((largest + batch_size - 1) // batch_size) * batch_size
        dataset.streams = [
            stream
            for _ in range(draws_per_stream)
            for stream in sorted(dataset.indices)
        ]
        logger.info(
            "Equal Arena source dispatch: %d draws per stream, source rows=%s; "
            "native replacement feedback, completion-ordered batches",
            draws_per_stream,
            {name: len(indices) for name, indices in dataset.indices.items()},
        )
    return dataset


def main(
    profile,
    args,
    *,
    controller_decorator: Callable[["RolloutController"], "RolloutController"] = (
        decorate_controller
    ),
    on_streams_resolved: Callable[[list["ArenaStreamConfig"]], None] | None = None,
):
    if profile not in ("swe", "swe-eval"):
        raise ValueError("Expected swe or swe-eval")
    evaluation_only = profile == "swe-eval"
    from examples.swe.efficiency import efficiency_agent_kwargs
    from examples.swe.train_swe_rl import get_arena_mixture_dataset
    from examples.swe.utils import SWEPPOConfig

    from areal import PPOTrainer
    from areal.api.cli_args import load_expr_config
    from areal.engine.sglang_remote import RemoteSGLangEngine
    from areal.infra.scheduler.slurm import SlurmScheduler

    config, _ = load_expr_config(args, SWEPPOConfig)
    efficiency_kwargs = efficiency_agent_kwargs(config.actor)
    selection_file = os.environ.get("QWEN_ARENA_TASK_IDS_FILE")
    selected = json.loads(Path(selection_file).read_text()) if selection_file else None
    if evaluation_only:
        if selected is None:
            raise ValueError("swe-eval requires QWEN_ARENA_TASK_IDS_FILE")
        select_task_indices(selected, selected)
        configure_evaluation_only(config, len(selected))
    else:
        # Training pauses can outlast the harness default. Evaluation keeps its
        # stream/server defaults; explicit task env overrides win in both modes.
        config.econfig.arena_task_envs.setdefault(
            "DSH_LLM_REQUEST_TIMEOUT_SECONDS", "7200"
        )
    dataset, streams = get_arena_mixture_dataset(
        config.econfig, size_multiple=config.train_dataset.batch_size
    )
    if selection_file:
        if len(streams) != 1:
            raise ValueError("Task selection requires exactly one Arena stream")
        dataset = select_arena_dataset(dataset, selected)
        if len(dataset) < config.train_dataset.batch_size:
            raise ValueError("Task selection must contain at least one training batch")
    # RolloutController cycles the loader to fill batches across epoch boundaries.
    # Keep the original rows so a short final batch does not duplicate head tasks.
    config.econfig.arena_streams = streams
    config.econfig.arena_streams_file = ""
    config.econfig.arena_streams_yaml_b64 = ""
    if on_streams_resolved is not None:
        on_streams_resolved(streams)
    if evaluation_only:
        validate_evaluation_only(config, dataset)
    if not evaluation_only:
        dataset = prepare_arena_training_dataset(dataset, streams, config)
    generation = config.eval_gconfig if evaluation_only else config.gconfig
    workflow = "examples.swe.arena_agent.ArenaStreamAgentWorkflow"
    kwargs = dict(
        experiment_name=f"{config.experiment_name}-{config.trial_name}",
        econfig=asdict(config.econfig),
        gen_args=dict(
            temperature=generation.temperature,
            top_p=generation.top_p,
            top_k=generation.top_k,
            max_completion_tokens=generation.max_new_tokens,
        ),
        timeout=config.econfig.timeout,
        reject_terminal_task_failures=not evaluation_only,
        **efficiency_kwargs,
    )

    class RecipeTrainer(PPOTrainer):
        def _init_scheduler(self):
            return configure_training_rpc(
                SlurmScheduler(
                    exp_config=self.config,
                    container_mounts=os.environ["QWEN_MOUNTS"],
                    startup_timeout=86400,
                )
            )

    # This public controller hook supplies SGLang options missing from the config
    # schema. Restore the factory even if initialization or training fails.
    factory = RemoteSGLangEngine.as_controller
    factory_descriptor = vars(RemoteSGLangEngine)["as_controller"]
    RemoteSGLangEngine.as_controller = staticmethod(
        lambda *args, **kwargs: controller_decorator(factory(*args, **kwargs))
    )
    try:
        with RecipeTrainer(
            config,
            train_dataset=dataset,
            valid_dataset=dataset if evaluation_only else None,
        ) as trainer:
            if not evaluation_only:
                validate_required_recovery(trainer.recover_info)
            trainer.train(
                workflow=workflow,
                workflow_kwargs=kwargs,
                dynamic_filter_fn=config.should_accept_fn,
                dynamic_filter_kwargs=getattr(config, "should_accept_kwargs", {}),
                eval_workflow=workflow if evaluation_only else None,
                eval_workflow_kwargs=kwargs if evaluation_only else None,
            )
    finally:
        RemoteSGLangEngine.as_controller = factory_descriptor


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
