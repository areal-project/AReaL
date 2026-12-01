# SPDX-License-Identifier: Apache-2.0
"""Training entrypoint for Arena Stream RL workflows.

TODO(agent): Adapt ArenaStreamAgentWorkflow and ArenaStreamDataset to AReaL's
upcoming standard environment protocol once finalized on ``main``.
"""

import sys
import warnings
from collections import Counter
from dataclasses import asdict, replace
from typing import Any

from datasets import Dataset

from examples.arena.arena_client import (
    ArenaAPIError,
    ArenaOpenAPIClient,
    infer_llm_protocol_from_harness,
    resolve_llm_protocol,
)
from examples.arena.arena_config import (
    build_weighted_arena_rows,
    load_arena_stream_configs,
)
from examples.arena.arena_dataset_snapshot import load_arena_dataset_snapshot
from examples.arena.arena_reward_mapping import (
    load_harness_mapping,
    prepare_reward_mapping,
)
from examples.arena.arena_stream import ArenaStreamDataset
from examples.arena.utils import ArenaPPOConfig, ArenaRewardRefConfig, ArenaStreamConfig

from areal.api.cli_args import load_expr_config
from areal.utils import logging
from areal.utils.environ import is_single_controller

logger = logging.getLogger("ArenaTrain")


def _stream_reward_ref(stream: dict[str, Any]) -> ArenaRewardRefConfig:
    value = stream.get("default_reward_ref")
    if value is None:
        return ArenaRewardRefConfig()
    if not isinstance(value, dict):
        raise ArenaAPIError("Arena Stream default_reward_ref must be an object")
    key = value.get("key")
    version = value.get("version")
    if (
        not isinstance(key, str)
        or not key
        or not isinstance(version, str)
        or not version
    ):
        raise ArenaAPIError(
            "Arena Stream default_reward_ref requires non-empty key and version"
        )
    return ArenaRewardRefConfig(key=key, version=version)


def _resolve_arena_stream(
    client: ArenaOpenAPIClient,
    configured: ArenaStreamConfig,
) -> tuple[ArenaStreamConfig, list[dict[str, str]]]:
    stream = client.resolve_stream(configured.stream_id)
    resolved_stream_id = stream.get("stream_id")
    if not isinstance(resolved_stream_id, str) or not resolved_stream_id:
        raise ArenaAPIError("The selected Arena Stream is missing a valid stream_id")
    actual_reward_ref = _stream_reward_ref(stream)
    expected_reward_ref = configured.expected_reward_ref
    if expected_reward_ref.key and expected_reward_ref != actual_reward_ref:
        raise ArenaAPIError(
            f"Arena Stream {configured.name!r} reward_ref drifted: expected "
            f"{expected_reward_ref.key}@{expected_reward_ref.version}, got "
            f"{actual_reward_ref.key}@{actual_reward_ref.version}"
        )

    if configured.llm_protocol:
        llm_protocol = resolve_llm_protocol(stream, configured.llm_protocol)
    elif configured.harness:
        llm_protocol = infer_llm_protocol_from_harness(configured.harness)
    else:
        llm_protocol = resolve_llm_protocol(stream)

    resolved = replace(
        configured,
        stream_id=resolved_stream_id,
        llm_protocol=llm_protocol,
        expected_reward_ref=(
            ArenaRewardRefConfig()
            if configured.reward_mapping_file
            else actual_reward_ref
        ),
    )
    rows = (
        load_arena_dataset_snapshot(
            client,
            configured.dataset_snapshot_file,
            resolved_stream_id,
            llm_protocol,
        )
        if configured.dataset_snapshot_file
        else client.get_all_dataset_rows(resolved_stream_id, llm_protocol)
    )
    mapping = (
        prepare_reward_mapping(
            client,
            resolved_stream_id,
            rows,
            configured.reward_mapping_file,
            stream=stream,
        )
        if configured.reward_mapping_file
        else {}
    )
    harnesses = (
        load_harness_mapping(configured.reward_mapping_file, resolved_stream_id)
        if configured.reward_mapping_file
        else {}
    )
    for row in rows:
        if harnesses:
            row["harness"] = configured.harness_override or harnesses[row["data_id"]]
            row["llm_protocol"] = (
                llm_protocol
                if configured.harness_override
                else infer_llm_protocol_from_harness(row["harness"])
            )
        reward_ref = mapping[row["data_id"]] if mapping else actual_reward_ref
        row.update(
            {
                "arena_stream_name": resolved.name,
                "reward_ref_key": reward_ref.key,
                "reward_ref_version": reward_ref.version,
            }
        )
    return resolved, rows


def get_arena_mixture_dataset(
    econfig,
    *,
    size_multiple: int = 1,
) -> tuple[Dataset, list[ArenaStreamConfig]]:
    """Load and deterministically mix prompt rows from configured Arena Streams."""
    client = ArenaOpenAPIClient(
        base_url=econfig.arena_base_url,
        timeout=econfig.arena_request_timeout,
        request_retries=econfig.arena_request_retries,
    )
    configured_streams = load_arena_stream_configs(econfig)
    resolved_streams: list[ArenaStreamConfig] = []
    rows_by_stream: dict[str, list[dict[str, str]]] = {}
    for configured in configured_streams:
        resolved, rows = _resolve_arena_stream(client, configured)
        resolved_streams.append(resolved)
        rows_by_stream[resolved.name] = rows

    rows = build_weighted_arena_rows(
        rows_by_stream,
        resolved_streams,
        epoch_size=int(getattr(econfig, "arena_mixture_epoch_size", 0)),
        size_multiple=size_multiple,
    )
    dataset = Dataset.from_list(rows)
    counts = Counter(row["arena_stream_name"] for row in rows)
    logger.info(
        "Created Arena mixture with %d prompt rows: %s",
        len(dataset),
        dict(sorted(counts.items())),
    )
    if size_multiple > 1 and len(dataset) % size_multiple:
        logger.warning(
            "Arena raw union has %d rows, not divisible by training batch size %d; "
            "the caller must pad or accept a final batch of %d rows",
            len(dataset),
            size_multiple,
            len(dataset) % size_multiple,
        )
    return dataset, resolved_streams


def get_arena_dataset(econfig) -> tuple[Dataset, str]:
    """Load one Arena Stream while retaining the original public return type."""
    dataset, resolved_streams = get_arena_mixture_dataset(econfig)
    if len(resolved_streams) != 1:
        raise ValueError(
            "get_arena_dataset supports one Stream; use "
            "get_arena_mixture_dataset for a multi-Stream configuration"
        )
    return dataset, resolved_streams[0].stream_id


def wrap_arena_training_dataset(
    dataset: Dataset, streams: list[ArenaStreamConfig], config: ArenaPPOConfig
) -> Dataset | ArenaStreamDataset:
    """Wrap Arena training dataset (TODO(agent): adapt to new sampling protocol)."""
    if len(streams) > 1 and config.rollout._version == "v1" and is_single_controller():
        return ArenaStreamDataset(dataset, stream_key="arena_stream_name")
    if len(streams) > 1:
        logger.warning(
            "Per-stream rejection compensation requires the v1 single-controller "
            "rollout path; using the ordinary mixture dataloader."
        )
    return dataset


def main(args):
    from areal import PPOTrainer

    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic")

    config, _ = load_expr_config(args, ArenaPPOConfig)
    econfig = config.econfig

    train_dataset, resolved_streams = get_arena_mixture_dataset(
        econfig, size_multiple=config.train_dataset.batch_size
    )
    valid_dataset = train_dataset
    train_dataset = wrap_arena_training_dataset(train_dataset, resolved_streams, config)
    econfig.arena_streams = resolved_streams
    econfig.arena_streams_yaml_b64 = ""
    econfig.arena_streams_file = ""
    workflow = "examples.arena.arena_agent.ArenaStreamAgentWorkflow"

    econfig_dict = asdict(econfig)
    workflow_kwargs = dict(
        econfig=econfig_dict,
        gen_args=dict(
            temperature=config.gconfig.temperature,
            top_p=config.gconfig.top_p,
            top_k=config.gconfig.top_k,
            max_completion_tokens=config.gconfig.max_new_tokens,
        ),
        timeout=econfig.timeout,
        experiment_name=f"{config.experiment_name}-{config.trial_name}",
    )

    eval_workflow_kwargs = workflow_kwargs.copy()
    eval_workflow_kwargs["gen_args"] = dict(
        temperature=0.0,
        max_completion_tokens=config.gconfig.max_new_tokens,
    )

    with PPOTrainer(
        config,
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
    ) as trainer:
        trainer.train(
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            eval_workflow=None,
            eval_workflow_kwargs=eval_workflow_kwargs,
            dynamic_filter_fn=getattr(config, "should_accept_fn", None),
            dynamic_filter_kwargs=getattr(config, "should_accept_kwargs", {}),
        )


if __name__ == "__main__":
    main(sys.argv[1:])
