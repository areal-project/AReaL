"""Training script for SWE-bench agent RL with AReaL proxy mode."""

import json
import sys
import warnings
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from datasets import Dataset

from examples.swe.arena_client import (
    ArenaAPIError,
    ArenaOpenAPIClient,
    infer_llm_protocol_from_harness,
    resolve_llm_protocol,
)
from examples.swe.arena_config import (
    build_weighted_arena_rows,
    load_arena_stream_configs,
)
from examples.swe.arena_dataset_snapshot import load_arena_dataset_snapshot
from examples.swe.arena_reward_mapping import (
    load_harness_mapping,
    prepare_reward_mapping,
)
from examples.swe.efficiency import efficiency_agent_kwargs
from examples.swe.utils import ArenaRewardRefConfig, ArenaStreamConfig, SWEPPOConfig

from areal.api.cli_args import load_expr_config
from areal.dataset.arena_stream import ArenaStreamDataset
from areal.utils import logging
from areal.utils.environ import is_single_controller

logger = logging.getLogger("SWETrain")


def get_swe_dataset(
    dataset_path: str,
    split: str = "train",
    min_items: int = 64,
) -> Dataset:
    """Create a HuggingFace Dataset from a SWE-bench JSONL file.

    Each line in the JSONL file should be a SWE-bench instance with at minimum:
    - instance_id: The SWE-bench instance ID (e.g., "django__django-10097")
    - problem_statement: The GitHub issue description
    - eval_script: Shell script to evaluate the agent's fix

    Args:
        dataset_path: Path to the SWE-bench JSONL file.
        split: Informational split label (not used for filtering).
        min_items: Minimum dataset size; items are duplicated if fewer exist.

    Returns:
        HuggingFace Dataset of SWE-bench instances.
    """
    path = Path(dataset_path)
    if not path.exists():
        raise FileNotFoundError(f"SWE-bench dataset not found: {dataset_path}")

    dataset_items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "instance_id" not in item:
                logger.warning(f"Skipping item missing 'instance_id': {line[:100]}")
                continue
            if "problem_statement" not in item:
                logger.warning(
                    "Skipping item missing 'problem_statement': "
                    f"{item.get('instance_id')}"
                )
                continue
            dataset_items.append(item)

    if not dataset_items:
        raise ValueError(f"No valid items found in dataset: {dataset_path}")

    # Duplicate dataset if fewer than min_items for efficient batching
    if len(dataset_items) < min_items:
        original_items = dataset_items.copy()
        while len(dataset_items) < min_items:
            dataset_items.extend(original_items)

    # ``Dataset.from_list`` infers its columns from the first record only, so
    # fields that appear exclusively in later heterogeneous records would be
    # silently dropped. Materialize the union schema before Arrow conversion to
    # preserve every field across records with different shapes.
    all_keys = sorted(set().union(*(item.keys() for item in dataset_items)))
    dataset_items = [{key: item.get(key) for key in all_keys} for item in dataset_items]

    dataset = Dataset.from_list(dataset_items)
    logger.info(
        f"Created SWE dataset with {len(dataset)} items "
        f"from {dataset_path} (split={split})"
    )
    return dataset


def group_filter(x: dict[str, Any]):
    """Filter out groups where all rollouts already solved the task."""
    return x["rewards"].mean() <= 0.95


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
            validation_workers=8,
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


class _ArenaMixtureClient(ArenaOpenAPIClient):
    """Reuse identical startup reads across logical variants of one Stream."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._streams = {}
        self._rows = {}
        self._published = {}

    def resolve_stream(self, stream_id="", *, client=None):
        if stream_id not in self._streams:
            self._streams[stream_id] = super().resolve_stream(stream_id, client=client)
        return deepcopy(self._streams[stream_id])

    def get_all_dataset_rows(
        self, stream_id, llm_protocol="chat_completions", *, client=None
    ):
        key = (stream_id, llm_protocol)
        if key not in self._rows:
            self._rows[key] = super().get_all_dataset_rows(
                stream_id, llm_protocol, client=client
            )
        return [row.copy() for row in self._rows[key]]

    def get_published_version(self, kind, key, version, *, client=None):
        ref = (kind, key, version)
        if ref not in self._published:
            self._published[ref] = super().get_published_version(
                kind, key, version, client=client
            )
        return deepcopy(self._published[ref])


def get_arena_mixture_dataset(
    econfig,
    *,
    size_multiple: int = 1,
) -> tuple[Dataset, list[ArenaStreamConfig]]:
    """Load and deterministically mix prompt rows from configured Arena Streams."""
    client = _ArenaMixtureClient(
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


def _install_aweagent_deps_on_ray_nodes(aweagent_root: str):
    """Install AReaL-SWEAgent dependencies on all Ray GPU nodes.

    Each node runs in a separate container with its own venv,
    so we must ensure packages like ``aenv`` are installed everywhere.
    """
    if not aweagent_root:
        aweagent_root = str(
            Path(__file__).resolve().parents[2].parent / "AReaL-SWEAgent"
        )
    try:
        import ray

        if not ray.is_initialized():
            return

        @ray.remote(num_gpus=0)
        def _install():
            import os
            import socket
            import subprocess

            ip = socket.gethostbyname(socket.gethostname())
            req_path = os.path.join(aweagent_root, "requirements.txt")
            result = subprocess.run(
                ["uv", "pip", "install", "-r", req_path],
                capture_output=True,
                text=True,
                timeout=120,
            )
            return (
                ip,
                result.returncode,
                result.stderr[-200:] if result.stderr else "",
            )

        nodes = [
            n
            for n in ray.nodes()
            if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0
        ]
        refs = []
        for node in nodes:
            node_ip = node["NodeManagerAddress"]
            refs.append(_install.options(resources={f"node:{node_ip}": 0.01}).remote())

        results = ray.get(refs, timeout=180)
        for ip, rc, err in results:
            if rc != 0:
                logger.warning(f"Failed to install AReaL-SWEAgent deps on {ip}: {err}")
            else:
                logger.info(f"AReaL-SWEAgent deps installed on {ip}")
    except Exception as e:
        logger.warning(f"Could not install AReaL-SWEAgent deps on Ray nodes: {e}")


def _resolve_aweagent_root(econfig) -> str:
    return (
        getattr(econfig, "agent_root", "")
        or getattr(econfig, "aweagent_root", "")
        or getattr(econfig, "swe_agent_root", "")
    )


def wrap_arena_training_dataset(
    dataset: Dataset, streams: list[ArenaStreamConfig], config: SWEPPOConfig
) -> Dataset | ArenaStreamDataset:
    """Enable source replacement feedback for supported Arena training paths."""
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

    config, _ = load_expr_config(args, SWEPPOConfig)
    econfig = config.econfig
    efficiency_kwargs = efficiency_agent_kwargs(config.actor)

    # When using Ray scheduler, ensure SWEAgent deps are on all nodes
    if config.scheduler.type == "ray" and econfig.dataset_source == "jsonl":
        import ray

        ray.init(address="auto", ignore_reinit_error=True)
        _install_aweagent_deps_on_ray_nodes(_resolve_aweagent_root(econfig))

    if econfig.dataset_source == "arena":
        train_dataset, resolved_streams = get_arena_mixture_dataset(
            econfig, size_multiple=config.train_dataset.batch_size
        )
        valid_dataset = train_dataset
        train_dataset = wrap_arena_training_dataset(
            train_dataset, resolved_streams, config
        )
        econfig.arena_streams = resolved_streams
        econfig.arena_streams_yaml_b64 = ""
        econfig.arena_streams_file = ""
        workflow = "examples.swe.arena_agent.ArenaStreamAgentWorkflow"
    elif econfig.dataset_source == "jsonl":
        # Resolve dataset paths from config
        train_path = config.train_dataset.path
        valid_path = config.valid_dataset.path

        def resolve_path(p: str) -> str:
            if Path(p).is_absolute() or Path(p).exists():
                return p
            if econfig.dataset_path:
                candidate = Path(econfig.dataset_path) / p
                if candidate.exists():
                    return str(candidate)
            return p

        train_dataset = get_swe_dataset(
            dataset_path=resolve_path(train_path),
            split="train",
        )
        valid_dataset = get_swe_dataset(
            dataset_path=resolve_path(valid_path),
            split="test",
        )

        workflow = "examples.swe.agent.SWEAgentWorkflow"
    else:
        raise ValueError(
            f"Unsupported econfig.dataset_source: {econfig.dataset_source!r}"
        )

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
    )
    if econfig.dataset_source == "arena":
        workflow_kwargs["experiment_name"] = (
            f"{config.experiment_name}-{config.trial_name}"
        )
        workflow_kwargs.update(efficiency_kwargs)

    # Eval workflow with lower temperature for deterministic evaluation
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
