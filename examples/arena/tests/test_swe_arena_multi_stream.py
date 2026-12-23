"""Unit tests for Arena multi-Stream terminal-reward routing."""

import asyncio
import base64
import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

from examples.arena.arena_agent import ArenaStreamAgentWorkflow
from examples.arena.arena_client import (
    ArenaAPIError,
    ArenaOpenAPIClient,
    ArenaTaskFailedError,
    ArenaTaskResult,
)
from examples.arena.arena_config import (
    build_weighted_arena_rows,
    load_arena_stream_configs,
    parse_arena_stream_config,
)
from examples.arena.arena_preflight import _arena_json, _recent_health, validate_streams
from examples.arena.train_arena_rl import get_arena_dataset, get_arena_mixture_dataset
from examples.arena.utils import ArenaRewardRefConfig, ArenaStreamConfig

from areal.utils import stats_tracker

REPO_ROOT = Path(__file__).resolve().parents[3]
MULTI_STREAM_CONFIG = REPO_ROOT / "examples/arena/arena_multi_stream.yaml"


@pytest.mark.parametrize("source", ["file", "base64", "inline"])
def test_load_arena_stream_configs_preserves_reward_specs(tmp_path, source):
    """All input transports retain per-stream settings and common task envs."""
    entries = [
        {
            "name": "astra",
            "stream_id": "stream-astra",
            "sampling_weight": 3,
            "harness": "claude-code@1.0.0",
            "expected_reward_ref": {
                "key": "astrocode-bench-reward",
                "version": "1.0.14",
            },
            "reward_threshold": 0.98,
            "reward_transform_fn": "examples.arena.reward_transforms.astra_partial_reward",
            "dataset_snapshot_file": " /snapshots/astra.json ",
        },
        {
            "name": "tbench",
            "stream_id": "stream-tbench",
            "sampling_weight": 1,
            "harness": "codex@2.0.0",
            "expected_reward_ref": {"key": "tb2-reward", "version": "4.0.0"},
        },
    ]
    payload = yaml.safe_dump({"streams": entries})
    config = {"arena_task_envs": {"COMMON": "1"}}
    if source == "file":
        path = tmp_path / "streams.yaml"
        path.write_text(payload, encoding="utf-8")
        config["arena_streams_file"] = str(path)
    elif source == "base64":
        config["arena_streams_yaml_b64"] = base64.b64encode(payload.encode()).decode()
    else:
        config["arena_streams"] = entries

    streams = load_arena_stream_configs(config)

    assert [stream.name for stream in streams] == ["astra", "tbench"]
    assert streams[0].sampling_weight == 3.0
    assert streams[0].expected_reward_ref == ArenaRewardRefConfig(
        key="astrocode-bench-reward", version="1.0.14"
    )
    assert streams[0].task_envs == {"COMMON": "1"}
    assert streams[1].reward_transform_fn == ""
    assert streams[0].dataset_snapshot_file == "/snapshots/astra.json"
    assert streams[1].dataset_snapshot_file == ""


@pytest.mark.parametrize("source", ["file", "base64"])
@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ("streams: []", "non-empty"),
        ("streams: wrong", "non-empty"),
        ("unexpected: []", "unknown top-level fields"),
    ],
)
def test_load_arena_stream_configs_rejects_invalid_yaml(
    tmp_path, source, payload, error
):
    """Both YAML transports reject malformed stream containers."""
    if source == "file":
        path = tmp_path / "streams.yaml"
        path.write_text(payload, encoding="utf-8")
        config = {"arena_streams_file": str(path)}
    else:
        config = {"arena_streams_yaml_b64": base64.b64encode(payload.encode()).decode()}

    with pytest.raises(ValueError, match=error):
        load_arena_stream_configs(config)


def test_arena_stream_profile_preserves_raw_rewards(monkeypatch):
    """Streams without a transform should retain their raw Arena rewards."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    streams = yaml.safe_load(MULTI_STREAM_CONFIG.read_text())["econfig"][
        "arena_streams"
    ]
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_streams": streams,
        }
    )
    data = {
        "arena_stream_name": "first",
        "stream_id": "your-first-stream",
    }

    transformed = [
        workflow._transform_reward(raw_reward, data) for raw_reward in (0.2, 0.75, 0.98)
    ]

    assert transformed == pytest.approx([0.2, 0.75, 0.98])


def test_load_arena_stream_configs_rejects_invalid_base64():
    """Corrupted launcher transport must fail instead of becoming legacy config."""
    with pytest.raises(ValueError, match="not valid base64 UTF-8"):
        load_arena_stream_configs({"arena_streams_yaml_b64": "not-base64%%%"})


def test_preflight_openapi_maps_read_only_operations(monkeypatch):
    """Multi-Stream preflight should not require an external Arena CLI."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    real_client = httpx.Client
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.headers["Authorization"] == "Bearer test-token"
        return httpx.Response(200, json={"path": request.url.path})

    def client_factory(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr("examples.arena.arena_preflight.httpx.Client", client_factory)

    _arena_json(
        "https://arena.example",
        ["stream", "get", "stream/a"],
        retries=0,
    )
    _arena_json(
        "https://arena.example",
        ["harness", "version-get", "claude/code", "1.2.4"],
        retries=0,
    )
    _arena_json(
        "https://arena.example",
        ["stream", "dataset", "stream/a", "--limit", "1"],
        retries=0,
    )
    _arena_json(
        "https://arena.example",
        [
            "stream",
            "tasks",
            "stream/a",
            "--limit",
            "100",
            "--offset",
            "23",
        ],
        retries=0,
    )

    assert [
        (request.method, request.url.raw_path.decode().split("?", 1)[0])
        for request in requests
    ] == [
        ("GET", "/openapi/v1/streams/stream%2Fa"),
        ("GET", "/openapi/v1/harnesses/claude%2Fcode/versions/1.2.4"),
        ("POST", "/openapi/v1/streams/stream%2Fa/dataset"),
        ("GET", "/openapi/v1/streams/stream%2Fa/tasks"),
    ]
    assert dict(requests[-1].url.params) == {"limit": "100", "offset": "23"}


def test_preflight_retries_known_transient_403(monkeypatch):
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    monkeypatch.setattr(
        "examples.arena.arena_preflight.time.sleep", lambda _delay: None
    )
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                403,
                text="spanner-http-ant-group-watch-all transient rejection",
            )
        return httpx.Response(200, json={"data": {"status": "PUBLISHED"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        payload = _arena_json(
            "https://arena.example",
            ["harness", "version-get", "claude", "1"],
            retries=1,
            client=client,
        )

    assert payload == {"data": {"status": "PUBLISHED"}}
    assert attempts == 2


def test_parse_arena_stream_config_rejects_metric_unsafe_name():
    """Stream names must be safe to embed in metric keys and dump metadata."""
    with pytest.raises(ValueError, match="may only contain"):
        parse_arena_stream_config({"name": "bad/name", "stream_id": "stream-a"})


def test_load_arena_stream_configs_allows_duplicate_ids_for_logical_harnesses():
    """One real Stream can have separate logical Harness metric namespaces."""
    streams = load_arena_stream_configs(
        {
            "arena_streams": [
                {"name": "a", "stream_id": "stream-a"},
                {"name": "b", "stream_id": "stream-a"},
            ]
        }
    )
    assert [stream.name for stream in streams] == ["a", "b"]
    assert [stream.stream_id for stream in streams] == ["stream-a", "stream-a"]


def test_build_weighted_arena_rows_uses_attempted_group_weights():
    """An explicit subset should realize weights without repeating rows."""
    streams = [
        ArenaStreamConfig(name="astra", stream_id="a", sampling_weight=3.0),
        ArenaStreamConfig(name="tbench", stream_id="b", sampling_weight=1.0),
    ]
    rows = build_weighted_arena_rows(
        {
            "astra": [
                {"arena_stream_name": "astra", "data_id": f"a-{index}"}
                for index in range(9)
            ],
            "tbench": [
                {"arena_stream_name": "tbench", "data_id": f"b-{index}"}
                for index in range(9)
            ],
        },
        streams,
        epoch_size=12,
    )

    assert Counter(row["arena_stream_name"] for row in rows) == {
        "astra": 9,
        "tbench": 3,
    }
    assert len({row["data_id"] for row in rows}) == 12
    assert [row["arena_stream_name"] for row in rows[:4]] == [
        "astra",
        "astra",
        "astra",
        "tbench",
    ]


@pytest.mark.parametrize(
    ("counts", "weights", "size_multiple", "prefix"),
    [
        ([4, 1], [1.0, 1.0], 1, ["a", "b"]),
        ([56, 441, 20], [1.0, 1.0, 1.0], 4, ["a", "b", "c", "a"]),
        ([2, 3], [2.0, 1.0], 1, ["a", "a", "b"]),
    ],
    ids=["unequal-datasets", "unrounded-batch", "weighted"],
)
def test_build_weighted_arena_rows_full_union_keeps_each_row_once(
    counts, weights, size_multiple, prefix
):
    """Weights control order; the default epoch never repeats or pads source rows."""
    names = list("abc"[: len(counts)])
    streams = [
        ArenaStreamConfig(name=name, stream_id=name, sampling_weight=weight)
        for name, weight in zip(names, weights)
    ]
    rows_by_stream = {
        name: [
            {"arena_stream_name": name, "data_id": f"{name}-{index}"}
            for index in range(count)
        ]
        for name, count in zip(names, counts)
    }

    rows = build_weighted_arena_rows(
        rows_by_stream, streams, size_multiple=size_multiple
    )

    assert Counter(
        (row["arena_stream_name"], row["data_id"]) for row in rows
    ) == Counter(
        (row["arena_stream_name"], row["data_id"])
        for source in rows_by_stream.values()
        for row in source
    )
    assert [row["arena_stream_name"] for row in rows[: len(prefix)]] == prefix


def test_build_weighted_arena_rows_rejects_oversized_static_epoch():
    """An explicit static epoch may not repeat source rows."""
    streams = [
        ArenaStreamConfig(name="large", stream_id="a", sampling_weight=1.0),
        ArenaStreamConfig(name="small", stream_id="b", sampling_weight=1.0),
    ]
    with pytest.raises(ValueError, match="cannot exceed the 5 unique source rows"):
        build_weighted_arena_rows(
            {
                "large": [
                    {"arena_stream_name": "large", "data_id": f"a-{index}"}
                    for index in range(4)
                ],
                "small": [{"arena_stream_name": "small", "data_id": "b-0"}],
            },
            streams,
            epoch_size=6,
        )


def test_build_weighted_arena_rows_common_weight_scale_is_invariant():
    """Only relative Stream weights should affect the virtual mixture."""
    rows_by_stream = {
        "a": [{"arena_stream_name": "a", "data_id": "a-0"}],
        "b": [
            {"arena_stream_name": "b", "data_id": "b-0"},
            {"arena_stream_name": "b", "data_id": "b-1"},
        ],
    }

    baseline = build_weighted_arena_rows(
        rows_by_stream,
        [
            ArenaStreamConfig(name="a", stream_id="a", sampling_weight=0.5),
            ArenaStreamConfig(name="b", stream_id="b", sampling_weight=1.0),
        ],
    )
    scaled = build_weighted_arena_rows(
        rows_by_stream,
        [
            ArenaStreamConfig(name="a", stream_id="a", sampling_weight=1.0),
            ArenaStreamConfig(name="b", stream_id="b", sampling_weight=2.0),
        ],
    )

    assert scaled == baseline


def test_build_weighted_arena_rows_rejects_mass_overflow():
    """Finite per-Stream weights must not produce an infinite aggregate mass."""
    with pytest.raises(ValueError, match="overflowed the mixture mass"):
        build_weighted_arena_rows(
            {
                "a": [{"arena_stream_name": "a", "data_id": "a-0"}],
                "b": [{"arena_stream_name": "b", "data_id": "b-0"}],
            },
            [
                ArenaStreamConfig(name="a", stream_id="a", sampling_weight=1e308),
                ArenaStreamConfig(name="b", stream_id="b", sampling_weight=1e308),
            ],
        )


def test_get_arena_mixture_dataset_resolves_and_mixes_streams(monkeypatch):
    """Dataset rows should carry Stream and reward-ref provenance."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    configured = [
        ArenaStreamConfig(
            name="astra",
            stream_id="stream-a",
            sampling_weight=2.0,
            harness="claude-code@1.0.0",
            expected_reward_ref=ArenaRewardRefConfig("reward-a", "1.0.0"),
        ),
        ArenaStreamConfig(
            name="tbench",
            stream_id="stream-b",
            sampling_weight=1.0,
            harness="codex@2.0.0",
            expected_reward_ref=ArenaRewardRefConfig("reward-b", "2.0.0"),
        ),
    ]

    def resolve_stream(_self, stream_id, **_kwargs):
        suffix = stream_id[-1]
        return {
            "stream_id": stream_id,
            "default_reward_ref": {
                "key": f"reward-{suffix}",
                "version": "1.0.0" if suffix == "a" else "2.0.0",
            },
        }

    def dataset_rows(_self, stream_id, llm_protocol, **_kwargs):
        return [
            {
                "stream_id": stream_id,
                "data_id": f"{stream_id}-{index}",
                "llm_protocol": llm_protocol,
                "arena_task_type": "swe",
            }
            for index in range(6)
        ]

    monkeypatch.setattr(ArenaOpenAPIClient, "resolve_stream", resolve_stream)
    monkeypatch.setattr(ArenaOpenAPIClient, "get_all_dataset_rows", dataset_rows)
    econfig = SimpleNamespace(
        arena_base_url="https://arena.example",
        arena_request_timeout=1.0,
        arena_request_retries=0,
        arena_streams=configured,
        arena_streams_file="",
        arena_mixture_epoch_size=9,
    )

    dataset, resolved = get_arena_mixture_dataset(econfig)

    assert Counter(dataset["arena_stream_name"]) == {"astra": 6, "tbench": 3}
    assert set(dataset["reward_ref_key"]) == {"reward-a", "reward-b"}
    assert [stream.llm_protocol for stream in resolved] == ["anthropic", "responses"]


def test_get_arena_dataset_retains_legacy_stream_id_return(monkeypatch):
    """The original single-Stream helper remains scalar-return compatible."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    monkeypatch.setattr(
        ArenaOpenAPIClient,
        "resolve_stream",
        lambda _self, stream_id, **_kwargs: {
            "stream_id": stream_id,
            "default_reward_ref": None,
        },
    )
    monkeypatch.setattr(
        ArenaOpenAPIClient,
        "get_all_dataset_rows",
        lambda _self, stream_id, llm_protocol, **_kwargs: [
            {
                "stream_id": stream_id,
                "data_id": "data-1",
                "llm_protocol": llm_protocol,
                "arena_task_type": "swe",
            }
        ],
    )
    econfig = SimpleNamespace(
        arena_base_url="https://arena.example",
        arena_request_timeout=1.0,
        arena_request_retries=0,
        arena_streams=[],
        arena_streams_file="",
        arena_mixture_epoch_size=0,
        stream_id="stream-a",
        arena_harness="",
        arena_llm_protocol="chat_completions",
        arena_task_envs={},
        arena_reward_threshold="0.98",
        arena_reward_transform_fn="",
    )

    dataset, stream_id = get_arena_dataset(econfig)

    assert len(dataset) == 1
    assert stream_id == "stream-a"


def test_multi_stream_preflight_pins_reward_ref_and_checks_health(
    monkeypatch, tmp_path
):
    """Preflight should validate every routing tuple without exposing env values."""
    streams_file = tmp_path / "streams.yaml"
    streams_file.write_text(
        """
streams:
  - name: astra
    stream_id: stream-a
    harness: claude@1
    task_envs:
      PRIVATE_VALUE: hidden
    expected_reward_ref:
      key: reward-a
      version: "1"
""".strip(),
        encoding="utf-8",
    )

    def arena_json(_base_url, args, *, retries, client):
        assert retries == 0
        assert isinstance(client, httpx.Client)
        if args[:2] == ["stream", "get"]:
            return {
                "data": {
                    "stream": {
                        "stream_id": "stream-a",
                        "status": "ACTIVE",
                        "default_reward_ref": {"key": "reward-a", "version": "1"},
                    }
                }
            }
        if args[:2] == ["harness", "version-get"]:
            return {"data": {"status": "PUBLISHED"}}
        if args[:2] == ["stream", "dataset"]:
            return {"data": {"total": 10}}
        if args[:2] == ["stream", "tasks"]:
            assert args[-4:] == ["--limit", "100", "--offset", "0"]
            return {
                "data": [
                    {
                        "task": {
                            "status": "DONE",
                            "harness_ref": {"key": "claude", "version": "1"},
                            "reward_ref": {"key": "reward-a", "version": "1"},
                        }
                    }
                ]
            }
        raise AssertionError(args)

    monkeypatch.setattr("examples.arena.arena_preflight._arena_json", arena_json)

    summaries = validate_streams(
        str(streams_file),
        base_url="https://arena.example",
        retries=0,
    )

    assert summaries[0]["expected_reward_ref"] == {
        "key": "reward-a",
        "version": "1",
    }
    assert summaries[0]["llm_protocol"] == "anthropic"
    assert summaries[0]["task_envs"] == ["PRIVATE_VALUE"]
    assert summaries[0]["recent_failure_rate"] == 0.0


def test_preflight_health_ignores_tasks_without_exact_provenance():
    """Health must not mix tasks from another or unidentifiable grader tuple."""
    rows = [
        {"status": "DONE"},
        {
            "status": "DONE",
            "harness_ref": {"key": "claude", "version": "1"},
        },
        {
            "status": "FAILED",
            "harness_ref": {"key": "claude", "version": "1"},
            "reward_ref": {"key": "reward-a", "version": "1"},
        },
    ]

    terminal, failures = _recent_health(
        rows,
        harness="claude@1",
        reward_ref=ArenaRewardRefConfig("reward-a", "1"),
    )

    assert (terminal, failures) == (1, 1)


@pytest.mark.parametrize("shared_stream", [False, True])
@pytest.mark.parametrize("with_observation", [False, True])
def test_workflow_routes_harness_transform_and_raw_metrics(
    monkeypatch, tmp_path, with_observation, shared_stream
):
    """A row should select all rollout and reward settings from its Stream."""
    second_stream_id = "stream-a" if shared_stream else "stream-b"
    stats_tracker.export_all(reset=True)
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    monkeypatch.setenv("ARENA_LLM_API_KEY", "llm-key")
    transforms = {
        "transform.a": lambda reward, _data: reward * 0.1,
        "transform.b": lambda reward, _data: reward + 0.25,
    }
    monkeypatch.setattr(
        "examples.arena.arena_agent.import_from_string", transforms.__getitem__
    )
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_result_dump_dir": str(tmp_path / "arena-results"),
            "arena_streams": [
                {
                    "name": "a",
                    "stream_id": "stream-a",
                    "harness": "claude@1",
                    "reward_transform_fn": "transform.a",
                },
                {
                    "name": "b",
                    "stream_id": second_stream_id,
                    "harness": "codex@2",
                    "task_envs": {"MODE": "b"},
                    "expected_reward_ref": {"key": "reward-b", "version": "2"},
                    "reward_transform_fn": "transform.b",
                },
            ],
        }
    )
    launched = {}
    display_name = "总项｜可见几何质量（占总分10%）"
    sub_scores = {display_name if with_observation else "quality": 0.25}
    raw = {"exit_code": 0, "reward_txt": "ok"}
    if with_observation:
        raw.update(
            {
                "reward_display": {"component_ids": {display_name: "quality"}},
                "reward_observation": {
                    "schema_version": 1,
                    "verifier_version": "test-v1",
                    "components": {
                        "quality": {
                            "value": 0.25,
                            "weight": 0.8,
                            "contribution": 0.2,
                            "share": 0.4,
                        }
                    },
                    "diagnostics": {"output_length": 1234},
                },
            }
        )

    async def resolve_stream(stream_id, **_kwargs):
        return {
            "stream_id": stream_id,
            "default_reward_ref": {"key": "reward-b", "version": "2"},
        }

    monkeypatch.setattr(
        workflow.client,
        "resolve_stream_async",
        resolve_stream,
    )

    async def register(**_kwargs):
        return "https://arena.example/api", "model-b"

    async def launch(**kwargs):
        launched.update(kwargs)
        kwargs["on_launch_success"]("task-b")
        return ArenaTaskResult(
            task_id="task-b",
            status="DONE",
            score=0.5,
            sub_scores=sub_scores,
            raw=raw,
            trace_id="trace-b",
        )

    async def delete(*_args, **_kwargs):
        return None

    monkeypatch.setattr(workflow.client, "register_llm_proxy_async", register)
    monkeypatch.setattr(workflow.client, "launch_one_task_result", launch)
    monkeypatch.setattr(workflow.client, "delete_llm_proxy_async", delete)
    data = {
        "arena_stream_name": "b",
        "stream_id": second_stream_id,
        "data_id": "data-b",
        "reward_ref_key": "reward-b",
        "reward_ref_version": "2",
    }

    async def run_workflow():
        transport = httpx.MockTransport(lambda _: httpx.Response(500))
        async with httpx.AsyncClient(transport=transport) as http_client:
            reward = await workflow.run(
                data,
                base_url="http://rollout-proxy",
                api_key="session-key",
                arena_http_client=http_client,
            )
            await workflow.persist_episode_result(data, reward)
            workflow.record_episode_metrics(data, reward)
            return reward

    reward = asyncio.run(run_workflow())

    assert reward == pytest.approx(0.75)
    assert launched["stream_id"] == second_stream_id
    assert launched["harness"] == "codex@2"
    assert launched["task_envs"] == {"MODE": "b"}
    stats = stats_tracker.export_all(reset=True)
    assert stats["rollout/arena_score"] == pytest.approx(0.5)
    assert stats["rollout/training_score"] == pytest.approx(0.75)
    assert stats["rollout/arena_raw_present"] == 1.0
    assert stats["rollout/stream/b/arena_score"] == pytest.approx(0.5)
    prefix = "rollout/stream/b"
    assert stats[f"{prefix}/reward_sub_score/quality"] == pytest.approx(0.25)
    assert stats[f"{prefix}/reward_sub_score/invalid_entries"] == 0.0
    assert stats[f"{prefix}/reward_observation/present"] == float(with_observation)
    assert stats[f"{prefix}/reward_breakdown/present"] == 0.0
    assert stats[f"{prefix}/reward_breakdown/valid"] == 0.0
    assert not any(
        key.startswith(
            (
                "rollout/reward_sub_score/",
                "rollout/reward_observation/",
                "rollout/reward_breakdown/",
                "rollout/stream/a/reward_",
            )
        )
        for key in stats
    )
    if with_observation:
        assert stats[f"{prefix}/reward_observation/valid"] == 1.0
        for field, expected in (
            ("value", 0.25),
            ("weight", 0.8),
            ("contribution", 0.2),
            ("share", 0.4),
        ):
            assert stats[
                f"{prefix}/reward_observation/components/quality/{field}"
            ] == pytest.approx(expected)
        assert stats[f"{prefix}/reward_observation/diagnostics/output_length"] == 1234.0
    dump_files = list((tmp_path / "arena-results").glob("arena_results_*.jsonl"))
    assert len(dump_files) == 1
    dump_record = json.loads(dump_files[0].read_text(encoding="utf-8"))
    assert dump_record["raw"] == raw
    assert dump_record["sub_scores"] == sub_scores
    assert dump_record["expected_reward_ref"] == {
        "key": "reward-b",
        "version": "2",
    }
    assert dump_files[0].stat().st_mode & 0o777 == 0o600


def test_workflow_rejects_row_reward_ref_mismatch(monkeypatch):
    """A row produced under another grader version must fail before launch."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    monkeypatch.setenv("ARENA_LLM_API_KEY", "llm-key")
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_streams": [
                {
                    "name": "a",
                    "stream_id": "stream-a",
                    "expected_reward_ref": {"key": "reward-a", "version": "1"},
                }
            ],
        }
    )

    with pytest.raises(ValueError, match="reward_ref mismatch"):
        asyncio.run(
            workflow.run(
                {
                    "arena_stream_name": "a",
                    "stream_id": "stream-a",
                    "data_id": "data-a",
                    "reward_ref_key": "reward-a",
                    "reward_ref_version": "2",
                },
                base_url="http://rollout-proxy",
                api_key="session-key",
            )
        )


def test_workflow_rejects_live_reward_ref_drift(monkeypatch):
    """A grader default changed after dataset discovery must block launch."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    monkeypatch.setenv("ARENA_LLM_API_KEY", "llm-key")
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_streams": [
                {
                    "name": "a",
                    "stream_id": "stream-a",
                    "llm_protocol": "anthropic",
                    "expected_reward_ref": {"key": "reward-a", "version": "1"},
                }
            ],
        }
    )

    async def resolve_stream(_stream_id, **_kwargs):
        return {
            "stream_id": "stream-a",
            "default_reward_ref": {"key": "reward-a", "version": "2"},
        }

    monkeypatch.setattr(
        workflow.client,
        "resolve_stream_async",
        resolve_stream,
    )

    with pytest.raises(ArenaAPIError, match="drifted before launch"):
        asyncio.run(
            workflow.run(
                {
                    "arena_stream_name": "a",
                    "stream_id": "stream-a",
                    "data_id": "data-a",
                    "llm_protocol": "anthropic",
                    "reward_ref_key": "reward-a",
                    "reward_ref_version": "1",
                },
                base_url="http://rollout-proxy",
                api_key="session-key",
            )
        )


@pytest.mark.parametrize(
    ("status", "context_overflow", "interaction_count", "expected"),
    [
        ("HARNESS_FAILED", True, 1, "unknown_failure_reject"),
        ("HARNESS_FAILED", True, 0, "unknown_failure_reject"),
        ("HARNESS_FAILED", False, 1, "unknown_failure_reject"),
        ("SETUP_FAILED", True, 1, "system_failure_reject"),
        ("TIMEOUT", False, 1, "unknown_failure_reject"),
        ("TIMEOUT", True, 0, "unknown_failure_reject"),
        ("NO_OUTPUT", False, 1, "unknown_failure_reject"),
        ("NO_OUTPUT", False, 0, "unknown_failure_reject"),
    ],
)
def test_arena_failure_classifier_is_conservative(
    status, context_overflow, interaction_count, expected
):
    """A status or overflow flag alone cannot prove healthy model failure."""
    error = ArenaTaskFailedError(task_id="task-1", status=status)

    disposition = ArenaStreamAgentWorkflow.classify_proxy_failure(
        error,
        context_overflow=context_overflow,
        interaction_count=interaction_count,
    )

    assert disposition == expected


def test_arena_failure_classifier_rejects_non_terminal_api_error():
    """Transport and result-processing errors are system failures."""
    disposition = ArenaStreamAgentWorkflow.classify_proxy_failure(
        ArenaAPIError("request failed"),
        context_overflow=True,
        interaction_count=1,
    )

    assert disposition == "system_failure_reject"


def test_arena_failure_classifier_rejects_claude_failure_without_health():
    """A Claude error envelope does not establish execution/export health."""
    error = ArenaTaskFailedError(
        task_id="task-1",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task-1",
            status="HARNESS_FAILED",
            score=0.0,
            raw={
                "error": "harness: harness agent phase exited with code 1: "
                "harness: agent phase error: claude reported error:"
            },
        ),
    )

    disposition = ArenaStreamAgentWorkflow.classify_proxy_failure(
        error,
        context_overflow=False,
        interaction_count=3,
    )

    assert disposition == "unknown_failure_reject"


@pytest.mark.parametrize(
    "code,encoding,interaction_count",
    [
        ("AGENT_MAX_TURNS_EXCEEDED", "outcome", 2),
        ("AGENT_RUN_TIMEOUT", "outcome_code", 2),
        ("AUTONOMOUS_INCOMPLETE_NO_SHIP", "error", 2),
        ("LLM_RESPONSE_TIMEOUT", "outcome_code", 2),
        ("LLM_RESPONSE_FAILED", "outcome", 0),
    ],
)
def test_gameagent_failure_uses_model_attribution(code, encoding, interaction_count):
    """Explicit model termination is recoverable; timeout remains ambiguous."""
    raw = {
        "outcome": {"code": code},
        "outcome_code": code,
        "error": f"harness failed\nGAMEAGENT_OUTCOME_CODE={code}\n",
    }
    error = ArenaTaskFailedError(
        task_id="task-1",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task-1",
            status="HARNESS_FAILED",
            score=0.0,
            raw={encoding: raw[encoding]},
        ),
    )

    disposition = ArenaStreamAgentWorkflow.classify_proxy_failure(
        error, context_overflow=False, interaction_count=interaction_count
    )

    expected = (
        "model_failure_zero"
        if interaction_count
        and code in {"AGENT_MAX_TURNS_EXCEEDED", "AUTONOMOUS_INCOMPLETE_NO_SHIP"}
        else "unknown_failure_reject"
    )
    assert disposition == expected


def _core_execution_timeout_error(
    *, completed_turns: int = 0, exit_code: int = -15
) -> ArenaTaskFailedError:
    """Production runner deadline with its final native turn still in progress."""
    outcome = {
        "code": "AGENT_RUN_TIMEOUT",
        "class": "agent",
        "source": "runner_deadline",
        "details": {"reason": "process_deadline"},
    }
    summary = "GAMEAGENT_OUTCOME_CODE=AGENT_RUN_TIMEOUT GAMEAGENT_OUTCOME_CLASS=agent"
    error = ArenaTaskFailedError(
        task_id="task-deadline",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task-deadline",
            status="HARNESS_FAILED",
            score=0.0,
            raw={
                "error": "harness: running setup hook (timeout=15m0s)",
                "harness": {
                    "phase": "agent",
                    "result_status": "ERROR",
                    "exit_code": 1,
                    "summary": summary,
                },
                "outcome": deepcopy(outcome),
            },
        ),
    )
    error.harness_result = {
        "implementation": "rust-core-runtime",
        "status": "ERROR",
        "exit_code": exit_code,
        "summary": summary,
        "turn_statuses": ["completed"] * completed_turns + ["inProgress"],
        "error": [None] * (completed_turns + 1),
        "continuations": completed_turns,
        "delivery": None,
        "raw": {"outcome": deepcopy(outcome)},
    }
    return error


@pytest.mark.parametrize("interaction_count", [0, 2])
@pytest.mark.parametrize("completed_turns", [0, 2])
@pytest.mark.parametrize("exit_code", [-9, -15])
@pytest.mark.parametrize("delivery", [None, {"status": "incomplete"}])
def test_core_execution_deadline_with_native_receipt_keeps_generated_prefix(
    interaction_count, completed_turns, exit_code, delivery
):
    """An agent budget deadline earns zero only when a generated prefix exists."""
    error = _core_execution_timeout_error(
        completed_turns=completed_turns, exit_code=exit_code
    )
    error.harness_result["delivery"] = delivery

    assert ArenaStreamAgentWorkflow.classify_proxy_failure(
        error, context_overflow=False, interaction_count=interaction_count
    ) == ("model_failure_zero" if interaction_count else "unknown_failure_reject")


@pytest.mark.parametrize(
    "root,path,value",
    [
        ("raw", ("outcome", "class"), "infrastructure"),
        ("raw", ("outcome", "source"), "provider_stream"),
        ("raw", ("outcome", "details"), {"reason": "request_timeout"}),
        ("raw", ("outcome_code",), "LLM_RESPONSE_TIMEOUT"),
        ("raw", ("harness", "phase"), "setup"),
        ("raw", ("harness", "exit_code"), True),
        ("raw", ("failure",), {"code": "COLLECT_FAILED"}),
        ("raw", ("trajectoryHealth",), "unhealthy"),
        ("receipt", ("implementation",), "other-runtime"),
        ("receipt", ("exit_code",), 1),
        ("receipt", ("status",), "OK"),
        ("receipt", ("summary",), "provider timeout"),
        ("receipt", ("observed_runner_timeout",), True),
        ("receipt", ("observed_external_interruption",), True),
        ("receipt", ("collection",), {"status": "ERROR"}),
        ("receipt", ("delivery",), {"error": "export failed"}),
        ("receipt", ("delivery",), {"status": "ERROR"}),
        ("receipt", ("failure",), {"code": "SYSTEM_FAILURE"}),
        ("receipt", ("error",), [{"message": "HTTP 504"}]),
        ("receipt", ("turn_statuses",), ["failed"]),
        ("receipt", ("raw", "outcome", "source"), "provider_http"),
        ("receipt", ("raw", "outcome_code"), "SYSTEM_FAILURE"),
        ("receipt", ("raw", "failure"), {"code": "SYSTEM_FAILURE"}),
    ],
)
def test_core_execution_deadline_conflicting_evidence_rejects(root, path, value):
    """An earlier overflow cannot turn service or conflicting errors into zero."""
    error = _core_execution_timeout_error()
    target = error.result.raw if root == "raw" else error.harness_result
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=True, interaction_count=2
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "fault", ["missing_receipt", "missing_score", "nonzero_score", "result_status"]
)
def test_core_execution_deadline_incomplete_result_rejects(fault):
    """A timeout code alone does not supply the required terminal evidence."""
    error = _core_execution_timeout_error()
    if fault == "missing_receipt":
        error.harness_result = None
    elif fault == "result_status":
        error.result = replace(error.result, status="TIMEOUT")
    else:
        error.result = replace(
            error.result, score=None if fault == "missing_score" else 1.0
        )

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "unknown_failure_reject"
    )


def test_arena_outer_agent_timeout_without_runner_receipt_stays_unscored():
    """The outer agent phase also covers setup and platform status polling."""
    error = ArenaTaskFailedError(
        task_id="task-outer-timeout",
        status="TIMEOUT",
        result=ArenaTaskResult(
            task_id="task-outer-timeout",
            status="TIMEOUT",
            score=0.0,
            raw={"error": "task timed out during agent"},
        ),
    )

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=True, interaction_count=2
        )
        == "unknown_failure_reject"
    )


def _core_model_failure_error(
    code: str, reason: str, message: str
) -> ArenaTaskFailedError:
    outcome = {
        "code": code,
        "class": "agent",
        "source": "core_model",
        "details": {"reason": reason},
    }
    summary = f"GAMEAGENT_OUTCOME_CODE={code} GAMEAGENT_OUTCOME_CLASS=agent"
    error = ArenaTaskFailedError(
        task_id="task-1",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task-1",
            status="HARNESS_FAILED",
            score=0.0,
            raw={
                "error": "harness: running setup hook (timeout=10m0s)\n" + summary,
                "harness": {
                    "phase": "agent",
                    "result_status": "ERROR",
                    "exit_code": 1,
                    "summary": summary,
                },
                "outcome": outcome,
            },
        ),
    )
    error.harness_result = {
        "implementation": "rust-core-runtime",
        "status": "ERROR",
        "exit_code": 1,
        "turn_statuses": ["failed"],
        "delivery": None,
        "summary": summary,
        "error": [{"message": message, "outcome": outcome.copy()}],
        "raw": {"outcome": outcome.copy()},
    }
    return error


@pytest.mark.parametrize(
    "code,reason,message",
    [
        (
            "LLM_RESPONSE_FAILED",
            "empty_completion",
            "model stopped without visible output or tool calls",
        ),
        (
            "LLM_OUTPUT_TOKEN_LIMIT_EXCEEDED",
            "provider_length_stop",
            "model stopped with reason: length",
        ),
        (
            "LLM_OUTPUT_TOKEN_LIMIT_EXCEEDED",
            "provider_length_stop",
            "provider terminal response includes final usage",
        ),
    ],
)
def test_core_model_failure_with_matching_native_receipt_keeps_zero(
    code, reason, message
):
    error = _core_model_failure_error(code, reason, message)

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "model_failure_zero"
    )
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=0
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "code,reason,message",
    [
        (
            "LLM_RESPONSE_FAILED",
            "empty_completion",
            "model stopped without visible output or tool calls",
        ),
        (
            "LLM_OUTPUT_TOKEN_LIMIT_EXCEEDED",
            "provider_length_stop",
            "model stopped with reason: length",
        ),
    ],
)
def test_core_single_turn_observation_policy_preserves_model_zero(
    code, reason, message
):
    """Policy metadata from an observational runner is not a delivery result."""
    error = _core_model_failure_error(code, reason, message)
    error.harness_result["continuations"] = 0
    error.harness_result["delivery"] = {
        "policy": "observation_only",
        "independent_blender_reopen": False,
    }

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "model_failure_zero"
    )
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=0
        )
        == "unknown_failure_reject"
    )
    if reason == "empty_completion":
        assert (
            ArenaStreamAgentWorkflow._harness_failure_reason(error)
            == "empty_completion"
        )


@pytest.mark.parametrize(
    "delivery",
    [
        {"policy": "observation_only", "independent_blender_reopen": True},
        {"policy": "observation_only", "independent_blender_reopen": "false"},
        {"policy": "observation_only", "independent_blender_reopen": 0},
        {"policy": "observation_only"},
        {"policy": "required", "independent_blender_reopen": False},
        {
            "policy": "observation_only",
            "independent_blender_reopen": False,
            "status": "incomplete",
        },
        {
            "policy": "observation_only",
            "independent_blender_reopen": False,
            "status": "ERROR",
        },
    ],
)
def test_core_single_turn_policy_rejects_execution_results_and_unknown_shapes(
    delivery,
):
    """A policy label cannot hide delivery work or loosely typed metadata."""
    error = _core_model_failure_error(
        "LLM_RESPONSE_FAILED",
        "empty_completion",
        "model stopped without visible output or tool calls",
    )
    error.harness_result["delivery"] = delivery

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "failure_field,value",
    [
        ("failure", {"code": "collection_failed"}),
        ("observed_runner_timeout", True),
        ("observed_external_interruption", True),
        ("collection", {"status": "ERROR"}),
    ],
)
def test_core_observation_policy_does_not_hide_runner_or_collection_failure(
    failure_field, value
):
    """Even a matching model error is unscored when its runner is unhealthy."""
    error = _core_model_failure_error(
        "LLM_RESPONSE_FAILED",
        "empty_completion",
        "model stopped without visible output or tool calls",
    )
    error.harness_result["delivery"] = {
        "policy": "observation_only",
        "independent_blender_reopen": False,
    }
    error.harness_result[failure_field] = value

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_receipt",
        "wrong_receipt_message",
        "wrong_receipt_outcome",
        "infrastructure_outcome",
        "missing_arena_score",
    ],
)
def test_core_model_failure_rejects_missing_or_conflicting_evidence(mutation):
    error = _core_model_failure_error(
        "LLM_RESPONSE_FAILED",
        "empty_completion",
        "model stopped without visible output or tool calls",
    )
    if mutation == "missing_receipt":
        error.harness_result = None
    elif mutation == "wrong_receipt_message":
        error.harness_result["error"][0]["message"] = "model service unavailable"
    elif mutation == "wrong_receipt_outcome":
        error.harness_result["error"][0]["outcome"]["class"] = "infrastructure"
    elif mutation == "infrastructure_outcome":
        error.result.raw["outcome"]["class"] = "infrastructure"
    else:
        error.result = replace(error.result, score=None)

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "unknown_failure_reject"
    )


def _core_context_failure_error() -> ArenaTaskFailedError:
    error = _core_model_failure_error(
        "LLM_RESPONSE_FAILED",
        "empty_completion",
        "model stopped without visible output or tool calls",
    )
    details = {
        "byteLimit": 2097152,
        "byteLimitExceeded": False,
        "bytes": 404340,
        "compactionEnabled": False,
        "estimatedTokens": 188711,
        "tokenLimit": 188416,
        "tokenLimitExceeded": True,
    }
    outcome = {
        "code": "LLM_CONTEXT_WINDOW_EXCEEDED",
        "class": "agent",
        "source": "core_context_budget",
        "details": details,
    }
    summary = (
        "GAMEAGENT_OUTCOME_CODE=LLM_CONTEXT_WINDOW_EXCEEDED "
        "GAMEAGENT_OUTCOME_CLASS=agent"
    )
    raw = dict(error.result.raw)
    raw["outcome"] = outcome
    raw["harness"] = {**raw["harness"], "summary": summary}
    raw["error"] = "harness: running setup hook (timeout=10m0s)\n" + summary
    error.result = replace(error.result, raw=raw)
    error.harness_result["summary"] = summary
    error.harness_result["error"] = [
        {
            "message": "context window limit exceeded: compaction is disabled "
            "(404340 bytes / 188711 estimated tokens)",
            "outcome": outcome.copy(),
        }
    ]
    error.harness_result["raw"] = {"outcome": outcome.copy()}
    return error


def _core_tool_budget_failure_error(continuations=0) -> ArenaTaskFailedError:
    error = _core_model_failure_error(
        "LLM_RESPONSE_FAILED",
        "empty_completion",
        "tool_call_budget_exceeded: argument_bytes (limit 65536, observed 94917)",
    )
    outcome = {
        "code": "LLM_RESPONSE_FAILED",
        "class": "agent",
        "source": "core_tool_decoder",
        "details": {
            "code": "tool_call_budget_exceeded",
            "budget": "argument_bytes",
            "limit": 65536,
            "observed": 94917,
        },
    }
    summary = "GAMEAGENT_OUTCOME_CODE=LLM_RESPONSE_FAILED GAMEAGENT_OUTCOME_CLASS=agent"
    raw = dict(error.result.raw)
    raw["outcome"] = outcome
    raw["harness"] = {**raw["harness"], "summary": summary}
    error.result = replace(error.result, raw=raw)
    receipt = error.harness_result
    receipt["summary"] = summary
    receipt["turn_statuses"] = ["completed"] * continuations + ["failed"]
    receipt["error"] = [None] * continuations + [
        {
            "message": "tool_call_budget_exceeded: argument_bytes (limit 65536, observed 94917)",
            "outcome": deepcopy(outcome),
        }
    ]
    receipt["continuations"] = continuations
    receipt["delivery"] = None
    receipt["raw"] = {"outcome": deepcopy(outcome)}
    return error


@pytest.mark.parametrize("continuations", [0, 1, 2])
def test_core_tool_budget_failure_with_matching_receipt_keeps_zero(continuations):
    error = _core_tool_budget_failure_error(continuations)

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "model_failure_zero"
    )
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=0
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "receipt_message",
        "receipt_error_outcome",
        "receipt_raw_outcome",
        "summary",
        "source",
        "boolean_limit",
        "limit_not_exceeded",
        "unexpected_detail",
        "continuations",
        "turn_statuses",
    ],
)
def test_core_tool_budget_failure_rejects_mismatched_evidence(mutation):
    error = _core_tool_budget_failure_error(continuations=1)
    if mutation == "receipt_message":
        error.harness_result["error"][-1]["message"] = "model service unavailable"
    elif mutation == "receipt_error_outcome":
        error.harness_result["error"][-1]["outcome"]["source"] = "core_model"
    elif mutation == "receipt_raw_outcome":
        error.harness_result["raw"]["outcome"]["details"]["observed"] += 1
    elif mutation == "summary":
        error.harness_result["summary"] = "GAMEAGENT_OUTCOME_CLASS=infrastructure"
    elif mutation == "source":
        error.result.raw["outcome"]["source"] = "core_model"
    elif mutation == "boolean_limit":
        error.result.raw["outcome"]["details"]["limit"] = True
    elif mutation == "limit_not_exceeded":
        error.result.raw["outcome"]["details"]["observed"] = 65536
    elif mutation == "unexpected_detail":
        error.result.raw["outcome"]["details"]["extra"] = "value"
    elif mutation == "continuations":
        error.harness_result["continuations"] = 0
    else:
        error.harness_result["turn_statuses"] = ["failed"]

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "unknown_failure_reject"
    )


def test_core_context_budget_exhaustion_keeps_zero_with_matching_native_receipt():
    error = _core_context_failure_error()

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "model_failure_zero"
    )
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=0
        )
        == "unknown_failure_reject"
    )
    assert (
        ArenaStreamAgentWorkflow._gameagent_outcome_metric_code(error.result.raw)
        == "LLM_CONTEXT_WINDOW_EXCEEDED"
    )


def _core_tool_json_failure_error() -> ArenaTaskFailedError:
    """Legacy Core drops the error code but retains the proxy message digest."""
    message = (
        "model reported a streaming error (event=error, code=None, "
        'type=Some("invalid_request_error"), reason=None)'
    )
    error = _core_model_failure_error(
        "LLM_RESPONSE_FAILED", "empty_completion", message
    )
    outcome = {
        "code": "LLM_RESPONSE_FAILED",
        "class": "infrastructure",
        "source": "provider_stream",
        "details": {
            "code": None,
            "reason": None,
            "errorShape": "object",
            "errorType": "invalid_request_error",
            "eventType": "error",
            "diagnosticSignals": {
                "authenticationHint": False,
                "contextLimitHint": False,
                "overloadHint": False,
                "rateLimitHint": False,
                "messageBytes": 54,
                "messageScannedChars": 54,
                "messageSha256": "ddd36581ad2c321e36429041d24f12b20185f0e7ca2068ef535b09c1f54bebaa",
            },
        },
    }
    summary = (
        "GAMEAGENT_OUTCOME_CODE=LLM_RESPONSE_FAILED "
        "GAMEAGENT_OUTCOME_CLASS=infrastructure"
    )
    error.result.raw["harness"]["summary"] = summary
    error.result.raw["error"] = summary
    error.harness_result["summary"] = summary
    error.harness_result["error"][0]["message"] = message
    _set_core_failure_outcome(error, outcome)
    return error


def _set_core_failure_outcome(error, outcome):
    """Keep the three independently transported outcome envelopes in agreement."""
    error.result.raw["outcome"] = deepcopy(outcome)
    error.harness_result["error"][-1]["outcome"] = deepcopy(outcome)
    error.harness_result["raw"]["outcome"] = deepcopy(outcome)


def _core_tool_argument_budget_failure_error() -> ArenaTaskFailedError:
    """Reproduce the production Core decoder's 64 KiB tool argument failure."""
    error = _core_model_failure_error(
        "LLM_RESPONSE_FAILED",
        "empty_completion",
        "tool_call_budget_exceeded: argument_bytes (limit 65536, observed 71071)",
    )
    _set_core_failure_outcome(
        error,
        {
            "code": "LLM_RESPONSE_FAILED",
            "class": "agent",
            "source": "core_tool_decoder",
            "details": {
                "budget": "argument_bytes",
                "code": "tool_call_budget_exceeded",
                "limit": 65536,
                "observed": 71071,
            },
        },
    )
    return error


@pytest.mark.parametrize("interaction_count", [0, 1, 3])
def test_core_tool_argument_budget_failure_requires_exportable_interactions(
    interaction_count,
):
    """A decoder budget violation is a model zero, independent of proxy flags."""
    error = _core_tool_argument_budget_failure_error()
    assert ArenaStreamAgentWorkflow.classify_proxy_failure(
        error, context_overflow=False, interaction_count=interaction_count
    ) == ("model_failure_zero" if interaction_count else "unknown_failure_reject")


@pytest.mark.parametrize(
    "mutation",
    [
        "infrastructure",
        "wrong_source",
        "wrong_budget",
        "wrong_code",
        "not_exceeded",
        "boolean_limit",
        "string_observed",
        "missing_receipt",
        "wrong_message",
        "wrong_outcome",
        "runner_timeout",
        "external_interruption",
        "receipt_failure",
        "failed_collection",
        "malformed_collection",
        "eval_failed",
        "missing_score",
    ],
)
def test_core_tool_argument_budget_conflicting_evidence_stays_rejected(mutation):
    """Only the matching agent-origin terminal byte violation earns reward zero."""
    error = _core_tool_argument_budget_failure_error()
    if mutation in {
        "infrastructure",
        "wrong_source",
        "wrong_budget",
        "wrong_code",
        "not_exceeded",
        "boolean_limit",
        "string_observed",
    }:
        outcome = deepcopy(error.result.raw["outcome"])
        if mutation == "infrastructure":
            outcome["class"] = "infrastructure"
        elif mutation == "wrong_source":
            outcome["source"] = "provider_http"
        else:
            key, value = {
                "wrong_budget": ("budget", "tool_count"),
                "wrong_code": ("code", "invalid_tool_json"),
                "not_exceeded": ("observed", 65536),
                "boolean_limit": ("limit", True),
                "string_observed": ("observed", "71071"),
            }[mutation]
            outcome["details"][key] = value
        _set_core_failure_outcome(error, outcome)
    elif mutation == "missing_receipt":
        error.harness_result = None
    elif mutation == "wrong_message":
        error.harness_result["error"][0]["message"] = "HTTP 503 service unavailable"
    elif mutation == "wrong_outcome":
        error.harness_result["error"][0]["outcome"]["details"]["observed"] = 90000
    elif mutation == "runner_timeout":
        error.harness_result["observed_runner_timeout"] = True
    elif mutation == "external_interruption":
        error.harness_result["observed_external_interruption"] = True
    elif mutation == "receipt_failure":
        error.harness_result["failure"] = {"kind": "collect_failed"}
    elif mutation == "failed_collection":
        error.harness_result["collection"] = {"status": "ERROR"}
    elif mutation == "malformed_collection":
        error.harness_result["collection"] = None
    elif mutation == "eval_failed":
        error.status = "EVAL_FAILED"
    else:
        error.result = replace(error.result, score=None)
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        != "model_failure_zero"
    )


def _core_review_failure_error(failure="invalid_tool_json", completed_turns=1):
    if failure == "invalid_tool_json":
        error = _core_tool_json_failure_error()
    elif failure == "context_limit":
        error = _core_context_failure_error()
    elif failure == "provider_context":
        error = _provider_context_failure_error()
    elif failure == "tool_argument_budget":
        error = _core_tool_argument_budget_failure_error()
    elif failure == "output_limit":
        error = _core_model_failure_error(
            "LLM_OUTPUT_TOKEN_LIMIT_EXCEEDED",
            "provider_length_stop",
            "model stopped with reason: length",
        )
    else:
        error = _core_model_failure_error(
            "LLM_RESPONSE_FAILED",
            "empty_completion",
            "model stopped without visible output or tool calls",
        )
    receipt = deepcopy(error.harness_result)
    receipt["turn_statuses"] = ["completed"] * completed_turns + ["failed"]
    receipt["error"] = [None] * completed_turns + receipt["error"]
    receipt["continuations"] = completed_turns
    receipt["delivery"] = {
        "status": "incomplete",
        "reasons": ["Registered inspection review pending: review.json"],
    }
    error.harness_result = receipt
    return error


@pytest.mark.parametrize(
    "failure",
    [
        "invalid_tool_json",
        "context_limit",
        "provider_context",
        "output_limit",
        "empty_response",
        "tool_argument_budget",
    ],
)
@pytest.mark.parametrize("completed_turns", [1, 2, 4])
@pytest.mark.parametrize("has_delivery", [False, True])
def test_core_review_terminal_model_failure_keeps_zero(
    failure, completed_turns, has_delivery
):
    """Successful earlier turns do not hide the final model-attributed failure."""
    error = _core_review_failure_error(failure, completed_turns)
    if not has_delivery:
        error.harness_result["delivery"] = None
    before = deepcopy(error.harness_result)

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error,
            context_overflow=False,
            invalid_tool_json=failure == "invalid_tool_json",
            interaction_count=2,
        )
        == "model_failure_zero"
    )
    assert error.harness_result == before


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_continuations",
        "wrong_continuations",
        "boolean_continuations",
        "prior_failed",
        "prior_cancelled",
        "prior_error",
        "terminal_completed",
        "error_count",
        "terminal_error",
        "empty_message",
        "missing_delivery",
        "complete_delivery",
        "unknown_delivery",
        "bad_delivery",
        "failed_collection",
        "runner_timeout",
        "external_interruption",
        "receipt_failure",
        "terminal_outcome",
        "receipt_outcome",
        "system_message",
        "missing_proxy_flag",
        "no_interactions",
        "authentication_hint",
        "overload_hint",
        "rate_limit_hint",
        "bad_hint_type",
        "wrong_terminal_digest",
        "missing_terminal_digest",
        "wrong_message_size",
        "noninteger_message_size",
    ],
)
def test_core_review_missing_or_conflicting_evidence_stays_rejected(mutation):
    """An earlier proxy flag cannot turn a later system error into reward zero."""
    error = _core_review_failure_error()
    receipt = error.harness_result
    if mutation == "missing_continuations":
        receipt.pop("continuations")
    elif mutation == "wrong_continuations":
        receipt["continuations"] = 2
    elif mutation == "boolean_continuations":
        receipt["continuations"] = True
    elif mutation in {"prior_failed", "prior_cancelled"}:
        receipt["turn_statuses"][0] = mutation.removeprefix("prior_")
    elif mutation == "prior_error":
        receipt["error"][0] = {"message": "HTTP 503 service unavailable"}
    elif mutation == "terminal_completed":
        receipt["turn_statuses"][-1] = "completed"
    elif mutation == "error_count":
        receipt["error"].pop(0)
    elif mutation == "terminal_error":
        receipt["error"][-1] = None
    elif mutation == "empty_message":
        receipt["error"][-1]["message"] = ""
    elif mutation == "missing_delivery":
        receipt.pop("delivery")
    elif mutation in {"complete_delivery", "unknown_delivery"}:
        receipt["delivery"]["status"] = mutation.removesuffix("_delivery")
    elif mutation == "bad_delivery":
        receipt["delivery"] = "incomplete"
    elif mutation == "failed_collection":
        receipt["collection"] = {"status": "ERROR"}
    elif mutation == "runner_timeout":
        receipt["observed_runner_timeout"] = True
    elif mutation == "external_interruption":
        receipt["observed_external_interruption"] = True
    elif mutation == "receipt_failure":
        receipt["failure"] = {"code": "EXPORT_FAILED"}
    elif mutation == "terminal_outcome":
        receipt["error"][-1]["outcome"]["source"] = "unknown"
    elif mutation == "receipt_outcome":
        receipt["raw"]["outcome"]["source"] = "unknown"
    elif mutation == "system_message":
        receipt["error"][-1]["message"] = "HTTP 503 service unavailable"
    elif mutation not in {"missing_proxy_flag", "no_interactions"}:
        outcome = deepcopy(error.result.raw["outcome"])
        signals = outcome["details"]["diagnosticSignals"]
        if mutation.endswith("_hint"):
            signals[
                {
                    "authentication_hint": "authenticationHint",
                    "overload_hint": "overloadHint",
                    "rate_limit_hint": "rateLimitHint",
                }[mutation]
            ] = True
        elif mutation == "bad_hint_type":
            signals["authenticationHint"] = "false"
        elif mutation == "wrong_terminal_digest":
            signals["messageSha256"] = "0" * 64
        elif mutation == "missing_terminal_digest":
            outcome["details"].pop("diagnosticSignals")
        elif mutation == "wrong_message_size":
            signals["messageBytes"] = 55
        elif mutation == "noninteger_message_size":
            signals["messageBytes"] = 54.0
        _set_core_failure_outcome(error, outcome)

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error,
            context_overflow=True,
            invalid_tool_json=mutation != "missing_proxy_flag",
            interaction_count=0 if mutation == "no_interactions" else 2,
        )
        == "unknown_failure_reject"
    )


def test_core_review_cleanup_failure_is_not_model_failure():
    """The observed three-turn cleanup failure remains a system rejection."""
    error = _core_review_failure_error(completed_turns=2)
    outcome = {
        "code": "HARNESS_INTERNAL_ERROR",
        "class": "infrastructure",
        "source": "core",
        "details": {"reason": "cleanup_failed"},
    }
    summary = "GAMEAGENT_OUTCOME_CODE=HARNESS_INTERNAL_ERROR GAMEAGENT_OUTCOME_CLASS=infrastructure"
    error.result.raw["error"] = summary
    error.result.raw["harness"]["summary"] = summary
    error.harness_result["summary"] = summary
    error.harness_result["error"][-1]["message"] = (
        "Runtime scope cleanup failed: CleanupFailed: executor output/exit "
        "stream was lost or violated ordering"
    )
    _set_core_failure_outcome(error, outcome)
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=True, invalid_tool_json=True, interaction_count=2
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "message",
    ["HTTP 503 service unavailable", "authentication failed", "request timed out"],
)
def test_core_review_context_code_cannot_override_terminal_system_error(message):
    """The final native error must not contradict its context outcome code."""
    error = _core_review_failure_error("provider_context")
    error.harness_result["error"][-1]["message"] = message
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=True, invalid_tool_json=True, interaction_count=2
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize("field", ["code", "reason"])
def test_core_review_explicit_tool_code_does_not_require_legacy_digest(field):
    error = _core_review_failure_error()
    outcome = deepcopy(error.result.raw["outcome"])
    outcome["details"][field] = "invalid_tool_json"
    outcome["details"].pop("diagnosticSignals")
    _set_core_failure_outcome(error, outcome)
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, invalid_tool_json=True, interaction_count=2
        )
        == "model_failure_zero"
    )


def test_core_tool_error_digest_matches_the_actual_proxy_error():
    """The legacy diagnostic must identify the proxy's real typed error text."""
    from areal.experimental.openai.tool_call_parser import (
        InvalidToolCallError,
        _build_tool_call,
    )

    with pytest.raises(InvalidToolCallError) as caught:
        _build_tool_call("example", chr(0xD800), False)
    message = str(caught.value).encode()
    signals = _core_tool_json_failure_error().result.raw["outcome"]["details"][
        "diagnosticSignals"
    ]
    assert len(message) == signals["messageBytes"]
    assert hashlib.sha256(message).hexdigest() == signals["messageSha256"]


def test_core_single_turn_legacy_receipt_keeps_existing_compatibility():
    error = _core_tool_json_failure_error()
    outcome = deepcopy(error.result.raw["outcome"])
    outcome["details"].pop("diagnosticSignals")
    _set_core_failure_outcome(error, outcome)
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, invalid_tool_json=True, interaction_count=2
        )
        == "model_failure_zero"
    )


@pytest.mark.parametrize(
    "failure",
    [
        "legacy_context",
        "current_context",
        "provider_context",
        "whitebox_deadline",
        "tool_budget",
        "tool_argument_budget",
        "agent_deadline",
    ],
)
def test_context_budget_failure_fetches_native_receipt_before_classification(
    monkeypatch,
    failure,
):
    for proxy_var in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.delenv(proxy_var, raising=False)
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    monkeypatch.setenv("ARENA_LLM_API_KEY", "llm-key")
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_streams": [{"name": "a", "stream_id": "stream-a"}],
        }
    )
    if failure == "whitebox_deadline":
        workflow.stream_configs["a"].harness = "whitebox-unified-b-areal@0.1.0"
        error = _whitebox_deadline_error()
        receipt = error.whitebox_lifecycle
        error.whitebox_lifecycle = None
        fetch_method = "get_whitebox_lifecycle_async"
    else:
        if failure == "tool_budget":
            error = _core_tool_budget_failure_error()
        else:
            error = (
                _current_core_context_failure_error()
                if failure == "current_context"
                else _core_context_failure_error()
            )
        if failure == "provider_context":
            error = _provider_context_failure_error()
        elif failure == "tool_argument_budget":
            error = _core_tool_argument_budget_failure_error()
        elif failure == "agent_deadline":
            error = _core_execution_timeout_error()
        receipt = error.harness_result
        error.harness_result = None
        fetch_method = "get_harness_result_async"
    fetched = []

    async def register(**_kwargs):
        return "https://arena.example/api", "model-a"

    async def launch(**kwargs):
        kwargs["on_launch_success"](error.task_id)
        raise error

    async def get_receipt(task_id, **_kwargs):
        fetched.append(task_id)
        return receipt

    async def delete(*_args, **_kwargs):
        return None

    monkeypatch.setattr(workflow.client, "register_llm_proxy_async", register)
    monkeypatch.setattr(workflow.client, "launch_one_task_result", launch)
    monkeypatch.setattr(workflow.client, fetch_method, get_receipt)
    monkeypatch.setattr(workflow.client, "delete_llm_proxy_async", delete)

    with pytest.raises(ArenaTaskFailedError) as caught:
        asyncio.run(
            workflow.run(
                {
                    "arena_stream_name": "a",
                    "stream_id": "stream-a",
                    "data_id": "data-a",
                },
                base_url="http://rollout-proxy",
                api_key="session-key",
            )
        )

    assert fetched == [error.task_id]
    assert (
        workflow.classify_proxy_failure(
            caught.value, context_overflow=False, interaction_count=2
        )
        == "model_failure_zero"
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_receipt",
        "wrong_receipt_message",
        "wrong_receipt_outcome",
        "wrong_source",
        "inconsistent_limit",
        "compaction_enabled",
        "missing_arena_score",
    ],
)
def test_core_context_budget_exhaustion_rejects_conflicting_evidence(mutation):
    error = _core_context_failure_error()
    if mutation == "missing_receipt":
        error.harness_result = None
    elif mutation == "wrong_receipt_message":
        error.harness_result["error"][0]["message"] = "model service unavailable"
    elif mutation == "wrong_receipt_outcome":
        error.harness_result["error"][0]["outcome"]["class"] = "infrastructure"
    elif mutation == "wrong_source":
        error.result.raw["outcome"]["source"] = "core_transport"
    elif mutation == "inconsistent_limit":
        error.result.raw["outcome"]["details"]["tokenLimit"] = 262144
    elif mutation == "compaction_enabled":
        error.result.raw["outcome"]["details"]["compactionEnabled"] = True
    else:
        error.result = replace(error.result, score=None)

    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=2
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "raw",
    [
        {"outcome_code": "UNKNOWN_FAILURE"},
        {"error": "XGAMEAGENT_OUTCOME_CODE=AGENT_MAX_TURNS_EXCEEDED"},
        {"error": "GAMEAGENT_OUTCOME_CODE=AGENT_MAX_TURNS_EXCEEDED-invalid"},
        {
            "outcome": {"code": "SYSTEM_FAILURE"},
            "error": "GAMEAGENT_OUTCOME_CODE=AGENT_MAX_TURNS_EXCEEDED",
        },
    ],
)
def test_gameagent_unknown_or_malformed_outcome_is_rejected(raw):
    """Malformed markers and unknown authoritative codes must not become zeros."""
    error = ArenaTaskFailedError(
        task_id="task-1",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task-1", status="HARNESS_FAILED", score=0.0, raw=raw
        ),
    )

    disposition = ArenaStreamAgentWorkflow.classify_proxy_failure(
        error, context_overflow=False, interaction_count=2
    )

    assert disposition == "unknown_failure_reject"


def test_arena_failure_classifier_rejects_ambiguous_harness_failure_raw():
    """Unattributed Harness text must not silently become training data."""
    error = ArenaTaskFailedError(
        task_id="task-1",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task-1",
            status="HARNESS_FAILED",
            score=0.0,
            raw={"error": "harness failed"},
        ),
    )

    disposition = ArenaStreamAgentWorkflow.classify_proxy_failure(
        error,
        context_overflow=False,
        interaction_count=3,
    )

    assert disposition == "unknown_failure_reject"


def test_workflow_audits_recovered_failure_with_final_zero_reward(
    monkeypatch, tmp_path
):
    """The audit row must agree with proxy-level model-failure recovery."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_result_dump_dir": str(tmp_path / "arena-results"),
            "stream_id": "stream-a",
        }
    )
    data = {"stream_id": "stream-a", "data_id": "data-a"}
    error = ArenaTaskFailedError(
        task_id="task-a",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task-a",
            status="HARNESS_FAILED",
            score=0.0,
            raw={"failure": "context_overflow"},
        ),
    )

    async def persist_result() -> None:
        await workflow.record_failure_disposition(data, error, "model_failure_zero")
        await workflow.persist_episode_result(data, 0.0)

    asyncio.run(persist_result())

    dump_file = next((tmp_path / "arena-results").glob("arena_results_*.jsonl"))
    records = [json.loads(line) for line in dump_file.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["status"] == "HARNESS_FAILED"
    assert records[0]["arena_score"] == 0.0
    assert records[0]["training_score"] == 0.0
    assert records[0]["raw"] == {"failure": "context_overflow"}


def test_core_tool_budget_failure_audits_zero_after_proxy_classification(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_result_dump_dir": str(tmp_path / "arena-results"),
            "stream_id": "stream-a",
        }
    )
    data = {"stream_id": "stream-a", "data_id": "data-a"}
    error = _core_tool_budget_failure_error()
    disposition = workflow.classify_proxy_failure(
        error, context_overflow=False, interaction_count=2
    )

    async def persist_episode() -> None:
        await workflow.record_failure_disposition(data, error, disposition)
        await workflow.persist_episode_result(data, 0.0)

    asyncio.run(persist_episode())

    dump_file = next((tmp_path / "arena-results").glob("arena_results_*.jsonl"))
    records = [json.loads(line) for line in dump_file.read_text().splitlines()]
    assert len(records) == 1
    assert records[0]["status"] == "HARNESS_FAILED"
    assert records[0]["arena_score"] == 0.0
    assert records[0]["training_score"] == 0.0


def test_workflow_audits_rejected_failure_without_training_reward(
    monkeypatch, tmp_path
):
    """System failures remain distinguishable from trainable zero rewards."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_result_dump_dir": str(tmp_path / "arena-results"),
            "stream_id": "stream-a",
        }
    )
    data = {"stream_id": "stream-a", "data_id": "data-a"}
    error = ArenaTaskFailedError(
        task_id="task-a",
        status="SETUP_FAILED",
        result=ArenaTaskResult(
            task_id="task-a",
            status="SETUP_FAILED",
            score=0.0,
            raw={"failure": "sandbox"},
        ),
    )

    asyncio.run(
        workflow.record_failure_disposition(data, error, "system_failure_reject")
    )

    dump_file = next((tmp_path / "arena-results").glob("arena_results_*.jsonl"))
    record = json.loads(dump_file.read_text())
    assert record["status"] == "SETUP_FAILED"
    assert record["training_score"] is None


def test_workflow_audits_terminal_result_when_transform_fails(monkeypatch, tmp_path):
    """A bad local transform must not discard an already-computed Arena result."""
    stats_tracker.export_all(reset=True)
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    monkeypatch.setenv("ARENA_LLM_API_KEY", "llm-key")
    monkeypatch.setattr(
        "examples.arena.arena_agent.import_from_string",
        lambda _path: lambda _reward, _data: float("nan"),
    )
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_result_dump_dir": str(tmp_path / "arena-results"),
            "arena_streams": [
                {
                    "name": "a",
                    "stream_id": "stream-a",
                    "reward_transform_fn": "transform.bad",
                }
            ],
        }
    )

    async def register(**_kwargs):
        return "https://arena.example/api", "model-a"

    async def launch(**kwargs):
        kwargs["on_launch_success"]("task-a")
        return ArenaTaskResult(
            task_id="task-a",
            status="DONE",
            score=0.5,
            raw={"grader": "complete"},
        )

    async def delete(*_args, **_kwargs):
        return None

    monkeypatch.setattr(workflow.client, "register_llm_proxy_async", register)
    monkeypatch.setattr(workflow.client, "launch_one_task_result", launch)
    monkeypatch.setattr(workflow.client, "delete_llm_proxy_async", delete)

    with pytest.raises(ValueError, match="non-finite"):
        asyncio.run(
            workflow.run(
                {
                    "arena_stream_name": "a",
                    "stream_id": "stream-a",
                    "data_id": "data-a",
                },
                base_url="http://rollout-proxy",
                api_key="session-key",
            )
        )

    dump_file = next((tmp_path / "arena-results").glob("arena_results_*.jsonl"))
    dump_record = json.loads(dump_file.read_text(encoding="utf-8"))
    assert dump_record["raw"] == {"grader": "complete"}
    assert dump_record["training_score"] is None
    stats = stats_tracker.export_all(reset=True)
    assert stats["rollout/arena/terminal_success"] == 1.0
    assert stats["rollout/arena/result_processing_success"] == 0.0


@pytest.mark.parametrize(
    "raw",
    [
        None,
        {"astrocode_report": {"case": {"resolved": True}}},
        {"exit_code": 0, "reward_txt": "1"},
        ["grader", "specific"],
    ],
)
def test_task_result_preserves_heterogeneous_raw(monkeypatch, raw):
    """Different grader payloads should not affect top-level score parsing."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"task_id": "task-1", "status": "PENDING"})
        return httpx.Response(
            200,
            json={
                "task_id": "task-1",
                "status": "DONE",
                "score": 0.25,
                "raw": raw,
                "artifacts_uri": "oss://artifact",
                "trace_id": "trace-1",
                "computed_at": "2026-08-17T00:00:00Z",
            },
        )

    async def launch():
        client = ArenaOpenAPIClient(base_url="https://arena.example", poll_interval=0.0)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http_client:
            return await client.launch_one_task_result(
                stream_id="stream-1",
                data_id="data-1",
                model_name="model-1",
                proxy_base_url="http://proxy",
                proxy_api_key="key",
                client=http_client,
            )

    result = asyncio.run(launch())

    assert result.score == pytest.approx(0.25)
    assert result.raw == raw
    assert result.trace_id == "trace-1"


@pytest.mark.parametrize(
    "payload",
    [
        0.25,
        {"data": {"status": "DONE", "score": 0.25}},
        {"result": {"output": {"status": "DONE", "score": 0.25}}},
    ],
)
def test_task_result_accepts_legacy_control_envelopes(monkeypatch, payload):
    """Known control envelopes remain compatible without inspecting raw."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    async def launch():
        client = ArenaOpenAPIClient(base_url="https://arena.example")
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http_client:
            return await client.launch_one_task_result(
                stream_id="stream-1",
                data_id="data-1",
                model_name="model-1",
                proxy_base_url="http://proxy",
                proxy_api_key="key",
                client=http_client,
            )

    result = asyncio.run(launch())

    assert result.status == "DONE"
    assert result.score == pytest.approx(0.25)


def test_result_dump_rejects_symlinked_directory(monkeypatch, tmp_path):
    """A sudo-launched audit writer must not follow attacker-controlled links."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")
    stats_tracker.export_all(reset=True)
    target = tmp_path / "target"
    target.mkdir()
    dump_link = tmp_path / "arena-results"
    dump_link.symlink_to(target, target_is_directory=True)
    workflow = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_result_dump_dir": str(dump_link),
            "stream_id": "stream-a",
        }
    )

    asyncio.run(
        workflow._dump_task_result(
            {"stream_id": "stream-a", "data_id": "data-a"},
            workflow.stream_configs["default"],
            ArenaTaskResult(task_id="task-a", status="DONE", score=1.0),
            training_score=1.0,
        )
    )

    assert list(target.iterdir()) == []
    stats = stats_tracker.export_all(reset=True)
    assert stats["rollout/arena/result_dump_success"] == 0.0


def test_task_result_does_not_extract_score_from_raw(monkeypatch):
    """A grader-local score field must not replace a missing envelope score."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"task_id": "task-1", "status": "PENDING"})
        return httpx.Response(
            200,
            json={
                "task_id": "task-1",
                "status": "DONE",
                "raw": {"score": 1.0, "reward": 1.0},
            },
        )

    async def launch():
        client = ArenaOpenAPIClient(base_url="https://arena.example", poll_interval=0.0)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http_client:
            await client.launch_one_task(
                stream_id="stream-1",
                data_id="data-1",
                model_name="model-1",
                proxy_base_url="http://proxy",
                proxy_api_key="key",
                client=http_client,
            )

    with pytest.raises(ArenaAPIError, match="top-level 'score'"):
        asyncio.run(launch())


def test_failed_task_retains_raw_in_typed_error(monkeypatch):
    """Failure diagnostics should survive without becoming reward zero."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "arena-token")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"task_id": "task-1", "status": "PENDING"})
        return httpx.Response(
            200,
            json={
                "task_id": "task-1",
                "status": "HARNESS_FAILED",
                "score": 0,
                "raw": {"error": "grader failed", "arca": {}},
            },
        )

    async def launch():
        client = ArenaOpenAPIClient(base_url="https://arena.example", poll_interval=0.0)
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        ) as http_client:
            await client.launch_one_task(
                stream_id="stream-1",
                data_id="data-1",
                model_name="model-1",
                proxy_base_url="http://proxy",
                proxy_api_key="key",
                client=http_client,
            )

    with pytest.raises(ArenaTaskFailedError) as exc_info:
        asyncio.run(launch())

    assert exc_info.value.result is not None
    assert exc_info.value.result.raw == {"error": "grader failed", "arca": {}}


def test_swe_identity_reward_preserves_partial_scores_and_rejects_invalid_values():
    from examples.arena.reward_transforms import identity_reward

    assert identity_reward(0.4, {}, reward_threshold=0.98) == 0.4
    for value in (float("nan"), float("inf"), -0.1, 1.1):
        with pytest.raises(ValueError, match="within"):
            identity_reward(value, {})


@pytest.fixture
def native_model_failure_receipt():
    return {
        "nativeRlReceiptVersion": 1,
        "nativeExecutionHealthy": True,
        "nativeExportHealthy": True,
        "status": "ERROR",
        "trajectoryHealth": "healthy",
        "nativeStopReason": "completed",
        "nativeFailure": None,
        "exportedRunCount": 2,
        "runTerminals": {"main": "run.failed", "child": "run.completed"},
        "runFailures": [
            {
                "runId": "main",
                "error": {
                    "code": "RUNTIME_EXECUTION_FAILED",
                    "details": {
                        "runtimeFailure": {
                            "code": "DSH_PUBLIC_ANSWER_MISSING",
                            "reason": "public_answer_missing",
                        }
                    },
                },
            }
        ],
    }


def _native_failure_disposition(
    raw, *, status="HARNESS_FAILED", interactions=1, context_overflow=False
):
    error = ArenaTaskFailedError(
        task_id="native-task",
        status=status,
        result=ArenaTaskResult(
            task_id="native-task", status=status, score=0.0, raw=raw
        ),
    )
    return ArenaStreamAgentWorkflow.classify_proxy_failure(
        error,
        context_overflow=context_overflow,
        interaction_count=interactions,
    )


def test_native_model_failure_healthy_receipt_keeps_zero(native_model_failure_receipt):
    assert (
        _native_failure_disposition(native_model_failure_receipt)
        == "model_failure_zero"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("nativeRlReceiptVersion", None),
        ("nativeExecutionHealthy", False),
        ("nativeExecutionHealthy", 1),
        ("nativeExportHealthy", False),
        ("status", "OK"),
        ("trajectoryHealth", "degraded"),
        ("nativeStopReason", "cancelled"),
        ("nativeFailure", {"code": "PROVIDER_FAILED"}),
        ("exportedRunCount", 3),
        ("runTerminals", {"main": "run.failed", "child": "run.cancelled"}),
        ("runTerminals", {"main": "run.failed", "child": "run.failed"}),
        ("runFailures", []),
        ("runFailures", [None]),
    ],
)
def test_native_failure_incomplete_or_system_receipt_rejected(
    native_model_failure_receipt,
    field,
    value,
):
    native_model_failure_receipt[field] = value
    assert (
        _native_failure_disposition(native_model_failure_receipt)
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "duplicate",
        "unknown_run",
        "outer_code",
        "native_code",
        "reason",
        "missing_details",
        "log_only",
    ],
)
def test_native_failure_malformed_attribution_rejected(
    native_model_failure_receipt, mutation
):
    raw = native_model_failure_receipt
    failure = raw["runFailures"][0]
    if mutation == "duplicate":
        raw["runFailures"].append(failure)
    elif mutation == "unknown_run":
        failure["runId"] = "unknown"
    elif mutation == "outer_code":
        failure["error"]["code"] = "SYSTEM_FAILURE"
    elif mutation == "native_code":
        failure["error"]["details"]["runtimeFailure"]["code"] = "PROVIDER_FAILED"
    elif mutation == "reason":
        failure["error"]["details"]["runtimeFailure"]["reason"] = "timeout"
    elif mutation == "missing_details":
        failure["error"].pop("details")
    else:
        raw = {"error": "DSH_PUBLIC_ANSWER_MISSING public_answer_missing"}
    assert _native_failure_disposition(raw) == "unknown_failure_reject"


def test_native_failure_without_interactions_rejected(native_model_failure_receipt):
    assert (
        _native_failure_disposition(native_model_failure_receipt, interactions=0)
        == "unknown_failure_reject"
    )


def test_native_failure_system_status_takes_precedence(native_model_failure_receipt):
    assert (
        _native_failure_disposition(native_model_failure_receipt, status="SETUP_FAILED")
        == "system_failure_reject"
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("interaction_count", [0, 3])
def test_grader_error_is_system_failure_even_with_model_evidence(
    context_overflow, interaction_count, native_model_failure_receipt
):
    """An evaluator ERROR cannot be rescued by model failure evidence."""
    error = ArenaTaskFailedError(
        task_id="task-1",
        status="ERROR",
        result=ArenaTaskResult(
            task_id="task-1",
            status="ERROR",
            score=0.0,
            raw=native_model_failure_receipt,
        ),
    )
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error,
            context_overflow=context_overflow,
            interaction_count=interaction_count,
        )
        == "system_failure_reject"
    )


@pytest.mark.parametrize(
    "message",
    [
        "shared model request budget exhausted",
        "model stopped without visible output or tool calls",
        "tool calls and finish reason disagree",
        "invalid tool name",
    ],
)
def test_unattributed_native_harness_error_is_not_a_model_zero(message):
    """Native exit code 1 alone does not establish healthy model attribution."""
    raw = {
        "error": f"harness: harness agent phase exited with code 1: {message}",
        "harness": {"exit_code": 1, "phase": "agent", "result_status": "ERROR"},
    }
    assert _native_failure_disposition(raw) == "unknown_failure_reject"


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("status", ["HARNESS_FAILED", "TIMEOUT", "NO_OUTPUT"])
def test_native_healthy_model_failure_requires_consistent_status(
    native_model_failure_receipt, status, context_overflow
):
    """Only a completed Harness model failure has enough evidence for recovery."""
    assert _native_failure_disposition(
        native_model_failure_receipt,
        status=status,
        context_overflow=context_overflow,
    ) == (
        "model_failure_zero" if status == "HARNESS_FAILED" else "unknown_failure_reject"
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize(
    "signal",
    [
        {"outcome": {"code": "AGENT_MAX_TURNS_EXCEEDED"}},
        {"outcome_code": "AGENT_MAX_TURNS_EXCEEDED"},
        {"outcome_code": "SYSTEM_FAILURE"},
        {"error": "GAMEAGENT_OUTCOME_CODE=AGENT_MAX_TURNS_EXCEEDED"},
        {
            "error": "harness: harness agent phase exited with code 1: "
            "harness: agent phase error: claude reported error:"
        },
    ],
)
@pytest.mark.parametrize(
    "health_field", [None, "nativeExecutionHealthy", "nativeExportHealthy"]
)
def test_native_receipt_conflicting_formats_never_recover(
    native_model_failure_receipt, signal, health_field, context_overflow
):
    """Neither healthy nor unhealthy receipts may hide conflicting format signals."""
    raw = native_model_failure_receipt
    raw.update(signal)
    if health_field is not None:
        raw[health_field] = False
    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow)
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize(
    "field",
    [
        "nativeRlReceiptVersion",
        "nativeExecutionHealthy",
        "nativeExportHealthy",
        "status",
        "trajectoryHealth",
        "nativeStopReason",
        "nativeFailure",
        "exportedRunCount",
        "runTerminals",
        "runFailures",
    ],
)
def test_native_receipt_missing_evidence_never_recovers(
    native_model_failure_receipt, field, context_overflow
):
    """Every health and attribution field is required, even with local overflow."""
    raw = native_model_failure_receipt
    raw.pop(field)
    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow)
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("nativeRlReceiptVersion", True),
        ("nativeRlReceiptVersion", 1.0),
        ("nativeRlReceiptVersion", 2),
        ("exportedRunCount", 2.0),
    ],
)
def test_native_receipt_invalid_numeric_contract_rejected(
    native_model_failure_receipt, field, value
):
    """Python numeric equality must not accept malformed versions or counts."""
    native_model_failure_receipt[field] = value
    assert (
        _native_failure_disposition(native_model_failure_receipt)
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("status", ["HARNESS_FAILED", "TIMEOUT", "NO_OUTPUT"])
@pytest.mark.parametrize("raw", [None, {}, [], {"nativeExportHealthy": False}])
def test_failure_without_health_evidence_never_recovers(status, raw, context_overflow):
    """Unknown results and infrastructure evidence cannot become training zeros."""
    assert (
        _native_failure_disposition(
            raw, status=status, context_overflow=context_overflow
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "raw,expected",
    [
        ({"nativeRlReceiptVersion": None}, "native"),
        ({"runFailures": []}, "native"),
        ({"harness": "AReaLHarness", "exit_code": 1}, "native"),
        ({"outcome": None}, "gameagent"),
        ({"error": "GAMEAGENT_OUTCOME_CODE=invalid"}, "gameagent"),
        ({"error": "gameagent.envarena: starting GameAgent gateway"}, "gameagent"),
        (
            {
                "error": "harness: harness agent phase exited with code 1: "
                "harness: agent phase error: claude reported error:"
            },
            "legacy-claude",
        ),
        (
            {
                "error": "harness: harness agent phase exited with code 1: "
                "running task lifecycle (claude=/tmp/runtime/claude, session=test)"
            },
            "legacy-claude",
        ),
        (
            {
                "error": "harness: harness agent phase exited with code 1: "
                "running task lifecycle (runner=/tmp/runtime/runner)"
            },
            None,
        ),
        (
            {"nativeExportHealthy": False, "outcome_code": "AGENT_MAX_TURNS_EXCEEDED"},
            None,
        ),
        (
            {
                "outcome": {},
                "error": "harness: harness agent phase exited with code 1: "
                "harness: agent phase error: claude reported error:",
            },
            None,
        ),
        ({}, None),
    ],
)
def test_harness_format_detection_does_not_depend_on_admission(raw, expected):
    """Malformed receipts keep their family; multiple families are ambiguous."""
    assert ArenaStreamAgentWorkflow._harness_result_format(raw) == expected


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize(
    "raw",
    [
        {"outcome": None, "error": "GAMEAGENT_OUTCOME_CODE=AGENT_MAX_TURNS_EXCEEDED"},
        {
            "outcome": {"code": "SYSTEM_FAILURE"},
            "outcome_code": "AGENT_MAX_TURNS_EXCEEDED",
        },
        {"outcome": {"code": "AGENT_MAX_TURNS_EXCEEDED"}, "outcome_code": None},
        {
            "outcome_code": "AGENT_MAX_TURNS_EXCEEDED",
            "error": "GAMEAGENT_OUTCOME_CODE=LLM_RESPONSE_FAILED",
        },
        {
            "error": "GAMEAGENT_OUTCOME_CODE=AGENT_MAX_TURNS_EXCEEDED\nGAMEAGENT_OUTCOME_CODE=invalid"
        },
        {"outcome_code": "AGENT_MAX_TURNS_EXCEEDED", "trajectoryHealth": "degraded"},
        {
            "outcome_code": "AGENT_MAX_TURNS_EXCEEDED",
            "failure": {"code": "EXPORT_FAILED"},
        },
        {"outcome_code": "AGENT_MAX_TURNS_EXCEEDED", "status": "OK"},
        {
            "outcome_code": "AGENT_MAX_TURNS_EXCEEDED",
            "error": "export failed: no space left",
        },
        {
            "outcome_code": "AGENT_MAX_TURNS_EXCEEDED",
            "error": "HTTP 503 service unavailable",
        },
    ],
)
def test_gameagent_conflicting_or_unhealthy_evidence_rejected(raw, context_overflow):
    """No representation or earlier overflow rescues conflicting evidence."""
    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow)
        == "unknown_failure_reject"
    )


def test_gameagent_consistent_repeated_outcomes_keep_zero():
    """Structured fields and repeated matching log markers are one outcome."""
    raw = {
        "outcome": {"code": "AGENT_MAX_TURNS_EXCEEDED"},
        "outcome_code": "AGENT_MAX_TURNS_EXCEEDED",
        "error": "GAMEAGENT_OUTCOME_CODE=AGENT_MAX_TURNS_EXCEEDED\n" * 2,
    }
    assert _native_failure_disposition(raw) == "model_failure_zero"


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize(
    "reason,model_error",
    [
        ("Prompt is too long", True),
        ("Maximum context length is 8192 tokens", True),
        ("Maximum context length is 500 tokens", True),
        ("Reached max turns", True),
        ("Max turns exceeded", True),
        ("", None),
        ("Invalid API key", False),
        ("Rate limit exceeded", False),
        ("HTTP 503 service unavailable; prompt too long", False),
        ("Connection reset", False),
        ("Request timed out", False),
        ("Export failed after max turns exceeded", False),
        ("An unspecified error occurred", False),
    ],
)
def test_claude_failure_requires_specific_model_reason(
    reason, model_error, context_overflow
):
    """The Claude envelope identifies the format, not automatically the cause."""
    raw = {
        "error": "harness: harness agent phase exited with code 1: "
        "harness: agent phase error: claude reported error: " + reason
    }
    expected = (
        "model_failure_zero"
        if (model_error is True or (model_error is None and context_overflow))
        else "unknown_failure_reject"
    )
    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow) == expected
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("log_prefix", ["", "2026/09/23 12:00:00 "])
@pytest.mark.parametrize("collect_hook", [False, True])
@pytest.mark.parametrize(
    "reason,model_error",
    [
        ("", None),
        ("\n", None),
        ("Prompt is too long", True),
        ("\nPrompt is too long", True),
        ("\nAn unspecified error occurred", False),
    ],
)
def test_claude_failure_followed_by_lifecycle_logs_preserves_attribution(
    reason, model_error, log_prefix, collect_hook, context_overflow
):
    """EnvArena collects and repeats the agent error after logging its reason."""
    collect_log = (
        f"{log_prefix}harness: running collect hook\nCollected 2 artifacts\n"
        if collect_hook
        else ""
    )
    raw = {
        "error": "harness: harness agent phase exited with code 1: "
        f"{log_prefix}harness: agent phase error: claude reported error: {reason}\n"
        f"{collect_log}"
        f"{log_prefix}harness: claude reported error: {reason}"
    }
    expected = (
        "model_failure_zero"
        if model_error is True or (model_error is None and context_overflow)
        else "unknown_failure_reject"
    )

    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow) == expected
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("reason", ["", "Prompt is too long"])
def test_claude_failure_truncated_collect_log_is_rejected(reason, context_overflow):
    """A log prefix cannot establish whether the collect phase later failed."""
    full_log = (
        f"harness: agent phase error: claude reported error: {reason}\n"
        "harness: running collect hook\n"
        "Collecting artifact " + "x" * 800 + "\n"
        "harness: collect phase error: collect hook: exit status 1\n"
        f"harness: claude reported error: {reason}"
    )
    raw = {
        "error": "harness: harness agent phase exited with code 1: " + full_log[:800]
    }

    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow)
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("reason", ["", "Prompt is too long"])
def test_claude_failure_followed_by_collect_error_is_rejected(reason, context_overflow):
    """A system failure after the agent error still vetoes model recovery."""
    raw = {
        "error": "harness: harness agent phase exited with code 1: "
        f"harness: agent phase error: claude reported error: {reason}\n"
        "harness: running collect hook\n"
        "harness: collect phase error: collect hook: exit status 1\n"
        f"harness: claude reported error: {reason}"
    }

    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow)
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("reason", ["", "Prompt is too long"])
def test_claude_failure_conflicting_terminal_error_is_rejected(
    reason, context_overflow
):
    raw = {
        "error": "harness: harness agent phase exited with code 1: "
        f"2026/09/23 12:00:00 harness: agent phase error: claude reported error: {reason}\n"
        "2026/09/23 12:00:00 harness: claude reported error: An unspecified error occurred"
    }

    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow)
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize("context_overflow", [False, True])
def test_claude_failure_collect_output_does_not_supply_model_reason(context_overflow):
    raw = {
        "error": "harness: harness agent phase exited with code 1: "
        "harness: agent phase error: claude reported error:\n"
        "harness: running collect hook\n"
        "Archived previous result: Prompt is too long\n"
        "harness: claude reported error:"
    }
    expected = "model_failure_zero" if context_overflow else "unknown_failure_reject"

    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow) == expected
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize(
    "raw",
    [
        # Sanitized shapes observed in production results/trajectory artifacts.
        {
            "error": "harness: harness agent phase exited with code 1: "
            "harness: running setup hook\nSelecting previously unselected package l"
        },
        {
            "error": "harness: harness agent phase exited with code 1: "
            "gameagent.envarena: starting GameAgent gateway on 127.0.0.1:18080"
        },
        {
            "error": "harness: harness agent phase exited with code 1: "
            "harness: agent phase error: claude exited: exit status 87: wrapper: starting claude"
        },
        {
            "harness": "AReaLHarness",
            "exit_code": 1,
            "run_completed": 0,
            "failure": None,
        },
        {
            "status": "ERROR",
            "runner_status": "ERROR",
            "finish_reason": "error",
            "error_summary": {
                "kind": "agent",
                "message": "unexpected finish_reason: error",
            },
        },
    ],
)
def test_observed_incomplete_trajectory_evidence_rejected(raw, context_overflow):
    """A startup log, exit code, or unattributed run error is not model attribution."""
    assert (
        _native_failure_disposition(raw, context_overflow=context_overflow)
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize(
    "signal",
    [
        {"failure": {"code": "EXPORT_FAILED"}},
        {"error": "LLM_RESPONSE_FAILED"},
        {"error": "HTTP 503 service unavailable"},
    ],
)
def test_healthy_native_receipt_cannot_hide_explicit_system_failure(
    native_model_failure_receipt, signal, context_overflow
):
    """Explicit contradictory failures veto even an otherwise complete receipt."""
    native_model_failure_receipt.update(signal)
    assert (
        _native_failure_disposition(
            native_model_failure_receipt, context_overflow=context_overflow
        )
        == "unknown_failure_reject"
    )


def _provider_context_failure_error(source="provider_stream"):
    error = _core_context_failure_error()
    outcome = {
        "code": "LLM_CONTEXT_WINDOW_EXCEEDED",
        "class": "agent",
        "source": source,
        "details": {
            "code": "context_length_exceeded",
            "errorShape": "object",
            "errorType": "context_length_exceeded",
            "eventType": "error",
            "reason": None,
        },
    }
    error.result.raw["outcome"] = outcome
    error.harness_result["error"][0] = {
        "message": "provider stream error: context_length_exceeded",
        "outcome": outcome.copy(),
    }
    error.harness_result["raw"]["outcome"] = outcome.copy()
    return error


def _current_core_context_failure_error(reason="compaction is disabled"):
    error = _core_context_failure_error()
    details = {"estimatedTokens": 189066, "inputLimit": 188416, "reason": reason}
    error.result.raw["outcome"]["details"] = details
    for outcome in (
        error.harness_result["error"][0]["outcome"],
        error.harness_result["raw"]["outcome"],
    ):
        outcome["details"] = details.copy()
    error.harness_result["error"][0]["message"] = (
        f"context window limit exceeded: {reason} "
        "(189066 estimated tokens / 188416 input tokens)"
    )
    return error


def _whitebox_deadline_error():
    error = _core_context_failure_error()
    error.result = replace(
        error.result,
        raw={
            "error": "harness agent phase exited with code 1",
            "harness": {"phase": "agent", "exit_code": 1},
        },
    )
    error.harness_result = None
    error.whitebox_lifecycle = {
        "schema": "whitebox-runner-lifecycle/v1",
        "status": "INTERRUPTED",
        "trigger": "BRIDGE_EXECUTION_DEADLINE",
        "native_exit_code": -9,
        "remaining_pids": [],
        "native_receipt_synthesized": False,
    }
    return error


@pytest.mark.parametrize("failure", ["tool_argument_budget", "empty_completion", None])
def test_arena_failure_reason_rates_include_successes_in_denominator(
    monkeypatch, failure
):
    """Dedicated cause rates count every terminal task, including successful ones."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    agent = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": "https://arena.example",
            "arena_streams": [{"name": "test", "stream_id": "stream"}],
        }
    )
    metrics = {}
    monkeypatch.setattr(
        "examples.arena.arena_agent._record_arena_metrics",
        lambda **values: metrics.update(values),
    )
    if failure == "tool_argument_budget":
        error = _core_tool_argument_budget_failure_error()
    elif failure == "empty_completion":
        error = _core_model_failure_error(
            "LLM_RESPONSE_FAILED",
            "empty_completion",
            "model stopped without visible output or tool calls",
        )
    else:
        error = None
    result = (
        error.result
        if error
        else ArenaTaskResult(task_id="success", status="OK", score=0.5)
    )
    agent._task_result.set(result)
    agent._record_attempt_metrics({}, error)
    for reason in ("tool_call_argument_bytes_exceeded", "empty_completion"):
        expected = "tool_argument_budget" if reason.startswith("tool_call") else reason
        assert metrics[f"harness_error/{reason}"] == float(failure == expected)
    metadata = agent.get_episode_metadata()
    assert metadata.get("harness_failure_reason") == (
        "tool_call_argument_bytes_exceeded"
        if failure == "tool_argument_budget"
        else failure
    )
