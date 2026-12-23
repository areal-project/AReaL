# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the registered environment and its real v1 proxy dispatch."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from examples.arena.arena_agent import ArenaBackend
from examples.arena.arena_client import (
    ArenaAPIError,
    ArenaTaskFailedError,
    ArenaTaskResult,
)
from tests.test_env_api import _FakeProxyClient, _patch_proxy_workflow

from areal.api import ENV_REGISTRY, EnvBackend, EpisodeOutcome, ProxyEndpoint
from areal.experimental.openai.proxy.server import (
    derive_session_gateway_api_key,
    derive_session_gateway_token,
)
from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
from areal.utils import stats_tracker


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    instance = ENV_REGISTRY.create(
        "arena", econfig={"arena_base_url": "https://arena.example", "stream_id": "s"}
    )
    assert isinstance(instance, EnvBackend)
    assert isinstance(instance, ArenaBackend)
    assert instance.name == "arena"
    yield instance
    stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
async def test_inline_backend_supplies_gateway_credentials_and_exports_metadata(
    backend, monkeypatch
):
    proxy = _FakeProxyClient()
    _patch_proxy_workflow(monkeypatch, proxy)
    backend.llm_route_mode = "session_gateway"
    engine = object()
    task = {"stream_id": "s", "data_id": "task"}

    async def run(row, **kwargs):
        assert row == task
        assert kwargs["worker_runtime"] is engine
        assert kwargs["api_key"] == proxy.session_api_key
        assert kwargs["proxy_gateway_api_key"] == derive_session_gateway_api_key(
            "admin"
        )
        assert kwargs["proxy_session_token"] == derive_session_gateway_token(
            "admin", proxy.session_id
        )
        backend._task_result.set(ArenaTaskResult("task-1", "DONE", 0.8))
        return 0.75

    monkeypatch.setattr(backend, "_run_task", run)
    episode = AsyncMock(wraps=backend.run_episode)
    monkeypatch.setattr(backend, "run_episode", episode)
    metadata = Mock(wraps=backend.get_episode_metadata)
    monkeypatch.setattr(backend, "get_episode_metadata", metadata)
    workflow = OpenAIProxyWorkflow(
        mode="inline",
        agent=backend,
        proxy_addr="http://proxy.local",
        admin_api_key="admin",
        export_style="concat",
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    result = await workflow.arun_episode(engine, task)
    episode.assert_not_awaited()
    metadata.assert_called_once_with()
    interaction = result["completion-1"]
    assert interaction.reward == 0.75
    assert interaction.metadata["arena_task_id"] == "task-1"
    assert interaction.metadata["arena_status"] == "DONE"
    assert interaction.metadata["session_id"] == proxy.session_id
    assert interaction.metadata["harness_failed"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error,reason",
    [
        (ArenaTaskFailedError("task-2", "EVAL_FAILED"), "EVAL_FAILED"),
        (ArenaAPIError("private service details"), "ArenaAPIError"),
        (TimeoutError(), "TimeoutError"),
    ],
)
async def test_backend_unscored_service_failures(backend, monkeypatch, error, reason):
    monkeypatch.setattr(backend, "_run_task", AsyncMock(side_effect=error))
    proxy = ProxyEndpoint("http://proxy.local", "key", "session")
    outcome = await backend.run_episode({}, proxy)
    assert isinstance(outcome, EpisodeOutcome)
    assert outcome.status == "env_error"
    assert outcome.reason == reason
    assert outcome.reward is None
    assert "private service details" not in str(outcome.metadata)


@pytest.mark.asyncio
async def test_backend_cancellation_propagates_and_close_releases_local_resources(
    backend, monkeypatch
):
    monkeypatch.setattr(
        backend, "_run_task", AsyncMock(side_effect=asyncio.CancelledError())
    )
    close = Mock()
    monkeypatch.setattr(backend._local_session_gateway_registry, "close", close)
    with pytest.raises(asyncio.CancelledError):
        await backend.run_episode(
            {}, ProxyEndpoint("http://proxy.local", "key", "session")
        )
    await backend.aclose()
    close.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,raw,expected",
    [
        ("HARNESS_FAILED", {"outcome_code": "AGENT_MAX_TURNS_EXCEEDED"}, "model_error"),
        ("HARNESS_FAILED", {"error": "HTTP 503 service unavailable"}, "env_error"),
        ("SETUP_FAILED", {"outcome_code": "AGENT_MAX_TURNS_EXCEEDED"}, "env_error"),
    ],
)
async def test_terminal_failure_preserves_task_identity_and_attribution(
    backend, monkeypatch, status, raw, expected
):
    result = ArenaTaskResult("remote-task", status, 0.0, raw=raw)
    error = ArenaTaskFailedError(result.task_id, status, result=result)
    monkeypatch.setattr(backend, "_run_task", AsyncMock(side_effect=error))
    outcome = await backend.run_episode(
        {}, ProxyEndpoint("http://proxy.local", "key", "session")
    )
    assert outcome.status == expected
    assert outcome.metadata["arena_task_id"] == result.task_id
    assert outcome.metadata["arena_status"] == status
    assert outcome.reward is None
    assert "raw" not in outcome.metadata
