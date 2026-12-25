# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pytest

from areal.api.env_api import (
    EnvBackend,
    EnvRegistry,
    EpisodeOutcome,
    ProxyEndpoint,
)
from areal.experimental.openai.proxy import workflow as workflow_module
from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow, _wrap_run
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra import workflow_context
from areal.infra.workflow_context import WorkflowContext
from areal.utils import stats_tracker


class _FakeProxyClient:
    def __init__(
        self,
        *,
        interaction_count: int = 1,
        context_overflow: bool = False,
        invalid_tool_json: bool = False,
        system_error: bool = False,
    ) -> None:
        self.session_api_key = "sk-sess-test"
        self.session_id = "sess-test-1"
        self.interaction_count = interaction_count
        self.context_overflow = context_overflow
        self.invalid_tool_json = invalid_tool_json
        self.model_execution_timeout = False
        self.system_error = system_error
        self.last_reward: float | None = None
        self.per_completion_rewards: dict[str, float] = {}
        self.interaction = InteractionWithTokenLogpReward(reward=None)

    async def __aenter__(self) -> _FakeProxyClient:
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    async def set_last_reward(self, reward: float, *, final_task_reward: bool) -> None:
        assert final_task_reward
        self.last_reward = reward
        self.interaction.reward = reward

    async def set_reward(self, completion_id: str, reward: float) -> None:
        self.per_completion_rewards[completion_id] = reward
        self.interaction.reward = reward

    async def export_interactions(self, **kwargs: Any) -> dict[str, Any]:
        if self.interaction_count == 0:
            return {}
        return {"completion-1": self.interaction}


class _StubBackend:
    """Plain class satisfying EnvBackend Protocol without inheritance."""

    name = "stub"

    def __init__(self, outcome: EpisodeOutcome | None = None) -> None:
        self._outcome = outcome or EpisodeOutcome(reward=1.0)
        self.seen_proxies: list[ProxyEndpoint] = []

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        self.seen_proxies.append(proxy)
        return self._outcome

    async def aclose(self) -> None:
        return None


def test_episode_outcome_and_proxy_endpoint_validation():
    with pytest.raises(ValueError, match="reward is required"):
        EpisodeOutcome(status="ok", reward=None)

    with pytest.raises(ValueError, match="finite"):
        EpisodeOutcome(reward=float("nan"))

    with pytest.raises(ValueError, match="status must be one of"):
        EpisodeOutcome(status="invalid", reward=1.0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="base_url"):
        ProxyEndpoint(base_url="", api_key="k", session_id="s")


def test_env_registry_register_and_lazy_resolve():
    registry = EnvRegistry()
    registry.register("stub_cls", _StubBackend)
    registry.register("stub_lazy", "tests.test_env_api:_StubBackend")

    assert registry.list_backends() == ["stub_cls", "stub_lazy"]
    assert registry.get("stub_cls") is _StubBackend
    assert registry.get("stub_lazy") is _StubBackend
    instance = registry.create("stub_lazy")
    assert isinstance(instance, EnvBackend)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("stub_cls", _StubBackend)

    with pytest.raises(KeyError, match="Unknown env backend"):
        registry.get("missing")


def _patch_proxy_workflow(monkeypatch, client: _FakeProxyClient) -> None:
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: client
    )
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    monkeypatch.setattr(
        workflow_context, "get_httpx_client", AsyncMock(return_value=object())
    )


@pytest.mark.asyncio
async def test_proxy_workflow_inline_env_backend_ok_exports_reward_and_metadata(
    monkeypatch,
):
    client = _FakeProxyClient()
    _patch_proxy_workflow(monkeypatch, client)

    outcome = EpisodeOutcome(
        reward=0.75,
        reason="solved",
        metrics={"turns": 3.0},
        metadata={"custom_tag": "demo", "source": "outcome"},
    )
    backend = _StubBackend(outcome=outcome)
    monkeypatch.setattr(
        backend, "get_episode_metadata", lambda: {"source": "agent"}, raising=False
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=backend, proxy_addr="http://proxy.local"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    workflow_context.set(WorkflowContext(task_id=7, sample_idx=0, group_size=2))
    try:
        result = await workflow.arun_episode(None, {"task_id": "t0"})
        exported_stats = stats_tracker.export_all(reset=True)
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert result is not None
    assert client.last_reward == 0.75
    assert result["completion-1"].reward == 0.75
    assert result["completion-1"].metadata["harness_failed"] is False
    assert result["completion-1"].metadata["harness_outcome_code"] == "solved"
    assert result["completion-1"].metadata["custom_tag"] == "demo"
    assert result["completion-1"].metadata["source"] == "agent"
    assert len(backend.seen_proxies) == 1
    assert backend.seen_proxies[0].base_url == "http://proxy.local"
    assert backend.seen_proxies[0].session_id == "sess-test-1"
    assert backend.seen_proxies[0].export_style == "individual"
    assert exported_stats["rollout/turns"] == pytest.approx(3.0)


def test_proxy_workflow_init_validates_env_backend_run_episode():
    class _SyncBackend:
        name = "sync_bad"

        def run_episode(self, task: dict[str, Any], proxy: ProxyEndpoint):
            return EpisodeOutcome(reward=1.0)

    with pytest.raises(TypeError, match="run_episode"):
        OpenAIProxyWorkflow(
            mode="inline", agent=_SyncBackend(), proxy_addr="http://proxy.local"
        )

    with pytest.raises(TypeError, match="callable 'run' or 'run_episode'"):
        OpenAIProxyWorkflow(
            mode="inline", agent=object(), proxy_addr="http://proxy.local"
        )


def test_subproc_wrap_run_dispatches_env_backend():
    backend = _StubBackend(outcome=EpisodeOutcome(reward=1.0, reason="done"))
    result = _wrap_run(
        backend,
        {"task_id": "sub-1"},
        {
            "OPENAI_BASE_URL": "http://proxy.local",
            "OPENAI_API_KEY": "sk-subproc",
            "AREAL_SESSION_ID": "sess-sub-1",
            "AREAL_EXPORT_STYLE": "concat",
        },
    )
    assert isinstance(result, EpisodeOutcome)
    assert result.reward == 1.0
    assert len(backend.seen_proxies) == 1
    assert backend.seen_proxies[0].base_url == "http://proxy.local"
    assert backend.seen_proxies[0].api_key == "sk-subproc"
    assert backend.seen_proxies[0].session_id == "sess-sub-1"
    assert backend.seen_proxies[0].export_style == "concat"


@pytest.mark.asyncio
@pytest.mark.parametrize("proxy_system_error", [False, True])
async def test_proxy_workflow_episode_outcome_model_error_respects_system_veto(
    monkeypatch, proxy_system_error
):
    client = _FakeProxyClient(system_error=proxy_system_error)
    _patch_proxy_workflow(monkeypatch, client)

    backend = _StubBackend(
        outcome=EpisodeOutcome(
            status="model_error",
            reason="max_turns",
            metadata={"env_truncated": True},
        )
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=backend, proxy_addr="http://proxy.local"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    workflow_context.set(WorkflowContext(task_id=8, sample_idx=1, group_size=2))
    try:
        result = await workflow.arun_episode(None, {"task_id": "t1"})
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    if proxy_system_error:
        assert result is None
        assert client.last_reward is None
    else:
        assert result is not None
        assert client.last_reward == 0.0
        assert result["completion-1"].reward == 0.0
        assert result["completion-1"].metadata["harness_failed"] is True
        assert result["completion-1"].metadata["harness_outcome_code"] == "max_turns"
        assert result["completion-1"].metadata["env_truncated"] is True


@pytest.mark.asyncio
async def test_proxy_workflow_episode_outcome_env_error_returns_none(monkeypatch):
    client = _FakeProxyClient()
    _patch_proxy_workflow(monkeypatch, client)

    backend = _StubBackend(
        outcome=EpisodeOutcome(
            status="env_error",
            reason="sandbox_timeout",
            metrics={"env_truncated": 1.0},
        )
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=backend, proxy_addr="http://proxy.local"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    workflow_context.set(WorkflowContext(task_id=9, sample_idx=0, group_size=2))
    try:
        result = await workflow.arun_episode(None, {"task_id": "t2"})
        exported_stats = stats_tracker.export_all(reset=True)
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert result is None
    assert client.last_reward is None
    assert exported_stats["rollout/env_truncated"] == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_proxy_workflow_episode_outcome_ok_rejects_on_proxy_system_error(
    monkeypatch,
):
    client = _FakeProxyClient(system_error=True)
    client.export_interactions = AsyncMock(
        return_value={"completion-1": client.interaction}
    )
    _patch_proxy_workflow(monkeypatch, client)

    backend = _StubBackend(
        outcome=EpisodeOutcome(
            reward=1.0,
            reason="solved",
            metrics={"turns": 2.0},
        )
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=backend, proxy_addr="http://proxy.local"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    workflow_context.set(WorkflowContext(task_id=11, sample_idx=0, group_size=2))
    try:
        result = await workflow.arun_episode(None, {"task_id": "t-ok-sys-err"})
        exported_stats = stats_tracker.export_all(reset=True)
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert result is None
    client.export_interactions.assert_not_awaited()
    assert exported_stats["rollout/turns"] == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_proxy_workflow_episode_outcome_model_error_zero_interactions_records_metrics(
    monkeypatch,
):
    client = _FakeProxyClient(interaction_count=0)
    _patch_proxy_workflow(monkeypatch, client)

    backend = _StubBackend(
        outcome=EpisodeOutcome(
            status="model_error",
            reason="max_turns",
            metrics={"turns": 0.0},
        )
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=backend, proxy_addr="http://proxy.local"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    workflow_context.set(WorkflowContext(task_id=12, sample_idx=0, group_size=2))
    try:
        result = await workflow.arun_episode(None, {"task_id": "t-zero-int"})
        exported_stats = stats_tracker.export_all(reset=True)
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert result is None
    assert client.last_reward is None
    assert exported_stats["rollout/turns"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_proxy_workflow_legacy_float_agent_remains_compatible(monkeypatch):
    client = _FakeProxyClient()
    _patch_proxy_workflow(monkeypatch, client)

    class _LegacyAgent:
        async def run(self, data: dict[str, Any], **kwargs: Any) -> float:
            return 0.5

    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=_LegacyAgent(), proxy_addr="http://proxy.local"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    workflow_context.set(WorkflowContext(task_id=10, sample_idx=0, group_size=1))
    try:
        result = await workflow.arun_episode(None, {"task_id": "legacy"})
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert result is not None
    assert client.last_reward == 0.5
    assert result["completion-1"].reward == 0.5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result,system_error,overflow,invalid,probe",
    [
        (EpisodeOutcome(status="env_error"), False, False, False, True),
        (EpisodeOutcome(status="env_error"), True, False, False, False),
        (EpisodeOutcome(reward=1.0), True, False, False, False),
        (1.0, True, False, False, False),
        (1.0, True, True, False, False),
        (1.0, True, False, True, False),
        (OSError("environment"), False, False, False, True),
        (OSError("proxy transport"), True, False, False, False),
    ],
)
async def test_failed_slot_routes_only_environment_errors_to_recovery(
    monkeypatch, result, system_error, overflow, invalid, probe
):
    from unittest.mock import Mock

    from areal.infra.group_recovery import GroupRecoveryPolicy

    client = _FakeProxyClient(
        system_error=system_error, context_overflow=overflow, invalid_tool_json=invalid
    )
    client.export_interactions = AsyncMock()
    _patch_proxy_workflow(monkeypatch, client)
    backend = _StubBackend()
    backend.group_recovery = Mock(spec=GroupRecoveryPolicy)
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=backend, proxy_addr="http://proxy.local"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    run_agent = (
        AsyncMock(side_effect=result)
        if isinstance(result, Exception)
        else AsyncMock(return_value=result)
    )
    monkeypatch.setattr(workflow, "_run_agent", run_agent)
    data = {"task_id": "test"}
    stats_tracker.export_all(reset=True)
    try:
        assert await workflow.arun_episode(None, data) is None
        metrics = stats_tracker.export_all(reset=True)
        if probe:
            backend.group_recovery.handle_slot_failure.assert_awaited_once_with(
                result if isinstance(result, Exception) else None, data
            )
        else:
            backend.group_recovery.handle_slot_failure.assert_not_awaited()
        if system_error:
            for name, value in (
                ("proxy_system_error", True),
                ("context_overflow", overflow),
                ("invalid_tool_json", invalid),
            ):
                assert metrics[f"rollout/{name}"] == float(value)
        client.export_interactions.assert_not_awaited()
        assert client.last_reward is None
    finally:
        stats_tracker.export_all(reset=True)
