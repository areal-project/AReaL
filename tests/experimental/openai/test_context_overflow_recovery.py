# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from areal.api import ModelResponse
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.proxy import workflow as workflow_module
from areal.experimental.openai.proxy.proxy_gateway import CompletedSessionInfo
from areal.experimental.openai.proxy.server import (
    derive_session_gateway_api_key,
    derive_session_gateway_token,
)
from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
from areal.experimental.openai.types import (
    InteractionWithTokenLogpReward,
    concat_tensor_interactions,
    normalize_logical_rollout_rewards,
)
from areal.infra import workflow_context
from areal.infra.workflow_context import WorkflowContext
from areal.utils import stats_tracker


class _FailingAgent:
    async def run(self, data, **kwargs):
        raise RuntimeError("harness failed")


class _SuccessfulAgent:
    async def run(self, data, **kwargs):
        return 1.0


class _RecordingSuccessfulAgent(_SuccessfulAgent):
    def __init__(self):
        self.persisted_rewards = []

    async def persist_episode_result(self, data, reward):
        self.persisted_rewards.append((data, reward))


class _SystemFailingAgent(_FailingAgent):
    @staticmethod
    def classify_proxy_failure(error, *, context_overflow, interaction_count):
        return "system_failure_reject"


class _ModelFailingAgent(_FailingAgent):
    @staticmethod
    def classify_proxy_failure(error, *, context_overflow, interaction_count):
        return "model_failure_zero"


class _RecordingFailingAgent(_FailingAgent):
    def __init__(self):
        self.failure_dispositions = []
        self.persisted_rewards = []

    async def record_failure_disposition(self, data, error, disposition):
        self.failure_dispositions.append((data, error, disposition))

    async def persist_episode_result(self, data, reward):
        self.persisted_rewards.append((data, reward))


class _FakeProxyClient:
    context_overflow = True
    context_overflow_message = "prompt exceeds context window"
    system_error = False
    system_error_message = ""

    def __init__(self, *args, interaction_count: int = 1, **kwargs):
        self.session_api_key = "session-key"
        self.session_id = "session-1"
        self.interaction_count = interaction_count
        self.interaction = InteractionWithTokenLogpReward(reward=None)
        self.last_reward = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None

    async def set_last_reward(self, reward: float, *, final_task_reward: bool):
        assert final_task_reward
        self.last_reward = reward
        self.interaction.reward = reward

    async def set_reward(self, completion_id: str, reward: float):
        raise AssertionError("Per-completion rewards are not expected")

    async def export_interactions(self, **kwargs):
        if self.interaction_count == 0:
            return {}
        if kwargs.get("reset_task_reward"):
            self.interaction.reward = 0.0
        return {"completion-1": self.interaction}


@pytest.mark.asyncio
async def test_caught_system_error_cannot_be_recovered_as_context_zero(monkeypatch):
    client = _FakeProxyClient()
    client.system_error = True
    client.export_interactions = AsyncMock()
    monkeypatch.setattr(workflow_module, "OpenAIProxyClient", lambda **_: client)
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=_SuccessfulAgent())
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    try:
        with pytest.raises(RuntimeError, match="system failure"):
            await workflow.arun_episode(None, {})
        client.export_interactions.assert_not_awaited()
    finally:
        stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["context_overflow", "invalid_tool_json"])
async def test_recovered_overflow_keeps_all_eleven_siblings(monkeypatch, failure):
    from areal.api import RolloutWorkflow
    from areal.infra.remote_inf_engine import GroupedRolloutWorkflow

    client = _FakeProxyClient()
    client.context_overflow = failure == "context_overflow"
    client.invalid_tool_json = failure == "invalid_tool_json"
    monkeypatch.setattr(workflow_module, "OpenAIProxyClient", lambda **_: client)
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    proxy = OpenAIProxyWorkflow(mode="inline", agent=_FailingAgent())
    monkeypatch.setattr(proxy, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(proxy, "_record_interaction_stats", lambda *_, **__: None)
    monkeypatch.setattr(proxy, "record_episode_metrics", lambda *_, **__: None)
    completed = []

    class Episodes(RolloutWorkflow):
        async def arun_episode(self, engine, data):
            index = workflow_context.get().sample_idx
            if index == 0:
                return await proxy.arun_episode(engine, data)
            await asyncio.sleep(0)
            completed.append(index)
            return {f"peer-{index}": InteractionWithTokenLogpReward(reward=1.0)}

    grouped = GroupedRolloutWorkflow(
        Episodes(),
        group_size=12,
        min_usable_group_size=8,
        logger=MagicMock(),
        reward_normalization=False,
    )
    try:
        result = await grouped.arun_episode(None, {})
        assert sorted(completed) == list(range(1, 12))
        assert len(result) == 12
        assert result["completion-1"].reward == 0.0
    finally:
        stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["inline", "online"])
@pytest.mark.parametrize("explicit_reference", [None, 2.0])
async def test_discounted_individual_export_supplies_terminal_reference(
    monkeypatch, mode, explicit_reference
):
    interactions = {}
    for key, reward in [("first", 0.0), ("last", 1.0)]:
        interaction = InteractionWithTokenLogpReward(
            reward=reward,
            output_message_list=[],
            model_response=ModelResponse(
                input_tokens=[1],
                output_tokens=[2],
                output_logprobs=[0.0],
                output_versions=[0],
            ),
        )
        interaction.interaction_id = key
        interactions[key] = interaction
    interactions["first"].rollout_reward = explicit_reference
    cache = InteractionCache.from_dict(interactions)

    class DiscountedProxyClient(_FakeProxyClient):
        context_overflow = False

        async def export_interactions(self, *, discount, style, **kwargs):
            return cache.export_interactions(style=style, reward_discount=discount)

    fake_client = DiscountedProxyClient()
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    workflow = OpenAIProxyWorkflow(
        mode=mode,
        agent=_SuccessfulAgent(),
        discount=0.5,
        proxy_gateway_addr="http://localhost",
    )
    if mode == "online":
        monkeypatch.setattr(
            workflow,
            "_run_agent",
            AsyncMock(
                return_value=CompletedSessionInfo(
                    session_api_key="session-key",
                    session_id="session-1",
                    worker_addr="",
                )
            ),
        )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=1))
    try:
        result = await workflow.arun_episode(engine=None, data={})
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert [v.reward for v in result.values()] == [0.5, 1.0]
    reference = explicit_reference if explicit_reference is not None else 1.0
    assert concat_tensor_interactions(result)["rollout_group"].rewards == (reference,)
    peer = InteractionWithTokenLogpReward(reward=3.0)
    assert normalize_logical_rollout_rewards([result, {"peer": peer}])
    expected = (torch.tensor([0.5, 1.0]) - (reference + 3.0) / 2) / (
        (3.0 - reference) / 2
    )
    torch.testing.assert_close(
        concat_tensor_interactions(result)["rewards"], expected, rtol=1e-6, atol=1e-6
    )


@pytest.mark.asyncio
async def test_inline_agent_receives_proxy_session_id(monkeypatch):
    calls = []

    class RecordingAgent:
        async def run(self, data, **kwargs):
            calls.append((data, kwargs))
            return 1.0

    http_client = object()
    monkeypatch.setattr(
        workflow_context, "get_httpx_client", AsyncMock(return_value=http_client)
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=RecordingAgent())

    reward = await workflow._run_agent(
        "session-key",
        {"data_id": "data-1"},
        session_id="session-1",
        worker_runtime="worker-1",
    )

    assert reward == 1.0
    assert calls == [
        (
            {"data_id": "data-1"},
            {
                "base_url": "",
                "http_client": http_client,
                "api_key": "session-key",
                "proxy_gateway_api_key": derive_session_gateway_api_key(
                    workflow._admin_api_key
                ),
                "session_id": "session-1",
                "proxy_session_token": derive_session_gateway_token(
                    workflow._admin_api_key, "session-1"
                ),
                "worker_runtime": "worker-1",
            },
        )
    ]


@pytest.mark.asyncio
async def test_context_overflow_recovers_existing_interactions_with_zero_reward(
    monkeypatch,
):
    """Harness failure after overflow should return the preceding trajectory."""
    fake_client = _FakeProxyClient()
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    agent = _RecordingFailingAgent()
    workflow = OpenAIProxyWorkflow(mode="inline", agent=agent)
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    stats_tracker.export_all(reset=True)
    workflow_context.set(WorkflowContext(task_id=1))
    try:
        result = await workflow.arun_episode(engine=None, data={})
    finally:
        workflow_context.set(WorkflowContext())

    assert result == {"completion-1": fake_client.interaction}
    assert fake_client.last_reward == 0.0
    assert len(agent.failure_dispositions) == 1
    assert agent.failure_dispositions[0][2] == "model_failure_zero"
    assert agent.persisted_rewards == [({}, 0.0)]
    stats = stats_tracker.export_all(reset=True)
    assert stats["rollout/context_overflow"] == 1.0
    assert stats["rollout/reward"] == 0.0


@pytest.mark.asyncio
async def test_context_overflow_overrides_successful_agent_reward_with_zero(
    monkeypatch,
):
    """Any observed overflow should make the recovered trajectory a failure."""
    fake_client = _FakeProxyClient()
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=_SuccessfulAgent())
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=4))
    try:
        result = await workflow.arun_episode(engine=None, data={})
    finally:
        workflow_context.set(WorkflowContext())

    assert result == {"completion-1": fake_client.interaction}
    # Only the provisional reward selects the newest interaction.
    assert fake_client.last_reward == 1.0
    assert fake_client.interaction.reward == 0.0


@pytest.mark.asyncio
async def test_first_request_context_overflow_without_interactions_returns_none(
    monkeypatch,
):
    """No trajectory can be recovered when overflow precedes all generations."""
    fake_client = _FakeProxyClient(interaction_count=0)
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=_FailingAgent())
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=2))
    try:
        result = await workflow.arun_episode(engine=None, data={})
    finally:
        workflow_context.set(WorkflowContext())

    assert result is None
    assert fake_client.last_reward is None


@pytest.mark.asyncio
async def test_successful_agent_with_empty_export_is_rejected_and_audited(monkeypatch):
    """Dropped/orphan-only exports are not usable grouped-rollout slots."""
    fake_client = _FakeProxyClient(interaction_count=0)
    fake_client.context_overflow = False
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    agent = _RecordingSuccessfulAgent()
    workflow = OpenAIProxyWorkflow(mode="inline", agent=agent)
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    stats_tracker.export_all(reset=True)
    workflow_context.set(WorkflowContext(task_id=6))
    try:
        result = await workflow.arun_episode(engine=None, data={})
    finally:
        workflow_context.set(WorkflowContext())

    assert result is None
    assert agent.persisted_rewards == [({}, None)]
    assert "rollout/reward" not in stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
async def test_non_context_agent_failure_still_propagates(monkeypatch):
    """Infrastructure and unrelated Harness failures must not become reward zero."""
    fake_client = _FakeProxyClient()
    fake_client.context_overflow = False
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=_FailingAgent())
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=3))
    try:
        with pytest.raises(RuntimeError, match="harness failed"):
            await workflow.arun_episode(engine=None, data={})
    finally:
        workflow_context.set(WorkflowContext())


@pytest.mark.asyncio
async def test_context_overflow_does_not_mask_classified_system_failure(monkeypatch):
    """Authoritative system attribution must override an overflow signal."""
    fake_client = _FakeProxyClient()
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=_SystemFailingAgent())
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=5))
    try:
        with pytest.raises(RuntimeError, match="harness failed"):
            await workflow.arun_episode(engine=None, data={})
    finally:
        workflow_context.set(WorkflowContext())

    assert fake_client.last_reward is None


@pytest.mark.asyncio
async def test_proxy_system_error_overrides_model_failure_classifier(monkeypatch):
    """An observed proxy 500 must reject even if Harness reports agent failure."""
    fake_client = _FakeProxyClient()
    fake_client.context_overflow = False
    fake_client.system_error = True
    fake_client.system_error_message = "backend unavailable"
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=_ModelFailingAgent())
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=7))
    try:
        with pytest.raises(RuntimeError, match="harness failed"):
            await workflow.arun_episode(engine=None, data={})
    finally:
        workflow_context.set(WorkflowContext())

    assert fake_client.last_reward is None


@pytest.mark.asyncio
@pytest.mark.parametrize("model_failure", [False, True])
@pytest.mark.parametrize("explicit_reference", [None, 2.0])
async def test_concat_episode_reward_preserves_unscored_branch_and_cached_tensors(
    monkeypatch, model_failure, explicit_reference
):
    missing = InteractionWithTokenLogpReward(reward=None)
    missing._cache = {
        "rewards": torch.zeros(2, dtype=torch.float64),
        "original_rewards": torch.zeros(2, dtype=torch.float64),
    }
    explicit = InteractionWithTokenLogpReward(
        reward=0.25, rollout_reward=explicit_reference
    )

    class BranchedClient(_FakeProxyClient):
        context_overflow = False

        async def export_interactions(self, **kwargs):
            return {"child": missing, "explicit": explicit, "main": self.interaction}

    client = BranchedClient()
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: client
    )
    agent = _ModelFailingAgent() if model_failure else _SuccessfulAgent()
    workflow = OpenAIProxyWorkflow(mode="inline", agent=agent, export_style="concat")
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=1))
    try:
        result = await workflow.arun_episode(None, {})
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)
    expected = 0.0 if model_failure else 1.0
    assert result["child"].reward is None
    assert result["main"].reward == expected
    assert result["explicit"].reward == 0.25
    for key in ["rewards", "original_rewards"]:
        torch.testing.assert_close(
            missing._cache[key], torch.zeros(2, dtype=torch.float64)
        )
    assert result["main"].rollout_reward is None
    assert explicit.rollout_reward == explicit_reference
    assert not normalize_logical_rollout_rewards([result])


@pytest.mark.asyncio
async def test_concat_per_completion_rewards_do_not_fill_unscored_branch(monkeypatch):
    class PerCompletionAgent:
        async def run(self, data, **kwargs):
            return {"main": 1.0}

    missing = InteractionWithTokenLogpReward(reward=None)

    class BranchedClient(_FakeProxyClient):
        context_overflow = False

        async def set_reward(self, completion_id, reward):
            assert completion_id == "main"
            self.interaction.reward = reward

        async def export_interactions(self, **kwargs):
            return {"child": missing, "main": self.interaction}

    client = BranchedClient()
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: client
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=PerCompletionAgent(), export_style="concat"
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=1))
    try:
        result = await workflow.arun_episode(None, {})
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)
    assert result["child"].reward is None
    assert result["main"].reward == 1.0
    assert not normalize_logical_rollout_rewards([result])
