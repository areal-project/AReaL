# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock

import pytest

from areal.experimental.openai.proxy import workflow as workflow_module
from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra import workflow_context
from areal.utils import stats_tracker


class _ProxyClient:
    context_overflow = False
    system_error = False
    interaction_count = 1

    def __init__(self):
        self.session_api_key = "session-key"
        self.session_id = "session-1"
        self.interaction = InteractionWithTokenLogpReward(reward=None)
        self.last_reward = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return None

    async def set_last_reward(self, reward, *, final_task_reward):
        assert final_task_reward
        self.last_reward = reward
        self.interaction.reward = reward

    async def export_interactions(self, **kwargs):
        return {"completion-1": self.interaction}


class _Agent:
    def __init__(self, reward):
        self.reward = reward

    async def run(self, data, **kwargs):
        return self.reward


@pytest.mark.asyncio
@pytest.mark.parametrize("reward", [1, 0, 1.0])
async def test_scalar_agent_reward_accepts_int(monkeypatch, reward):
    client = _ProxyClient()
    monkeypatch.setattr(workflow_module, "OpenAIProxyClient", lambda **_: client)
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=_Agent(reward))
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    try:
        result = await workflow.arun_episode(None, {})
    finally:
        stats_tracker.export_all(reset=True)
    assert client.last_reward == float(reward)
    assert type(client.last_reward) is float
    assert result["completion-1"].reward == float(reward)


@pytest.mark.asyncio
async def test_scalar_agent_reward_still_rejects_bool(monkeypatch):
    client = _ProxyClient()
    monkeypatch.setattr(workflow_module, "OpenAIProxyClient", lambda **_: client)
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=_Agent(True))
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    try:
        with pytest.raises(ValueError, match="Invalid reward type"):
            await workflow.arun_episode(None, {})
    finally:
        stats_tracker.export_all(reset=True)
