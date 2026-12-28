# SPDX-License-Identifier: Apache-2.0

import json
from copy import deepcopy
from unittest.mock import AsyncMock

import httpx
import pytest

from areal.workflow.openai import math_agent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [
        {"messages": "2+2?"},
        {"messages_chat": "2+2?", "messages": "ignored"},
        {"messages": [{"role": "user", "content": "2+2?"}]},
    ],
    ids=["string", "messages-chat-override", "message-list"],
)
async def test_multi_turn_math_agent_preserves_prompt_on_retry(data, monkeypatch):
    """Keep the prompt intact across retries without mutating the dataset row."""
    original = deepcopy(data)
    requests = []
    reward = AsyncMock(side_effect=[0.0, 1.0])
    monkeypatch.setattr(math_agent, "AsyncRewardWrapper", lambda fn: reward)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content)["messages"])
        message = {"role": "assistant", "content": "3" if len(requests) == 1 else "4"}
        return httpx.Response(
            200,
            json={
                "id": f"resp_{len(requests)}",
                "object": "chat.completion",
                "created": 0,
                "model": "default",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        rewards = await math_agent.MultiTurnMathAgent(max_turns=2).run(
            {**data, "answer": "4"},
            http_client=client,
            base_url="http://proxy.test/v1",
            api_key="test",
        )

    assert requests[0] == [{"role": "user", "content": "2+2?"}]
    assert requests[1][:1] == requests[0]
    assert [m["role"] for m in requests[1]] == ["user", "assistant", "user"]
    assert rewards == {"resp_1": 0.0, "resp_2": 1.0}
    assert data == original
