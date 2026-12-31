# SPDX-License-Identifier: Apache-2.0

import asyncio
import json

import httpx
import pytest
from agents.exceptions import MaxTurnsExceeded

from areal.workflow.openai import math_agent

# Workflow kwargs as examples/agent_workflow/train.py builds them.
EXAMPLE_KWARGS = dict(
    temperature=1.0,
    top_p=1.0,
    max_tokens=2048,  # gconfig.max_tokens: prompt + completion budget
    max_completion_tokens=1024,  # gconfig.max_new_tokens: per-call output cap
    max_turns=3,
)

_FINAL_ANSWER = {
    "type": "message",
    "id": "msg_1",
    "role": "assistant",
    "status": "completed",
    "content": [{"type": "output_text", "text": "\\boxed{4}", "annotations": []}],
}
_TOOL_CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_1",
    "name": "add",
    "arguments": json.dumps({"a": 2, "b": 2}),
    "status": "completed",
}


@pytest.fixture(autouse=True)
def _fake_reward(monkeypatch):
    """The real reward runs in a process pool and is irrelevant here."""

    async def fake_reward(**_):
        return 1.0

    monkeypatch.setattr(math_agent, "AsyncRewardWrapper", lambda fn: fake_reward)


def _run(agent, output_item: dict, requests: list[dict]) -> float:
    """Run the agent through the real openai-agents Runner against a fake server.

    Every model call returns ``output_item``; the JSON body of each request the
    SDK sends is appended to ``requests``.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": f"resp_{len(requests)}",
                "object": "response",
                "created_at": 0,
                "model": "default",
                "status": "completed",
                "output": [output_item],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    async def main():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            return await agent.run(
                {"messages": [{"role": "user", "content": "2+2?"}], "answer": "4"},
                base_url="http://proxy.test/v1",
                api_key="test",
                http_client=hc,
            )

    return asyncio.run(main())


@pytest.mark.parametrize(
    "sampling,cap",
    [({}, 1024), ({"max_new_tokens": 64, "top_k": 3, "stop": ["END"]}, 64)],
)
def test_math_tool_agent_sends_configured_completion_cap(sampling, cap):
    """The Responses SDK receives the effective sampling settings for each run."""
    requests = []
    _run(
        math_agent.MathToolAgent(**EXAMPLE_KWARGS, **sampling), _FINAL_ANSWER, requests
    )

    assert len(requests) == 1
    assert requests[0]["max_output_tokens"] == cap
    for key in ("top_k", "stop"):
        assert requests[0].get(key) == sampling.get(key)
    assert requests[0]["temperature"] == 1.0
    assert requests[0]["top_p"] == 1.0


def test_math_tool_agent_stops_at_configured_max_turns():
    """A model that keeps calling tools is stopped after max_turns model calls."""
    requests = []
    with pytest.raises(MaxTurnsExceeded):
        _run(math_agent.MathToolAgent(**EXAMPLE_KWARGS), _TOOL_CALL, requests)

    assert len(requests) == 3


def test_math_tool_agent_without_limits_keeps_sdk_defaults():
    """Without configured limits, no output cap is sent and the SDK turn cap applies."""
    from agents.run import DEFAULT_MAX_TURNS

    requests = []
    reward = _run(
        math_agent.MathToolAgent(temperature=1.0), _FINAL_ANSWER, requests=requests
    )
    assert reward == 1.0
    assert len(requests) == 1
    assert "max_output_tokens" not in requests[0]

    requests = []
    with pytest.raises(MaxTurnsExceeded):
        _run(math_agent.MathToolAgent(temperature=1.0), _TOOL_CALL, requests)
    assert len(requests) == DEFAULT_MAX_TURNS
