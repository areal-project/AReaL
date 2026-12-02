# SPDX-License-Identifier: Apache-2.0

import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import openai
import pytest

from areal.api import EnvBackend, EpisodeOutcome, ModelResponse
from areal.api.cli_args import AgentConfig, InferenceEngineConfig
from areal.experimental.openai.proxy import workflow as workflow_module
from areal.experimental.openai.proxy.server import SessionData
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra import workflow_context
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.infra.workflow_context import WorkflowContext
from areal.utils import stats_tracker


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["inline", "subproc"])
@pytest.mark.parametrize(
    "step_rewards, done, agent_kwargs, export_style, model_stop_reason, "
    "expected_assignments, expected_returns",
    [
        pytest.param(
            (0.25, 0.5),
            True,
            {"reward_mode": "dense", "truncation_policy": "drop"},
            "individual",
            "length",
            [("completion-1", 0.25), ("completion-2", 0.5)],
            [0.75, 0.5],
            id="dense-individual",
        ),
        pytest.param(
            (None, None),
            True,
            {"reward_mode": "dense", "missing_reward_policy": "ignore"},
            "individual",
            "stop",
            [],
            [0.0, 0.0],
            id="dense-all-missing",
        ),
        pytest.param(
            (0.25, 0.5),
            True,
            {"reward_mode": "dense"},
            "concat",
            "stop",
            [],
            None,
            id="dense-concat",
        ),
        pytest.param(
            (0.25,),
            False,
            {"truncation_policy": "retain_terminal"},
            "individual",
            "stop",
            [(None, 0.25)],
            [0.25],
            id="retain-terminal",
        ),
        pytest.param(
            (0.25,),
            False,
            {"truncation_policy": "retain_zero"},
            "individual",
            "stop",
            [(None, 0.0)],
            [0.0],
            id="retain-zero",
        ),
        pytest.param(
            (0.25,),
            False,
            {"truncation_policy": "drop"},
            "individual",
            "stop",
            [],
            None,
            id="drop",
        ),
        pytest.param(
            (None,),
            True,
            {},
            "individual",
            "stop",
            [],
            None,
            id="missing-terminal-reward",
        ),
    ],
)
async def test_openenv_agent_exports_environment_metadata_through_proxy(
    monkeypatch,
    step_rewards,
    done,
    agent_kwargs,
    export_style,
    model_stop_reason,
    expected_assignments,
    expected_returns,
    mode,
):
    """Exercise episode dispatch, SDK requests, and individual proxy export."""

    class EchoClient:
        def __init__(self, *, base_url):
            assert base_url == "http://env.invalid"
            self.turn = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            closed.append(self)

        async def reset(self):
            return SimpleNamespace(observation="ready", done=False)

        async def step(self, action):
            self.turn += 1
            assert action.tool_name == "echo_message"
            assert action.arguments == {"message": f"reply-{self.turn}"}
            return SimpleNamespace(
                observation=f"echo-{self.turn}",
                reward=step_rewards[self.turn - 1],
                done=done and self.turn == len(step_rewards),
                metadata=None,
            )

    def completion_endpoint(request):
        assert request.url.path == "/chat/completions"
        assert request.headers["authorization"] == "Bearer session-key"
        messages = json.loads(request.content)["messages"]
        request_messages.append(messages)
        turn = len(request_messages)
        completion_id = f"completion-{turn}"
        assistant = {
            "role": "assistant",
            "content": f"reply-{turn}",
            "reasoning_content": f"reasoning-{turn}",
            "name": "echo-model",
        }
        session.completions[completion_id] = InteractionWithTokenLogpReward(
            _interaction_id=completion_id,
            messages=messages,
            output_message_list=[assistant],
            chat_template_type="concat" if export_style == "concat" else "hf",
            model_response=ModelResponse(
                input_tokens=[1] + [2] * (turn - 1),
                output_tokens=[2],
                output_logprobs=[-0.1],
                output_versions=[1],
                stop_reason=model_stop_reason,
            ),
        )
        return httpx.Response(
            200,
            json={
                "id": completion_id,
                "object": "chat.completion",
                "created": 0,
                "model": "default",
                "choices": [
                    {
                        "index": 0,
                        "message": {**assistant, "refusal": None},
                        "finish_reason": model_stop_reason,
                    }
                ],
            },
        )

    class ProxyClient:
        context_overflow = False
        system_error = False
        session_id = "session-1"
        session_api_key = "session-key"

        @property
        def interaction_count(self):
            return len(session.completions)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            session.finish()

        async def set_last_reward(self, reward):
            received.append((None, reward))
            session.completions.set_last_reward(reward)

        async def set_reward(self, completion_id, reward):
            received.append((completion_id, reward))
            session.completions.set_reward(completion_id, reward)

        async def export_interactions(
            self, *, discount, style, drop_retry_orphans, is_eval
        ):
            export_calls.append((discount, style, drop_retry_orphans, is_eval))
            assert session.is_completed
            return session.export_interactions(
                discount=discount, style=style, drop_retry_orphans=drop_retry_orphans
            )

    closed = []
    outcomes = []
    owned_http_clients = []
    received = []
    request_messages = []
    export_calls = []
    session = SessionData(session_id="session-1")
    monkeypatch.setitem(
        sys.modules,
        "echo_env",
        SimpleNamespace(
            EchoEnv=EchoClient,
            CallToolAction=SimpleNamespace,
        ),
    )
    monkeypatch.setenv("OPENENV_BASE_URL", "http://env.invalid")
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *_a, **_kw: ProxyClient()
    )
    monkeypatch.setattr(workflow_context, "get_aiohttp_session", AsyncMock())
    agent_config = AgentConfig(
        agent_cls_path="examples.openenv.agent.EchoAgent",
        mode=mode,
        export_style=export_style,
    )
    engine = RemoteInfEngine(
        InferenceEngineConfig(agent=agent_config), backend=SimpleNamespace()
    )
    workflow = engine._resolve_workflow(
        agent_config.agent_cls_path,
        {"max_turns": len(step_rewards), **agent_kwargs},
        proxy_addr="http://proxy.invalid",
    )
    assert isinstance(workflow, workflow_module.OpenAIProxyWorkflow)
    if mode == "subproc":
        workflow.agent = pickle.loads(pickle.dumps(workflow.agent))
        for var in (
            "OPENAI_BASE_URL",
            "OPENAI_API_KEY",
            "ANTHROPIC_BASE_URL",
            "ANTHROPIC_API_KEY",
            "AREAL_SESSION_ID",
            "AREAL_EXPORT_STYLE",
        ):
            monkeypatch.setenv(var, "")
    agent = workflow.agent
    assert isinstance(agent, EnvBackend)
    assert agent.name == "openenv_echo"
    run_backend_episode = agent.run_episode
    default_http_client = openai.DefaultAsyncHttpxClient

    def create_owned_http_client():
        client = default_http_client(transport=httpx.MockTransport(completion_endpoint))
        owned_http_clients.append(client)
        return client

    monkeypatch.setattr(openai, "DefaultAsyncHttpxClient", create_owned_http_client)
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    original_context = workflow_context.get()
    workflow_context.set(WorkflowContext(task_id=1))
    try:
        # Run the subprocess entry point on a worker thread to share test doubles.
        with ThreadPoolExecutor(max_workers=1) as executor:
            if mode == "subproc":
                monkeypatch.setattr(
                    workflow_module, "_get_executor", lambda *, max_workers: executor
                )
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(completion_endpoint)
            ) as http:
                shared_http = AsyncMock(return_value=http)
                monkeypatch.setattr(workflow_context, "get_httpx_client", shared_http)

                async def run_episode(task, proxy):
                    assert proxy.http_client is (http if mode == "inline" else None)
                    assert proxy.session_id == session.session_id
                    assert proxy.export_style == export_style
                    outcome = await run_backend_episode(task, proxy)
                    outcomes.append(outcome)
                    return outcome

                monkeypatch.setattr(agent, "run_episode", run_episode)
                if export_style == "concat":
                    with pytest.raises(
                        ValueError, match=r"export_style=['\"]individual['\"]"
                    ):
                        await workflow.arun_episode(engine, {"messages": []})
                else:
                    interactions = await workflow.arun_episode(engine, {"messages": []})
                assert not http.is_closed
                assert shared_http.await_count == int(mode == "inline")
                if mode == "subproc":
                    if export_style != "concat":
                        assert len(owned_http_clients) == 1
                    assert all(client.is_closed for client in owned_http_clients)
                else:
                    assert not owned_http_clients
    finally:
        workflow_context.set(original_context)
        metrics = stats_tracker.export_all(reset=True)
        await agent.aclose()

    assert session.is_completed
    assert received == expected_assignments
    if export_style == "concat":
        assert not outcomes
        assert not request_messages
        assert not closed
        assert not export_calls
        return

    assert len(request_messages) == len(step_rewards)
    if len(step_rewards) == 2:
        assert request_messages[1] == [
            {"role": "user", "content": "ready"},
            {
                "role": "assistant",
                "content": "reply-1",
                "reasoning_content": "reasoning-1",
                "name": "echo-model",
            },
            {"role": "user", "content": "echo-1"},
        ]
        assert (
            session.completions["completion-2"].parent
            is session.completions["completion-1"]
        )
    assert len(closed) == 1
    expected_metadata = {
        "env_terminated": done,
        "env_truncated": not done,
        "env_stop_reason": None if done else "max_turns",
    }
    (outcome,) = outcomes
    assert isinstance(outcome, EpisodeOutcome)
    assert outcome.metadata == expected_metadata
    assert outcome.metrics == {"env_truncated": float(not done)}
    assert metrics["rollout/env_truncated"] == outcome.metrics["env_truncated"]
    if expected_returns is None:
        assert outcome.status == "env_error"
        assert outcome.reason == ("rollout_rejected" if done else "max_turns")
        assert outcome.reward is None
        assert interactions is None
        assert not export_calls
        return

    assert outcome.status == "ok"
    assert outcome.reason == expected_metadata["env_stop_reason"]
    if agent_kwargs.get("reward_mode") == "dense":
        assert outcome.reward == dict(expected_assignments)
    else:
        assert outcome.reward == expected_assignments[0][1]
    assert export_calls == [(1.0, "individual", False, False)]
    assert list(interactions) == [
        f"completion-{turn}" for turn in range(1, len(step_rewards) + 1)
    ]
    assert [
        interaction.reward for interaction in interactions.values()
    ] == expected_returns
    expected_metadata["harness_failed"] = False
    if outcome.reason is not None:
        expected_metadata["harness_outcome_code"] = outcome.reason
    expected_metadata["session_id"] = "session-1"
    for interaction in interactions.values():
        assert interaction.metadata == expected_metadata
        assert interaction.to_tensor_dict()["is_truncated"].item() == (
            model_stop_reason == "length"
        )
