# SPDX-License-Identifier: Apache-2.0

import json
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import openai
import pytest

from examples.openenv import train as openenv_train
from examples.openenv.gridworld_agent import GridWorldAgent, parse_gridworld_move

from areal.api import EnvBackend, EpisodeOutcome, ModelResponse, ProxyEndpoint, cli_args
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
        agent_cls_path="examples.openenv.echo_agent.EchoAgent",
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
    run_agent_episode = agent.run_episode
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
                    outcome = await run_agent_episode(task, proxy)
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


class MoveAction(StrEnum):
    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"


@pytest.fixture
def gridworld_sdk(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "grid_world_env.models",
        SimpleNamespace(GridWorldAction=SimpleNamespace, MoveAction=MoveAction),
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("dOwN", MoveAction.DOWN),
        ("UP or RIGHT? I choose left.", MoveAction.LEFT),
        ("I might move upwards or downtown.", MoveAction.RIGHT),
    ],
)
def test_parse_gridworld_move_uses_last_direction_word(gridworld_sdk, text, expected):
    assert parse_gridworld_move(text).action is expected


@pytest.mark.parametrize(
    "token_limits, expected",
    [
        pytest.param({}, 16, id="default"),
        pytest.param({"max_tokens": 64}, 64, id="max-tokens"),
        pytest.param({"max_completion_tokens": 32}, 32, id="max-completion-tokens"),
        pytest.param({"max_completion_tokens": 32, "max_tokens": 64}, 32, id="both"),
    ],
)
def test_gridworld_agent_resolves_completion_token_limit(token_limits, expected):
    """An explicit completion limit takes precedence over max_tokens."""
    agent = GridWorldAgent(env_url="http://env.invalid", **token_limits)

    assert agent.max_completion_tokens == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["inline", "subproc"])
@pytest.mark.parametrize("goal", [True, False], ids=["goal", "turn-limit"])
async def test_gridworld_agent_assigns_dense_rewards(
    gridworld_sdk, monkeypatch, mode, goal
):
    """Run a pickled agent through OpenEnv and the OpenAI HTTP client."""
    moves = (
        [MoveAction.DOWN] * 4 + [MoveAction.RIGHT] * 4
        if goal
        else [MoveAction.RIGHT] * 10
    )
    requests = []
    actions = []
    closed = []
    owned_clients = []

    class GridWorldClient:
        def __init__(self, *, base_url):
            assert base_url == "http://env.invalid"
            self.x = self.y = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            closed.append(self)

        async def reset(self):
            observation = SimpleNamespace(x=self.x, y=self.y, message="Ready.")
            return SimpleNamespace(observation=observation, done=False)

        async def step(self, action):
            actions.append(action.action)
            if action.action is MoveAction.DOWN:
                self.x = min(self.x + 1, 4)
            if action.action is MoveAction.RIGHT:
                self.y = min(self.y + 1, 4)
            observation = SimpleNamespace(x=self.x, y=self.y, message="Moved.")
            done = (self.x, self.y) == (4, 4)
            return SimpleNamespace(
                observation=observation, reward=1.0 if done else -0.1, done=done
            )

    def completion_endpoint(request):
        assert request.url.path == "/chat/completions"
        assert request.headers["authorization"] == "Bearer session-key"
        body = json.loads(request.content)
        requests.append(body)
        turn = len(requests)
        return httpx.Response(
            200,
            json={
                "id": f"completion-{turn}",
                "object": "chat.completion",
                "created": 0,
                "model": "default",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": f"Maybe LEFT. Choose {moves[turn - 1].lower()}.",
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    def create_owned_client():
        client = httpx.AsyncClient(transport=httpx.MockTransport(completion_endpoint))
        owned_clients.append(client)
        return client

    monkeypatch.setitem(
        sys.modules, "grid_world_env", SimpleNamespace(GridWorldEnv=GridWorldClient)
    )
    monkeypatch.setattr(openai, "DefaultAsyncHttpxClient", create_owned_client)
    if mode == "inline":
        monkeypatch.setenv("OPENENV_BASE_URL", "http://unused.invalid")
        agent = GridWorldAgent(env_url="http://env.invalid")
    else:
        monkeypatch.setenv("OPENENV_BASE_URL", "http://env.invalid")
        agent = GridWorldAgent()
    agent = pickle.loads(pickle.dumps(agent))
    assert isinstance(agent, EnvBackend)
    assert agent.name == "openenv_gridworld"
    row = {"messages": [{"role": "system", "content": "Navigate to the goal."}]}

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(completion_endpoint)
    ) as http:
        proxy = ProxyEndpoint(
            base_url="http://proxy.invalid",
            api_key="session-key",
            session_id="session-1",
            http_client=http if mode == "inline" else None,
            export_style="individual",
        )
        outcome = await agent.run_episode(row, proxy)
        await agent.aclose()
        assert not http.is_closed

    assert len(owned_clients) == int(mode == "subproc")
    assert all(client.is_closed for client in owned_clients)
    assert len(closed) == 1
    assert actions == moves
    assert len(requests) == len(moves)
    assert requests[0]["model"] == "default"
    assert requests[0]["temperature"] == requests[0]["top_p"] == 1.0
    assert requests[0]["max_completion_tokens"] == 16
    assert requests[0]["messages"] == [
        *row["messages"],
        {
            "role": "user",
            "content": "Current position: (0, 0). Ready. Next move (UP/DOWN/LEFT/RIGHT)?",
        },
    ]
    assert requests[1]["messages"] == [
        *requests[0]["messages"],
        {"role": "assistant", "content": f"Maybe LEFT. Choose {moves[0].lower()}."},
        {
            "role": "user",
            "content": (
                f"Current position: ({int(goal)}, {int(not goal)}). "
                "Moved. Next move (UP/DOWN/LEFT/RIGHT)?"
            ),
        },
    ]
    assert outcome == EpisodeOutcome(
        reward={
            f"completion-{turn}": 1.0 if goal and turn == len(moves) else -0.1
            for turn in range(1, len(moves) + 1)
        },
        reason=None if goal else "max_turns",
        metrics={"env_truncated": float(not goal)},
        metadata={
            "env_terminated": goal,
            "env_truncated": not goal,
            "env_stop_reason": None if goal else "max_turns",
        },
    )


def test_build_openenv_dataset_uses_experiment_prompts():
    echo = openenv_train.build_openenv_dataset("echo", 2)
    assert echo[:]["messages"] == [
        [{"role": "user", "content": f"Reply with a short greeting #{i}."}]
        for i in range(2)
    ]
    gridworld = openenv_train.build_openenv_dataset("gridworld", 2)
    assert (
        gridworld[:]["messages"]
        == [
            [
                {
                    "role": "system",
                    "content": (
                        "You are navigating a 5x5 grid from (0,0) to (4,4). "
                        "DOWN increases x by 1; RIGHT increases y by 1. "
                        "Reply with exactly one direction word: UP, DOWN, LEFT, or RIGHT."
                    ),
                }
            ]
        ]
        * 2
    )


def test_build_openenv_dataset_rejects_unknown_task_kind():
    with pytest.raises(ValueError, match="unknown_kind"):
        openenv_train.build_openenv_dataset("unknown_kind", 1)


@pytest.mark.parametrize("task_kind", ["echo", "gridworld"])
def test_openenv_training_presets_load_and_dispatch(monkeypatch, tmp_path, task_kind):
    monkeypatch.setenv("OPENENV_BASE_URL", "http://env.invalid")
    monkeypatch.setenv("AREAL_PROXY_ADMIN_KEY", "test-admin-key")
    # Create the real NFS directory without changing the suite's resolver globals.
    monkeypatch.setattr(
        cli_args.name_resolve, "reconfigure", cli_args.name_resolve.make_repository
    )
    trainer = MagicMock()
    monkeypatch.setattr(openenv_train, "PPOTrainer", trainer)
    config_path = (
        Path(__file__).resolve().parents[3]
        / "examples"
        / "openenv"
        / f"config_{task_kind}.yaml"
    )

    openenv_train.main(["--config", str(config_path), f"cluster.fileroot={tmp_path}"])

    trainer.assert_called_once()
    (config,) = trainer.call_args.args
    dataset = trainer.call_args.kwargs["train_dataset"]
    assert trainer.call_args.kwargs["valid_dataset"] is None
    assert config.task_kind == task_kind
    assert config.cluster.n_gpus_per_node == 1
    assert Path(config.cluster.name_resolve.nfs_record_root).is_dir()
    assert config.actor.path == "Qwen/Qwen2.5-0.5B-Instruct"
    assert config.rollout.backend == "sglang:d1p1t1"
    assert config.actor.backend == "fsdp:d1p1t1"
    assert config.actor.attn_impl == "sdpa"
    assert config.actor.mb_spec.max_tokens_per_mb == 1024
    assert config.actor.weight_update_mode == "disk"
    assert not config.enable_offload
    assert config.sglang.disable_cuda_graph
    assert config.sglang.attention_backend == "triton"
    assert config.sglang.mem_fraction_static == 0.25
    assert config.rollout.agent.export_style == "individual"
    assert config.rollout.agent.reasoning_parser == ""
    assert config.rollout.agent.tool_call_parser == "qwen"
    assert config.rollout.agent.admin_api_key == "test-admin-key"
    assert (
        config.rollout.scheduling_spec[0].env_vars["OPENENV_BASE_URL"]
        == "http://env.invalid"
    )
    if task_kind == "echo":
        assert config.workflow == "examples.openenv.echo_agent.EchoAgent"
        assert len(dataset) == 16
        assert config.max_turns == 2
        assert config.reward_mode == "episode"
        assert config.truncation_policy == "retain_zero"
        assert config.rollout.agent.turn_discount == 1.0
        assert config.train_dataset.batch_size == config.gconfig.n_samples == 2
        assert config.gconfig.max_new_tokens == 24
        assert config.total_train_steps == 2
    else:
        assert config.workflow == "examples.openenv.gridworld_agent.GridWorldAgent"
        assert len(dataset) == 64
        assert config.max_turns == 10
        assert config.reward_mode == "dense"
        assert config.truncation_policy == "retain_terminal"
        assert config.rollout.agent.turn_discount == 0.95
        assert config.train_dataset.batch_size == config.gconfig.n_samples == 4
        assert config.gconfig.max_new_tokens == 16
        assert config.total_train_steps == 10
        assert (
            config.actor.adv_norm.mean_level
            == config.actor.adv_norm.std_level
            == "batch"
        )
        assert config.actor.optimizer.lr == 1e-5
    trainer.return_value.__enter__.return_value.train.assert_called_once_with(
        workflow=config.workflow,
        workflow_kwargs={
            "temperature": 1.0,
            "top_p": 1.0,
            "max_tokens": config.gconfig.max_tokens,
            "max_completion_tokens": config.gconfig.max_new_tokens,
            "max_turns": config.max_turns,
            "reward_mode": config.reward_mode,
            "missing_reward_policy": "reject",
            "truncation_policy": config.truncation_policy,
        },
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("click('12')", "click('12')"),
        (
            "<think>Need to press submit</think>\n```python\nfill('13', 'hi')\n```",
            "fill('13', 'hi')",
        ),
        ("I will try scroll('down') then click('9').", "click('9')"),
        ("", "noop()"),
    ],
)
def test_parse_browsergym_action_extracts_call(monkeypatch, text, expected):
    from examples.openenv.browsergym_agent import parse_browsergym_action

    monkeypatch.setitem(
        sys.modules,
        "browsergym_env.models",
        SimpleNamespace(BrowserGymAction=SimpleNamespace),
    )
    assert parse_browsergym_action(text).action_str == expected


@pytest.mark.asyncio
async def test_browsergym_agent_runs_episode_and_forwards_task_name(monkeypatch):
    """Pickled BrowserGymAgent resets with task_name/seed and scores episode reward."""
    from examples.openenv.browsergym_agent import BrowserGymAgent

    reset_calls = []
    actions = []

    class BrowserGymClient:
        def __init__(self, *, base_url):
            assert base_url == "http://browsergym.invalid"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return None

        async def reset(self, **kwargs):
            reset_calls.append(kwargs)
            return SimpleNamespace(
                observation=SimpleNamespace(
                    goal="Click Submit",
                    url="http://miniwob/click-test",
                    axtree_txt="[12] button 'Submit'",
                    text="",
                    error="",
                    last_action_error=False,
                    screenshot=None,
                ),
                done=False,
            )

        async def step(self, action):
            actions.append(action.action_str)
            return SimpleNamespace(
                observation=SimpleNamespace(
                    goal="Click Submit",
                    url="http://miniwob/click-test",
                    axtree_txt="",
                    text="",
                    error="",
                    last_action_error=False,
                    screenshot=None,
                ),
                reward=1.0,
                done=True,
                metadata=None,
            )

    def completion_endpoint(request):
        body = json.loads(request.content)
        assert body["model"] == "qwen-local"
        assert "Click Submit" in body["messages"][-1]["content"]
        return httpx.Response(
            200,
            json={
                "id": "bg-1",
                "object": "chat.completion",
                "created": 0,
                "model": "qwen-local",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "click('12')"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setitem(
        sys.modules,
        "browsergym_env",
        SimpleNamespace(BrowserGymEnv=BrowserGymClient),
    )
    monkeypatch.setitem(
        sys.modules,
        "browsergym_env.models",
        SimpleNamespace(BrowserGymAction=SimpleNamespace),
    )

    agent = BrowserGymAgent(
        env_backend={
            "type": "openenv",
            "env": "browsergym",
            "url": "http://browsergym.invalid",
        },
        model="qwen-local",
        record_trajectory=True,
    )
    agent = pickle.loads(pickle.dumps(agent))
    assert isinstance(agent, EnvBackend)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(completion_endpoint)
    ) as http:
        proxy = ProxyEndpoint(
            base_url="http://proxy.invalid",
            api_key="eval-key",
            session_id="eval-0",
            http_client=http,
            export_style="individual",
        )
        outcome = await agent.run_episode(
            {"task_name": "click-test", "seed": 42}, proxy
        )
        await agent.aclose()

    assert reset_calls == [{"task_name": "click-test", "seed": 42}]
    assert actions == ["click('12')"]
    assert outcome.status == "ok"
    assert outcome.reward == 1.0
    assert outcome.metadata["trajectory"] == [
        {
            "turn": 1,
            "goal": "Click Submit",
            "url": "http://miniwob/click-test",
            "last_action_error": False,
            "response": "click('12')",
            "action": "click('12')",
        }
    ]

    # Quote-aware action parser must preserve nested-looking calls inside string args.
    from examples.openenv.browsergym_agent import parse_browsergym_action_str

    assert parse_browsergym_action_str("fill('12', 'noop()')") == "fill('12', 'noop()')"
    assert (
        parse_browsergym_action_str("""fill('12', "click('42')")""")
        == """fill('12', "click('42')")"""
    )
