# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from openai.types.chat import ChatCompletionMessageFunctionToolCall

from examples.swe.arena_agent import ArenaStreamAgentWorkflow
from examples.swe.arena_client import (
    ArenaMissingScoreError,
    ArenaTaskFailedError,
    ArenaTaskResult,
)

from areal.api import ModelResponse
from areal.experimental.openai.client import AsyncCompletionsWithReward
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.proxy import workflow as wf
from areal.experimental.openai.proxy.server import (
    ExportTrajectoriesRequest,
    SessionData,
    deserialize_interactions,
)
from areal.experimental.openai.types import InteractionWithTokenLogpReward as Turn
from areal.experimental.openai.types import concat_tensor_interactions
from areal.infra import workflow_context
from areal.infra.workflow_context import WorkflowContext
from areal.utils import stats_tracker


class Backend:
    _create_stream = AsyncCompletionsWithReward._create_stream
    _build_chat_completion = AsyncCompletionsWithReward._build_chat_completion

    def __init__(self):
        self.counts = []

    async def create(
        self,
        *,
        messages,
        areal_cache,
        model,
        stream=False,
        store=True,
        temperature=1,
        top_p=1,
        **kwargs,
    ):
        assert store
        await asyncio.sleep(0)
        n = int(messages[-1]["content"])
        self.counts.append(n)
        key = str(len(self.counts))
        turn = Turn(messages=messages, chat_template_type="concat")
        areal_cache[key] = turn
        prompt = [1, 2]
        if turn.parent is not None:
            parent = turn.parent.model_response
            prompt = parent.input_tokens + parent.output_tokens + prompt
        calls = [
            ChatCompletionMessageFunctionToolCall(
                id=f"c{key}-{i}",
                type="function",
                function={"name": "test", "arguments": "{}"},
            )
            for i in range(n)
        ]
        turn.model_response = ModelResponse(
            input_tokens=prompt,
            output_tokens=[3, 4],
            output_versions=[0, 0],
            output_logprobs=[-0.25, -0.5],
            stop_reason="tool_calls" if n else "stop",
        )
        fields = dict(
            completion_id=key,
            current_time=123,
            model=model,
            output_text="real",
            tool_calls=calls,
            reasoning_text="thought",
            response=turn.model_response,
        )
        turn.completion, msg = self._build_chat_completion(**fields)
        turn.output_message_list = [msg.model_dump(exclude_none=True)]
        return self._create_stream(**fields) if stream else turn.completion


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.example")
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    agent = ArenaStreamAgentWorkflow(
        econfig={
            "arena_tool_call_limit": 480,
            "arena_streams": [{"name": "test", "stream_id": "stream"}],
        }
    )
    backend = Backend()
    monkeypatch.setattr(srv, "_engine", None)
    monkeypatch.setattr(
        srv,
        "_openai_client",
        SimpleNamespace(chat=SimpleNamespace(completions=backend)),
    )
    monkeypatch.setattr(srv, "_session_cache", {})
    monkeypatch.setattr(srv, "_message_preprocessors", [])
    monkeypatch.setattr(srv, "_session_invalid_tool_errors", {})
    monkeypatch.setattr(srv, "_resume_streams", None)
    session = SessionData("s", metadata=agent.get_session_metadata({}))
    srv._session_cache["s"] = session
    return agent, backend, session


async def request(messages, stream, **extra):
    result = await srv.chat_completions(
        {"model": "local", "messages": messages, "stream": stream, **extra}, "s"
    )
    if not stream:
        choice = result.choices[0]
        return (
            choice.finish_reason,
            choice.message.content,
            len(choice.message.tool_calls or []),
        )
    frames = [x async for x in result.body_iterator]
    assert frames[-1] == "data: [DONE]\n\n"
    items = [json.loads(x[6:]) for x in frames[:-1] if x.startswith("data: ")]
    assert len({x["id"] for x in items}) == 1
    choices = [x["choices"][0] for x in items]
    if choices[-1]["finish_reason"] == "stop":
        assert not any(
            c["delta"].get("reasoning_content") or c["delta"].get("tool_calls")
            for c in choices
        )
    return (
        choices[-1]["finish_reason"],
        "".join(c["delta"].get("content") or "" for c in choices),
        sum(
            bool(t.get("id"))
            for c in choices
            for t in c["delta"].get("tool_calls") or []
        ),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("parallel", [1, 17, 40])
@pytest.mark.parametrize(
    "status",
    [
        "OK",
        "NO_OUTPUT",
        "COLLECT_FAILED",
        "MISSING",
        "CANCELLED",
        "EVAL_FAILED",
        "SETUP_FAILED",
        "TIMEOUT",
        "WRONG_SESSION",
    ],
)
async def test_cap_retry_and_positive_score(
    setup, stream, parallel, monkeypatch, status
):
    agent, backend, session = setup
    history = [{"role": "user", "content": "479"}]
    assert await request(history, stream, store=False) == ("tool_calls", "real", 479)
    assert await request(history, not stream) == ("tool_calls", "real", 479)
    assert len(session.completions) == 1
    history = (
        history
        + session.completions["1"].output_message_list
        + [{"role": "user", "content": str(parallel)}]
    )
    terminal = ("stop", "Tool call limit reached.", 0)
    assert (
        await asyncio.gather(request(history, stream), request(history, not stream))
        == [terminal] * 2
    )
    assert (
        await request([{"role": "system", "content": "new budget"}], stream) == terminal
    )
    assert backend.counts == [479, parallel]
    leaf = session.completions["2"]
    assert len(leaf.completion.choices[0].message.tool_calls) == parallel
    assert leaf.model_response.stop_reason == "tool_calls"
    assert leaf.parent is session.completions["1"]
    assert set(session.stream_completion_aliases.values()) == {"1", "2"}
    info = await srv.end_session("s")
    assert info["tool_call_count"] == 479 + parallel and info["interaction_count"] == 2
    assert not info["system_error"]
    assert info["tool_limit_receipt"] == dict(
        leaf="2", session_id="s", released=479, generated=479 + parallel
    )
    agent.reject_terminal_task_failures = True
    if status == "WRONG_SESSION":
        info["tool_limit_receipt"]["session_id"] = "other"

    class Client:
        session_id = "s"
        session_api_key = "key"
        system_error = context_overflow = False
        interaction_count = info["interaction_count"]
        tool_call_count = info["tool_call_count"]
        tool_limit_receipt = info["tool_limit_receipt"]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def set_last_reward(self, value):
            session.completions.set_last_reward(value)

        async def export_interactions(self, **kwargs):
            assert kwargs["episode_reward"] == 0.0
            response = await srv.export_trajectories(
                ExportTrajectoriesRequest(session_id="s", **kwargs)
            )
            return deserialize_interactions(response.interactions)

    monkeypatch.setattr(wf, "OpenAIProxyClient", lambda **kw: Client())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    agent.persist_episode_result = AsyncMock()
    agent.record_episode_metrics = Mock()
    error = None
    if status == "OK":
        agent._task_result.set(
            ArenaTaskResult(task_id="t", status="OK", score=1.0, raw={})
        )
    elif status == "MISSING":
        error = ArenaMissingScoreError(
            "missing score", ArenaTaskResult("t", "DONE", None)
        )
    else:
        terminal_status = "COLLECT_FAILED" if status == "WRONG_SESSION" else status
        error = ArenaTaskFailedError(
            "t", terminal_status, result=ArenaTaskResult("t", terminal_status, None)
        )
    workflow = wf.OpenAIProxyWorkflow(
        mode="inline", agent=agent, export_style="concat", drop_retry_orphans=True
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow, "_run_agent", AsyncMock(return_value=1.0, side_effect=error)
    )
    workflow_context.set(WorkflowContext(task_id=2, sample_idx=0, group_size=12))
    try:
        result = await workflow.arun_episode(None, {})
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)
    if status in {
        "CANCELLED",
        "SETUP_FAILED",
        "EVAL_FAILED",
        "TIMEOUT",
        "WRONG_SESSION",
    }:
        assert result is None
        return
    assert list(result) == ["2"]
    assert result["2"].metadata["released_tool_calls"] == 479
    assert result["2"].metadata["suppressed_tool_calls"] == parallel
    tensors = concat_tensor_interactions(result)
    assert tensors["loss_mask"].tolist() == [[0, 0, 1, 1, 0, 0, 1, 1]]
    assert tensors["rollout_group"].rewards == (0.0,)
    assert tensors["rewards"].item() == tensors["original_rewards"].item() == 0
    assert agent.persist_episode_result.call_args.args[-1] == 0.0


@pytest.mark.asyncio
async def test_actual_branch_and_auxiliary(setup):
    agent, backend, session = setup
    session.metadata["auxiliary_system_prompts"] = ["title"]
    await request(
        [{"role": "system", "content": "title"}, {"role": "user", "content": "500"}],
        False,
    )
    assert not session.completions and session.generated_tool_calls == 0
    await request([{"role": "user", "content": "400"}], False)
    await request([{"role": "user", "content": "80"}], True)
    leaves = session.export_interactions(discount=1, style="concat", episode_reward=1.0)
    assert list(leaves) == ["3"] and leaves["3"].parent is None
    assert leaves["3"].to_tensor_dict()["loss_mask"].sum() == 2
    assert (
        leaves["3"].reward
        == leaves["3"].original_reward
        == leaves["3"].rollout_reward
        == 0.0
    )


@pytest.mark.asyncio
async def test_disabled_and_threshold(setup):
    agent, backend, session = setup
    receipt = {"leaf": "leaf", "released": 478, "generated": 479}
    assert not agent.confirm_tool_limit(None, receipt, 479)
    receipt["generated"] = 480
    assert agent.confirm_tool_limit(None, receipt, 480)
    agent = ArenaStreamAgentWorkflow(
        econfig={"arena_streams": [{"name": "test", "stream_id": "stream"}]}
    )
    assert not agent.confirm_tool_limit(None, receipt, 480)
    disabled = SessionData("s", metadata=agent.get_session_metadata({}))
    srv._session_cache["s"] = disabled
    assert disabled.tool_call_limit is None
    for n in (480, 481):
        assert await request([{"role": "user", "content": str(n)}], False) == (
            "tool_calls",
            "real",
            n,
        )
    assert backend.counts == [480, 481]
    disabled.completions.set_last_reward(1.0)
    assert (
        len(
            disabled.export_interactions(discount=1, style="concat", episode_reward=1.0)
        )
        == 2
    )


@pytest.mark.asyncio
async def test_ordered_request_and_positive_below_cap(setup):
    agent, backend, session = setup
    history = [{"role": "user", "content": "1"}]
    await request(history, False, tools=[{"a": 1, "b": 2}])
    await request(history, False, tools=[{"b": 2, "a": 1}])
    assert backend.counts == [1, 1]
    session.completions.set_last_reward(1.0)
    leaves = session.export_interactions(
        discount=1, style="concat", drop_retry_orphans=True, episode_reward=1.0
    )
    assert list(leaves) == ["2"] and leaves["2"].reward == 1.0


@pytest.mark.asyncio
async def test_real_proxy_failure_vetoes_receipt(setup):
    _, _, session = setup
    await request([{"role": "user", "content": "480"}], False)
    session.mark_system_error("real backend failure")
    info = await srv.end_session("s")
    assert info["system_error"] and info["tool_limit_receipt"] is None


@pytest.mark.asyncio
async def test_paused_summary_after_cap(setup, monkeypatch):
    _, backend, session = setup
    await request([{"role": "user", "content": "480"}], False)
    session.metadata["auxiliary_system_prompts"] = ["summary"]
    monkeypatch.setattr(srv, "_resume_streams", asyncio.Event())
    out = await asyncio.wait_for(
        request([{"role": "system", "content": "summary"}], True), timeout=2
    )
    assert out == ("stop", "Tool call limit reached.", 0)
    assert backend.counts == [480]


@pytest.mark.parametrize("limit", [0, -1, True, 0.5, "10"])
def test_invalid_tool_call_limit(limit):
    with pytest.raises(ValueError, match="arena_tool_call_limit"):
        ArenaStreamAgentWorkflow(econfig={"arena_tool_call_limit": limit})


@pytest.mark.asyncio
async def test_small_limit_counts_parallel_calls_and_rejects_expired_retry(setup):
    _, backend, _ = setup
    session = SessionData("s", metadata={"tool_call_limit": 3})
    srv._session_cache["s"] = session
    assert await request([{"role": "user", "content": "2"}], False) == (
        "tool_calls",
        "real",
        2,
    )
    assert await request([{"role": "user", "content": "3"}], False) == (
        "stop",
        "Tool call limit reached.",
        0,
    )
    end = await srv.end_session("s")
    assert end["tool_limit_receipt"]["released"] == 2
    assert end["tool_limit_receipt"]["generated"] == 5
    with pytest.raises(srv.HTTPException) as exc:
        await request([{"role": "user", "content": "1"}], False)
    assert exc.value.status_code == 410
    assert backend.counts == [2, 3]
