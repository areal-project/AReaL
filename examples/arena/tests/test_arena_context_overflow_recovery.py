# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch

from examples.arena.arena_agent import ArenaStreamAgentWorkflow, _ArenaTaskWaitTimeout
from examples.arena.arena_client import ArenaTaskFailedError, ArenaTaskResult
from examples.arena.tests.test_swe_arena_abbreviated_receipt import (
    _error as _runner_failure_error,
)
from examples.arena.tests.test_swe_arena_multi_stream import (
    _core_execution_timeout_error,
    _core_review_failure_error,
    _core_tool_budget_failure_error,
)
from tests.experimental.openai.test_context_overflow_recovery import (
    _FakeProxyClient,
    _RecordingFailingAgent,
)

from areal.api import ModelResponse
from areal.experimental.openai.proxy import workflow as workflow_module
from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
from areal.experimental.openai.types import (
    InteractionWithTokenLogpReward,
)
from areal.infra import workflow_context
from areal.infra.workflow_context import WorkflowContext
from areal.utils import stats_tracker


class _CoreToolBudgetFailingAgent(_RecordingFailingAgent):
    def __init__(self):
        super().__init__()
        self.error = _core_tool_budget_failure_error()

    async def run(self, data, **kwargs):
        raise self.error

    @staticmethod
    def classify_proxy_failure(error, *, context_overflow, interaction_count):
        return ArenaStreamAgentWorkflow.classify_proxy_failure(
            error,
            context_overflow=context_overflow,
            interaction_count=interaction_count,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    ["invalid_tool_json", "context_limit", "tool_argument_budget", "agent_deadline"],
)
@pytest.mark.parametrize("proxy_system_error", [False, True])
@pytest.mark.parametrize("export_style", ["individual", "concat"])
async def test_tw_review_failure_recovers_zero_with_system_error_veto(
    monkeypatch, failure, proxy_system_error, export_style
):
    """The actual Arena classifier exports model failures and rejects proxy faults."""
    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.example")
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    client = _FakeProxyClient()
    client.context_overflow = False
    client.invalid_tool_json = failure == "invalid_tool_json"
    client.system_error = proxy_system_error
    client.export_interactions = AsyncMock(
        return_value={"completion-1": client.interaction}
    )
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: client
    )
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    agent = ArenaStreamAgentWorkflow(
        econfig={"arena_streams": [{"name": "test", "stream_id": "stream"}]}
    )
    agent.persist_episode_result = AsyncMock()
    error = (
        _core_execution_timeout_error(completed_turns=2)
        if failure == "agent_deadline"
        else _core_review_failure_error(failure, completed_turns=2)
    )
    workflow = OpenAIProxyWorkflow(
        mode="inline", agent=agent, export_style=export_style
    )
    monkeypatch.setattr(workflow, "_run_agent", AsyncMock(side_effect=error))
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    workflow_context.set(WorkflowContext(task_id=22, sample_idx=3, group_size=12))
    try:
        if proxy_system_error:
            with pytest.raises(ArenaTaskFailedError):
                await workflow.arun_episode(None, {})
            assert client.last_reward is None
            client.export_interactions.assert_not_awaited()
        else:
            result = await workflow.arun_episode(None, {})
            assert result["completion-1"].reward == client.last_reward == 0.0
            if export_style == "concat":
                assert (
                    client.export_interactions.await_args.kwargs["episode_reward"]
                    == 0.0
                )
            else:
                assert result["completion-1"].rollout_reward == 0.0
            agent.persist_episode_result.assert_awaited_once_with({}, 0.0)
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)


@pytest.mark.parametrize("receipt", ["envelope", "full"])
@pytest.mark.parametrize("overflow", [False, True])
@pytest.mark.parametrize(
    "fault", [None, "http500", "timeout", "collect", "broken_native", "bad_exit"]
)
def test_runner_overflow_requires_unambiguous_terminal_failure(
    receipt, overflow, fault
):
    raw = {
        "error": "harness: running setup hook (timeout=10m0s)",
        "harness": {"phase": "agent", "exit_code": 1, "result_status": "ERROR"},
    }
    if receipt == "full":
        raw = {
            "implementation": "rust-core-runtime",
            "status": "ERROR",
            "exit_code": 1,
            "execution_state": "exited",
            "turn_statuses": ["failed"],
            "recorded_turn_statuses": ["failed"],
            "root_turn_statuses": ["failed"],
            "unconfirmed_tools": [],
            "unconfirmed_tool_count": 0,
            "delivery": None,
            "error": [
                {
                    "message": "model reported a streaming error (event=error, "
                    'code=Some("context_length_exceeded"), '
                    'type=Some("context_length_exceeded"), reason=None)'
                }
            ],
        }
    if fault == "broken_native":
        raw["nativeRlReceiptVersion"] = 1
    elif fault == "bad_exit":
        (raw["harness"] if receipt == "envelope" else raw)["exit_code"] = 137
    elif fault:
        message = {
            "http500": "HTTP 500 Internal Server Error",
            "timeout": "agent timed out",
            "collect": "collect hook failed",
        }[fault]
        if receipt == "full":
            raw["error"].append({"message": message})
        else:
            raw["error"] += "\n" + message
    error = ArenaTaskFailedError(
        task_id="task",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task", status="HARNESS_FAILED", score=0, raw=raw
        ),
    )
    actual = ArenaStreamAgentWorkflow.classify_proxy_failure(
        error, context_overflow=overflow, interaction_count=1
    )
    assert actual == (
        "model_failure_zero" if overflow and fault is None else "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "message,interaction_count,expected",
    [
        (
            "context window limit exceeded: compaction is disabled "
            "(510810 bytes / 196803 estimated tokens)",
            65,
            "model_failure_zero",
        ),
        (
            "context window limit exceeded: compaction is disabled "
            "(510810 bytes / 196803 estimated tokens)",
            0,
            "unknown_failure_reject",
        ),
        ("model stopped with reason: length", 12, "model_failure_zero"),
        ("model stopped with reason: length", 0, "unknown_failure_reject"),
        (
            "model stopped without visible output or tool calls",
            11,
            "model_failure_zero",
        ),
        (
            "model stopped without visible output or tool calls",
            0,
            "unknown_failure_reject",
        ),
        ("model stopped without visible output", 11, "unknown_failure_reject"),
        ("model stopped with reason: error", 12, "unknown_failure_reject"),
        ("agent timed out", 65, "unknown_failure_reject"),
        ("HTTP 400 context length exceeded", 65, "unknown_failure_reject"),
    ],
)
def test_harness_model_failure_uses_terminal_receipt(
    message, interaction_count, expected
):
    raw = {
        "error": "harness: running setup hook (timeout=10m0s)",
        "harness": {"phase": "agent", "exit_code": 1, "result_status": "ERROR"},
    }
    error = ArenaTaskFailedError(
        task_id="task",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task", status="HARNESS_FAILED", score=0, raw=raw
        ),
    )
    error.harness_result = {
        "implementation": "rust-core-runtime",
        "status": "ERROR",
        "exit_code": 1,
        "turn_statuses": ["failed"],
        "delivery": None,
        "error": [{"message": message}],
    }
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=interaction_count
        )
        == expected
    )
    assert error.result.raw == raw


@pytest.mark.parametrize(
    "message",
    [
        "model stopped with reason: length",
        "model stopped without visible output or tool calls",
    ],
)
def test_harness_model_failure_does_not_override_system_error(message):
    error = ArenaTaskFailedError(
        task_id="task",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task",
            status="HARNESS_FAILED",
            score=0,
            raw={
                "error": "harness: agent phase error: HTTP 500 Internal Server Error",
                "harness": {
                    "phase": "agent",
                    "exit_code": 1,
                    "result_status": "ERROR",
                },
            },
        ),
    )
    error.harness_result = {
        "implementation": "rust-core-runtime",
        "status": "ERROR",
        "exit_code": 1,
        "turn_statuses": ["failed"],
        "delivery": None,
        "error": [{"message": message}],
    }
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=12
        )
        == "unknown_failure_reject"
    )


def test_gameagent_metadata_does_not_change_receipt_family():
    error = ArenaTaskFailedError(
        task_id="task",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task",
            status="HARNESS_FAILED",
            score=0,
            raw={
                "outcome_code": "AGENT_MAX_TURNS_EXCEEDED",
                "harness": {"phase": "agent"},
            },
        ),
    )
    assert (
        ArenaStreamAgentWorkflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=1
        )
        == "model_failure_zero"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("valid_siblings", [7, 8, 11])
@pytest.mark.parametrize("normalization", ["none", "mean", "std"])
@pytest.mark.parametrize(
    "status", ["LOCAL_WAIT_TIMEOUT", "FAILED", "ERROR", "CANCELLED"]
)
async def test_arena_terminal_failure_preserves_healthy_siblings(
    monkeypatch, valid_siblings, normalization, status
):
    """Unscored task failures keep siblings and the configured group threshold."""
    from areal.api import RolloutWorkflow
    from areal.infra.remote_inf_engine import GroupedRolloutWorkflow

    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.example")
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    client = _FakeProxyClient()
    client.context_overflow = True
    client.invalid_tool_json = True
    client.export_interactions = AsyncMock()
    monkeypatch.setattr(workflow_module, "OpenAIProxyClient", lambda **_: client)
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    agent = ArenaStreamAgentWorkflow(reject_terminal_task_failures=True)
    proxy = OpenAIProxyWorkflow(mode="inline", agent=agent)
    monkeypatch.setattr(proxy, "_grant_capacity", AsyncMock())
    error = (
        _ArenaTaskWaitTimeout("task", 15000)
        if status == "LOCAL_WAIT_TIMEOUT"
        else ArenaTaskFailedError(
            task_id="task",
            status=status,
            result=ArenaTaskResult(
                task_id="task",
                status=status,
                score=None,
                raw={"error": "reward exec (http_5xx): reward exited with code 1"},
            ),
        )
    )
    monkeypatch.setattr(proxy, "_run_agent", AsyncMock(side_effect=error))
    finished = []
    healthy = {}
    rejected = asyncio.Event()
    failed_siblings = 12 - valid_siblings

    class Episodes(RolloutWorkflow):
        async def arun_episode(self, engine, data):
            index = workflow_context.get().sample_idx
            if index < failed_siblings:
                result = await proxy.arun_episode(engine, data)
                rejected.set()
                return result
            await rejected.wait()
            await asyncio.sleep(0)
            interaction = InteractionWithTokenLogpReward(
                reward=float(index % 2),
                model_response=ModelResponse(
                    input_tokens=[1, index + 2],
                    output_tokens=[index + 20],
                    output_logprobs=[-0.1],
                    output_versions=[4],
                ),
            )
            healthy[f"peer-{index}"] = interaction
            finished.append(index)
            return {f"peer-{index}": interaction}

    grouped = GroupedRolloutWorkflow(
        Episodes(),
        group_size=12,
        min_usable_group_size=8,
        logger=MagicMock(),
        reward_normalization=normalization != "none",
        reward_normalization_use_std=normalization == "std",
    )
    try:
        result = await grouped.arun_episode(None, {})
        assert sorted(finished) == list(range(failed_siblings, 12))
        assert client.last_reward is None
        client.export_interactions.assert_not_awaited()
        if valid_siblings < 8:
            assert result is None
        else:
            assert result == healthy
            raw_rewards = torch.tensor(
                [float(index % 2) for index in range(failed_siblings, 12)]
            )
            expected = raw_rewards
            if normalization != "none":
                expected = raw_rewards - raw_rewards.mean()
                if normalization == "std":
                    expected = expected / raw_rewards.std(unbiased=False)
            actual = torch.tensor([result[key].reward for key in healthy])
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
            for index in range(failed_siblings, 12):
                row = result[f"peer-{index}"]
                assert row.model_response.output_tokens == [index + 20]
                assert row.model_response.output_versions == [4]
    finally:
        stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("receipt_kind", ["core", "review", "runner", "adopted_runner"])
@pytest.mark.parametrize("interaction_count", [0, 1])
@pytest.mark.parametrize("proxy_system_error", [False, True])
async def test_core_tool_budget_failure_recovers_proxy_interactions_with_zero_reward(
    monkeypatch, receipt_kind, interaction_count, proxy_system_error
):
    """Recover verified budget failures only with usable tokens and a healthy proxy."""
    fake_client = _FakeProxyClient(interaction_count=interaction_count)
    fake_client.context_overflow = False
    fake_client.system_error = proxy_system_error
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    agent = _CoreToolBudgetFailingAgent()
    if receipt_kind == "review":
        agent.error = _core_tool_budget_failure_error(continuations=2)
    elif receipt_kind in {"runner", "adopted_runner"}:
        agent.error = _runner_failure_error(
            adopted=receipt_kind == "adopted_runner",
            message="tool_call_budget_exceeded: argument_bytes (limit 65536, observed 69773)",
        )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=agent)
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    stats_tracker.export_all(reset=True)
    workflow_context.set(WorkflowContext(task_id=17))
    try:
        if proxy_system_error or interaction_count == 0:
            with pytest.raises(ArenaTaskFailedError):
                await workflow.arun_episode(engine=None, data={})
            assert fake_client.last_reward is None
            assert agent.failure_dispositions[0][2] == (
                "system_failure_reject"
                if proxy_system_error
                else "unknown_failure_reject"
            )
            return
        result = await workflow.arun_episode(engine=None, data={})
        assert result == {"completion-1": fake_client.interaction}
        assert fake_client.last_reward == 0.0
        assert fake_client.interaction.reward == 0.0
        assert agent.failure_dispositions[0][2] == "model_failure_zero"
        assert agent.persisted_rewards == [({}, 0.0)]
        stats = stats_tracker.export_all(reset=True)
        assert stats["rollout/reward"] == 0.0
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,can_reject_sample",
    [
        ("HARNESS_FAILED", True),
        ("TIMEOUT", True),
        ("NO_OUTPUT", True),
        ("EVAL_FAILED", True),
        ("SETUP_FAILED", True),
        ("COLLECT_FAILED", True),
        ("FAILED", True),
        ("ERROR", True),
        ("CANCELLED", True),
        ("LOCAL_WAIT_TIMEOUT", True),
        ("CLIENT_TIMEOUT", False),
    ],
)
@pytest.mark.parametrize("reject_terminal_task_failures", [False, True])
@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize("proxy_system_error", [False, True])
async def test_arena_unhealthy_receipt_rejection_preserves_failure_scope(
    monkeypatch,
    status,
    can_reject_sample,
    reject_terminal_task_failures,
    context_overflow,
    proxy_system_error,
):
    """Task failures stay unscored; proxy failures still abort the group."""
    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.example")
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    fake_client = _FakeProxyClient()
    fake_client.context_overflow = context_overflow
    fake_client.system_error = proxy_system_error
    fake_client.export_interactions = AsyncMock()
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    agent = ArenaStreamAgentWorkflow(
        econfig={
            "arena_streams": [
                {
                    "name": "test",
                    "stream_id": "stream",
                }
            ]
        },
        reject_terminal_task_failures=reject_terminal_task_failures,
    )
    agent.persist_episode_result = AsyncMock()
    error = ArenaTaskFailedError(
        task_id="task",
        status=status,
        result=ArenaTaskResult(
            task_id="task",
            status=status,
            score=0.0,
            raw={
                "nativeRlReceiptVersion": 1,
                "nativeExportHealthy": False,
                "outcome_code": "AGENT_MAX_TURNS_EXCEEDED",
                "error": "harness: harness agent phase exited with code 1: "
                "harness: agent phase error: claude reported error:",
            },
        ),
    )
    if status == "LOCAL_WAIT_TIMEOUT":
        error = _ArenaTaskWaitTimeout("task", 15000.0)
    elif status == "CLIENT_TIMEOUT":
        error = TimeoutError("client poll timed out")
    workflow = OpenAIProxyWorkflow(mode="inline", agent=agent)
    monkeypatch.setattr(workflow, "_run_agent", AsyncMock(side_effect=error))
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=6))
    try:
        if (
            reject_terminal_task_failures
            and can_reject_sample
            and not proxy_system_error
        ):
            assert await workflow.arun_episode(engine=None, data={}) is None
        else:
            with pytest.raises(type(error)) as caught:
                await workflow.arun_episode(engine=None, data={})
            assert caught.value is error
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)
    assert fake_client.last_reward is None
    fake_client.export_interactions.assert_not_awaited()
    agent.persist_episode_result.assert_awaited_once_with({}, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("context_overflow", [False, True])
@pytest.mark.parametrize(
    "raw,requires_overflow",
    [
        ({"outcome_code": "AGENT_MAX_TURNS_EXCEEDED"}, False),
        (
            {
                "error": "harness: harness agent phase exited with code 1: "
                "harness: agent phase error: claude reported error: Prompt is too long"
            },
            False,
        ),
        (
            {
                "error": "harness: harness agent phase exited with code 1: "
                "2026/09/23 12:00:00 harness: agent phase error: claude reported error:\n"
                "2026/09/23 12:00:00 harness: running collect hook\n"
                "2026/09/23 12:00:00 harness: claude reported error:"
            },
            True,
        ),
    ],
)
@pytest.mark.parametrize(
    "trajectory",
    ["usable", "system_error", "no_interactions", "empty_export", "failed_export"],
)
async def test_arena_legacy_model_failure_requires_usable_proxy_trajectory(
    monkeypatch, raw, requires_overflow, context_overflow, trajectory
):
    """Real legacy classification only trains successfully exported model interactions."""
    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.example")
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    fake_client = _FakeProxyClient(
        interaction_count=0 if trajectory == "no_interactions" else 1
    )
    fake_client.context_overflow = context_overflow
    fake_client.system_error = trajectory == "system_error"
    fake_client.export_interactions = AsyncMock(
        return_value={}
        if trajectory == "empty_export"
        else {"completion-1": fake_client.interaction},
        side_effect=RuntimeError("export failed")
        if trajectory == "failed_export"
        else None,
    )
    monkeypatch.setattr(
        workflow_module, "OpenAIProxyClient", lambda *args, **kwargs: fake_client
    )
    agent = ArenaStreamAgentWorkflow(
        econfig={"arena_streams": [{"name": "test", "stream_id": "stream"}]}
    )
    agent.persist_episode_result = AsyncMock()
    error = ArenaTaskFailedError(
        task_id="task",
        status="HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task", status="HARNESS_FAILED", score=0.0, raw=raw
        ),
    )
    workflow = OpenAIProxyWorkflow(mode="inline", agent=agent)
    monkeypatch.setattr(workflow, "_run_agent", AsyncMock(side_effect=error))
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    monkeypatch.setattr(
        workflow, "_record_interaction_stats", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        workflow, "record_episode_metrics", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=8))
    try:
        if trajectory in {"system_error", "no_interactions"} or (
            requires_overflow and not context_overflow
        ):
            with pytest.raises(ArenaTaskFailedError):
                await workflow.arun_episode(engine=None, data={})
            assert fake_client.last_reward is None
            fake_client.export_interactions.assert_not_awaited()
        elif trajectory == "failed_export":
            with pytest.raises(RuntimeError, match="export failed"):
                await workflow.arun_episode(engine=None, data={})
            agent.persist_episode_result.assert_not_awaited()
        else:
            result = await workflow.arun_episode(engine=None, data={})
            if trajectory == "empty_export":
                assert result is None
                agent.persist_episode_result.assert_awaited_once_with({}, None)
            else:
                assert result["completion-1"].reward == 0.0
                agent.persist_episode_result.assert_awaited_once_with({}, 0.0)
    finally:
        workflow_context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)
