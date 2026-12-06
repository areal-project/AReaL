# SPDX-License-Identifier: Apache-2.0

import asyncio
from dataclasses import asdict, replace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
import torch
from omegaconf import OmegaConf

from examples.swe.arena_agent import ArenaStreamAgentWorkflow
from examples.swe.arena_client import ArenaTaskFailedError, ArenaTaskResult
from examples.swe.utils import SWEPPOConfig
from tests.test_swe_arena_abbreviated_receipt import _error as _runner_failure_error
from tests.test_swe_arena_multi_stream import (
    _core_model_failure_error,
    _core_tool_budget_failure_error,
)

from areal.api import RolloutWorkflow
from areal.infra import workflow_context
from areal.infra.remote_inf_engine import GroupedRolloutWorkflow
from areal.infra.workflow_executor import (
    _RolloutResult,
    consume_workflow_result,
    is_consumed_rollout_metric,
)
from areal.utils import stats_tracker
from areal.utils.rollout_metrics import ConsumedMetrics
from areal.utils.scalar_capture import capture_scalars


@pytest.fixture
def workflow(monkeypatch):
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    monkeypatch.setenv("ARENA_LLM_API_KEY", "test-key")
    agent = ArenaStreamAgentWorkflow(
        econfig={"arena_base_url": "https://arena.example"}
    )
    monkeypatch.setattr(
        agent.client,
        "register_llm_proxy_async",
        AsyncMock(return_value=("http://arena.example/proxy", "model-1")),
    )
    monkeypatch.setattr(agent.client, "delete_llm_proxy_async", AsyncMock())
    monkeypatch.setattr(agent, "_dump_task_result", AsyncMock())
    return agent


async def run_agent(workflow, data_id="data-1"):
    async with httpx.AsyncClient(trust_env=False) as client:
        return await workflow.run(
            {"stream_id": "stream-1", "data_id": data_id},
            base_url="http://rollout-proxy",
            api_key="session-key",
            arena_http_client=client,
        )


def test_auxiliary_request_policy_is_explicit_and_copied(workflow):
    workflow.gen_args = {"temperature": 0.7}
    assert workflow.get_session_metadata({}) == {
        "generation_args": {"temperature": 0.7}
    }
    prompts = ["Generate a session title."]
    workflow.econfig["arena_auxiliary_system_prompts"] = prompts
    metadata = workflow.get_session_metadata({})
    assert metadata["auxiliary_system_prompts"] == prompts
    metadata["auxiliary_system_prompts"].clear()
    assert prompts == ["Generate a session title."]


@pytest.mark.parametrize("prompts", [None, ["Title"]])
def test_auxiliary_policy_loads_through_training_yaml(
    tmp_path, monkeypatch, workflow, prompts
):
    from areal.api import cli_args
    from areal.utils.stats_logger import StatsLogger

    cfg = OmegaConf.structured(SWEPPOConfig)
    for key in OmegaConf.missing_keys(cfg):
        OmegaConf.update(cfg, key, "test")
    data = OmegaConf.to_container(cfg, resolve=True)
    data["econfig"].pop("arena_auxiliary_system_prompts", None)
    if prompts is not None:
        data["econfig"]["arena_auxiliary_system_prompts"] = prompts
    path = tmp_path / "experiment.yaml"
    OmegaConf.save(OmegaConf.create(data), path)
    monkeypatch.setattr(cli_args.name_resolve, "reconfigure", lambda config: None)
    monkeypatch.setattr(cli_args, "save_config", lambda config, path: None)
    monkeypatch.setattr(
        StatsLogger, "get_log_path", staticmethod(lambda config: str(tmp_path))
    )

    loaded, _ = cli_args.load_expr_config(["--config", str(path)], SWEPPOConfig)
    assert loaded.econfig.arena_auxiliary_system_prompts == (prompts or [])
    workflow.econfig = asdict(loaded.econfig)
    metadata = workflow.get_session_metadata({})
    assert metadata.get("auxiliary_system_prompts", []) == (prompts or [])


@pytest.mark.parametrize("prompts", ["Title request", [""], [123]])
def test_invalid_auxiliary_request_policy_is_rejected(workflow, prompts):
    workflow.econfig["arena_auxiliary_system_prompts"] = prompts
    with pytest.raises(ValueError, match="nonempty strings"):
        workflow.get_session_metadata({})


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["EVAL_FAILED", "HARNESS_FAILED", "SETUP_FAILED"])
@pytest.mark.parametrize("with_result", [False, True])
async def test_rejected_terminal_failure_is_counted_without_export(
    workflow, monkeypatch, status, with_result
):
    result = ArenaTaskResult(task_id="task-1", status=status, score=None)
    error = ArenaTaskFailedError(
        "task-1", status, result=result if with_result else None
    )
    monkeypatch.setattr(
        workflow.client, "launch_one_task_result", AsyncMock(side_effect=error)
    )
    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        with pytest.raises(ArenaTaskFailedError) as raised:
            await run_agent(workflow)
    assert raised.value is error
    assert metrics["rollout/task_attempt/error"] == [1.0]
    assert metrics["rollout/task_error"] == [1.0]
    assert metrics[f"rollout/task_status/{status}"] == [1.0]
    assert metrics["rollout/harness_error"] == [float(status == "HARNESS_FAILED")]
    assert metrics["rollout/stream/stream-1/task_error"] == [1.0]
    assert metrics["rollout/stream/stream-1/harness_error"] == [
        float(status == "HARNESS_FAILED")
    ]
    assert "rollout/training_score" not in metrics


@pytest.mark.asyncio
async def test_recovered_harness_failure_export_does_not_double_count(
    workflow, monkeypatch
):
    result = ArenaTaskResult(
        task_id="task-1",
        status="HARNESS_FAILED",
        score=None,
        raw={"outcome_code": "AGENT_MAX_TURNS_EXCEEDED"},
    )
    error = ArenaTaskFailedError("task-1", result.status, result=result)
    monkeypatch.setattr(
        workflow.client, "launch_one_task_result", AsyncMock(side_effect=error)
    )
    data = {"stream_id": "stream-1", "data_id": "data-1"}
    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        with pytest.raises(ArenaTaskFailedError):
            await run_agent(workflow)
        await workflow.record_failure_disposition(data, error, "model_failure_zero")
        workflow.record_episode_metrics(data, 0.0)
    assert metrics["rollout/harness_error"] == [1.0]
    assert metrics["rollout/harness_error/AGENT_MAX_TURNS_EXCEEDED"] == [1.0]
    assert metrics["rollout/task_attempt/error"] == [1.0]
    assert metrics["rollout/training_score"] == [0.0]


@pytest.mark.asyncio
async def test_tool_call_budget_exceeded_harness_failure_records_rate(
    workflow, monkeypatch
):
    summary = "GAMEAGENT_OUTCOME_CODE=LLM_RESPONSE_FAILED GAMEAGENT_OUTCOME_CLASS=agent"
    outcome = {
        "code": "LLM_RESPONSE_FAILED",
        "class": "agent",
        "source": "core_tool_decoder",
        "details": {
            "code": "tool_call_budget_exceeded",
            "budget": "argument_bytes",
            "limit": 65536,
            "observed": 94917,
        },
    }
    message = "tool_call_budget_exceeded: argument_bytes (limit 65536, observed 94917)"
    result = ArenaTaskResult(
        task_id="task-1",
        status="HARNESS_FAILED",
        score=0.0,
        raw={
            "error": f"harness: running setup hook (timeout=10m0s)\n{summary}",
            "harness": {
                "phase": "agent",
                "result_status": "ERROR",
                "exit_code": 1,
                "summary": summary,
            },
            "outcome": outcome,
        },
    )
    error = ArenaTaskFailedError("task-1", result.status, result=result)
    error.harness_result = {
        "implementation": "rust-core-runtime",
        "status": "ERROR",
        "exit_code": 1,
        "turn_statuses": ["failed"],
        "delivery": None,
        "summary": summary,
        "error": [{"message": message, "outcome": outcome.copy()}],
        "raw": {"outcome": outcome.copy()},
    }
    monkeypatch.setattr(
        workflow.client, "launch_one_task_result", AsyncMock(side_effect=error)
    )
    monkeypatch.setattr(
        workflow.client,
        "get_harness_result_async",
        AsyncMock(return_value=error.harness_result),
    )

    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        with pytest.raises(ArenaTaskFailedError):
            await run_agent(workflow)

    assert metrics["rollout/harness_error"] == [1.0]
    assert metrics["rollout/harness_error/tool_call_budget_exceeded_rate"] == [1.0]


@pytest.mark.asyncio
async def test_other_harness_failure_records_zero_tool_call_budget_rate(
    workflow, monkeypatch
):
    error = ArenaTaskFailedError(
        "task-1",
        "HARNESS_FAILED",
        result=ArenaTaskResult(
            task_id="task-1", status="HARNESS_FAILED", score=0.0, raw={}
        ),
    )
    monkeypatch.setattr(
        workflow.client, "launch_one_task_result", AsyncMock(side_effect=error)
    )

    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        with pytest.raises(ArenaTaskFailedError):
            await run_agent(workflow)

    assert metrics["rollout/harness_error/tool_call_budget_exceeded_rate"] == [0.0]


@pytest.mark.asyncio
async def test_structured_budget_metric_requires_matching_receipt(
    workflow, monkeypatch
):
    outcome = {
        "code": "LLM_RESPONSE_FAILED",
        "class": "agent",
        "source": "core_tool_decoder",
        "details": {
            "code": "tool_call_budget_exceeded",
            "budget": "argument_bytes",
            "limit": 100,
            "observed": 101,
        },
    }
    summary = "GAMEAGENT_OUTCOME_CODE=LLM_RESPONSE_FAILED GAMEAGENT_OUTCOME_CLASS=agent"
    result = ArenaTaskResult(
        task_id="task-1",
        status="HARNESS_FAILED",
        score=0.0,
        raw={
            "error": f"harness: running setup hook (timeout=10m0s)\n{summary}",
            "harness": {
                "phase": "agent",
                "result_status": "ERROR",
                "exit_code": 1,
                "summary": summary,
            },
            "outcome": outcome,
        },
    )
    error = ArenaTaskFailedError("task-1", result.status, result=result)
    error.harness_result = {
        "implementation": "rust-core-runtime",
        "status": "ERROR",
        "exit_code": 1,
        "turn_statuses": ["failed"],
        "delivery": None,
        "summary": summary,
        "error": [
            {
                "message": "tool_call_budget_exceeded: argument_bytes (limit 100, observed 101)",
                "outcome": outcome.copy(),
            }
        ],
        "raw": {"outcome": outcome.copy()},
    }
    monkeypatch.setattr(
        workflow.client, "launch_one_task_result", AsyncMock(side_effect=error)
    )
    monkeypatch.setattr(
        workflow.client,
        "get_harness_result_async",
        AsyncMock(return_value=error.harness_result),
    )

    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        with pytest.raises(ArenaTaskFailedError):
            await run_agent(workflow)

    assert metrics["rollout/harness_error/tool_call_budget_exceeded_rate"] == [1.0]

    error.harness_result["raw"]["outcome"]["details"]["observed"] = 102
    monkeypatch.setattr(
        workflow.client, "launch_one_task_result", AsyncMock(side_effect=error)
    )
    monkeypatch.setattr(
        workflow.client,
        "get_harness_result_async",
        AsyncMock(return_value=error.harness_result),
    )
    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        with pytest.raises(ArenaTaskFailedError):
            await run_agent(workflow)
    assert metrics["rollout/harness_error/tool_call_budget_exceeded_rate"] == [0.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["DONE", "EVAL_FAILED"])
async def test_non_harness_terminal_task_records_zero_tool_call_budget_rate(
    workflow, monkeypatch, status
):
    result = ArenaTaskResult(
        task_id="task-1", status=status, score=0.5 if status == "DONE" else None
    )
    if status == "DONE":
        launch = AsyncMock(return_value=result)
        expected_status_metric = "rollout/task_status/DONE"
    else:
        launch = AsyncMock(
            side_effect=ArenaTaskFailedError("task-1", status, result=result)
        )
        expected_status_metric = "rollout/task_status/EVAL_FAILED"
    monkeypatch.setattr(workflow.client, "launch_one_task_result", launch)

    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        if status == "DONE":
            await run_agent(workflow)
        else:
            with pytest.raises(ArenaTaskFailedError):
                await run_agent(workflow)

    assert metrics[expected_status_metric] == [1.0]
    assert metrics["rollout/harness_error/tool_call_budget_exceeded_rate"] == [0.0]


@pytest.mark.parametrize("receipt_kind", ["core", "review", "runner", "adopted_runner"])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing_receipt",
        "failed_collection",
        "malformed_collection",
        "runner_timeout",
        "external_interruption",
        "receipt_failure",
        "wrong_message",
        "eval_failed",
    ],
)
def test_budget_failure_metrics_and_metadata_require_healthy_receipt(
    workflow, receipt_kind, fault
):
    """Both metric names accept the same receipts as model-failure recovery."""
    if receipt_kind in {"core", "review"}:
        error = _core_tool_budget_failure_error(
            continuations=2 if receipt_kind == "review" else 0
        )
    else:
        error = _runner_failure_error(
            adopted=receipt_kind == "adopted_runner",
            message="tool_call_budget_exceeded: argument_bytes (limit 65536, observed 69773)",
        )
    if fault == "missing_receipt":
        error.harness_result = None
    elif fault == "failed_collection":
        error.harness_result["collection"] = {"status": "ERROR"}
    elif fault == "malformed_collection":
        error.harness_result["collection"] = None
    elif fault == "runner_timeout":
        error.harness_result["observed_runner_timeout"] = True
    elif fault == "external_interruption":
        error.harness_result["observed_external_interruption"] = True
    elif fault == "receipt_failure":
        error.harness_result["failure"] = {"code": "EXPORT_FAILED"}
    elif fault == "wrong_message":
        error.harness_result["error"][-1]["message"] = "HTTP 503 service unavailable"
    elif fault == "eval_failed":
        error.status = "EVAL_FAILED"

    workflow._task_result.set(error.result)
    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        workflow._record_attempt_metrics({}, error)

    for name in ("tool_call_budget_exceeded_rate", "tool_call_argument_bytes_exceeded"):
        assert metrics[f"rollout/harness_error/{name}"] == [float(fault is None)]
    assert metrics["rollout/harness_error/empty_completion"] == [0.0]
    assert workflow.get_episode_metadata().get("harness_failure_reason") == (
        "tool_call_argument_bytes_exceeded" if fault is None else None
    )
    assert workflow.classify_proxy_failure(
        error, context_overflow=False, interaction_count=2
    ) == (
        "model_failure_zero"
        if fault is None
        else "system_failure_reject"
        if fault == "eval_failed"
        else "unknown_failure_reject"
    )
    # Cause metrics count the terminal Harness failure even without exportable tokens.
    assert (
        workflow.classify_proxy_failure(
            error, context_overflow=False, interaction_count=0
        )
        != "model_failure_zero"
    )


@pytest.mark.asyncio
async def test_concurrent_failure_reasons_keep_metadata_and_terminal_denominator(
    workflow, monkeypatch
):
    """Rejected failures count once, without sharing their reason across sessions."""
    errors = {
        "budget": _core_tool_budget_failure_error(),
        "empty": _core_model_failure_error(
            "LLM_RESPONSE_FAILED",
            "empty_completion",
            "model stopped without visible output or tool calls",
        ),
    }
    for name, error in errors.items():
        error.task_id = name
        error.result = replace(error.result, task_id=name)

    async def launch(**kwargs):
        await asyncio.sleep(0)
        name = kwargs["data_id"]
        if name in errors:
            raise errors[name]
        if name == "cancelled":
            raise asyncio.CancelledError()
        return ArenaTaskResult(task_id=name, status="DONE", score=0.5)

    async def receipt(task_id, **kwargs):
        return errors[task_id].harness_result

    async def run_and_check_reason(name):
        try:
            await run_agent(workflow, name)
        except (ArenaTaskFailedError, asyncio.CancelledError):
            pass
        await asyncio.sleep(0)
        expected = {
            "budget": "tool_call_argument_bytes_exceeded",
            "empty": "empty_completion",
        }.get(name)
        assert workflow.get_episode_metadata().get("harness_failure_reason") == expected
        # A later success in the same session must clear the previous reason.
        await run_agent(workflow, "success")
        assert "harness_failure_reason" not in workflow.get_episode_metadata()

    monkeypatch.setattr(workflow.client, "launch_one_task_result", launch)
    monkeypatch.setattr(workflow.client, "get_harness_result_async", receipt)
    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        await asyncio.gather(
            *(
                run_and_check_reason(name)
                for name in ("budget", "empty", "success", "cancelled")
            )
        )

    consumed = ConsumedMetrics()
    consume_workflow_result(_RolloutResult(0, None, metrics), metrics=consumed)
    stats = consumed.export()
    assert stats["rollout/task_attempt_count"] == 8
    assert stats["rollout/task_result_count"] == 7
    for reason in (
        "tool_call_budget_exceeded_rate",
        "tool_call_argument_bytes_exceeded",
        "empty_completion",
    ):
        assert stats[f"rollout/harness_error/{reason}"] == pytest.approx(1 / 7)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [RuntimeError("launch failed"), asyncio.CancelledError()]
)
async def test_local_failure_does_not_invent_terminal_result(
    workflow, monkeypatch, error
):
    monkeypatch.setattr(
        workflow.client, "launch_one_task_result", AsyncMock(side_effect=error)
    )
    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        with pytest.raises(type(error)):
            await run_agent(workflow)
    assert metrics["rollout/task_attempt/success"] == [0.0]
    assert metrics["rollout/task_attempt/cancelled"] == [
        float(isinstance(error, asyncio.CancelledError))
    ]
    assert "rollout/harness_error" not in metrics
    assert "rollout/stream/stream-1/harness_error" not in metrics


@pytest.mark.asyncio
async def test_concurrent_rejected_group_preserves_terminal_denominator(
    workflow, monkeypatch
):
    async def launch(**kwargs):
        # Let calls overlap to exercise the shared workflow's task-local state.
        await asyncio.sleep(0)
        data_id = kwargs["data_id"]
        if data_id == "success":
            return ArenaTaskResult(task_id=data_id, status="DONE", score=0.5)
        if data_id == "cancelled":
            raise asyncio.CancelledError()
        raise ArenaTaskFailedError(data_id, data_id)

    monkeypatch.setattr(workflow.client, "launch_one_task_result", launch)
    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        await asyncio.gather(
            *(
                run_agent(workflow, name)
                for name in ["success", "HARNESS_FAILED", "EVAL_FAILED", "cancelled"]
            ),
            return_exceptions=True,
        )
    consumed = ConsumedMetrics()
    assert (
        consume_workflow_result(_RolloutResult(0, None, metrics), metrics=consumed)
        is None
    )
    stats = consumed.export()
    assert stats["rollout/task_attempt_count"] == 4
    assert stats["rollout/task_result_count"] == 3
    assert stats["rollout/task_attempt/cancelled"] == 0.25
    assert stats["rollout/harness_error"] == pytest.approx(1 / 3)
    assert stats["rollout/task_error"] == pytest.approx(2 / 3)
    assert "rollout/reward_sample_count" not in stats
    assert consumed.export() == {}


@pytest.mark.asyncio
async def test_stream_attempts_keep_independent_terminal_denominators(workflow):
    """Concurrent streams retain failures even when no trajectory is accepted."""

    async def attempt(stream, status):
        result = (
            ArenaTaskResult(task_id=stream, status=status, score=1.0)
            if status == "DONE"
            else None
        )
        error = (
            asyncio.CancelledError()
            if status == "cancelled"
            else ArenaTaskFailedError(stream, status)
            if result is None
            else None
        )
        workflow._task_result.set(result)
        await asyncio.sleep(0)
        workflow._record_attempt_metrics({"arena_stream_name": stream}, error)

    with capture_scalars(select=is_consumed_rollout_metric) as metrics:
        await asyncio.gather(
            attempt("a", "DONE"),
            attempt("a", "HARNESS_FAILED"),
            attempt("b", "EVAL_FAILED"),
            attempt("b", "cancelled"),
        )
    consumed = ConsumedMetrics()
    consume_workflow_result(_RolloutResult(0, None, metrics), metrics=consumed)
    stats = consumed.export()
    assert stats["rollout/stream/a/harness_error"] == 0.5
    assert stats["rollout/stream/a/task_error"] == 0.5
    assert stats["rollout/stream/a/task_result_count"] == 2
    assert stats["rollout/stream/b/harness_error"] == 0
    assert stats["rollout/stream/b/task_error"] == 1
    assert stats["rollout/stream/b/task_result_count"] == 1
    assert stats["rollout/stream/b/task_attempt_count"] == 2
    assert stats["rollout/task_result_count"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("has_finished_jobs", [False, True])
async def test_impossible_group_cancels_only_outstanding_arena_jobs(
    workflow, has_finished_jobs
):
    """Prune only live jobs and retain observed attempts, terminal results, and scores."""
    finished_jobs = {9, 10} if has_finished_jobs else set()
    exporting = asyncio.Event()
    completed = asyncio.Event()
    first_four_done = asyncio.Event()
    allow_fifth = asyncio.Event()
    release_receipt = asyncio.Event()
    all_launched = asyncio.Event()
    launched = []
    cancelled = []
    rejected = []
    never = asyncio.Event()

    async def handle(request):
        index = workflow_context.get().sample_idx
        path = request.url.path
        if path.endswith("/launch_one_task"):
            launched.append(index)
            if len(launched) == 12:
                all_launched.set()
            if index == 11:
                await release_receipt.wait()
            return httpx.Response(
                202,
                json={
                    "job_id": f"j-{index}",
                    "task_id": f"t-{index}",
                    "status": "RUNNING",
                },
            )
        if path == f"/openapi/v1/tasks/t-{index}/result":
            await all_launched.wait()
            if index in finished_jobs:
                return httpx.Response(200, json={"status": "DONE", "score": 0.75})
            if index == 4:
                await allow_fifth.wait()
            elif index > 4:
                await never.wait()
            return httpx.Response(200, json={"status": "EVAL_FAILED"})
        assert (request.method, path) == ("POST", f"/openapi/v1/jobs/j-{index}/cancel")
        cancelled.append(index)
        release_receipt.set()
        return httpx.Response(200, json={})

    class Member(RolloutWorkflow):
        record_group_metrics = Mock()

        async def arun_episode(self, engine, data):
            try:
                reward = await workflow.run(
                    data,
                    base_url="http://proxy",
                    api_key="test",
                    arena_http_client=http,
                )
            except ArenaTaskFailedError:
                rejected.append(workflow_context.get().sample_idx)
                if len(rejected) == 4:
                    first_four_done.set()
                return None
            workflow.record_episode_metrics(data, reward)
            if workflow_context.get().sample_idx == 9:
                completed.set()
                return {"completed": torch.tensor([reward])}
            # The score is recorded, but this member is still closing its session.
            exporting.set()
            await never.wait()

    inner = Member()
    grouped = GroupedRolloutWorkflow(inner, 12, Mock(), min_usable_group_size=8)
    stats_tracker.get("rollout").export()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        with capture_scalars(select=is_consumed_rollout_metric) as metrics:
            task = asyncio.create_task(
                grouped.arun_episode(None, {"stream_id": "s", "data_id": "d"})
            )
            try:
                await asyncio.wait_for(first_four_done.wait(), 3)
                if has_finished_jobs:
                    await asyncio.wait_for(completed.wait(), 3)
                    await asyncio.wait_for(exporting.wait(), 3)
                assert not task.done()
                assert not cancelled
                allow_fifth.set()
                assert await asyncio.wait_for(asyncio.shield(task), 3) is None
            finally:
                release_receipt.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    assert sorted(launched) == list(range(12))
    assert sorted(rejected) == list(range(5))
    assert sorted(cancelled) == sorted(set(range(5, 12)) - finished_jobs)
    terminal_count = len(rejected) + len(finished_jobs)
    inner.record_group_metrics.assert_not_called()
    consumed = ConsumedMetrics()
    consume_workflow_result(_RolloutResult(0, None, metrics), metrics=consumed)
    stats = consumed.export()
    for scope in ("rollout", "rollout/stream/s"):
        assert stats[f"{scope}/task_attempt_count"] == len(launched)
        assert stats[f"{scope}/task_result_count"] == terminal_count
        assert stats[f"{scope}/task_attempt/error"] == pytest.approx(
            len(rejected) / len(launched)
        )
        assert stats[f"{scope}/task_status/EVAL_FAILED"] == pytest.approx(
            len(rejected) / terminal_count
        )
        assert stats[f"{scope}/task_attempt/cancelled"] == pytest.approx(
            len(cancelled) / len(launched)
        )
    assert stats["rollout/incomplete_trajectories"] == 5
    for key in ("rollout/arena_score", "rollout/raw_reward"):
        if has_finished_jobs:
            assert stats[key] == pytest.approx(0.75)
            assert stats[f"{key}__count"] == len(finished_jobs)
        else:
            assert key not in stats

    operational = stats_tracker.get("rollout").export()
    for name in ("launch_success", "call_success", "cleanup_success"):
        assert operational[f"rollout/arena/{name}__count"] == len(launched)
