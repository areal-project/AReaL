# SPDX-License-Identifier: Apache-2.0

"""Only backend-confirmed running deadlines may supply model-timeout evidence."""

import hashlib
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from examples.arena.arena_agent import ArenaBackend
from examples.arena.tests.test_swe_arena_multi_stream import (
    _core_tool_json_failure_error,
    _set_core_failure_outcome,
)
from tests.experimental.openai.test_context_overflow_recovery import _FakeProxyClient

from areal.experimental.openai.proxy import workflow as workflow_module
from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
from areal.infra import workflow_context
from areal.utils import stats_tracker
from areal.utils.errors import ModelExecutionTimeoutError


def _model_timeout_error():
    """Legacy Core preserves the terminal proxy message digest after label loss."""
    error = _core_tool_json_failure_error()
    outcome = deepcopy(error.result.raw["outcome"])
    message = ModelExecutionTimeoutError.message.encode("utf-8")
    outcome["details"]["diagnosticSignals"].update(
        messageSha256=hashlib.sha256(message).hexdigest(),
        messageBytes=len(message),
        messageScannedChars=len(message),
    )
    _set_core_failure_outcome(error, outcome)
    return error


@pytest.mark.parametrize(
    "terminal_message,accepted",
    [
        ("model HTTP status 422", True),
        ("model HTTP status 422 Unprocessable Entity", True),
        ("model HTTP status 422 Unprocessable Entity: upstream timeout", False),
        ("model HTTP status 503 Service Unavailable", False),
    ],
)
@pytest.mark.parametrize(
    "fault", [None, "no_local_proof", "wrong_digest", "wrong_status"]
)
def test_core_http_timeout_status_text_requires_matching_proof(
    terminal_message, accepted, fault
):
    """Source-derived Core HttpFailure fixture; no deployed-image provenance.

    AReaL-Harness 9a586229 core/engine/src/model.rs formats reqwest::StatusCode
    with its reason phrase. Keep legacy bare-status receipts supported too.
    """
    error = _model_timeout_error()
    outcome = deepcopy(error.result.raw["outcome"])
    outcome["source"] = "provider_http"
    outcome["details"].update(eventType="http_error", httpStatus=422)
    if fault == "wrong_digest":
        outcome["details"]["diagnosticSignals"]["messageSha256"] = "0" * 64
    elif fault == "wrong_status":
        outcome["details"]["httpStatus"] = 503
    _set_core_failure_outcome(error, outcome)
    error.harness_result["error"][-1]["message"] = terminal_message
    assert ArenaBackend.classify_proxy_failure(
        error,
        context_overflow=False,
        interaction_count=2,
        model_execution_timeout=fault != "no_local_proof",
    ) == (
        "model_failure_zero" if accepted and fault is None else "unknown_failure_reject"
    )


@pytest.mark.parametrize("interaction_count", [0, 2])
@pytest.mark.parametrize("local_timeout", [False, True])
def test_model_timeout_requires_local_and_terminal_proof(
    interaction_count, local_timeout
):
    disposition = ArenaBackend.classify_proxy_failure(
        _model_timeout_error(),
        context_overflow=False,
        interaction_count=interaction_count,
        model_execution_timeout=local_timeout,
    )
    assert disposition == (
        "model_failure_zero"
        if interaction_count and local_timeout
        else "unknown_failure_reject"
    )


@pytest.mark.parametrize(
    "fault",
    [
        "runner_deadline",
        "missing_receipt",
        "wrong_digest",
        "wrong_terminal",
        "collection_failed",
        "external_interruption",
        "system_message",
    ],
)
def test_ambiguous_or_conflicting_timeout_stays_rejected(fault):
    error = _model_timeout_error()
    if fault == "runner_deadline":
        outcome = {
            "class": "agent",
            "code": "AGENT_RUN_TIMEOUT",
            "source": "runner_deadline",
            "details": {"reason": "process_deadline"},
        }
        _set_core_failure_outcome(error, outcome)
        summary = (
            "GAMEAGENT_OUTCOME_CODE=AGENT_RUN_TIMEOUT GAMEAGENT_OUTCOME_CLASS=agent"
        )
        error.result.raw["harness"]["summary"] = summary
        error.harness_result["summary"] = summary
    elif fault == "missing_receipt":
        error.harness_result = None
    elif fault == "wrong_digest":
        outcome = deepcopy(error.result.raw["outcome"])
        outcome["details"]["diagnosticSignals"]["messageSha256"] = "0" * 64
        _set_core_failure_outcome(error, outcome)
    elif fault == "wrong_terminal":
        error.harness_result["raw"]["outcome"]["source"] = "core"
    elif fault == "collection_failed":
        error.harness_result["collection"] = {"status": "ERROR"}
    elif fault == "system_message":
        error.harness_result["error"][-1]["message"] = "HTTP 503 service unavailable"
    else:
        error.harness_result["observed_external_interruption"] = True
    assert (
        ArenaBackend.classify_proxy_failure(
            error,
            context_overflow=False,
            interaction_count=2,
            model_execution_timeout=True,
        )
        == "unknown_failure_reject"
    )


@pytest.mark.parametrize("retained_code", [False, True])
@pytest.mark.parametrize("completed_turns", [0, 2])
def test_timeout_terminal_wrapper_survives_code_preservation(
    retained_code, completed_turns
):
    """Both legacy label loss and preserved typed errors bind to the final turn."""
    error = _model_timeout_error()
    if retained_code:
        outcome = deepcopy(error.result.raw["outcome"])
        outcome["details"]["code"] = ModelExecutionTimeoutError.code
        _set_core_failure_outcome(error, outcome)
        error.harness_result["error"][-1]["message"] = (
            "model reported a streaming error (event=error, "
            'code=Some("model_execution_timeout"), '
            'type=Some("invalid_request_error"), reason=None)'
        )
    error.harness_result["turn_statuses"] = ["completed"] * completed_turns + ["failed"]
    error.harness_result["error"] = [None] * completed_turns + error.harness_result[
        "error"
    ]
    error.harness_result["continuations"] = completed_turns
    assert (
        ArenaBackend.classify_proxy_failure(
            error,
            context_overflow=False,
            interaction_count=2,
            model_execution_timeout=True,
        )
        == "model_failure_zero"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("system_error", [False, True])
@pytest.mark.parametrize("style", ["individual", "concat"])
async def test_timeout_episode_exports_zero_only_with_system_veto_clear(
    monkeypatch, system_error, style
):
    """Actual Arena classification and proxy export preserve the system veto."""
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test-token")
    proxy = _FakeProxyClient()
    proxy.context_overflow = False
    proxy.model_execution_timeout = True
    proxy.system_error = system_error
    proxy.export_interactions = AsyncMock(
        return_value={"completion-1": proxy.interaction}
    )
    monkeypatch.setattr(workflow_module, "OpenAIProxyClient", lambda **kwargs: proxy)
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    agent = ArenaBackend(
        econfig={"arena_base_url": "https://arena.example", "stream_id": "stream"}
    )
    agent.persist_episode_result = AsyncMock()
    workflow = OpenAIProxyWorkflow(
        mode="inline",
        agent=agent,
        proxy_addr="http://rollout-proxy",
        export_style=style,
    )
    error = _model_timeout_error()
    monkeypatch.setattr(agent, "_run_task", AsyncMock(side_effect=error))
    monkeypatch.setattr(
        workflow_context, "get_httpx_client", AsyncMock(return_value=object())
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    try:
        if system_error:
            with pytest.raises(type(error)) as raised:
                await workflow.arun_episode(None, {})
            assert raised.value is error
            assert proxy.last_reward is None
            proxy.export_interactions.assert_not_awaited()
        else:
            result = await workflow.arun_episode(None, {})
            assert result["completion-1"].reward == 0.0
            if style == "individual":
                assert result["completion-1"].rollout_reward == 0.0
            else:
                assert (
                    proxy.export_interactions.await_args.kwargs["episode_reward"] == 0.0
                )
            agent.persist_episode_result.assert_awaited_once_with({}, 0.0)
    finally:
        stats_tracker.export_all(reset=True)
