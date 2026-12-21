# SPDX-License-Identifier: Apache-2.0
"""CPU contract tests for the Harbor recipe and its optional SDK adapters."""

from __future__ import annotations

import asyncio
import importlib.util
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from examples.harbor.tbench_backend import TerminalBenchBackend

from areal.api.env_api import ProxyEndpoint
from areal.experimental.env.harbor import HarborBackend

requires_sdk = pytest.mark.skipif(
    importlib.util.find_spec("harbor") is None, reason="Harbor SDK is optional"
)


def _result(rewards, **kwargs):
    return SimpleNamespace(verifier_result=SimpleNamespace(rewards=rewards), **kwargs)


def test_weighted_objective_preserves_named_metrics_and_default_selector():
    rewards = {"correctness": 1.0, "performance": 0.2, "reward": 0.0}
    assert (
        HarborBackend(reward_weights={})._result_to_outcome(_result(rewards)).reward
        == 0
    )
    backend = HarborBackend(reward_weights={"correctness": 0.7, "performance": 0.3})
    outcome = backend._result_to_outcome(_result(rewards))
    assert outcome.reward == pytest.approx(0.76)
    assert outcome.metrics["harbor_reward_performance"] == 0.2
    for invalid in (None, True, float("inf"), float("nan"), "1"):
        broken = {"correctness": 1, "reward": 1}
        if invalid is not None:
            broken["performance"] = invalid
        outcome = backend._result_to_outcome(_result(broken))
        assert outcome.status == "env_error"
        assert outcome.reward is None
    for invalid in (True, float("inf"), float("nan"), "1"):
        with pytest.raises(ValueError, match="reward_weights"):
            HarborBackend(reward_weights={"score": invalid})


@pytest.mark.parametrize("grade", [0, 1])
@pytest.mark.parametrize(
    "error", [None, "AgentTimeoutError", "NonZeroAgentExitCodeError"]
)
def test_tb1_preserves_authoritative_binary_verdict(grade, error):
    backend = TerminalBenchBackend()
    rewards = {"all_passed": grade, "pass_ratio": 0.5}
    exc = SimpleNamespace(exception_type=error) if error else None
    outcome = backend._result_to_outcome(_result(rewards, exception_info=exc))
    assert outcome.status == "ok"
    assert outcome.reward == grade
    assert outcome.metadata["harbor_rewards"] == rewards


def test_tb1_rejects_ungraded_timeouts_and_incomplete_steps():
    backend = TerminalBenchBackend()
    timeout = SimpleNamespace(exception_type="AgentTimeoutError")
    good = {"all_passed": 1}
    for result in [
        _result(None, exception_info=timeout),
        _result({}, exception_info=timeout),
        _result(good, reward_valid=False),
        _result({"reward": 1}),
        _result({"all_passed": True}),
        _result({"all_passed": 0.2}),
        _result({"all_passed": 1, "pass_ratio": float("nan")}),
        _result(
            good,
            reward_valid=True,
            exception_info=SimpleNamespace(exception_type="TransportError"),
        ),
        _result(
            good,
            step_results=[SimpleNamespace(verifier=object(), verifier_result=None)],
        ),
        _result(good, step_results=[_result({"reward": float("nan")})]),
        _result(
            good,
            agent_result=SimpleNamespace(
                metadata={"harbor_infra_error_code": "sandbox_transport_error"}
            ),
        ),
    ]:
        outcome = backend._result_to_outcome(result)
        assert outcome.status == "env_error"
        assert outcome.reward is None
    limit = SimpleNamespace(exception_type="ContextLengthExceededError")
    assert (
        backend._result_to_outcome(_result(None, exception_info=limit)).status
        == "model_error"
    )
    assert (
        backend._result_to_outcome(
            _result(None, exception_info=limit, verifier=object())
        ).status
        == "env_error"
    )


def test_empty_group_streak_crosses_instances_but_resets_on_progress(tmp_path):
    from areal.infra.workflow_executor import WorkflowContractError

    def group(rewards, enabled=True):
        backend = TerminalBenchBackend(
            max_consecutive_unusable_groups=2 if enabled else 0,
            run_key=str(tmp_path),
        )
        backend.record_group_metrics({}, rewards, 2)

    group([None, None])
    group([0.0, 1.0])
    group([None, 1.0])
    group([None, None], enabled=False)
    with pytest.raises(WorkflowContractError, match="unusable groups"):
        group([None, None])
    group([0.0, 0.0])


@pytest.fixture
def task(tmp_path):
    task = tmp_path / "tiny"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "environment/Dockerfile").write_text("FROM scratch\n")
    (task / "task.toml").write_text('version = "1.0"\n')
    (task / "instruction.md").write_text("Return an answer.\n")
    (task / "tests/test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    return {
        "task_path": str(task),
        "task_id": "exact-id",
        "manifest_index": 7,
        "parser_name": "pytest",
    }


@requires_sdk
@pytest.mark.asyncio
@pytest.mark.parametrize("budget,expected_calls", [(19000, 2), (110, 1)])
async def test_real_trial_construction_and_camel_exchange(
    tmp_path, task, monkeypatch, budget, expected_calls
):
    """Real Trial.create and Camel loop with mock inference, sandbox and verdict."""
    from harbor.models.agent.context import AgentContext
    from harbor.trial.trial import Trial

    from examples.harbor.camel_harbor_agent import resolve_ephemeral_credential

    monkeypatch.setenv("OPENAI_API_KEY", "wrong-ambient-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://unused.invalid")
    seen = {}
    refs = []

    async def fake_run(trial):
        try:
            agent = trial.agent
            ref = trial.config.agent.kwargs["credential_ref"]
            refs.append(ref)
            assert trial.config.agent.kwargs["task_name"] == task["task_id"]
            assert trial.config.agent.env == {}
            assert not trial.config.agent.model_api_key_name
            assert trial.config.verifier.import_path.endswith(":TB1PassRatioVerifier")
            assert trial.config.verifier.kwargs["parser_name"] == "pytest"
            assert "unit-secret" not in trial.config.model_dump_json()
            await asyncio.sleep(0)
            key = resolve_ephemeral_credential(ref)
            calls = []

            async def reply(request):
                assert request.url.path == "/v1/chat/completions"
                assert request.headers["Authorization"] == f"Bearer {key}"
                payload = json.loads(request.content)
                assert payload["temperature"] == 0.7
                assert payload["top_p"] == 0.9
                assert payload["max_tokens"] == 21
                calls.append(payload)
                if len(calls) == 1:
                    message = {
                        "tool_calls": [
                            {
                                "id": "id",
                                "type": "function",
                                "function": {
                                    "name": "shell_exec",
                                    "arguments": '{"id":"s","command":"pwd"}',
                                },
                            }
                        ]
                    }
                else:
                    assert "/workspace" in payload["messages"][-1]["content"]
                    message = {"content": "Done"}
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": message}],
                        "usage": {"prompt_tokens": 90, "completion_tokens": 10},
                    },
                )

            env = SimpleNamespace(
                exec=AsyncMock(
                    return_value=SimpleNamespace(
                        return_code=0, stdout="/workspace", stderr=""
                    )
                )
            )
            async with httpx.AsyncClient(
                transport=httpx.MockTransport(reply)
            ) as client:
                agent._injected_http_client = client
                await agent.run("Operate a shell", env, AgentContext())
            # The previous turn used 100 tokens. The shell output alone
            # exceeds the remaining 10 in the tight-budget case.
            assert len(calls) == expected_calls
            env.exec.assert_awaited_once()
            seen[trial.config.trial_name] = key
            return _result(
                {"all_passed": int(key.endswith("1")), "pass_ratio": 0.5},
                trial_name=trial.config.trial_name,
            )
        finally:
            trial._close_logger_handler()

    monkeypatch.setattr(Trial, "run", fake_run)
    backend = TerminalBenchBackend(
        model="openai/default",
        trials_dir=tmp_path / "trials",
        agent_kwargs={
            "temperature": 0.7,
            "top_p": 0.9,
            "max_tokens_per_turn": 21,
            "max_total_tokens": budget,
            "prompt_style": "clean",
        },
    )
    proxies = [
        ProxyEndpoint("http://localhost:9900/v1", f"unit-secret-{i}", f"session-{i}")
        for i in range(2)
    ]
    outcomes = await asyncio.gather(*(backend.run_episode(task, p) for p in proxies))
    for i, outcome in enumerate(outcomes):
        assert outcome.status == "ok", outcome.reason
        assert outcome.reward == i
        assert outcome.metadata["harbor_task_id"] == "exact-id"
        assert outcome.metadata["harbor_manifest_index"] == 7
        assert seen[outcome.metadata["harbor_trial_name"]] == proxies[i].api_key
    for ref in refs:
        with pytest.raises(ValueError, match="expired"):
            resolve_ephemeral_credential(ref)
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert b"unit-secret" not in path.read_bytes()


@requires_sdk
@pytest.mark.asyncio
async def test_expired_or_cancelled_trial_releases_credential(
    tmp_path, task, monkeypatch
):
    from harbor.trial.trial import Trial

    from examples.harbor.camel_harbor_agent import resolve_ephemeral_credential

    started = asyncio.Event()
    refs = []

    async def create(config):
        refs.append(config.agent.kwargs["credential_ref"])
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(Trial, "create", create)
    proxy = ProxyEndpoint("http://localhost:9000", "dummy", "id")
    backend = TerminalBenchBackend(trials_dir=tmp_path, trial_timeout_sec=0.05)
    outcome = await backend.run_episode(task, proxy)
    assert outcome.status == "env_error" and outcome.reason == "TrialWallClockTimeout"
    started.clear()
    job = asyncio.create_task(backend.run_episode(task, proxy))
    await asyncio.wait_for(started.wait(), timeout=2)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert len(refs) == 2
    for ref in refs:
        with pytest.raises(ValueError, match="expired"):
            resolve_ephemeral_credential(ref)


@requires_sdk
@pytest.mark.asyncio
async def test_failed_setup_and_background_command(tmp_path):
    from examples.harbor.camel_harbor_agent import (
        CamelHarborAgent,
        HarborSandboxTransportError,
    )

    agent = CamelHarborAgent(logs_dir=tmp_path, model_name="openai/default")
    env = SimpleNamespace(
        exec=AsyncMock(
            return_value=SimpleNamespace(
                return_code=1, stderr="Permission denied", stdout=""
            )
        )
    )
    with pytest.raises(HarborSandboxTransportError, match="Permission denied"):
        await agent.setup(env)
    message = await agent._execute_tool(
        env, "shell_exec", {"id": "session", "block": False, "command": "sleep 10"}
    )
    assert "exit_code=1" in message and "Permission denied" in message
    assert "Started background command" not in message


@requires_sdk
@pytest.mark.asyncio
async def test_verifier_discards_stale_outputs_and_keeps_zero(tmp_path, monkeypatch):
    from harbor.models.trial.paths import TrialPaths
    from harbor.models.verifier.result import VerifierResult
    from harbor.verifier.verifier import Verifier

    from examples.harbor.tb1_pass_ratio_verifier import TB1PassRatioVerifier

    paths = TrialPaths(trial_dir=tmp_path / "verifier")
    paths.mkdir()
    verifier = TB1PassRatioVerifier(
        task=SimpleNamespace(), trial_paths=paths, environment=SimpleNamespace()
    )
    paths.reward_json_path.write_text('{"reward":true}')
    with pytest.raises(ValueError):
        verifier._parse_reward_json()

    async def verify(self):
        assert not paths.reward_json_path.exists()
        paths.test_stdout_path.write_text("==== 9 passed, 1 failed in 1.0s ====")
        return VerifierResult(rewards={"reward": 0.0})

    monkeypatch.setattr(Verifier, "verify", verify)
    rewards = (await verifier.verify()).rewards
    assert rewards["pass_ratio"] == 0.9
    assert rewards["all_passed"] == rewards["reward"] == 0


@requires_sdk
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "grade,condition,expected",
    [
        (1, "normal", 1),
        (0, "normal", 0),
        (None, "normal", None),
        (1, "overflow", 1),
        (0, "overflow", 0),
        (None, "overflow", None),
        (1, "group_recovery", 1),
        (1, "invalid_tool", 0),
        (1, "timeout", 0),
        (1, "system_error", None),
        (1, "no_opt_in", 0),
    ],
)
async def test_verifier_grade_reaches_exported_tokens_and_task_id(
    grade, condition, expected, monkeypatch, task, tmp_path
):
    """Exercise real inline dispatch, episode hooks and reward finalization."""
    from harbor.trial.trial import Trial

    from areal.api import ModelResponse
    from areal.experimental.openai.cache import InteractionCache
    from areal.experimental.openai.finalization import (
        finalize_interactions,
        response_validator_for_policy,
    )
    from areal.experimental.openai.proxy import workflow as proxy
    from areal.experimental.openai.types import (
        InteractionWithTokenLogpReward,
        concat_tensor_interactions,
    )
    from areal.infra import workflow_context
    from areal.utils import stats_tracker

    cache = InteractionCache()
    leaf = InteractionWithTokenLogpReward(
        messages=[{"role": "user", "content": "Update a file."}],
        output_message_list=[{"role": "assistant", "content": ""}],
        chat_template_type="concat",
        model_response=ModelResponse(
            input_tokens=[1, 2],
            output_tokens=[3],
            output_logprobs=[-0.5],
            output_versions=[0],
        ),
    )
    leaf.interaction_id = "answer"
    cache[leaf.interaction_id] = leaf

    class LocalProxyClient:
        session_id = "000001:0-check"
        session_api_key = "local-fixture"
        context_overflow = condition != "normal"
        invalid_tool_json = condition == "invalid_tool"
        model_execution_timeout = condition == "timeout"
        system_error = condition == "system_error"
        interaction_count = 1

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def set_last_reward(self, value, *, final_task_reward):
            assert final_task_reward and value == grade
            cache.set_last_reward(value, final_task_reward=final_task_reward)

        async def export_interactions(
            self,
            *,
            style,
            discount,
            episode_reward=None,
            response_validation_policy="final_response",
            reset_task_reward=False,
            **kwargs,
        ):
            assert reset_task_reward == (expected != grade)
            assert response_validation_policy == (
                "final_response" if reset_task_reward else "artifact_reward"
            )
            return finalize_interactions(
                cache,
                style=style,
                reward_discount=discount,
                episode_reward=episode_reward,
                reset_task_reward=reset_task_reward,
                response_validator=response_validator_for_policy(
                    response_validation_policy
                ),
                scope_to_task=True,
            )

    rewards = {"all_passed": grade, "pass_ratio": 0.9} if grade is not None else None
    trial = SimpleNamespace(run=AsyncMock(return_value=_result(rewards)))
    monkeypatch.setattr(Trial, "create", AsyncMock(return_value=trial))
    monkeypatch.setattr(proxy, "OpenAIProxyClient", lambda **kwargs: LocalProxyClient())
    monkeypatch.setattr(workflow_context, "get_aiohttp_session", AsyncMock())
    monkeypatch.setattr(workflow_context, "get_httpx_client", AsyncMock())
    workflow = proxy.OpenAIProxyWorkflow(
        mode="inline",
        agent=TerminalBenchBackend(model="openai/default", trials_dir=tmp_path),
        export_style="concat",
        proxy_addr="http://127.0.0.1:8080",
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    if condition == "group_recovery":
        workflow.group_recovery = AsyncMock()
    if condition == "no_opt_in":
        monkeypatch.setattr(workflow.agent, "preserve_reward_on_context_overflow", None)
    persist = AsyncMock()
    monkeypatch.setattr(
        workflow.agent, "persist_episode_result", persist, raising=False
    )
    workflow_context.set(
        workflow_context.WorkflowContext(task_id=1, sample_idx=0, group_size=2)
    )
    try:
        exported = await workflow.arun_episode(None, task)
    finally:
        workflow_context.set(workflow_context.WorkflowContext())
        stats_tracker.export_all(reset=True)
    trial.run.assert_awaited_once()
    persist.assert_awaited_once_with(task, expected)
    if expected is None:
        assert exported is None
        return
    assert exported["answer"].metadata["harbor_task_id"] == task["task_id"]
    assert exported["answer"].metadata["harbor_rewards"]["all_passed"] == grade
    assert exported["answer"].metadata["session_id"] == LocalProxyClient.session_id
    tensors = concat_tensor_interactions(exported)
    assert tensors["rollout_group"].rewards == (expected,)
    assert tensors["loss_mask"].sum().item() == 1
