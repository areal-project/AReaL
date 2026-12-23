# SPDX-License-Identifier: Apache-2.0
import asyncio
import errno
from collections import Counter
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from examples.swe.arena_agent import ArenaStreamAgentWorkflow
from examples.swe.arena_client import ArenaOpenAPIClient
from examples.swe.arena_recovery import ArenaRecovery
from tests.test_grouped_rollout_workflow import _interaction, _Logger

from areal.experimental.openai.proxy import workflow as proxy
from areal.infra import workflow_context
from areal.infra.remote_inf_engine import GroupedRolloutWorkflow
from areal.infra.workflow_context import WorkflowContext
from areal.infra.workflow_executor import WorkflowContractError


def test_arena_recovery_reads_replaced_state_after_stale_handle(tmp_path, monkeypatch):
    recovery = ArenaRecovery(tmp_path, Mock())
    recovery.publish(2, 3.0)
    real_read = Path.read_text
    stale_attempts = 0
    monkeypatch.setattr("areal.infra.group_recovery.time.sleep", Mock())

    def read(path, *args, **kwargs):
        nonlocal stale_attempts
        if path == tmp_path / "state" and stale_attempts < 8:
            stale_attempts += 1
            if stale_attempts == 4:
                recovery.publish(3, 0.0)
            raise OSError(errno.ESTALE, "stale recovery file")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    assert recovery.state()[:2] == (3, 0.0)
    assert stale_attempts == 8


def test_arena_recovery_bounds_persistent_stale_handle(tmp_path, monkeypatch):
    recovery = ArenaRecovery(tmp_path, Mock())
    read = Mock(side_effect=OSError(errno.ESTALE, "stale recovery file"))
    sleep = Mock()
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr("areal.infra.group_recovery.time.sleep", sleep)
    with pytest.raises(OSError) as raised:
        recovery.state()
    assert raised.value.errno == errno.ESTALE
    assert read.call_count == 21
    delays = [call.args[0] for call in sleep.call_args_list]
    assert len(delays) == 20
    assert max(delays) <= 1.0
    assert 11 < sum(delays) < 16


def test_arena_recovery_preserves_nontransient_io_error(tmp_path, monkeypatch):
    recovery = ArenaRecovery(tmp_path, Mock())
    read = Mock(side_effect=OSError(errno.EACCES, "permission denied"))
    monkeypatch.setattr(Path, "read_text", read)
    with pytest.raises(OSError) as raised:
        recovery.state()
    assert raised.value.errno == errno.EACCES
    read.assert_called_once()


class Session:
    context_overflow = system_error = invalid_tool_json = False
    interaction_count = 1
    session_api_key = "fake"

    def __init__(self, *args, task_id, **kwargs):
        self.session_id = task_id
        self.reward = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def set_last_reward(self, reward, *, final_task_reward):
        assert final_task_reward
        self.reward = reward

    async def export_interactions(self, **kwargs):
        assert self.reward is not None
        return {self.session_id: _interaction(self.reward)}


@pytest.fixture
def build(tmp_path, monkeypatch):
    monkeypatch.setenv("ARENA_OPENAPI_BASE", "https://arena.invalid")
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test")
    monkeypatch.setattr(proxy, "OpenAIProxyClient", Session)
    monkeypatch.setattr(
        workflow_context, "get_aiohttp_session", AsyncMock(return_value=object())
    )
    workflow_context.set(WorkflowContext(task_id=12))

    def create(http):
        agent = ArenaStreamAgentWorkflow(
            econfig={"arena_streams": [{"name": "test", "stream_id": "s"}]},
            recovery_directory=str(tmp_path),
        )
        # Bound the receipt wait for the simulated, unresponsive launch POST.
        agent.client.timeout = 0.1
        agent.group_recovery.interval = 0.005
        agent.group_recovery.confirmation_delay = 0.01
        agent.group_recovery.max_backoff = 0.01
        agent.persist_episode_result = AsyncMock()
        agent.record_group_metrics = lambda *args: None
        wf = proxy.OpenAIProxyWorkflow(
            mode="inline", agent=agent, export_style="concat"
        )
        wf._grant_capacity = AsyncMock()
        wf._afinalize_processor_cache_group = AsyncMock()

        async def call(*args, **kwargs):
            slot = workflow_context.get().sample_idx
            result = await agent.client._launch_and_wait(
                http, "https://arena.invalid/launch", {"slot": slot}
            )
            return result.score

        wf._run_agent = call
        monkeypatch.setattr(
            workflow_context, "get_httpx_client", AsyncMock(return_value=http)
        )
        return GroupedRolloutWorkflow(
            wf, 12, _Logger(), reward_normalization=True, min_usable_group_size=8
        )

    yield create
    workflow_context.set(WorkflowContext())


@pytest.mark.asyncio
@pytest.mark.parametrize("successes,code", [(8, 404), (7, 404), (8, 500)])
async def test_slot_admission(build, successes, code):
    calls = Counter()

    async def handler(request):
        if request.url.path.endswith("streams/s"):
            calls["probe"] += 1
            return httpx.Response(200, json={"stream_id": "s", "status": "ACTIVE"})
        slot = workflow_context.get().sample_idx
        calls[slot] += 1
        if slot < successes:
            await asyncio.sleep(0.015)
            return httpx.Response(200, json={"status": "DONE", "score": float(slot)})
        return httpx.Response(code)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        group = build(http)
        normalize = Mock(wraps=group._normalize_group_rewards)
        group._normalize_group_rewards = normalize
        result = await group.arun_episode(
            None, {"stream_id": "s", "arena_stream_name": "test"}
        )
    assert all(calls[i] == 1 for i in range(successes))
    assert all(calls[i] == (3 if code == 404 else 1) for i in range(successes, 12))
    assert calls["probe"] >= 1
    if successes == 7:
        normalize.assert_not_called()
        assert result is None
    else:
        assert len(normalize.call_args.args[0]) == 8
        assert len(result) == 8
        assert all(x.rollout_reward is not None for x in result.values())
    assert group.workflow._afinalize_processor_cache_group.await_count == 1


@pytest.mark.asyncio
async def test_outage_replays_entire_prompt_and_drains_siblings(build, monkeypatch):
    identities = {}

    class RecordingSession(Session):
        def __init__(self, *args, task_id, sampling_seed_identity, **kwargs):
            super().__init__(*args, task_id=task_id, **kwargs)
            ctx = workflow_context.get()
            identities[ctx.attempt_id, ctx.sample_idx] = (
                task_id,
                sampling_seed_identity,
            )

    monkeypatch.setattr(proxy, "OpenAIProxyClient", RecordingSession)
    attempts = {}
    probes = 0
    cancelled = []
    completed = []

    async def handler(request):
        nonlocal probes
        if request.url.path.endswith("streams/s"):
            probes += 1
            return (
                httpx.Response(503)
                if probes < 3
                else httpx.Response(200, json={"stream_id": "s"})
            )
        ctx = workflow_context.get()
        slots = attempts.setdefault(ctx.attempt_id, set())
        assert ctx.sample_idx not in slots
        slots.add(ctx.sample_idx)
        if len(attempts) == 1:
            if ctx.sample_idx == 11:
                await asyncio.sleep(0.03)
                return httpx.Response(500)
            if ctx.sample_idx == 10:
                try:
                    await asyncio.sleep(3)
                except asyncio.CancelledError:
                    cancelled.append(ctx.sample_idx)
                    # A late success from retired work must not escape.
            completed.append(ctx.sample_idx)
        return httpx.Response(
            200, json={"status": "DONE", "score": float(ctx.sample_idx)}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        group = build(http)
        result = await asyncio.wait_for(
            group.arun_episode(None, {"stream_id": "s", "arena_stream_name": "test"}), 5
        )
    assert list(attempts.values()) == [set(range(12))] * 2
    old, new = attempts
    for slot in range(12):
        first_session, first_seed_identity = identities[old, slot]
        replay_session, replay_seed_identity = identities[new, slot]
        assert first_session != replay_session
        assert first_seed_identity == replay_seed_identity == f"12:{slot}"
    assert len(result) == 12 and all(new in key and old not in key for key in result)
    assert cancelled == [10] and len(completed) == 11 and probes == 3
    assert group.workflow._afinalize_processor_cache_group.await_count == 2


@pytest.mark.asyncio
async def test_probe_credential_failure_and_stop(tmp_path):
    client = AsyncMock(spec=ArenaOpenAPIClient)
    guard = ArenaRecovery(tmp_path, client)
    guard.interval = 0.01
    guard.confirmation_delay = 0.01
    client.probe_stream.return_value = False
    assert not await guard.diagnose({"stream_id": "s"})
    task = asyncio.create_task(guard.wait_ready({"stream_id": "s"}))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    client.probe_stream.side_effect = WorkflowContractError("unauthorized")
    with pytest.raises(WorkflowContractError):
        await guard.wait_ready({"stream_id": "s"})
    with pytest.raises(WorkflowContractError):
        guard.state()


@pytest.mark.asyncio
async def test_poll_404_three_gets_one_launch_one_owned_cancel():
    calls = Counter()

    def api(req):
        calls[req.url.path] += 1
        if req.url.path == "/launch":
            return httpx.Response(
                200, json={"status": "RUNNING", "task_id": "task", "job_id": "job"}
            )
        if req.url.path.endswith("/cancel"):
            return httpx.Response(200, json={})
        return httpx.Response(404)

    client = ArenaOpenAPIClient("https://arena.invalid", "test")
    client.group_recovery_enabled = True
    from examples.swe.arena_client import ArenaAPIError

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        with pytest.raises(ArenaAPIError) as exc:
            await client._launch_and_wait(http, "https://arena.invalid/launch", {})
    assert exc.value.__cause__.response.status_code == 404
    assert calls == {
        "/launch": 1,
        "/openapi/v1/tasks/task/result": 3,
        "/openapi/v1/jobs/job/cancel": 1,
    }


@pytest.mark.asyncio
async def test_stream_detail_probe_can_wait_for_statistics(monkeypatch):
    def stream_info(request):
        assert request.url.path == "/openapi/v1/streams/s"
        assert request.extensions["timeout"]["read"] == 30.0
        return httpx.Response(200, json={"stream_id": "s", "status": "ACTIVE"})

    cli = ArenaOpenAPIClient("https://arena.invalid", "test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(stream_info)) as http:
        monkeypatch.setattr(
            workflow_context, "get_httpx_client", AsyncMock(return_value=http)
        )
        assert await cli.probe_stream("s")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403])
async def test_probe_configuration_fails_closed(status, monkeypatch, tmp_path):
    cli = ArenaOpenAPIClient("https://arena.invalid", "test")
    guard = ArenaRecovery(tmp_path, cli)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(status))
    ) as http:
        monkeypatch.setattr(
            workflow_context, "get_httpx_client", AsyncMock(return_value=http)
        )
        with pytest.raises(WorkflowContractError, match=str(status)):
            await guard.diagnose({"stream_id": "s"})
        with pytest.raises(WorkflowContractError):
            await guard.wait_ready({"stream_id": "s"})


@pytest.mark.asyncio
async def test_programming_failure_propagates(build):
    async def api(_):
        raise AssertionError("application bug")

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        group = build(http)
        with pytest.raises(WorkflowContractError, match="Fatal Arena workflow"):
            await group.arun_episode(
                None, {"stream_id": "s", "arena_stream_name": "test"}
            )


@pytest.mark.asyncio
async def test_two_workers_share_outage_and_one_probe(tmp_path):
    probes = 0
    healthy = False
    started = asyncio.Event()

    async def probe(_):
        nonlocal probes
        probes += 1
        started.set()
        await asyncio.sleep(0.03)
        return healthy

    guards = [
        ArenaRecovery(tmp_path, AsyncMock(spec=ArenaOpenAPIClient)) for _ in range(2)
    ]
    for guard in guards:
        guard.client.probe_stream.side_effect = probe
        guard.interval = guard.max_backoff = 0.005
        guard.confirmation_delay = 0.01
    data = {"stream_id": "s"}
    assert await asyncio.gather(*(g.diagnose(data) for g in guards)) == [False, False]
    assert probes == 2
    healthy = True
    assert await asyncio.gather(*(g.wait_ready(data) for g in guards)) == [1, 1]
    assert probes == 3


@pytest.mark.asyncio
async def test_cancel_inflight_group_drains_slots_without_retry(build):
    started = asyncio.Event()
    cancelled = set()

    async def api(req):
        ctx = workflow_context.get()
        if ctx.sample_idx == 11:
            started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.add(ctx.sample_idx)
            raise

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        group = build(http)
        task = asyncio.create_task(
            group.arun_episode(None, {"stream_id": "s", "arena_stream_name": "test"})
        )
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancelled == set(range(12))
    assert group.workflow._afinalize_processor_cache_group.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("result_route", [False, True])
async def test_transient_probe_leaves_inflight_group_in_its_generation(
    tmp_path, result_route
):
    client = AsyncMock(spec=ArenaOpenAPIClient)
    guard = ArenaRecovery(tmp_path, client)
    guard.interval = guard.confirmation_delay = 0.01
    started = asyncio.Event()
    finish = asyncio.Event()
    attempt = AsyncMock()

    async def group(attempt_id):
        await attempt(attempt_id)
        started.set()
        await finish.wait()
        return "original group"

    if result_route:
        client.probe_stream.return_value = True
        client.probe_known_result.side_effect = [False, True]
    else:
        client.probe_stream.side_effect = [False, True]

    task = asyncio.create_task(guard.run_group({"stream_id": "s"}, group))
    try:
        await asyncio.wait_for(started.wait(), 1)
        assert await guard.diagnose(
            {"stream_id": "s"}, reference="known" if result_route else ""
        )
        assert guard.state()[:2] == (0, 0)
        finish.set()
        assert await asyncio.wait_for(task, 1) == "original group"
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    attempt.assert_awaited_once()
    assert client.probe_stream.await_count == 2
    assert client.probe_known_result.await_count == (2 if result_route else 0)


@pytest.mark.asyncio
async def test_other_inflight_group_is_fenced_on_shared_service_outage(tmp_path):
    from examples.swe.arena_recovery import ArenaUnavailable

    probes = AsyncMock(side_effect=[False, False, True])
    guards = [
        ArenaRecovery(tmp_path, AsyncMock(spec=ArenaOpenAPIClient)) for _ in range(2)
    ]
    for guard in guards:
        guard.client.probe_stream = probes
        guard.interval = guard.max_backoff = 0.01
        guard.confirmation_delay = 0.01
    data = {"stream_id": "s"}
    other_started = asyncio.Event()
    drained = asyncio.Event()
    attempts = [[], []]

    async def first(attempt):
        attempts[0].append(attempt)
        if len(attempts[0]) == 1:
            await other_started.wait()
            assert not await guards[0].diagnose(data)
            raise ArenaUnavailable
        return "prompt-1"

    async def second(attempt):
        attempts[1].append(attempt)
        if len(attempts[1]) == 1:
            other_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                drained.set()
        assert drained.is_set()
        return "prompt-2"

    result = await asyncio.wait_for(
        asyncio.gather(
            guards[0].run_group(data, first), guards[1].run_group(data, second)
        ),
        2,
    )
    assert result == ["prompt-1", "prompt-2"]
    assert [len(set(ids)) for ids in attempts] == [2, 2]
    assert probes.await_count == 3


@pytest.mark.asyncio
async def test_missing_shared_route_is_repaired_without_admitting_failed_slot():
    from examples.swe.arena_agent import (
        _WorkerGatewayTarget,
        _WorkerSessionGatewayRegistry,
    )
    from examples.swe.arena_client import ArenaNotFound

    registry = _WorkerSessionGatewayRegistry(persistent=True)
    client = AsyncMock(spec=ArenaOpenAPIClient)
    client.llm_proxy_exists_async.side_effect = ArenaNotFound("route lookup exhausted")
    target = ("https://arena.invalid/v1", "stream-areal-test")
    slot = _WorkerGatewayTarget(
        target=target,
        deployment_id="test",
        client=client,
        http_client=None,
        proxy_gateway_api_key="",
        registration_timeout=1,
        probe_interval=60,
        last_probe_at=0,
    )
    slot.users = 2
    registry._register_target = AsyncMock(return_value=target)
    with pytest.raises(ArenaNotFound):
        await registry._ensure_target_locked(("arena", "proxy"), slot)
    assert not slot.known_missing and slot.users == 2
    await registry._ensure_target_locked(("arena", "proxy"), slot)
    registry._register_target.assert_awaited_once()
    client.llm_proxy_exists_async.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("flag", ["context_overflow", "invalid_tool_json"])
@pytest.mark.parametrize("has_interaction", [True, False])
async def test_partial_group_counts_model_zero(
    build, monkeypatch, flag, has_interaction
):
    async def api(req):
        if req.url.path.endswith("streams/s"):
            return httpx.Response(200, json={"stream_id": "s"})
        slot = workflow_context.get().sample_idx
        if slot < 8:
            return httpx.Response(200, json={"status": "DONE", "score": 1})
        return httpx.Response(404)

    monkeypatch.setattr(
        Session, flag, property(lambda self: workflow_context.get().sample_idx == 7)
    )
    if not has_interaction:
        monkeypatch.setattr(
            Session,
            "interaction_count",
            property(lambda self: int(workflow_context.get().sample_idx != 7)),
        )
    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        group = build(http)
        observed = []
        normalize = group._normalize_group_rewards

        def record_inputs(results):
            observed.extend(next(iter(result.values())).reward for result in results)
            return normalize(results)

        group._normalize_group_rewards = record_inputs
        out = await group.arun_episode(None, {"stream_id": "s"})
        if not has_interaction:
            assert out is None and not observed
            return
        assert len(out) == 8
        assert sorted(observed) == [0] + [1] * 7
        assert sum(v.rollout_reward < 0 for v in out.values()) == 1


@pytest.mark.asyncio
async def test_poll_503_reads_same_result_without_cancel(build):
    calls = Counter()

    async def api(req):
        path = req.url.path
        calls[path] += 1
        if path.endswith("/streams/s"):
            return httpx.Response(200, json={"stream_id": "s"})
        if path.endswith("/result"):
            return (
                httpx.Response(503)
                if calls[path] == 1
                else httpx.Response(
                    200, json={"task_id": "t", "status": "DONE", "score": 1}
                )
            )
        assert path.endswith("/launch_one_task")
        return httpx.Response(
            200, json={"task_id": "t", "status": "RUNNING", "job_id": "j"}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        agent = build(http).workflow.agent
        agent.client.poll_interval = 0
        result = await agent.client._launch_and_wait(
            http, "https://arena.invalid/openapi/v1/streams/s/launch_one_task", {}
        )
        assert result.task_id == "t"
        assert sorted(calls.values()) == [1, 1, 2]


@pytest.mark.asyncio
async def test_global_404_then_recovery_replays_once(build):
    calls = Counter()
    healthy = False

    async def api(req):
        nonlocal healthy
        path = req.url.path
        if path == "/openapi/v1/streams":
            calls["control"] += 1
            # Keep the global route unavailable through both confirmation probes.
            healthy = calls["control"] == 2
            return httpx.Response(404)
        if path.endswith("/streams/s"):
            return (
                httpx.Response(200, json={"stream_id": "s"})
                if healthy
                else httpx.Response(404)
            )
        ctx = workflow_context.get()
        calls[ctx.attempt_id, ctx.sample_idx] += 1
        return (
            httpx.Response(200, json={"status": "DONE", "score": 1})
            if healthy
            else httpx.Response(404)
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        group = build(http)
        out = await asyncio.wait_for(group.arun_episode(None, {"stream_id": "s"}), 5)
        assert len(out) == 12 and calls.pop("control") == 2
        assert Counter(calls.values()) == {3: 12, 1: 12}


@pytest.mark.asyncio
@pytest.mark.parametrize("transient", [True, False])
async def test_launch_permission_is_operation_specific(build, transient):
    calls = Counter()

    async def api(req):
        calls[req.url.path] += 1
        if req.url.path.endswith("/streams/s"):
            return httpx.Response(200, json={"stream_id": "s"})
        return httpx.Response(
            403,
            text="spanner-http-ant-group-watch-all"
            if transient
            else "permission denied",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        group = build(http)
        if transient:
            assert await group.arun_episode(None, {"stream_id": "s"}) is None
            assert calls["/openapi/v1/streams/s"] > 0
        else:
            with pytest.raises(WorkflowContractError, match="permission denied"):
                await group.arun_episode(None, {"stream_id": "s"})
            assert calls["/openapi/v1/streams/s"] == 0


@pytest.mark.asyncio
async def test_gateway_keepalive_recreates_missing_alias(build):
    registered = asyncio.Event()
    calls = []

    async def api(req):
        calls.append(req.method)
        if req.method == "PATCH":
            return httpx.Response(404)
        assert req.method == "POST"
        registered.set()
        return httpx.Response(200, json={"model_name": "stream-areal-test"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        agent = build(http).workflow.agent
        agent.registration_probe_interval = 0.01
        work = asyncio.create_task(
            agent._maintain_gateway_registration(
                model_name="stream-areal-test",
                deployment_id="test",
                proxy_base_url="http://example.invalid/v1",
                proxy_api_key="test",
                protocol="chat_completions",
                client=http,
            )
        )
        try:
            await asyncio.wait_for(registered.wait(), 3)
        finally:
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)
        assert calls == ["PATCH"] * 3 + ["POST"]


@pytest.mark.asyncio
async def test_result_route_outage_while_stream_is_healthy(tmp_path, monkeypatch):
    calls = Counter()

    def api(req):
        calls[req.url.path] += 1
        if req.url.path.endswith("/streams/s"):
            return httpx.Response(200, json={"stream_id": "s"})
        assert req.url.path.endswith("/tasks/known/result")
        return (
            httpx.Response(404)
            if calls[req.url.path] <= 2
            else httpx.Response(
                200, json={"task_id": "known", "status": "DONE", "score": 0}
            )
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        monkeypatch.setattr(
            workflow_context, "get_httpx_client", AsyncMock(return_value=http)
        )
        guard = ArenaRecovery(
            tmp_path, ArenaOpenAPIClient("https://arena.invalid", "test")
        )
        guard.interval = 0.005
        guard.confirmation_delay = 0.01
        guard.client.last_readable_result = "known"
        assert not await guard.diagnose({"stream_id": "s"}, reference="known")
        # Another worker can own the recovery probe.
        other = ArenaRecovery(
            tmp_path, ArenaOpenAPIClient("https://arena.invalid", "test")
        )
        other.interval = 0.005
        assert await other.wait_ready({"stream_id": "s"}) == 1
        assert set(calls.values()) == {3}


def test_recovery_directory_ownership(tmp_path):
    from pathlib import Path

    from examples.swe.arena_recovery import training_kwargs

    from areal.infra.group_recovery import CALLBACK_CLOCK

    with training_kwargs(str(tmp_path), {}) as kw:
        owned = Path(kw["recovery_directory"])
        assert owned.is_dir() and Path(kw[CALLBACK_CLOCK]).parent == owned
    assert not owned.exists()
    with training_kwargs(
        str(tmp_path), {"recovery_directory": str(tmp_path / "provided")}
    ) as kw:
        provided = Path(kw["recovery_directory"])
    assert provided.is_dir()


@pytest.mark.asyncio
async def test_launch_route_wide_404_probes_method_without_relaunch(build):
    attempts = Counter()
    probes = 0

    async def api(req):
        nonlocal probes
        if req.url.path.endswith("/streams/s"):
            return httpx.Response(200, json={"stream_id": "s"})
        if req.method == "OPTIONS":
            probes += 1
            return (
                httpx.Response(404)
                if probes <= 2
                else httpx.Response(405, headers={"Allow": "POST"})
            )
        attempts[workflow_context.get().attempt_id] += 1
        return (
            httpx.Response(404, text="404 page not found")
            if probes < 3
            else httpx.Response(200, json={"status": "DONE", "score": 1})
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        group = build(http)

        async def actual_launch(*args, **kwargs):
            return (
                await group.workflow.agent.client._launch_and_wait(
                    http,
                    "https://arena.invalid/openapi/v1/streams/s/launch_one_task",
                    {},
                )
            ).score

        group.workflow._run_agent = actual_launch
        out = await asyncio.wait_for(group.arun_episode(None, {"stream_id": "s"}), 5)
        assert len(out) == 12 and list(attempts.values()) == [36, 12] and probes == 3


@pytest.mark.parametrize("as_string", [True, False])
def test_programmatic_trainer_workflow_scope(tmp_path, as_string):
    from contextlib import ExitStack
    from pathlib import Path

    from areal.infra.group_recovery import enter_workflow_scope

    workflow = (
        "examples.swe.arena_agent.ArenaStreamAgentWorkflow"
        if as_string
        else ArenaStreamAgentWorkflow
    )
    with ExitStack() as stack:
        train = enter_workflow_scope(stack, workflow, str(tmp_path), {"timeout": 60})
        evaluate = enter_workflow_scope(stack, workflow, str(tmp_path), {"timeout": 20})
        assert train["timeout"] == 60 and evaluate["timeout"] == 20
        assert train["recovery_directory"] != evaluate["recovery_directory"]
        assert all(Path(kw["recovery_directory"]).exists() for kw in (train, evaluate))
    assert not list(tmp_path.iterdir())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["isolated", "permission", "retirement", "backend", "proxy"]
)
async def test_single_failure_boundary_after_eleven_successes(
    build, monkeypatch, failure
):
    from contextlib import asynccontextmanager

    from areal.infra import remote_inf_engine

    finished = set()
    ready = asyncio.Event()

    @asynccontextmanager
    async def backend_scope(engine):
        yield
        slot = workflow_context.get().sample_idx
        if slot < 11:
            finished.add(slot)
            if len(finished) == 11:
                ready.set()
        elif failure == "backend":
            raise OSError("backend session close")

    monkeypatch.setattr(remote_inf_engine, "backend_session", backend_scope)

    if failure == "proxy":
        failed_slot = property(lambda self: workflow_context.get().sample_idx == 11)
        monkeypatch.setattr(Session, "system_error", failed_slot)
        monkeypatch.setattr(Session, "context_overflow", failed_slot)

    async def api(request):
        if request.url.path.endswith("/streams/s"):
            assert failure != "proxy", "Proxy failures must not probe Arena"
            return httpx.Response(200, json={"stream_id": "s"})
        slot = workflow_context.get().sample_idx
        if slot == 11:
            await asyncio.wait_for(ready.wait(), 2)
            if failure == "permission":
                return httpx.Response(403)
            if failure == "isolated":
                return httpx.Response(500)
        return httpx.Response(200, json={"status": "DONE", "score": float(slot)})

    async with httpx.AsyncClient(transport=httpx.MockTransport(api)) as http:
        group = build(http)
        if failure == "retirement":
            group.workflow._afinalize_processor_cache_group.side_effect = OSError(
                "retirement"
            )
        episode = group.arun_episode(None, {"stream_id": "s"})
        if failure in ("isolated", "proxy"):
            assert len(await episode) == 11
        elif failure == "backend":
            with pytest.raises(WorkflowContractError, match="complete or retire"):
                await episode
        else:
            with pytest.raises(WorkflowContractError):
                await episode
        assert finished == set(range(11))
        group.workflow._afinalize_processor_cache_group.assert_awaited_once()


def test_recovery_clock_reopens_stale_state_and_progress(monkeypatch, tmp_path):
    import errno
    import json
    from pathlib import Path

    from areal.infra.group_recovery import recovery_clock

    clock, progress = tmp_path / "state", tmp_path / "progress"
    clock.write_text(json.dumps({"generation": 9, "paused": True}))
    progress.touch()
    expected = progress.stat().st_mtime_ns
    read_text, stat = Path.read_text, Path.stat
    stale_paths = {clock, progress}

    def stale_once(path):
        if path in stale_paths:
            stale_paths.remove(path)
            raise OSError(errno.ESTALE, "stale handle")

    def read_state(path):
        stale_once(path)
        return read_text(path)

    def stat_progress(path, *args, **kwargs):
        stale_once(path)
        return stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_state)
    monkeypatch.setattr(Path, "stat", stat_progress)
    assert recovery_clock(str(clock), progress) == (9, True, expected)
    assert not stale_paths
