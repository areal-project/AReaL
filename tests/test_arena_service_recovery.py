# SPDX-License-Identifier: Apache-2.0
import asyncio
from collections import Counter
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

    async def set_last_reward(self, reward):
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
        agent.group_recovery.interval = 0.005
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
    assert bool(calls["probe"]) == (code != 404)
    if successes == 7:
        normalize.assert_not_called()
        assert result is None
    else:
        assert len(normalize.call_args.args[0]) == 8
        assert len(result) == 8
        assert all(x.rollout_reward is not None for x in result.values())
    assert group.workflow._afinalize_processor_cache_group.await_count == 1


@pytest.mark.asyncio
async def test_outage_replays_entire_prompt_and_drains_siblings(build):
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
    assert len(result) == 12 and all(new in key and old not in key for key in result)
    assert cancelled == [10] and len(completed) == 11 and probes == 3
    assert group.workflow._afinalize_processor_cache_group.await_count == 2


@pytest.mark.asyncio
async def test_probe_credential_failure_and_stop(tmp_path):
    client = AsyncMock(spec=ArenaOpenAPIClient)
    guard = ArenaRecovery(tmp_path, client)
    guard.interval = 0.01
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
@pytest.mark.parametrize("status", [401, 403, 404])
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
async def test_retirement_revokes_only_attempt_and_rejects_late_start_and_export(
    monkeypatch,
):
    from fastapi import HTTPException

    from areal.experimental.openai.proxy import proxy_rollout_server as server
    from areal.experimental.openai.proxy.server import (
        ExportTrajectoriesRequest,
        ProcessorCacheGroupRequest,
        SessionData,
        StartSessionRequest,
    )

    def session(name, group):
        return SessionData(
            session_id=name, prefix_matcher=None, processor_cache_group_id=group
        )

    owned = session("obsolete", "attempt:a")
    other = session("sibling", "attempt:b")
    store = {"obsolete": owned, "sibling": other}
    monkeypatch.setattr(server, "_session_cache", store)
    monkeypatch.setattr(server, "_session_invalid_tool_errors", {})
    monkeypatch.setattr(server, "_retired_groups", set())
    monkeypatch.setattr(
        server,
        "_session_to_api_key",
        {"obsolete": "old-token", "sibling": "live-token"},
    )
    monkeypatch.setattr(
        server,
        "_api_key_to_session",
        {"old-token": "obsolete", "live-token": "sibling"},
    )
    monkeypatch.setattr(server, "_engine", None)
    old_export = asyncio.create_task(
        server.export_trajectories(ExportTrajectoriesRequest(session_id="obsolete"))
    )
    await asyncio.sleep(0)
    req = ProcessorCacheGroupRequest(group_id="attempt:a", retire_sessions=True)
    await server.end_processor_cache_group(req)
    await server.end_processor_cache_group(req)
    with pytest.raises(HTTPException) as err:
        await old_export
    assert err.value.status_code == 410
    assert list(store) == ["sibling"] and server._api_key_to_session == {
        "live-token": "sibling"
    }
    with pytest.raises(HTTPException) as err:
        await server.start_session(
            StartSessionRequest(
                task_id="late",
                processor_cache_group_id="attempt:a",
                processor_cache_group_size=12,
            )
        )
    assert err.value.status_code == 410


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
    data = {"stream_id": "s"}
    assert await asyncio.gather(*(g.diagnose(data) for g in guards)) == [False, False]
    assert probes == 1
    healthy = True
    assert await asyncio.gather(*(g.wait_ready(data) for g in guards)) == [1, 1]
    assert probes == 2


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
async def test_other_inflight_group_is_fenced_on_shared_service_outage(tmp_path):
    from examples.swe.arena_recovery import ArenaUnavailable

    probes = AsyncMock(side_effect=[False, True])
    guards = [
        ArenaRecovery(tmp_path, AsyncMock(spec=ArenaOpenAPIClient)) for _ in range(2)
    ]
    for guard in guards:
        guard.client.probe_stream = probes
        guard.interval = guard.max_backoff = 0.01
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
    assert probes.await_count == 2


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
