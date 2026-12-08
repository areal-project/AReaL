# SPDX-License-Identifier: Apache-2.0
"""CPU protocol and shared-controller tests with an in-process Arena transport."""

import asyncio
import hashlib
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from examples.swe.arena_agent import ArenaStreamAgentWorkflow
from examples.swe.arena_client import ArenaOpenAPIClient
from tests.test_rollout_controller_arena_streams import make_arena_stream_controller
from tests.test_trainer_eval_before_train import _build_ppo_trainer

from areal.experimental.openai.proxy.workflow import OpenAIProxyWorkflow
from areal.infra import workflow_context
from areal.infra.controller.rollout_controller import (
    RolloutController,
    _RemoteRolloutTaskInput,
)
from areal.infra.remote_inf_engine import RemoteInfEngine
from areal.infra.rollout_clock import (
    POLICY,
    ClockOwner,
    RolloutClockPool,
    current_launch_clock,
    inline_clock,
    wall_timeout,
)
from areal.trainer.rl_trainer import PPOTrainer

STREAM = "example-scene-stream"
DATA_ID = "env:example-scene@1.0.0"
ARENA = "http://arena.test"


class ClockGateway:
    def __init__(self):
        self.events = []
        self.ready = {}
        self.revision = 1
        self.closed = False
        self.commands = {}
        self.lose_reply = False

    def __call__(self, request):
        assert request.headers["Authorization"] == "Bearer test"
        capability = request.headers["X-Rollout-Owner"]
        assert len(capability) >= 32
        if request.method == "PUT":
            data = json.loads(request.content)
            self.owner = capability
            self.digest = data["bind_sha256"]
            self.ready = dict.fromkeys(data["senders"], True)
            self.cap_ms = data["max_pause_ms"]
        else:
            assert self.owner == capability
        if request.url.path.endswith("/state"):
            body = json.loads(request.content)
            key = body["command_id"]
            if key in self.commands:
                assert self.commands[key] == body
            elif body["expected_revision"] != self.revision:
                return httpx.Response(409)
            else:
                self.commands[key] = body
                self.revision += 1
                self.closed = body["close"]
                self.ready = body["ready"].copy()
                self.events.append(("clock", self.ready.copy(), self.closed))
            if self.lose_reply:
                self.lose_reply = False
                raise httpx.ReadError("lost reply")
        return httpx.Response(
            200,
            json={
                "policy": POLICY,
                "revision": self.revision,
                "ready": self.ready,
                "closed": self.closed,
                "lease_until_ms": 120000,
                "max_pause_ms": self.cap_ms,
            },
        )


@pytest.fixture
def domain():
    api = ClockGateway()
    owner = ClockOwner(
        ARENA,
        "test",
        ["train", "eval"],
        1500,
        200000,
        transport=httpx.MockTransport(api),
    )
    try:
        yield owner, api
    finally:
        if not owner.closed and not owner._client.is_closed:
            owner.close()


def make_members(owner, events, routed=False):
    pool = RolloutClockPool(owner)
    members = []
    router = Mock(control_seq=1) if routed else None
    if router:
        router.set_state.side_effect = lambda value: events.append(("router", value))
    for sender in ("train", "eval"):
        member = object.__new__(RolloutController)
        member._backend_router = router
        member._routing_members = members
        member._proxy_started = True
        member._dispatcher = Mock()
        for action in ("resume", "pause"):
            getattr(member._dispatcher, action).side_effect = (
                lambda s=sender, a=action: events.append((s, "dispatcher", a))
            )
        member._collective_rpc = lambda method, s=sender, **kw: events.append(
            (s, "worker", method)
        )
        member._proxy_collective_rpc = lambda method, s=sender, **kw: events.append(
            (s, "proxy", method)
        )
        members.append(member)
    for sender, member in zip(("train", "eval"), members, strict=True):
        member.attach_rollout_clock(pool, sender, members)
    events.clear()
    return members


@pytest.mark.parametrize("routed", [False, True])
@pytest.mark.asyncio
async def test_shared_pool_fences_every_member_before_handover(domain, routed):
    owner, api = domain
    train, evaluation = make_members(owner, api.events, routed)
    train.pause()
    assert api.events[0] == ("clock", {"train": False, "eval": False}, False)
    for sender in ("train", "eval"):
        for part in ("worker", "proxy", "dispatcher"):
            assert (sender, part, "pause") in api.events
    train.pause_generation_sync()
    train.offload()
    train.onload()
    await train.continue_generation()
    assert not any(api.ready.values())
    api.events.clear()
    evaluation.resume()
    assert api.events[-1] == ("clock", {"train": False, "eval": True}, False)
    assert api.events[-2] == ("eval", "dispatcher", "resume")
    assert api.events.index(("eval", "worker", "resume")) < api.events.index(
        ("eval", "proxy", "resume")
    )
    if routed:
        assert api.events.index(("router", "READY")) < len(api.events) - 2
    assert ("train", "worker", "resume") not in api.events
    evaluation.pause()
    owner.close()
    with pytest.raises(RuntimeError):
        train.resume()
    assert api.closed and not any(api.ready.values())


@pytest.mark.parametrize("failure", ["dispatcher", "worker", "proxy", "offloaded"])
def test_failed_handoff_latches_pool_closed(domain, failure):
    owner, api = domain
    train, _ = make_members(owner, api.events)
    train.pause()
    if failure == "dispatcher":
        train.dispatcher.check_health.side_effect = RuntimeError("failed")
    elif failure == "worker":
        train._collective_rpc = Mock(side_effect=RuntimeError("failed"))
    elif failure == "proxy":
        train._proxy_collective_rpc = Mock(side_effect=RuntimeError("failed"))
    else:
        train.offload()
    with pytest.raises(RuntimeError):
        train.resume()
    assert api.closed and not any(api.ready.values())
    if failure != "offloaded":
        close_index = next(
            i
            for i, event in enumerate(api.events)
            if event == ("clock", {"train": False, "eval": False}, True)
        )
        assert ("train", "dispatcher", "pause") in api.events[close_index + 1 :]
    with pytest.raises(RuntimeError):
        train.resume()


def test_partial_resume_stops_workers_even_if_arena_close_fails():
    owner = Mock(closed=False, ready={"train": False})
    pool = RolloutClockPool(owner)
    events = []

    def start():
        events.append("first worker resumed")
        raise RuntimeError("second worker failed")

    def close():
        events.append("close attempted")
        raise RuntimeError("gateway unreachable")

    def stop():
        events.append("stop attempted")
        raise RuntimeError("one worker unreachable")

    owner.close.side_effect = close
    with pytest.raises(RuntimeError, match="second worker failed"):
        pool.resume("train", start, stop)
    with pytest.raises(RuntimeError, match="pool is unavailable"):
        pool.resume("train", start, stop)
    assert events == ["first worker resumed", "close attempted", "stop attempted"]
    owner.set.assert_not_called()


def test_ambiguous_delivery_replays_command_but_conflict_never_adopts_revision(domain):
    owner, api = domain
    api.lose_reply = True
    owner.set()
    assert len(api.commands) == 1 and owner.revision == 2
    api.revision += 1  # another writer's update
    with pytest.raises(RuntimeError, match="409"):
        owner.set("train")
    with pytest.raises(RuntimeError, match="unavailable"):
        owner.set("eval")
    with pytest.raises(RuntimeError, match="409"):
        owner.close()
    assert not any(api.ready.values()) and owner.revision == 2


@pytest.mark.asyncio
async def test_group_leaves_late_launch_and_retry_share_only_the_sender(domain):
    owner, api = domain
    owner.set()
    seen = {}
    binding = owner.binding("train")
    worker = object.__new__(RemoteInfEngine)
    RemoteInfEngine.configure_rollout_clock(worker, **vars(binding))
    assert hashlib.sha256(binding.binding_token.encode()).hexdigest() == api.digest
    assert binding.binding_token != api.owner
    assert binding.binding_token not in repr(worker.rollout_clock)

    async def handler(request):
        if request.method == "GET":
            return httpx.Response(
                200, json={"task_id": "task", "status": "DONE", "score": 1}
            )
        assert request.url.path == f"/openapi/v1/streams/{STREAM}/launch_one_task"
        body = json.loads(request.content)
        assert body["data_id"] == DATA_ID
        launch = body.pop("rollout_clock")
        assert api.owner not in request.content.decode()
        assert "x-rollout-owner" not in request.headers
        assert binding.binding_token not in json.dumps(body)
        assert launch["binding_token"] == binding.binding_token
        assert launch["sender"] == "train" and launch["domain_id"] == owner.domain
        key = launch["launch_id"]
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 1:
            raise httpx.ReadError("missing receipt")
        return httpx.Response(
            202,
            json={
                "job_id": "job",
                "task_id": "task",
                "status": "PENDING",
                "clock_policy": POLICY,
                "max_pause_ms": 1500,
            },
        )

    client = ArenaOpenAPIClient(ARENA, "test", poll_interval=0, request_retries=1)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:

        async def leaf():
            return await client.launch_one_task(
                STREAM, DATA_ID, "model", "http://proxy.test", "session", client=http
            )

        with inline_clock(worker.rollout_clock):
            early = asyncio.create_task(leaf())
            await asyncio.sleep(0)
            late = asyncio.create_task(leaf())
            assert await asyncio.gather(early, late) == [1, 1]
    assert current_launch_clock.get() is None
    assert len(seen) == 2 and set(seen.values()) == {2}


@pytest.mark.asyncio
async def test_unacknowledged_policy_cancels_known_job(domain):
    owner, _ = domain
    calls = []

    def handler(req):
        calls.append(req.url.path)
        return httpx.Response(
            202, json={"task_id": "task", "job_id": "job", "status": "PENDING"}
        )

    client = ArenaOpenAPIClient(ARENA, "test")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with (
            inline_clock(owner.binding("train")),
            pytest.raises(ValueError, match="acknowledge"),
        ):
            await client.launch_one_task(
                STREAM, DATA_ID, "model", "http://proxy.test", "session", client=http
            )
    assert calls[-1] == "/openapi/v1/jobs/job/cancel"


def test_local_timeouts_keep_a_bounded_pause_allowance():
    assert wall_timeout(2, 1500) == 3.5
    assert wall_timeout(None, 1500) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("enabled", "hangs"), [(False, False), (True, False), (True, True)]
)
async def test_local_episode_pause_allowance_and_exact_job_cleanup(
    domain, monkeypatch, enabled, hangs
):
    owner, _ = domain
    monkeypatch.setenv("ARENA_OPENAPI_TOKEN", "test")
    agent = ArenaStreamAgentWorkflow(
        econfig={
            "arena_base_url": ARENA,
            "arena_llm_route_mode": "direct",
            "arena_poll_interval": 0,
        },
        timeout=0.04,
    )
    cancelled = []

    async def handler(request):
        if request.url.path.endswith("/launch_one_task"):
            body = json.loads(request.content)
            assert ("rollout_clock" in body) == enabled
            return httpx.Response(
                202,
                json={
                    "job_id": "owned",
                    "task_id": "task",
                    "status": "PENDING",
                    **(
                        {"clock_policy": POLICY, "max_pause_ms": owner.max_pause_ms}
                        if enabled
                        else {}
                    ),
                },
            )
        if request.url.path.endswith("/result"):
            if hangs:
                await asyncio.Event().wait()
            await asyncio.sleep(0.12)
            return httpx.Response(
                200, json={"task_id": "task", "status": "DONE", "score": 1}
            )
        cancelled.append(request.url.path)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        monkeypatch.setattr(
            workflow_context, "get_httpx_client", AsyncMock(return_value=http)
        )
        proxy = OpenAIProxyWorkflow(
            mode="inline", agent=agent, proxy_addr="http://proxy.test"
        )
        worker = SimpleNamespace(
            rollout_clock=owner.binding("train") if enabled else None
        )
        episode = proxy._run_agent(
            "session-key",
            {"stream_id": STREAM, "data_id": DATA_ID},
            session_id="session",
            worker_runtime=worker,
        )
        if enabled and not hangs:
            assert await episode == 1
        else:
            with pytest.raises(TimeoutError):
                await episode
    assert cancelled == (
        [] if enabled and not hangs else ["/openapi/v1/jobs/owned/cancel"]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_delayed_worker_callback_keeps_or_expires_original_future(
    domain, enabled
):
    owner, _ = domain
    controller = make_arena_stream_controller()
    controller.config.request_timeout = 0.03
    if enabled:
        controller._clock_pool = RolloutClockPool(owner)
    handles = []

    async def rpc(_worker, method, **kwargs):
        if method == "submit":
            handles.append(
                asyncio.get_running_loop().call_later(
                    0.09, controller._resolve_task_future, 1
                )
            )
            return 1
        assert method == "get_rollout_result"
        return {"trajectory": {"score": 1}, "metrics": {}}

    controller.scheduler.async_call_engine = rpc
    controller.staleness_manager.on_rollout_enqueued()
    controller.staleness_manager.on_rollout_submitted()
    task = _RemoteRolloutTaskInput(
        1, {"stream_id": STREAM, "data_id": DATA_ID}, None, {}, None
    )
    try:
        result = await controller._create_submit_callback(task)()
    finally:
        for handle in handles:
            handle.cancel()
    assert (result is not None) == enabled
    assert controller._pending_futures == {}


def test_eval_only_train_loop_closes_without_starting_train(domain):
    owner, api = domain
    train, evaluation = make_members(owner, api.events)
    trainer = _build_ppo_trainer([])
    trainer.rollout = train
    trainer.eval_rollout = evaluation
    trainer._clock_pool = train._clock_pool
    trainer.config.total_train_steps = 0
    trainer._requires_proxy_workflow = lambda agent: True
    trainer._ensure_proxy_started = lambda: None
    trainer._collect_eval_results = lambda *args: None
    trainer._evaluate_before_train = lambda **kwargs: PPOTrainer._evaluate_fn(
        trainer, None, {}
    )
    train.pause()
    api.events.clear()
    trainer.train(workflow=object(), eval_workflow=object())
    assert [event[1] for event in api.events if event[0] == "clock"] == [
        {"train": False, "eval": True},
        {"train": False, "eval": False},
        {"train": False, "eval": False},
    ]
    assert api.closed and ("train", "worker", "resume") not in api.events


def test_stale_pause_cannot_close_real_senders(domain):
    owner, api = domain
    train, _ = make_members(owner, api.events)
    api.revision += 1
    with pytest.raises(RuntimeError, match="409"):
        train.pause()
    assert not api.events


def test_lease_renews_then_dispatcher_failure_closes_domain(monkeypatch):
    import areal.infra.rollout_clock as clock_module

    monkeypatch.setattr(clock_module, "_RENEW_INTERVAL_SECONDS", 0.01)
    gateway = ClockGateway()
    renewed = threading.Event()
    failed = threading.Event()

    def endpoint(request):
        if request.url.path.endswith("/renew"):
            renewed.set()
        return gateway(request)

    owner = ClockOwner(
        ARENA, "test", ["train"], 1500, 200000, transport=httpx.MockTransport(endpoint)
    )
    try:
        assert renewed.wait(2)

        def unhealthy():
            raise RuntimeError("lost worker")

        owner.watch(unhealthy, lambda _: failed.set())
        assert failed.wait(2)
        assert gateway.closed and gateway.ready == {"train": False}
        with pytest.raises(RuntimeError):
            owner.set("train")
    finally:
        owner.close()
