# SPDX-License-Identifier: Apache-2.0

import asyncio
import socket
from collections import Counter
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from aiohttp import ClientSession, web

from areal.utils.sglang_image import MM_PLACEHOLDER_MISMATCH
from areal.v2.inference_service.router.app import create_app
from areal.v2.inference_service.router.backend import (
    Acquire,
    BackendRegistry,
    BackendSpec,
    CloseSession,
    RegisterBackends,
    Release,
    RoutingError,
    SetPoolState,
)
from areal.v2.inference_service.router.client import (
    GenerationConnectionError,
    GenerationRejectedError,
    RouteClient,
)
from areal.v2.inference_service.router.config import RouterConfig

IDENTITY = {"pool_id": "pool", "run_id": "run"}


async def registry(capacities=(2, 2)):
    state = BackendRegistry()
    await state.register(
        RegisterBackends(
            **IDENTITY,
            weight_version=0,
            backends=[
                BackendSpec(
                    backend_id=str(i), backend_addr=f"http://backend-{i}", capacity=c
                )
                for i, c in enumerate(capacities)
            ],
        )
    )
    return state


async def transition(state, status, seq, version=0):
    await state.set_state(
        "pool",
        SetPoolState(
            run_id="run",
            control_seq=seq,
            state=status,
            weight_version=version,
        ),
    )


async def acquire(state, request_id, session_id=None):
    return await state.acquire(
        Acquire(**IDENTITY, request_id=request_id, session_id=session_id)
    )


async def release(state, lease, outcome="completed"):
    await state.release(Release(**IDENTITY, lease_id=lease.lease_id, outcome=outcome))


@pytest.mark.asyncio
async def test_new_sessions_balance_normalized_load_atomically_and_stay_sticky():
    state = await registry((2, 4))
    await transition(state, "READY", 0)
    leases = await asyncio.gather(
        *[acquire(state, str(i), f"session-{i}") for i in range(30)]
    )
    assert Counter(x.backend_id for x in leases) == {"0": 10, "1": 20}
    sticky = await acquire(state, "next-turn", "session-0")
    assert sticky.backend_id == leases[0].backend_id
    await asyncio.gather(*[release(state, x) for x in [*leases, sticky]])
    snapshot = await state.snapshot(**IDENTITY)
    assert snapshot["outstanding"] == 0
    assert snapshot["sessions"] == 30  # Tool waiting / idle bindings cost no N.


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "s"])
async def test_duplicate_acquire_release_and_finished_request_cannot_double_count(
    session_id,
):
    state = await registry()
    await transition(state, "READY", 0)
    leases = await asyncio.gather(
        *[acquire(state, "request", session_id) for _ in range(10)]
    )
    assert len({x.lease_id for x in leases}) == 1
    with pytest.raises(RoutingError, match="REQUEST_CONFLICT"):
        await acquire(state, "request", "another-session")
    await transition(state, "PAUSED", 1)
    assert await acquire(state, "request", session_id) == leases[0]
    await asyncio.gather(*[release(state, x) for x in leases])
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 0
    pool = state._pools["pool"]
    assert not pool.requests and not pool.leases
    assert pool.finished_requests == {"request": session_id}
    with pytest.raises(RoutingError, match="REQUEST_FINISHED"):
        await acquire(state, "request", session_id)
    with pytest.raises(RoutingError, match="REQUEST_CONFLICT"):
        await acquire(state, "request", "another-session")


@pytest.mark.asyncio
@pytest.mark.parametrize("close_before_release", [False, True])
async def test_session_close_reclaims_history_without_losing_active_retry(
    close_before_release,
):
    state = await registry()
    await transition(state, "READY", 0)
    first = await acquire(state, "first", "s")
    await release(state, first)
    last = await acquire(state, "last", "s")
    unrelated = await acquire(state, "unrelated", "other")
    pool = state._pools["pool"]
    close = CloseSession(**IDENTITY, session_id="s")
    if close_before_release:
        await state.close_session(close)
        # A lost acquire reply is recoverable after close, until release.
        assert await acquire(state, "last", "s") == last
        assert pool.session_outstanding["s"] == 1
    await release(state, last)
    await state.close_session(close)
    assert not pool.finished_requests and not pool.session_finished_requests
    assert "s" not in pool.sessions and "s" not in pool.session_outstanding
    assert set(pool.requests) == {"unrelated"}
    assert set(pool.leases) == {unrelated.lease_id}
    for request_id in ("first", "last", "new"):
        with pytest.raises(RoutingError, match="SESSION_CLOSED"):
            await acquire(state, request_id, "s")
    # Lost release replies must not decrement a different active execution.
    await release(state, first)
    await release(state, last)
    assert pool.outstanding == 1
    await release(state, unrelated)
    await transition(state, "CLOSED", 1)
    await state.close_session(close)
    await release(state, unrelated)
    assert not pool.requests and not pool.leases
    assert not pool.finished_requests and not pool.session_finished_requests
    assert not pool.sessions and not pool.closed_sessions
    assert not pool.session_outstanding


@pytest.mark.asyncio
async def test_pause_close_and_old_run_rejections_do_not_create_leases():
    state = await registry()
    with pytest.raises(RoutingError, match="PAUSED"):
        await acquire(state, "paused", "s")
    await transition(state, "READY", 0)
    lease = await acquire(state, "active", "s")
    close = CloseSession(**IDENTITY, session_id="s")
    await state.close_session(close)
    await state.close_session(close)
    with pytest.raises(RoutingError, match="SESSION_CLOSED"):
        await acquire(state, "late", "s")
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 1
    await release(state, lease)
    assert (await state.snapshot(**IDENTITY))["sessions"] == 0
    with pytest.raises(RoutingError, match="SESSION_CLOSED"):
        await acquire(state, "much-later", "s")
    with pytest.raises(RoutingError, match="STALE_RUN"):
        await state.acquire(Acquire(pool_id="pool", run_id="old", request_id="old"))


@pytest.mark.asyncio
async def test_weight_publication_requires_drain_and_late_resume_cannot_reopen_failure():
    state = await registry()
    await transition(state, "READY", 0)
    lease = await acquire(state, "old", "s")
    await transition(state, "PAUSED", 1)
    with pytest.raises(RoutingError, match="NOT_DRAINED"):
        await transition(state, "PAUSED", 2, version=1)
    await release(state, lease, "aborted")
    await transition(state, "PAUSED", 2, version=1)
    await transition(state, "PAUSED", 2, version=1)
    with pytest.raises(RoutingError, match="STALE_CONTROL"):
        await transition(state, "READY", 1, version=1)
    await transition(state, "READY", 3, version=1)
    new = await acquire(state, "continuation", "s")
    assert new.backend_id == lease.backend_id
    assert (lease.weight_version, new.weight_version) == (0, 1)
    await transition(state, "FAILED", 4, version=1)
    with pytest.raises(RoutingError, match="FAILED"):
        # A lost acquire reply must not admit a first send after another
        # worker failed the pool, even though this request owns a reservation.
        await acquire(state, "continuation", "s")
    with pytest.raises(RoutingError, match="POOL_TERMINAL"):
        await transition(state, "READY", 5, version=1)
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 1


@pytest.mark.asyncio
async def test_unhealthy_bound_backend_is_not_migrated_and_pools_cannot_double_own():
    state = await registry()
    await transition(state, "READY", 0)
    lease = await acquire(state, "r1", "s")
    await state.update_health("pool", "run", lease.backend_id, False)
    with pytest.raises(RoutingError, match="UNAVAILABLE"):
        await acquire(state, "r2", "s")
    with pytest.raises(RoutingError, match="BACKEND_ALREADY_OWNED"):
        await state.register(
            RegisterBackends(
                pool_id="other",
                run_id="other",
                weight_version=0,
                backends=[
                    BackendSpec(
                        backend_id="b", backend_addr=lease.backend_addr, capacity=2
                    )
                ],
            )
        )


@pytest.mark.asyncio
async def test_route_validates_target_and_preserves_owner_response_and_counts():
    app = create_app(RouterConfig(admin_api_key="test"))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://router",
        headers={"Authorization": "Bearer test"},
    ) as client:
        assert (
            await client.post("/register", json={"worker_addr": "http://owner"})
        ).status_code == 200
        original = await client.post("/route", json={"api_key": "test"})
        assert original.json() == {
            "worker_addr": "http://owner",
            "url": None,
            "api_key": None,
        }
        for body in (
            {"target": "unknown"},
            {"target": "backend"},
            {"target": "backend", **IDENTITY, "request_id": ""},
        ):
            assert (await client.post("/route", json=body)).status_code == 422
        assert (
            await client.post(
                "/routing/backends/register",
                json={
                    **IDENTITY,
                    "weight_version": 0,
                    "backends": [
                        {
                            "backend_id": "b",
                            "backend_addr": "http://backend",
                            "capacity": 1,
                        }
                    ],
                },
            )
        ).status_code == 200
        assert (
            await client.post(
                "/route", json={"target": "backend", **IDENTITY, "request_id": "r"}
            )
        ).json()["detail"]["code"] == "PAUSED"
        assert (
            await client.post("/route", json={"api_key": "test"})
        ).json() == original.json()
        await client.post(
            "/routing/pools/pool/state",
            json={
                "run_id": "run",
                "control_seq": 0,
                "state": "READY",
                "weight_version": 0,
            },
        )
        routed = await client.post(
            "/route", json={"target": "backend", **IDENTITY, "request_id": "r"}
        )
        assert set(routed.json()) == {
            "lease_id",
            "backend_id",
            "backend_addr",
            "weight_version",
        }


@pytest.mark.asyncio
async def test_cancel_acquire_asgi_requires_admin_and_fences_late_route():
    app = create_app(RouterConfig(admin_api_key="test"))
    state = app.state.backend_registry
    await state.register(
        RegisterBackends(
            **IDENTITY,
            weight_version=0,
            backends=[
                BackendSpec(backend_id="0", backend_addr="http://backend", capacity=1)
            ],
        )
    )
    await transition(state, "READY", 0)
    pending = {**IDENTITY, "request_id": "retired", "target": "backend"}
    admin = {"Authorization": "Bearer test"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://router"
    ) as client:
        response = await client.post("/routing/cancel_acquire", json=pending)
        assert response.status_code == 401
        response = await client.post(
            "/routing/cancel_acquire",
            json=pending,
            headers={"Authorization": "Bearer invalid"},
        )
        assert response.status_code == 403
        response = await client.post(
            "/routing/cancel_acquire", json=pending, headers=admin
        )
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}
        response = await client.post("/route", json=pending, headers=admin)
        assert response.status_code == 409
        assert response.json() == {"detail": {"code": "REQUEST_FINISHED"}}
        await state.update_health("pool", "run", "0", False)
        response = await client.post(
            "/route", json={**pending, "request_id": "next"}, headers=admin
        )
        assert response.status_code == 503
        assert response.json() == {
            "detail": {"code": "UNAVAILABLE", "retry_key": "pool"}
        }
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 0


@pytest_asyncio.fixture
async def live_client():
    state = await registry()
    await transition(state, "READY", 0)
    controls = {
        "lose_acquire": False,
        "lose_release": False,
        "delay_acquire": None,
        "acquired": asyncio.Event(),
        "requests": [],
        "cancelled_acquires": [],
        "cancel_acquire_reply": None,
    }

    async def handler(request):
        path = request.path
        if path in ("/generate", "/v1/completions"):
            return await controls["generate"](request)
        body = await request.json() if request.method == "POST" else {}
        try:
            result = {"status": "ok"}
            if path == "/route":
                controls["requests"].append(body["request_id"])
                result = (await state.acquire(Acquire(**body))).model_dump()
                controls["acquired"].set()
                if controls["delay_acquire"] is not None:
                    await controls["delay_acquire"].wait()
                if controls["lose_acquire"]:
                    controls["lose_acquire"] = False
                    return web.json_response({}, status=500)
            elif path == "/routing/release":
                await state.release(Release(**body))
                if controls["lose_release"]:
                    controls["lose_release"] = False
                    return web.json_response({}, status=500)
            elif path == "/routing/cancel_acquire":
                controls["cancelled_acquires"].append(body["request_id"])
                if (reply := controls["cancel_acquire_reply"]) is not None:
                    status, payload = reply
                    return web.json_response(payload, status=status)
                await state.cancel_acquire(Acquire(**body))
            elif path == "/routing/close_session":
                await state.close_session(CloseSession(**body))
            elif request.method == "GET":
                result = await state.snapshot(
                    pool_id=path.split("/")[3], run_id=request.query["run_id"]
                )
            else:
                await state.set_state(path.split("/")[3], SetPoolState(**body))
            return web.json_response(result)
        except RoutingError as exc:
            return web.json_response(
                {"detail": {"code": exc.code, "retry_key": exc.retry_key}},
                status=409,
            )

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    controls["address"] = f"http://127.0.0.1:{port}"
    route = RouteClient(
        f"http://127.0.0.1:{port}", "pool", "run", "test", metadata_timeout=2
    )
    route.set_sender_state(False, 0)
    async with ClientSession() as session:
        yield state, route, session, controls
        tasks = list(route._tasks)
        if tasks:
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 3)
    await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["recover", "close", "timeout"])
async def test_unavailable_bound_backend_waits_without_sending(live_client, action):
    state, route, session, controls = live_client
    sent = []

    async def generate(lease):
        sent.append(lease.backend_id)
        return "result", "completed"

    await route.execute(session, "sticky", generate)
    backend = sent.pop()
    await state.update_health("pool", "run", backend, False)
    initial_requests = len(controls["requests"])
    if action == "timeout":
        route.control_timeout = 0.2
    task = asyncio.create_task(route.execute(session, "sticky", generate))
    async with asyncio.timeout(2):
        while len(controls["requests"]) == initial_requests:
            await asyncio.sleep(0.01)
    snapshot = await state.snapshot(**IDENTITY)
    assert snapshot["state"] == "READY"
    assert snapshot["outstanding"] == 0
    assert sent == []

    if action == "recover":
        await state.update_health("pool", "run", backend, True)
        assert await asyncio.wait_for(task, 2) == ("result", 0)
        assert sent == [backend]
    elif action == "close":
        await route.close_session(session, "sticky")
        with pytest.raises(RoutingError, match="SESSION_CLOSED"):
            await asyncio.wait_for(task, 2)
        assert sent == []
        assert (await state.snapshot(**IDENTITY))["state"] == "READY"
    else:
        with pytest.raises(RoutingError, match="CONTROL_TIMEOUT"):
            await asyncio.wait_for(task, 2)
        assert sent == []
        assert (await state.snapshot(**IDENTITY))["state"] == "READY"
        assert await route.execute(session, "healthy", generate) == ("result", 0)
        assert sent == [str(1 - int(backend))]
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["recover", "pause", "cancel"])
async def test_no_healthy_backend_waits_without_creating_session(live_client, action):
    state, route, session, controls = live_client
    sent = []
    for backend in ("0", "1"):
        await state.update_health("pool", "run", backend, False)

    async def generate(lease):
        sent.append(lease.backend_id)
        return "result", "completed"

    task = asyncio.create_task(route.execute(session, "new", generate))
    async with asyncio.timeout(2):
        while not controls["requests"]:
            await asyncio.sleep(0.01)
    snapshot = await state.snapshot(**IDENTITY)
    assert snapshot["state"] == "READY"
    assert snapshot["sessions"] == snapshot["outstanding"] == 0
    assert sent == []

    if action == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await state.update_health("pool", "run", "0", True)
        async with asyncio.timeout(2):
            while route._tasks:
                await asyncio.sleep(0.01)
        assert sent == []
        assert (await state.snapshot(**IDENTITY))["sessions"] == 0
    else:
        if action == "pause":
            route.set_sender_state(True, 1)
        await state.update_health("pool", "run", "0", True)
        if action == "pause":
            await asyncio.sleep(0.3)
            assert not task.done()
            assert sent == []
            assert (await state.snapshot(**IDENTITY))["sessions"] == 0
            route.set_sender_state(False, 2)
        assert await asyncio.wait_for(task, 2) == ("result", 0)
        assert sent == ["0"]
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 0


@pytest.mark.asyncio
async def test_lost_metadata_replies_never_duplicate_generation(live_client):
    state, route, session, controls = live_client
    controls.update(lose_acquire=True, lose_release=True)
    sent = []

    async def generate(lease):
        sent.append(lease)
        return "result", "completed"

    assert await route.execute(session, "s", generate) == ("result", 0)
    assert len(sent) == 1
    assert len(controls["requests"]) == 2
    assert len(set(controls["requests"])) == 1
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("already_acquired", [False, True])
async def test_cancel_acquire_fences_late_requests(already_acquired):
    state = await registry()
    await transition(state, "READY", 0)
    request = Acquire(**IDENTITY, request_id="cancelled", session_id="original")
    other = await acquire(state, "other", "stays-in-flight")
    if already_acquired:
        await state.acquire(request)

    await state.cancel_acquire(request)
    await state.cancel_acquire(request)
    with pytest.raises(RoutingError, match="REQUEST_FINISHED"):
        await state.acquire(request)
    with pytest.raises(RoutingError, match="REQUEST_CONFLICT"):
        await state.cancel_acquire(request.model_copy(update={"session_id": "wrong"}))
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 1
    await release(state, other)
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 0


@pytest.mark.asyncio
async def test_acquire_timeout_reconciles_without_failing_pool(live_client):
    state, route, session, controls = live_client
    route.metadata_timeout = 0.12
    controls["delay_acquire"] = asyncio.Event()
    sent = []

    async def generate(lease):
        sent.append(lease)
        return "result", "completed"

    try:
        with pytest.raises(RoutingError, match="ACQUIRE_CANCELLED"):
            await route.execute(session, "timed-out", generate)
        assert controls["cancelled_acquires"] == controls["requests"]
        assert sent == []
        snapshot = await state.snapshot(**IDENTITY)
        assert snapshot["state"] == "READY" and snapshot["outstanding"] == 0
    finally:
        controls["delay_acquire"].set()
    assert await route.execute(session, "next", generate) == ("result", 0)
    assert len(sent) == 1


@pytest.mark.asyncio
async def test_unconfirmed_acquire_cancellation_retains_lease(live_client, monkeypatch):
    state, route, session, controls = live_client
    route.metadata_timeout = 0.12
    controls["delay_acquire"] = asyncio.Event()
    original_post = route._post

    async def post(client_session, path, body):
        if path == "/routing/cancel_acquire":
            raise RoutingError("METADATA_UNCERTAIN")
        return await original_post(client_session, path, body)

    async def generate(_lease):
        pytest.fail("An unconfirmed route must never start generation")

    monkeypatch.setattr(route, "_post", post)
    try:
        with pytest.raises(RoutingError, match="METADATA_UNCERTAIN"):
            await route.execute(session, "timed-out", generate)
        snapshot = await state.snapshot(**IDENTITY)
        assert snapshot["state"] == "FAILED" and snapshot["outstanding"] == 1
    finally:
        controls["delay_acquire"].set()


@pytest.mark.asyncio
@pytest.mark.parametrize("status,payload", [(200, {"status": "pending"}), (503, [])])
async def test_acquire_cancellation_requires_router_acknowledgement(
    live_client, status, payload
):
    state, route, session, controls = live_client
    route.metadata_timeout = 0.12
    controls["delay_acquire"] = asyncio.Event()
    controls["cancel_acquire_reply"] = (status, payload)

    async def generate(_lease):
        pytest.fail("An unconfirmed route must never start generation")

    try:
        with pytest.raises(RoutingError, match="METADATA_UNCERTAIN"):
            await route.execute(session, "timed-out", generate)
        assert controls["cancelled_acquires"]
        snapshot = await state.snapshot(**IDENTITY)
        assert snapshot["state"] == "FAILED" and snapshot["outstanding"] == 1
    finally:
        controls["delay_acquire"].set()


@pytest.mark.asyncio
async def test_cancel_uncertain_acquire_preserves_stale_run(live_client, monkeypatch):
    state, route, session, _ = live_client
    post = AsyncMock(
        side_effect=[RoutingError("METADATA_UNCERTAIN"), RoutingError("STALE_RUN")]
    )
    monkeypatch.setattr(route, "_post", post)
    fail_pool = AsyncMock()
    monkeypatch.setattr(route, "fail_pool", fail_pool)
    generate = AsyncMock()

    with pytest.raises(RoutingError, match="STALE_RUN"):
        await route.execute(session, "stale", generate)

    assert [call.args[1] for call in post.await_args_list] == [
        "/route",
        "/routing/cancel_acquire",
    ]
    fail_pool.assert_not_awaited()
    generate.assert_not_awaited()
    assert (await state.snapshot(**IDENTITY))["state"] == "READY"


@pytest.mark.asyncio
async def test_metadata_retry_uses_remaining_total_budget(live_client, monkeypatch):
    from areal.v2.inference_service.router import client as router_client

    _, route, session, controls = live_client
    route.metadata_timeout = 0.36
    monkeypatch.setattr(router_client, "_METADATA_ATTEMPT_TIMEOUT", 0.18)
    controls["delay_acquire"] = asyncio.Event()
    request = {**IDENTITY, "target": "backend", "request_id": "delayed"}
    timeouts = []
    original_post = session.post

    def post(*args, **kwargs):
        timeouts.append(kwargs["timeout"].total)
        return original_post(*args, **kwargs)

    monkeypatch.setattr(session, "post", post)
    try:
        with pytest.raises(RoutingError, match="METADATA_UNCERTAIN"):
            await route._post(session, "/route", request)
    finally:
        controls["delay_acquire"].set()
    assert len(timeouts) == 2
    assert timeouts[0] == pytest.approx(0.18)
    assert 0 < timeouts[1] < 0.13


@pytest.mark.asyncio
async def test_pool_outage_shares_a_probe_across_workflows(live_client):
    state, route, session, controls = live_client
    for backend in ("0", "1"):
        await state.update_health("pool", "run", backend, False)
    sent = []

    async def generate(lease):
        sent.append(lease.backend_id)
        return "result", "completed"

    tasks = [asyncio.create_task(route.execute(session, "first", generate))]
    try:
        async with asyncio.timeout(2):
            while "pool" not in route._probe_at:
                await asyncio.sleep(0.01)
        tasks.extend(
            asyncio.create_task(route.execute(session, f"pending-{i}", generate))
            for i in range(48)
        )
        await asyncio.sleep(0.35)
        assert len(controls["requests"]) == 1
        assert sent == []
        await state.update_health("pool", "run", "0", True)
        assert await asyncio.wait_for(asyncio.gather(*tasks), 3) == [("result", 0)] * 49
        assert sent == ["0"] * 49
        assert (await state.snapshot(**IDENTITY))["outstanding"] == 0
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("pool_outage", [False, True])
async def test_outage_deadline_survives_probe_caller_rotation(
    live_client, monkeypatch, pool_outage
):
    from areal.v2.inference_service.router import client as router_client

    state, route, session, controls = live_client
    sticky_session = "sticky"
    lease = await acquire(state, "bind", sticky_session)
    await release(state, lease)
    await state.update_health("pool", "run", lease.backend_id, False)
    if pool_outage:
        other = "1" if lease.backend_id == "0" else "0"
        await state.update_health("pool", "run", other, False)
    key = "pool" if pool_outage else f"backend:{lease.backend_id}"
    clock = router_client.time.monotonic()
    monkeypatch.setattr(router_client, "time", SimpleNamespace(monotonic=lambda: clock))
    monkeypatch.setattr(router_client, "_ROUTE_PROBE_INTERVAL", 0.05)
    route.control_timeout = 1.0
    generate = AsyncMock()
    first = asyncio.create_task(route.execute(session, sticky_session, generate))
    try:
        async with asyncio.timeout(2):
            while key not in route._probe_at:
                await asyncio.sleep(0.005)
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        clock += 2.0
        with pytest.raises(RoutingError, match="CONTROL_TIMEOUT") as caught:
            await asyncio.wait_for(route.execute(session, sticky_session, generate), 2)
        assert caught.value.retry_key == key
        assert len(controls["requests"]) == 2
        generate.assert_not_awaited()
        expected = "FAILED" if pool_outage else "READY"
        assert (await state.snapshot(**IDENTITY))["state"] == expected
    finally:
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)


@pytest.mark.asyncio
async def test_successful_acquire_resets_bound_backend_outage(live_client, monkeypatch):
    from areal.v2.inference_service.router import client as router_client

    state, route, session, controls = live_client
    lease = await acquire(state, "bind", "sticky")
    await release(state, lease)
    generate = AsyncMock(return_value=("result", "completed"))
    await state.update_health("pool", "run", lease.backend_id, False)
    route.control_timeout = 0.0
    with pytest.raises(RoutingError, match="CONTROL_TIMEOUT"):
        await route.execute(session, "sticky", generate)

    # A fresh caller has no retry key and therefore claims no backend probe.
    route.control_timeout = 2.0
    await state.update_health("pool", "run", lease.backend_id, True)
    assert await route.execute(session, "sticky", generate) == ("result", 0)

    monkeypatch.setattr(router_client, "_ROUTE_PROBE_INTERVAL", 0.05)
    await state.update_health("pool", "run", lease.backend_id, False)
    task = asyncio.create_task(route.execute(session, "sticky", generate))
    try:
        async with asyncio.timeout(2):
            while len(controls["requests"]) < 3:
                await asyncio.sleep(0.005)
            await state.update_health("pool", "run", lease.backend_id, True)
            assert await task == ("result", 0)
        assert generate.await_count == 2
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("release_committed", [False, True])
async def test_release_recovers_with_independent_session(
    live_client, release_committed
):
    state, route, session, controls = live_client
    route.metadata_timeout = 0.2
    sent = []

    async def generate(lease):
        sent.append(lease)
        if release_committed:
            # The registry committed the release, but the caller lost its reply.
            await release(state, lease)
        await session.close()
        return "result", "completed"

    assert await route.execute(session, "s", generate) == ("result", 0)
    assert len(sent) == len(controls["requests"]) == 1
    snapshot = await state.snapshot(**IDENTITY)
    assert snapshot["state"] == "READY"
    assert snapshot["outstanding"] == 0


@pytest.mark.asyncio
async def test_release_transport_failure_still_fails_pool(live_client, monkeypatch):
    state, route, session, controls = live_client
    original_post = route._post
    release_sessions = []
    sent = []

    async def unavailable(client_session, path, body):
        if path == "/routing/release":
            release_sessions.append(client_session)
            raise RoutingError("METADATA_UNCERTAIN")
        return await original_post(client_session, path, body)

    monkeypatch.setattr(route, "_post", unavailable)

    async def generate(lease):
        sent.append(lease)
        return "result", "completed"

    with pytest.raises(RoutingError, match="EXECUTION_UNCERTAIN"):
        await route.execute(session, "s", generate)
    assert len(sent) == len(controls["requests"]) == 1
    assert len(release_sessions) == 2
    assert release_sessions[0] is session
    assert release_sessions[1] is not session
    assert release_sessions[1].closed
    snapshot = await state.snapshot(**IDENTITY)
    assert snapshot["state"] == "FAILED"
    assert snapshot["outstanding"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["close", "pause_and_resume", "cancel"])
async def test_late_acquire_cannot_send_after_close_pause_or_cancel(
    live_client, action
):
    state, route, session, controls = live_client
    barrier = asyncio.Event()
    controls["delay_acquire"] = barrier
    sent = []

    async def generate(lease):
        sent.append(lease)
        return "ok", "completed"

    task = asyncio.create_task(route.execute(session, "s", generate))
    await asyncio.wait_for(controls["acquired"].wait(), 2)
    first_id = controls["requests"][0]
    if action == "close":
        await route.close_session(session, "s")
    elif action == "pause_and_resume":
        route.set_sender_state(True, 1)
        route.set_sender_state(False, 2)
    else:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    barrier.set()
    result = await asyncio.gather(task, return_exceptions=True)
    await asyncio.gather(*list(route._tasks), return_exceptions=True)
    if action == "pause_and_resume":
        assert result == [("ok", 0)]
        assert controls["requests"][-1] != first_id
        assert len(sent) == 1
    else:
        assert not sent
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 0


@pytest.mark.asyncio
async def test_cancelled_caller_retains_terminal_response_and_release(live_client):
    state, route, session, _ = live_client
    started, finish = asyncio.Event(), asyncio.Event()

    async def generate(lease):
        started.set()
        await finish.wait()
        return "tokens", "completed"

    caller = asyncio.create_task(route.execute(session, "s", generate))
    await asyncio.wait_for(started.wait(), 2)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    await route.close_session(session, "s")
    assert (await state.snapshot(**IDENTITY))["outstanding"] == 1
    finish.set()
    await asyncio.gather(*list(route._tasks))
    snapshot = await state.snapshot(**IDENTITY)
    assert snapshot["outstanding"] == snapshot["sessions"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("broken_transport", [False, True])
async def test_uncertain_execution_fails_pool_without_decrement_or_retry(
    live_client, broken_transport
):
    state, route, session, controls = live_client

    async def generate(lease):
        if broken_transport:
            await session.close()
        raise TimeoutError("reply lost")

    with pytest.raises(RoutingError, match="EXECUTION_UNCERTAIN"):
        await route.execute(session, "s", generate)
    snapshot = await state.snapshot(**IDENTITY)
    assert snapshot["state"] == "FAILED"
    assert snapshot["outstanding"] == 1
    assert len(controls["requests"]) == 1
    with pytest.raises(RoutingError, match="FAILED"):
        await route.execute(session, "s", generate)


@pytest.mark.asyncio
async def test_engine_direct_http_abort_continuation_uses_lease_versions(
    live_client, monkeypatch
):
    from areal.api.cli_args import GenerationHyperparameters, InferenceEngineConfig
    from areal.api.io_struct import ModelRequest
    from areal.engine.sglang_remote import SGLangBackend
    from areal.infra import workflow_context
    from areal.infra.remote_inf_engine import RemoteInfEngine

    state, _, http, controls = live_client
    await state.register(
        RegisterBackends(
            pool_id="gen",
            run_id="run",
            weight_version=0,
            backends=[
                BackendSpec(
                    backend_id="b", backend_addr=controls["address"], capacity=2
                )
            ],
        )
    )
    await state.set_state(
        "gen",
        SetPoolState(run_id="run", control_seq=0, state="READY", weight_version=0),
    )
    route = RouteClient(controls["address"], "gen", "run", "test", metadata_timeout=2)
    route.set_sender_state(False, 0)
    engine = RemoteInfEngine(
        InferenceEngineConfig(backend="sglang:d1"), SGLangBackend()
    )
    engine.route_client = route
    engine.addresses = ["original-management-address"]
    engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)
    calls, updates = [], []

    async def publish_after_drain():
        for _ in range(200):
            if (await state.snapshot("gen", "run"))["outstanding"] == 0:
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("abort lease did not drain")
        await state.set_state(
            "gen",
            SetPoolState(run_id="run", control_seq=2, state="PAUSED", weight_version=1),
        )
        route.set_sender_state(False, 3)
        await state.set_state(
            "gen",
            SetPoolState(run_id="run", control_seq=3, state="READY", weight_version=1),
        )

    async def generate(request):
        calls.append(await request.json())
        # A response-time engine version must never relabel the old segment.
        engine.set_version(99)
        aborted = len(calls) == 1
        if aborted:
            await state.set_state(
                "gen",
                SetPoolState(
                    run_id="run", control_seq=1, state="PAUSED", weight_version=0
                ),
            )
            route.set_sender_state(True, 1)
            updates.append(asyncio.create_task(publish_after_drain()))
        return web.json_response(
            {
                "meta_info": {
                    "finish_reason": {"type": "abort" if aborted else "stop"},
                    "output_token_logprobs": [[-0.1, 4 if aborted else 5]],
                }
            }
        )

    async def get_http():
        return http

    controls["generate"] = generate
    monkeypatch.setattr(workflow_context, "get_aiohttp_session", get_http)
    response = await asyncio.wait_for(
        engine.agenerate(
            ModelRequest(
                input_ids=[1, 2, 3],
                gconfig=GenerationHyperparameters(
                    n_samples=1, max_new_tokens=5, max_tokens=16
                ),
            )
        ),
        5,
    )
    await asyncio.gather(*updates)
    assert response.output_tokens == [4, 5]
    assert response.output_versions == [0, 1]
    assert calls[1]["input_ids"] == [1, 2, 3, 4]
    assert engine.addresses == ["original-management-address"]
    snapshot = await state.snapshot("gen", "run")
    assert snapshot["outstanding"] == snapshot["sessions"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,body,rejected",
    [
        (
            400,
            {
                "error": {
                    "message": "Requested token count exceeds the model's maximum context length of 262144 tokens."
                }
            },
            True,
        ),
        (
            400,
            {
                "error": {
                    "message": "The input (262148 tokens) is longer than the model's context length (262144 tokens)."
                }
            },
            True,
        ),
        (
            400,
            {
                "error": {
                    "message": "Multimodal prompt is too long after expanding multimodal tokens. "
                    "After expanding len(req.origin_input_ids_unpadded)=9000 + max_new_tokens=512 >= context_len=8192"
                }
            },
            True,
        ),
        (
            400,
            {
                "error": {
                    "message": "Input length (64 tokens) exceeds the maximum allowed length (64 tokens). Use a shorter input or enable --allow-auto-truncate."
                }
            },
            True,
        ),
        (
            400,
            {
                "error": {
                    "message": "Input length (63 tokens) exceeds the maximum allowed length (64 tokens). Use a shorter input or enable --allow-auto-truncate."
                }
            },
            False,
        ),
        (
            400,
            {
                "error": {
                    "message": "Input length (65 tokens) exceeds the maximum allowed length (64 tokens)."
                }
            },
            False,
        ),
        (400, {"error": {"message": MM_PLACEHOLDER_MISMATCH}}, True),
        (
            400,
            {"error": {"message": "No data iterator found for token: <|video_pad|>"}},
            True,
        ),
        (
            500,
            {"error": {"message": "No data iterator found for token: <|video_pad|>"}},
            False,
        ),
        (
            400,
            {"error": {"message": "No data iterator found for token: <|video_pad|>."}},
            False,
        ),
        (
            400,
            {"error": {"message": "No data iterator found for token: unknown"}},
            False,
        ),
        (500, {"error": {"message": MM_PLACEHOLDER_MISMATCH}}, False),
        (400, {"error": {"message": MM_PLACEHOLDER_MISMATCH + " extra"}}, False),
        (
            400,
            {"error": {"message": "Image count 67 exceeds limit 64 per request."}},
            True,
        ),
        (
            400,
            {"error": {"message": "Image count 1 exceeds limit 0 per request."}},
            True,
        ),
        (
            400,
            {"error": {"message": "Image count 67 exceeds limit 64 per request"}},
            False,
        ),
        (
            400,
            {
                "error": {
                    "message": "Image count 67 exceeds limit 64 per request. Extra"
                }
            },
            False,
        ),
        (
            400,
            {"error": {"message": "Image count 64 exceeds limit 64 per request."}},
            False,
        ),
        (
            400,
            {"error": {"message": "Image count 4 exceeds limit 64 per request."}},
            False,
        ),
        (
            500,
            {"error": {"message": "Image count 67 exceeds limit 64 per request."}},
            False,
        ),
        (400, {"error": {"message": "Unknown scheduler error"}}, False),
        (400, {"error": {"code": "context_length_exceeded"}}, False),
        (400, "invalid JSON", False),
        (
            500,
            {
                "error": {
                    "message": "Requested token count exceeds the model's maximum context length"
                }
            },
            False,
        ),
    ],
)
async def test_engine_rejection_releases_only_confirmed_unscheduled_requests(
    live_client, monkeypatch, status, body, rejected
):
    from areal.api.cli_args import GenerationHyperparameters, InferenceEngineConfig
    from areal.api.io_struct import ModelRequest
    from areal.engine.sglang_remote import SGLangBackend
    from areal.experimental.openai.proxy.proxy_rollout_server import (
        _backend_context_length_message,
    )
    from areal.infra import workflow_context
    from areal.infra.remote_inf_engine import RemoteInfEngine

    state, _, http, controls = live_client
    await state.register(
        RegisterBackends(
            pool_id="reject",
            run_id="run",
            weight_version=0,
            backends=[
                BackendSpec(
                    backend_id="b", backend_addr=controls["address"], capacity=2
                )
            ],
        )
    )
    await state.set_state(
        "reject",
        SetPoolState(run_id="run", control_seq=0, state="READY", weight_version=0),
    )
    route = RouteClient(
        controls["address"], "reject", "run", "test", metadata_timeout=2
    )
    route.set_sender_state(False, 0)
    engine = RemoteInfEngine(
        InferenceEngineConfig(backend="sglang:d1"), SGLangBackend()
    )
    engine.route_client = route
    engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)
    calls = []

    async def generate(request):
        calls.append(await request.json())
        if len(calls) == 1:
            if isinstance(body, str):
                return web.Response(status=status, text=body)
            return web.json_response(body, status=status)
        return web.json_response(
            {
                "meta_info": {
                    "finish_reason": {"type": "stop"},
                    "output_token_logprobs": [[-0.1, 4]],
                }
            }
        )

    async def get_http():
        return http

    controls["generate"] = generate
    monkeypatch.setattr(workflow_context, "get_aiohttp_session", get_http)
    request = ModelRequest(
        input_ids=[1, 2, 3],
        gconfig=GenerationHyperparameters(n_samples=1, max_new_tokens=5, max_tokens=16),
    )
    error_type = GenerationRejectedError if rejected else RoutingError
    with pytest.raises(error_type) as error:
        await engine.agenerate(request)
    assert len(calls) == 1  # Rejection never transparently retries generation.
    snapshot = await state.snapshot("reject", "run")
    assert snapshot["state"] == ("READY" if rejected else "FAILED")
    assert snapshot["outstanding"] == (0 if rejected else 1)
    if rejected:
        # Preserve the bounded HTTP cause for the proxy's existing overflow
        # disposition, instead of reporting a router/system failure.
        message = body["error"]["message"]
        assert _backend_context_length_message(error.value) == (
            None
            if message == MM_PLACEHOLDER_MISMATCH
            or message.startswith(
                ("Image count ", "No data iterator found for token: ")
            )
            else message
        )
        response = await engine.agenerate(request)
        assert response.output_tokens == [4]
        assert (await state.snapshot("reject", "run"))["outstanding"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["connect", "redirect", "post_send_disconnect"])
async def test_routed_generation_only_releases_confirmed_connect_failures(
    live_client, monkeypatch, failure
):
    from areal.api.cli_args import GenerationHyperparameters, InferenceEngineConfig
    from areal.api.io_struct import ModelRequest
    from areal.engine.sglang_remote import SGLangBackend
    from areal.infra import workflow_context
    from areal.infra.remote_inf_engine import RemoteInfEngine

    state, _, http, controls = live_client
    calls = []

    async def get_http():
        return http

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as refused:
        refused.bind(("127.0.0.1", 0))
        closed_address = f"http://127.0.0.1:{refused.getsockname()[1]}"
        address = closed_address if failure == "connect" else controls["address"]

        async def generate(request):
            calls.append(await request.json())
            if failure == "redirect":
                return web.Response(
                    status=307, headers={"Location": f"{closed_address}/generate"}
                )
            request.transport.close()
            return web.Response()

        controls["generate"] = generate
        await state.register(
            RegisterBackends(
                pool_id="connect-check",
                run_id="run",
                weight_version=0,
                backends=[
                    BackendSpec(backend_id="b", backend_addr=address, capacity=2)
                ],
            )
        )
        await state.set_state(
            "connect-check",
            SetPoolState(run_id="run", control_seq=0, state="READY", weight_version=0),
        )
        route = RouteClient(
            controls["address"], "connect-check", "run", "test", metadata_timeout=2
        )
        route.set_sender_state(False, 0)
        engine = RemoteInfEngine(
            InferenceEngineConfig(backend="sglang:d1"), SGLangBackend()
        )
        engine.route_client = route
        engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)
        monkeypatch.setattr(workflow_context, "get_aiohttp_session", get_http)
        request = ModelRequest(
            input_ids=[1, 2, 3],
            gconfig=GenerationHyperparameters(
                n_samples=1, max_new_tokens=5, max_tokens=16
            ),
        )
        if failure == "connect":
            with pytest.raises(GenerationConnectionError, match="before sending"):
                await engine.agenerate(request)
        else:
            with pytest.raises(RoutingError, match="EXECUTION_UNCERTAIN"):
                await engine.agenerate(request)

    snapshot = await state.snapshot("connect-check", "run")
    assert snapshot["state"] == ("READY" if failure == "connect" else "FAILED")
    assert snapshot["outstanding"] == (0 if failure == "connect" else 1)
    assert len(calls) == (0 if failure == "connect" else 1)


_VLLM_CTX_MSG = (
    "This model's maximum context length is 4096 tokens. "
    "However, you requested 5000 tokens."
)
_VLLM_ERR = {
    "object": "error",
    "message": _VLLM_CTX_MSG,
    "type": "BadRequestError",
    "code": 400,
}


async def _make_routed_vllm_engine(live_client, monkeypatch, pool_id: str, generate):
    from areal.api.cli_args import InferenceEngineConfig
    from areal.engine.vllm_remote import VLLMBackend
    from areal.infra import workflow_context
    from areal.infra.remote_inf_engine import RemoteInfEngine

    state, _, http, controls = live_client
    await state.register(
        RegisterBackends(
            pool_id=pool_id,
            run_id="run",
            weight_version=0,
            backends=[
                BackendSpec(
                    backend_id="b", backend_addr=controls["address"], capacity=2
                )
            ],
        )
    )
    await state.set_state(
        pool_id,
        SetPoolState(run_id="run", control_seq=0, state="READY", weight_version=0),
    )
    route = RouteClient(controls["address"], pool_id, "run", "test", metadata_timeout=2)
    route.set_sender_state(False, 0)
    engine = RemoteInfEngine(InferenceEngineConfig(backend="vllm:d1"), VLLMBackend())
    engine.route_client = route
    engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)

    async def get_http():
        return http

    controls["generate"] = generate
    monkeypatch.setattr(workflow_context, "get_aiohttp_session", get_http)
    return state, engine


def _vllm_ok(tokens: list[str], text: str = "ok"):
    return web.json_response(
        {
            "choices": [
                {
                    "text": text,
                    "finish_reason": "stop",
                    "logprobs": {
                        "tokens": tokens,
                        "token_logprobs": [-0.1] * len(tokens),
                    },
                }
            ]
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,body,rejected",
    [
        (400, {"error": _VLLM_ERR}, True),
        (400, _VLLM_ERR, True),
        (400, {"error": {"message": "Unknown scheduler error"}}, False),
        (400, "invalid JSON", False),
        (500, {"error": {"message": _VLLM_CTX_MSG}}, False),
    ],
)
async def test_vllm_engine_rejection_releases_only_confirmed_context_overflow(
    live_client, monkeypatch, status, body, rejected
):
    from areal.api.cli_args import GenerationHyperparameters
    from areal.api.io_struct import ModelRequest
    from areal.experimental.openai.proxy.proxy_rollout_server import (
        _backend_context_length_message,
    )

    calls = []

    async def generate(request):
        calls.append(await request.json())
        if len(calls) == 1:
            return (
                web.Response(status=status, text=body)
                if isinstance(body, str)
                else web.json_response(body, status=status)
            )
        return _vllm_ok(["token_id:4"])

    state, engine = await _make_routed_vllm_engine(
        live_client, monkeypatch, "vllm-reject", generate
    )
    request = ModelRequest(
        input_ids=[1, 2, 3],
        gconfig=GenerationHyperparameters(n_samples=1, max_new_tokens=5, max_tokens=16),
    )
    with pytest.raises(GenerationRejectedError if rejected else RoutingError) as error:
        await engine.agenerate(request)
    assert len(calls) == 1
    snapshot = await state.snapshot("vllm-reject", "run")
    assert snapshot["state"] == ("READY" if rejected else "FAILED")
    assert snapshot["outstanding"] == (0 if rejected else 1)
    if rejected:
        assert _backend_context_length_message(error.value) == _VLLM_CTX_MSG
        assert (await engine.agenerate(request)).output_tokens == [4]
        assert (await state.snapshot("vllm-reject", "run"))["outstanding"] == 0


@pytest.mark.asyncio
async def test_vllm_router_responses_previous_response_id_overflow_falls_back(
    live_client, monkeypatch
):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import PreTrainedTokenizerFast

    from areal.experimental.openai.client import ArealOpenAI

    vocab = {
        w: i
        for i, w in enumerate("[UNK] [EOS] user assistant first next reply".split())
    }
    backend_tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend_tok.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend_tok, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role }} {{ m.content }} [EOS] {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    seen_prompt_lens = []

    async def generate(request):
        seen_prompt_lens.append(len((await request.json())["prompt"]))
        if len(seen_prompt_lens) == 2:
            return web.json_response({"error": _VLLM_ERR}, status=400)
        return _vllm_ok(["token_id:6", "token_id:1"], text="reply")

    state, engine = await _make_routed_vllm_engine(
        live_client, monkeypatch, "vllm-responses", generate
    )
    client = ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    try:
        r1 = await client.responses.create(input="first", max_output_tokens=4)
        r2 = await client.responses.create(
            previous_response_id=r1.id, input="next", max_output_tokens=4
        )
        assert len(seen_prompt_lens) == 3 and seen_prompt_lens[1] > seen_prompt_lens[2]
        assert r2.previous_response_id is None
        snapshot = await state.snapshot("vllm-responses", "run")
        assert snapshot["state"] == "READY" and snapshot["outstanding"] == 0
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_rejected_generation_release_failure_still_fails_pool(
    live_client, monkeypatch
):
    state, route, session, _ = live_client

    async def generate(lease):
        raise GenerationRejectedError("confirmed rejection")

    async def release(*args):
        raise TimeoutError("release acknowledgement lost")

    monkeypatch.setattr(route, "release", release)
    with pytest.raises(RoutingError, match="EXECUTION_UNCERTAIN"):
        await route.execute(session, "s", generate)
    snapshot = await state.snapshot(**IDENTITY)
    assert snapshot["state"] == "FAILED"
    assert snapshot["outstanding"] == 1


@pytest.mark.asyncio
async def test_retirement_requires_explicit_process_teardown_before_reusing_backends():
    state = await registry()
    await transition(state, "READY", 0)
    completed = await acquire(state, "completed")
    await release(state, completed)
    lease = await acquire(state, "uncertain", "s")
    await transition(state, "FAILED", 1)
    pool = state._pools["pool"]
    assert set(pool.leases) == {lease.lease_id}
    assert pool.outstanding == 1
    with pytest.raises(RoutingError, match="POOL_TERMINAL"):
        await transition(state, "CLOSED", 2)
    await state.set_state(
        "pool",
        SetPoolState(
            run_id="run",
            control_seq=2,
            state="CLOSED",
            weight_version=0,
            old_processes_stopped=True,
        ),
    )
    await release(state, lease)
    await release(state, completed)
    await state.close_session(CloseSession(**IDENTITY, session_id="late"))
    await state.register(pool.registration)
    assert pool.state == "CLOSED" and pool.outstanding == 0
    assert not pool.requests and not pool.leases
    assert not pool.finished_requests and not pool.session_finished_requests
    assert not pool.sessions and not pool.closed_sessions
    assert not pool.session_outstanding
    with pytest.raises(RoutingError, match="STALE_RUN"):
        await state.release(
            Release(
                pool_id="pool", run_id="old", lease_id=lease.lease_id, outcome="failed"
            )
        )
    await state.register(
        RegisterBackends(
            pool_id="recovered",
            run_id="new",
            weight_version=0,
            backends=[
                BackendSpec(backend_id="b", backend_addr=lease.backend_addr, capacity=2)
            ],
        )
    )
    with pytest.raises(RoutingError, match="CLOSED"):
        await acquire(state, "old-sender", "new-session")
    assert (await state.snapshot("recovered", "new"))["outstanding"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("healthy_before_pause", [False, True])
async def test_health_probe_across_pause_cannot_change_resumed_health(
    healthy_before_pause,
):
    state = await registry((2,))
    assert await state.health_targets() == []
    await transition(state, "READY", 0)
    target = (await state.health_targets())[0]
    pool_id, run_id, backend_id, _, probe_seq = target
    await state.update_health(
        pool_id, run_id, backend_id, healthy_before_pause, control_seq=probe_seq
    )
    await transition(state, "PAUSED", 1)
    assert await state.health_targets() == []
    # The same old response is invalid during pause and after resume, including
    # a late success that could otherwise reopen a genuinely failed backend.
    for resumed in (False, True):
        if resumed:
            await transition(state, "READY", 2)
        await state.update_health(
            pool_id,
            run_id,
            backend_id,
            not healthy_before_pause,
            control_seq=probe_seq,
        )
        snapshot = await state.snapshot(**IDENTITY)
        assert snapshot["backends"][backend_id]["healthy"] == healthy_before_pause
    current_seq = (await state.health_targets())[0][-1]
    await state.update_health(
        pool_id, run_id, backend_id, True, control_seq=current_seq
    )
    lease = await acquire(state, "after-resume", "sticky")
    assert lease.backend_id == backend_id
    await release(state, lease)


@pytest.mark.asyncio
@pytest.mark.parametrize("sender_paused", [False, True])
async def test_intentional_pause_does_not_expire_health_budget(
    live_client, sender_paused
):
    state, route, session, _ = live_client
    route.control_timeout = 0.01
    await transition(state, "PAUSED", 1)
    route.set_sender_state(sender_paused, 1)
    sent = []

    async def generate(lease):
        sent.append(lease)
        return "tokens", "completed"

    task = asyncio.create_task(route.execute(session, "paused", generate))
    try:
        await asyncio.sleep(0.15)
        assert not task.done()
        assert sent == []
        await transition(state, "READY", 2)
        route.set_sender_state(False, 2)
        assert await asyncio.wait_for(task, 2) == ("tokens", 0)
        assert len(sent) == 1
        assert (await state.snapshot(**IDENTITY))["outstanding"] == 0
    finally:
        route.close_local_session("paused")
        await asyncio.gather(task, return_exceptions=True)
