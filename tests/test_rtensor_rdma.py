# SPDX-License-Identifier: Apache-2.0
"""RTensor transport tests without requiring the optional RDMA engine."""

import asyncio
import mmap
import socket
import subprocess
import sys
import threading
import uuid
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from flask import Flask

from areal.infra.rpc import rdma_tensor_batch as transport
from areal.infra.rpc import rtensor
from areal.infra.rpc.guard import data_blueprint
from areal.infra.rpc.rtensor import HttpRTensorBackend, TensorShardInfo


@pytest.fixture
def configured(tmp_path, monkeypatch):
    path = tmp_path / "token"
    path.write_text(uuid.uuid4().hex)
    monkeypatch.setenv("AREAL_RTENSOR_TRANSPORT", "rdma")
    monkeypatch.setenv("AREAL_RTENSOR_RDMA_TOKEN_FILE", str(path))
    monkeypatch.setattr(rtensor, "_storage", {})
    monkeypatch.setattr(rtensor, "_storage_stats", {})
    runtime = transport.RTensorTransport(capacity=1024**2)
    monkeypatch.setattr(transport, "runtime", runtime)
    try:
        yield path
    finally:
        runtime.shutdown()


linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Requires Linux shared memory or native sockets",
)


@pytest.fixture
def app(configured):
    app = Flask(__name__)
    app.register_blueprint(data_blueprint.data_bp)
    return app


def test_empty_credentials_fail_closed(configured):
    configured.write_text("   ")
    assert not transport.authorized("")
    assert not transport.authorized("x")
    configured.unlink()
    assert not transport.authorized("x")


@linux_only
def test_shm_windows_handle_unaligned_and_repeated_ack(configured):
    original = [
        torch.tensor(True),
        torch.empty(0),
        torch.arange(2048, dtype=torch.float32).view(64, 32).T,
        torch.tensor(7, dtype=torch.bfloat16),
    ]
    output = [torch.empty(t.shape, dtype=t.dtype) for t in original]
    total = sum(t.nbytes for t in original)
    for offset in range(0, total, 2001):
        desc = transport.runtime.exports.offer(original, "shm", offset, 2001)
        transport._consume(desc, output)
        lease = desc["lease"]
        assert transport.runtime.exports.release(lease)
        assert transport.runtime.exports.release(lease)
        assert not transport._shm_path(lease).exists()
    for expected, actual in zip(original, output, strict=True):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)


@linux_only
def test_expired_shm_lease_cannot_release_new_payload(configured):
    first = transport.runtime.exports.offer([torch.ones(1)], "shm", 0, 16)
    assert transport.runtime.exports.release(first["lease"], expired=True)
    other = transport.runtime.exports.offer([torch.zeros(1)], "shm", 0, 16)
    assert not transport.runtime.exports.release(first["lease"])
    assert other["lease"] in transport.runtime.exports.live
    with pytest.raises(FileNotFoundError):
        transport._consume(first, [torch.empty(1)])


@linux_only
def test_stalled_native_read_is_reaped_before_reuse(configured):
    slot = transport.RegisteredBuffer()
    slot.channel, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    slot.channel.settimeout(0.05)
    with child:
        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        slot.process = worker
        try:
            with pytest.raises(TimeoutError):
                slot.read("127.0.0.1:1234", 100, 8)
            assert worker.poll() is not None
            assert slot.channel is None and slot.process is None
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(),
        TimeoutError(),
        transport.RTensorTransportUnavailableError("resolve_409"),
        transport.RTensorTransportUnavailableError("resolve_503"),
    ],
)
def test_failed_transfer_falls_back_to_legacy(configured, monkeypatch, error):
    backend = HttpRTensorBackend()
    monkeypatch.setattr(transport, "fetch", AsyncMock(side_effect=error))
    fallback = AsyncMock(return_value=[torch.ones(1)])
    monkeypatch.setattr(backend, "_fetch_http", fallback)
    before = transport.runtime.stats().get("http_bytes", 0)
    result = asyncio.run(
        backend._fetch_shard_group(None, "test", [(0, TensorShardInfo("s", "test"))])
    )
    fallback.assert_awaited_once()
    torch.testing.assert_close(result[0], torch.ones(1), rtol=0, atol=0)
    assert transport.runtime.stats()["http_bytes"] == before + 4


def test_descriptor_rejects_wrong_peer_and_overflow(configured):
    desc = dict(
        mode="rdma",
        ids=["s"],
        offset=0,
        lease=uuid.uuid4().hex,
        specs=[["torch.int32", [2]]],
        length=8,
        address=1,
        endpoint="127.0.0.2:10",
        crc=0,
    )
    for change in [
        dict(length=9),
        dict(address=-1),
        dict(endpoint="127.0.0.3:10"),
        dict(ids=["another"]),
        dict(specs=[["torch.uint8", [2**50]]]),
    ]:
        with pytest.raises((transport.RTensorTransportUnavailableError, MemoryError)):
            offer = {**desc, **change}
            transport._validate_identity(offer, "rdma", ["s"], 0)
            transport._validate_metadata(offer, "127.0.0.2", "rdma", ["s"], 0)


@linux_only
def test_ack_retry_and_duplicate_id_isolation(configured):
    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return desc

    desc = transport.runtime.exports.offer([torch.ones(2)], "shm", 0, 10)
    desc["ids"] = ["s"]
    session = Mock()
    session.post.side_effect = [Response(), TimeoutError(), Response()]
    left, right = asyncio.run(transport.fetch(session, "127.0.0.1:4321", ["s", "s"]))
    assert session.post.call_count == 3
    left.zero_()
    torch.testing.assert_close(right, torch.ones(2), rtol=0, atol=0)
    assert transport.runtime.exports.release(desc["lease"])


def test_http_fallback_checks_size_before_encoding(app, monkeypatch):
    monkeypatch.setattr(
        data_blueprint.rtensor, "fetch", lambda _: torch.zeros(64, dtype=torch.bfloat16)
    )
    encoder = Mock(side_effect=AssertionError("Budget enforced too late"))
    monkeypatch.setattr(data_blueprint, "serialize_value", encoder)
    response = app.test_client().post(
        "/data/batch", json={"shard_ids": ["x"], "max_response_bytes": 200}
    )
    assert response.status_code == 413
    encoder.assert_not_called()


@linux_only
def test_bad_checksum_rejects_corrupt_shm_before_copy(configured):
    desc = transport.runtime.exports.offer([torch.ones(10)], "shm", 0, 1024)
    desc["crc"] ^= 1
    destination = torch.zeros(10)
    with pytest.raises(transport.RTensorTransportUnavailableError, match="checksum"):
        transport._consume(desc, [destination])
    assert destination.count_nonzero() == 0


@linux_only
def test_cancelled_transfer_does_not_ack_inflight_read(configured, monkeypatch):
    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return desc

    async def cancel(*args):
        raise asyncio.CancelledError

    desc = transport.runtime.exports.offer([torch.ones(2)], "shm", 0, 10)
    desc["ids"] = ["s"]
    session = Mock()
    session.post.return_value = Response()
    monkeypatch.setattr(asyncio, "to_thread", cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(transport.fetch(session, "127.0.0.1:4321", ["s"]))
    session.post.assert_called_once()
    assert desc["lease"] in transport.runtime.exports.live


def test_missing_token_uses_legacy_backend(configured, monkeypatch):
    configured.unlink()
    backend = HttpRTensorBackend()
    fallback = AsyncMock(return_value=[torch.ones(1)])
    monkeypatch.setattr(backend, "_fetch_http", fallback)
    asyncio.run(
        backend._fetch_shard_group(
            None, "127.0.0.2:4321", [(0, TensorShardInfo("s", "127.0.0.2:4321"))]
        )
    )
    fallback.assert_awaited_once()


@pytest.mark.asyncio
async def test_saturated_rdma_allows_shm_and_releases_on_cancel(
    configured, monkeypatch
):
    """Different transports must make progress even with slow remote peers."""
    release = asyncio.Event()
    saturated = asyncio.Event()
    ongoing = 0

    async def fetch(session, addr, ids, peer, mode):
        nonlocal ongoing
        if mode == "shm":
            return ["local"]
        ongoing += 1
        if ongoing == 6:
            saturated.set()
        try:
            await release.wait()
            return ["remote"]
        finally:
            ongoing -= 1

    monkeypatch.setattr(transport, "_fetch_admitted", fetch)
    tasks = [
        asyncio.create_task(transport.fetch(None, "192.0.2.2:4321", ["a"]))
        for _ in range(7)
    ]
    try:
        await asyncio.wait_for(saturated.wait(), timeout=2)
        assert ongoing == 6
        local = transport.fetch(None, "127.0.0.1:4321", ["a"])
        assert await asyncio.wait_for(local, timeout=2) == ["local"]
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        release.set()
        assert (
            await asyncio.wait_for(asyncio.gather(*tasks[1:]), timeout=2)
            == [["remote"]] * 6
        )
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert ongoing == 0
    permits = transport.runtime.admission["rdma"]
    assert all(permits.acquire(blocking=False) for _ in range(6))
    for _ in range(6):
        permits.release()


@linux_only
def test_large_readonly_shm_window_keeps_exact_bfloat16_bits(configured):
    """Large copies preserve bytes even with a partial tail."""
    original = torch.arange(530000, dtype=torch.int32).to(torch.bfloat16)
    actual = torch.empty_like(original)
    offset = 0
    while offset < original.nbytes:
        desc = transport.runtime.exports.offer([original], "shm", offset, 1024**2)
        try:
            read, checksum, copy = transport._consume(desc, [actual])
            assert read == 0 and checksum >= 0 and copy >= 0
        finally:
            transport.runtime.exports.release(desc["lease"])
        offset += desc["length"]
    torch.testing.assert_close(actual, original, rtol=0, atol=0)


@linux_only
def test_local_fetch_spans_windows_and_releases_leases(app):
    from werkzeug.serving import make_server

    data = {
        "a": torch.tensor(7, dtype=torch.int8),
        "b": torch.arange(1024 * 513).reshape(1024, 513).to(torch.bfloat16).T,
    }
    for sid, tensor in data.items():
        rtensor.store(sid, tensor)
    with app.test_client() as client:
        for action in ("resolve", "release"):
            assert client.post(f"/data/rdma/{action}", json={}).status_code == 404
    before = transport.runtime.stats()
    with make_server("127.0.0.1", 0, app, threaded=True) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            addr = f"127.0.0.1:{server.server_port}"
            shards = [TensorShardInfo(s, addr) for s in ("a", "b", "a")]
            result = HttpRTensorBackend().fetch(shards)
        finally:
            server.shutdown()
            thread.join(timeout=5)

    for actual, shard in zip(result, shards, strict=True):
        torch.testing.assert_close(actual, data[shard.shard_id], rtol=0, atol=0)
    assert result[0].data_ptr() != result[2].data_ptr()
    after = transport.runtime.stats()
    assert after["shm_bytes"] - before.get("shm_bytes", 0) == sum(
        t.nbytes for t in data.values()
    )
    assert after["ack_count"] - before.get("ack_count", 0) == 3
    assert after.get("http_count", 0) == before.get("http_count", 0)
    assert not transport.runtime.exports.live


@pytest.mark.parametrize("remove_first", [False, True])
@linux_only
def test_resolve_rejects_replaced_shard_between_windows(app, remove_first):
    client = app.test_client()
    headers = {transport.AUTH_HEADER: transport.job_token()}
    payload = dict(shard_ids=["s"], mode="shm", offset=0, capacity=1024**2)
    original = torch.zeros(1024**2, dtype=torch.uint8)

    def put(tensor):
        response = client.put("/data/s", json=data_blueprint.serialize_value(tensor))
        assert response.status_code == 200

    put(original)
    first = client.post("/data/rdma/resolve", json=payload, headers=headers).get_json()
    assert 0 < first["length"] < original.nbytes
    assert (
        client.post(
            "/data/rdma/release", json={"lease": first["lease"]}, headers=headers
        ).status_code
        == 200
    )
    if remove_first:
        assert rtensor.remove("s")
    put(torch.ones_like(original))
    payload.update(offset=first["length"], versions=first["versions"])
    assert (
        client.post("/data/rdma/resolve", json=payload, headers=headers).status_code
        == 409
    )
    assert not transport.runtime.exports.live


def _fake_registration(slot):
    if slot.region is None:
        slot.region = mmap.mmap(-1, slot.capacity)
    slot.address = 1
    slot.endpoint = "127.0.0.2:1234"


@pytest.mark.parametrize("count", [1, 2])
@linux_only
def test_stalled_producer_exports_leave_capacity_for_other_transport(
    configured, monkeypatch, count, request
):
    monkeypatch.setattr(
        transport, "runtime", transport.RTensorTransport(capacity=1024**2, count=count)
    )
    monkeypatch.setattr(transport.RegisteredBuffer, "start", _fake_registration)
    request.addfinalizer(transport.runtime.shutdown)
    tensor = torch.ones(1024**2, dtype=torch.uint8)
    offers = [
        transport.runtime.exports.offer([tensor], mode, 0, tensor.nbytes)
        for mode in ("rdma", "shm")
        for _ in range(count)
    ]
    assert len(transport.runtime.exports.live) == 2 * count
    assert (
        sum(desc["length"] for desc in offers)
        == count * transport.runtime.imports.capacity
    )
    out = torch.empty_like(tensor)
    transport._consume(offers[-1], [out])
    n = offers[-1]["length"]
    torch.testing.assert_close(out[:n], tensor[:n], atol=0, rtol=0)
    assert transport.runtime.exports.release(offers[0]["lease"])
    replacement = transport.runtime.exports.offer([tensor], "rdma", 0, tensor.nbytes)
    assert replacement["length"] == n


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["budget", "shm_open", "rdma_read", "unversioned"])
@linux_only
async def test_failed_offer_only_releases_safe_leases(
    configured, monkeypatch, scenario
):
    monkeypatch.setattr(transport.RegisteredBuffer, "start", _fake_registration)
    mode = "shm" if scenario == "shm_open" else "rdma"
    tensor = torch.ones(1024**2, dtype=torch.uint8)
    offer = transport.runtime.exports.offer([tensor], mode, 0, tensor.nbytes)
    offer.update(ids=["s"], versions=["v1"])
    ids = ["s"]
    error = transport.RTensorTransportUnavailableError
    if scenario == "budget":
        monkeypatch.setattr(transport, "MAX_BATCH_BYTES", 1024**2)
        ids.append("s")
        error = MemoryError
    elif scenario == "shm_open":
        transport._shm_path(offer["lease"]).unlink()
        error = FileNotFoundError
    elif scenario == "unversioned":
        del offer["versions"]
    else:
        monkeypatch.setattr(
            transport.RegisteredBuffer, "read", Mock(side_effect=TimeoutError())
        )
        error = TimeoutError

    session = Mock()
    response = AsyncMock(status=200)
    response.json.return_value = offer
    session.post.return_value = response
    response.__aenter__.return_value = response
    release = AsyncMock(
        side_effect=lambda session,
        url,
        headers,
        lease: transport.runtime.exports.release(lease)
    )
    monkeypatch.setattr(transport, "_release", release)
    with pytest.raises(error):
        await transport._fetch_admitted(
            session, "127.0.0.2:4321", ids, "127.0.0.2", mode
        )
    if scenario == "rdma_read":
        release.assert_not_awaited()
        assert offer["lease"] in transport.runtime.exports.live
    else:
        release.assert_awaited_once()
        assert not transport.runtime.exports.live


@pytest.mark.asyncio
@linux_only
async def test_client_rejects_changed_generation_even_if_server_allows_it(configured):
    """A stale or mixed deployment cannot splice two individually valid windows."""
    tensor = torch.zeros(16, dtype=torch.uint8)
    session = Mock()
    offset = 0
    version = uuid.uuid4().hex

    def post(url, *, json, **kwargs):
        nonlocal offset
        response = AsyncMock(status=200)
        response.__aenter__.return_value = response
        if url.endswith("/release"):
            assert transport.runtime.exports.release(json["lease"])
        else:
            assert json["offset"] == offset
            if offset:
                assert json["versions"] == [version]
                tensor.fill_(1)
            offer = transport.runtime.exports.offer([tensor], "shm", offset, 8)
            offer.update(ids=["s"], versions=[uuid.uuid4().hex if offset else version])
            response.json.return_value = offer
            offset += 8
        return response

    session.post.side_effect = post
    with pytest.raises(
        transport.RTensorTransportUnavailableError, match="version changed"
    ):
        await transport.fetch(session, "127.0.0.1:4321", ["s"])
    assert offset == 16
    assert not transport.runtime.exports.live


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.0.0.2", "::1"])
def test_loopback_uses_shm_without_network_probe(monkeypatch, host):
    monkeypatch.setattr(transport, "local_ip", Mock(side_effect=AssertionError))
    assert transport._mode(host) == "shm"


@pytest.mark.parametrize("error", [KeyError, ValueError, TypeError, RuntimeError])
@pytest.mark.asyncio
async def test_programming_errors_never_trigger_http_fallback(
    configured, monkeypatch, error
):
    backend = HttpRTensorBackend()
    monkeypatch.setattr(transport, "fetch", AsyncMock(side_effect=error))
    fallback = AsyncMock()
    monkeypatch.setattr(backend, "_fetch_http", fallback)
    with pytest.raises(error):
        await backend._fetch_shard_group(
            None, "test", [(0, TensorShardInfo("x", "test"))]
        )
    fallback.assert_not_awaited()


@pytest.mark.parametrize(
    "path,body",
    [
        ("batch", {"shard_ids": ["x"], "max_response_bytes": True}),
        (
            "rdma/resolve",
            {"shard_ids": ["x"], "mode": "shm", "offset": True, "capacity": 1},
        ),
        (
            "rdma/resolve",
            {"shard_ids": ["x", "x"], "mode": "shm", "offset": 0, "capacity": 1},
        ),
        ("rdma/release", {"lease": 1}),
        ("rdma/release", {"lease": "not-a-lease"}),
    ],
)
def test_invalid_payloads_return_uniform_errors(app, path, body):
    response = app.test_client().post(
        "/data/" + path,
        json=body,
        headers={transport.AUTH_HEADER: transport.job_token()},
    )
    assert response.status_code == 400
    assert response.json["status"] == "error"
    assert response.json["message"]


@linux_only
@pytest.mark.parametrize("mode", ["shm", "rdma"])
def test_saturated_resolve_leaves_release_available(app, monkeypatch, mode):
    monkeypatch.setattr(transport.RegisteredBuffer, "start", _fake_registration)
    rtensor.store("s", torch.ones(1))
    client = app.test_client()
    headers = {transport.AUTH_HEADER: transport.job_token()}
    payload = dict(shard_ids=["s"], mode=mode, offset=0, capacity=4)

    def resolve():
        return client.post("/data/rdma/resolve", json=payload, headers=headers)

    leases = [resolve().json["lease"] for _ in range(2)]
    monkeypatch.setattr(
        transport.runtime.exports.rdma.condition,
        "wait_for",
        Mock(side_effect=AssertionError("blocked WSGI thread")),
    )
    full = resolve()
    assert full.status_code == 503 and "Retry-After" in full.headers
    assert full.json["status"] == "error"
    assert (
        client.post(
            "/data/rdma/release", json={"lease": leases[0]}, headers=headers
        ).status_code
        == 200
    )
    assert resolve().status_code == 200


@linux_only
def test_shutdown_continues_after_single_cleanup_failure(configured, monkeypatch):
    runtime = transport.runtime
    monkeypatch.setattr(transport.RegisteredBuffer, "start", _fake_registration)
    lease = runtime.exports.offer([torch.ones(1)], "rdma", 0, 4)["lease"]
    path = transport._shm_path(
        runtime.exports.offer([torch.ones(1)], "shm", 0, 4)["lease"]
    )
    failed = runtime.exports.live[lease].slot
    with monkeypatch.context() as patch:
        patch.setattr(failed, "close", Mock(side_effect=BufferError))
        other = Mock()
        patch.setattr(runtime.imports.slots[1], "close", other)
        runtime.shutdown()
        other.assert_called_once()
        assert not path.exists()
    failed.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    ["crc_missing", "crc_bool", "crc_negative", "crc_mismatch", "startup", "bad_spec"],
)
async def test_rdma_release_if_read_not_started_or_already_complete(
    configured, monkeypatch, failure
):
    offer = dict(
        mode="rdma",
        ids=["s"],
        lease=uuid.uuid4().hex,
        offset=0,
        length=4,
        specs=[["torch.float32", [1]]],
        endpoint="192.0.2.2:2345",
        address=42,
        crc=0,
    )
    start = Mock(side_effect=OSError) if failure == "startup" else _fake_registration
    if failure == "crc_missing":
        del offer["crc"]
    if failure == "crc_bool":
        offer["crc"] = True
    if failure == "crc_negative":
        offer["crc"] = -1
    if failure == "bad_spec":
        offer["specs"] = [[]]
    monkeypatch.setattr(transport.RegisteredBuffer, "start", start)
    read = Mock()
    monkeypatch.setattr(transport.RegisteredBuffer, "read", read)
    release = AsyncMock(return_value=True)
    monkeypatch.setattr(transport, "_release", release)
    client = transport.WindowClient(None, "url", {}, "192.0.2.2", "rdma", ["s"], ["s"])
    with pytest.raises((OSError, transport.RTensorTransportUnavailableError)):
        await client.receive(offer, 0, None)
    assert read.call_count == int(failure == "crc_mismatch")
    release.assert_awaited_once_with(None, "url", {}, offer["lease"])


@linux_only
@pytest.mark.asyncio
async def test_retry_busy_producer_without_legacy_fallback(configured):
    session = Mock()

    def response(status, body):
        resp = AsyncMock(status=status, headers={"Retry-After": "0"})
        resp.__aenter__.return_value = resp
        resp.json.return_value = body
        return resp

    source = torch.arange(16)
    offer = transport.runtime.exports.offer([source], "shm", 0, source.nbytes)
    offer["ids"] = ["s"]
    session.post.side_effect = [
        response(503, {}),
        response(200, offer),
        response(200, {}),
    ]
    result = await transport.fetch(session, "localhost:1234", ["s"])
    torch.testing.assert_close(result[0], source)
    assert session.post.call_count == 3
    assert transport.runtime.exports.release(offer["lease"])


def test_unknown_transport_fails_fast(configured, monkeypatch):
    monkeypatch.setenv("AREAL_RTENSOR_TRANSPORT", "rmda")
    with pytest.raises(ValueError, match="http or rdma"):
        transport.enabled()


def test_worker_configuration_is_consistent(configured, monkeypatch):
    monkeypatch.setenv("AREAL_RTENSOR_RDMA_DEVICE", "first")
    assert transport.enabled()
    monkeypatch.setenv("AREAL_RTENSOR_RDMA_DEVICE", "second")
    monkeypatch.setenv("AREAL_RTENSOR_TRANSPORT", "http")
    monkeypatch.delenv("AREAL_RTENSOR_RDMA_TOKEN_FILE")
    assert transport.runtime.settings.device == "first"
    assert transport.enabled()
    assert transport.job_token() == configured.read_text()
