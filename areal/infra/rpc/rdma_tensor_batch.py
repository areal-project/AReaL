# SPDX-License-Identifier: Apache-2.0
"""CPU RTensor transport. HTTP exchanges leases for each transfer window.

Set AREAL_RTENSOR_TRANSPORT=rdma on trusted Linux peers. Set
AREAL_RTENSOR_RDMA_TOKEN_FILE to a private file containing the same random
ASCII token on each worker. Control requests carry it over plaintext HTTP.
Remote hosts need Mooncake TransferEngine and accessible RDMA devices. Local
workers need a shared /dev/shm mount. The original HTTP backend remains the
default and handles failed transfers subject to a per-shard wire budget.
"""

from __future__ import annotations

import asyncio
import atexit
import hashlib
import hmac
import json
import math
import mmap
import os
import socket
import subprocess
import sys
import threading
import time
import uuid
import zlib
from collections import Counter, deque
from contextlib import asynccontextmanager, contextmanager
from functools import lru_cache
from pathlib import Path

import aiohttp
import numpy as np
import torch

from areal.utils import logging
from areal.utils.network import format_hostport, gethostip, split_hostport

logger = logging.getLogger("RTensorTransport")
AUTH_HEADER = "X-AReaL-RTensor-Job"
MAX_SHARDS = 32
DTYPES = {
    str(dtype): dtype
    for dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.bfloat16,
        torch.float16,
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    )
}


class Unavailable(Exception):
    """Use the original HTTP backend for this group."""


def enabled() -> bool:
    return os.environ.get("AREAL_RTENSOR_TRANSPORT") == "rdma"


@lru_cache(maxsize=1)
def job_token() -> str:
    value = Path(os.environ["AREAL_RTENSOR_RDMA_TOKEN_FILE"]).read_text().strip()
    if not value or not value.isascii() or not value.isprintable():
        raise Unavailable("invalid job token")
    return value


def authorized(token: str) -> bool:
    try:
        return bool(
            enabled()
            and token
            and token.isascii()
            and hmac.compare_digest(token, job_token())
        )
    except (KeyError, OSError, Unavailable, UnicodeError):
        return False


@lru_cache(maxsize=1)
def local_ip() -> str:
    return gethostip()


def _limit(key: str, default: int, maximum: int) -> int:
    value = int(os.environ.get("AREAL_RTENSOR_" + key, default))
    if not 1 <= value <= maximum:
        raise Unavailable(f"Invalid RTensor {key}")
    return value


def _timeout() -> int:
    return _limit("TIMEOUT_S", 30, 600)


def _capacity() -> int:
    return _limit("BUFFER_MIB", 512, 4096) * 1024**2


def fallback_wire_limit() -> int:
    """Bound one exceptional legacy response, including base64 expansion."""
    return _limit("HTTP_MAX_MIB", 1024, 16384) * 1024**2


def _shm_path(lease: str) -> Path:
    if not isinstance(lease, str) or uuid.UUID(lease).hex != lease:
        raise Unavailable("Invalid SHM lease")
    # Only open this job's private, unguessable tmpfs file, never a peer-supplied path.
    name = hmac.new(job_token().encode(), lease.encode(), hashlib.sha256).hexdigest()
    return Path("/dev/shm") / f"areal-rtensor-{name}"


class RegisteredBuffer:
    """One killable native engine. Quarantine its slot until wait() succeeds."""

    def __init__(self, capacity: int | None = None):
        self.capacity = capacity if capacity is not None else _capacity()
        self.region = None
        self.process = None
        self.channel = None
        self.address = None
        self.endpoint = None

    def _reply(self):
        reply = self.channel.recv(4096)
        if not reply:
            raise Unavailable("RDMA helper exited")
        result = json.loads(reply)
        if isinstance(result, dict):
            raise Unavailable(f"RDMA helper failed: {result.get('error')}")
        return result

    def start(self) -> None:
        if self.process is not None:
            if self.process.poll() is None and self.channel is not None:
                return
            self.close()
        device = os.environ["AREAL_RTENSOR_RDMA_DEVICE"]
        worker = Path(__file__).with_name("_rdma_worker.py")
        ip = local_ip()
        fd = os.memfd_create("rtensor")
        try:
            os.posix_fallocate(fd, 0, self.capacity)
            self.region = mmap.mmap(fd, 0)
            self.channel, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
            self.channel.settimeout(_timeout())
            with child:
                self.process = subprocess.Popen(
                    [
                        sys.executable,
                        str(worker),
                        str(child.fileno()),
                        str(fd),
                        ip,
                        device,
                        str(_timeout()),
                    ],
                    pass_fds=(child.fileno(), fd),
                )
            port, self.address = self._reply()
            self.endpoint = format_hostport(ip, port)
        except BaseException:
            self.close()
            raise
        finally:
            os.close(fd)

    def read(self, endpoint: str, address: int, length: int) -> None:
        self.start()
        try:
            self.channel.sendall(json.dumps([endpoint, address, length]).encode())
            if self._reply() != 0:
                raise Unavailable("RDMA READ failed")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired as exc:
                # Keep the mapping and process attached. start() must retry reap.
                raise Unavailable("RDMA helper still draining") from exc
            self.process = None
        if self.region is not None:
            self.region.close()
            self.region = None


class SlotPool:
    """Bound both posted offers and native registrations per worker role."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.free = [
            RegisteredBuffer(capacity) for _ in range(_limit("BUFFER_COUNT", 2, 8))
        ]
        self.slots = tuple(self.free)
        self.condition = threading.Condition()

    def take(self) -> RegisteredBuffer:
        with self.condition:
            if not self.condition.wait_for(lambda: self.free, timeout=_timeout()):
                raise Unavailable("slot wait timeout")
            return self.free.pop()

    def put(self, slot: RegisteredBuffer) -> None:
        with self.condition:
            self.free.append(slot)
            self.condition.notify()

    @contextmanager
    def borrow(self):
        slot = self.take()
        try:
            yield slot
        finally:
            self.put(slot)


_pool_lock = threading.Lock()
_pools: dict[str, SlotPool] = {}


def _pool(role: str) -> SlotPool:
    with _pool_lock:
        if role not in _pools:
            # Split the original export byte budget equally. Keep the full
            # import capacity for peers offering larger windows.
            _pools[role] = SlotPool(
                _capacity() if role == "import" else _capacity() // 2
            )
        return _pools[role]


def _byte_slice(tensor: torch.Tensor, start: int, end: int) -> memoryview:
    # contiguous() on a large strided view would allocate a second full tensor.
    # Pack such views in bounded logical slices instead.
    if tensor.is_contiguous():
        flat = tensor.detach().reshape(-1)
        # A length-one strided view can be contiguous with stride != 1.
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        array = flat.view(torch.uint8).numpy()
        return memoryview(array)[start:end]
    size = tensor.element_size()
    first, last = start // size, (end + size - 1) // size
    values = torch.take(tensor.detach(), torch.arange(first, last, device="cpu"))
    return memoryview(values.view(torch.uint8).numpy())[
        start % size : start % size + end - start
    ]


def _copy_window(
    region: mmap.mmap,
    tensors: list[torch.Tensor],
    offset: int,
    length: int,
    *,
    to_region: bool,
) -> None:
    cursor = 0
    for tensor in tensors:
        if offset >= tensor.nbytes:
            offset -= tensor.nbytes
            continue
        count = min(tensor.nbytes - offset, length - cursor)
        chunk = count if tensor.is_contiguous() else 1024**2
        for i in range(0, count, chunk):
            n = min(chunk, count - i)
            view = _byte_slice(tensor, offset + i, offset + i + n)
            with memoryview(region)[cursor : cursor + n] as block:
                dst, src = (block, view) if to_region else (view, block)
                # Large Python memoryview assignments hold the GIL while
                # copying. Use native byte arrays without converting dtype.
                if n >= 1024**2:
                    np.copyto(
                        np.frombuffer(dst, np.uint8), np.frombuffer(src, np.uint8)
                    )
                else:
                    dst[:] = src
            cursor += n
        if cursor == length:
            return
        offset = 0
    if cursor != length:
        raise Unavailable("Incomplete tensor window")


class Exports:
    """Keep leases until ACK. An orphan's registration is destroyed before reuse."""

    def __init__(self):
        self.lock = threading.Lock()
        self.live = {}
        self.released = deque(maxlen=1024)

    def offer(
        self, tensors: list[torch.Tensor], mode: str, offset: int, capacity: int
    ) -> dict:
        if mode not in ("shm", "rdma") or sys.byteorder != "little":
            raise Unavailable("Unsupported mode")
        if not all(
            t.device.type == "cpu"
            and t.layout == torch.strided
            and str(t.dtype) in DTYPES
            and not t.is_conj()
            and not t.is_neg()
            for t in tensors
        ):
            raise Unavailable("Unsupported tensor")
        total = sum(t.nbytes for t in tensors)
        if (
            type(offset) is not int
            or offset < 0
            or offset >= max(1, total)
            or type(capacity) is not int
            or capacity < 1
        ):
            raise ValueError("Invalid requested window")
        pool = _pool(f"export_{mode}")
        length = min(total - offset, pool.capacity, capacity)
        lease = uuid.uuid4().hex
        offer = dict(
            lease=lease,
            mode=mode,
            offset=offset,
            length=length,
            specs=[[str(t.dtype), list(t.shape)] for t in tensors],
        )
        slot = pool.take()
        path = None
        try:
            if length and mode == "shm":
                path = _shm_path(lease)
                fd = os.open(path, os.O_EXCL | os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    os.posix_fallocate(fd, 0, length)
                    with mmap.mmap(fd, length) as region:
                        _copy_window(region, tensors, offset, length, to_region=True)
                        offer["crc"] = zlib.crc32(region)
                finally:
                    os.close(fd)
            elif length:
                slot.start()
                _copy_window(slot.region, tensors, offset, length, to_region=True)
                offer.update(
                    endpoint=slot.endpoint,
                    address=slot.address,
                    crc=zlib.crc32(memoryview(slot.region)[:length]),
                )
            timer = threading.Timer(
                _timeout() * 3, self.release, args=(lease,), kwargs={"expired": True}
            )
            timer.daemon = True
            with self.lock:
                self.live[lease] = (slot, path, timer, mode)
                timer.start()
            return offer
        except BaseException:
            with self.lock:
                self.live.pop(lease, None)
            pool.put(slot)
            if path is not None:
                path.unlink(missing_ok=True)
            raise

    def release(self, lease: str, *, expired: bool = False) -> bool:
        if not isinstance(lease, str) or not lease:
            return False
        with self.lock:
            record = self.live.pop(lease, None)
            if record is None:
                return lease in self.released
            if not expired:
                self.released.append(lease)
        slot, path, timer, mode = record
        timer.cancel()
        try:
            if path is not None:
                path.unlink(missing_ok=True)
            if expired:
                logger.warning("RTENSOR_LEASE_EXPIRED mode=%s", mode)
                if mode == "rdma":
                    slot.close()
        finally:
            _pool(f"export_{mode}").put(slot)
        return True


exports = Exports()


@atexit.register
def _shutdown() -> None:
    for lease in list(exports.live):
        exports.release(lease, expired=True)
    for pool in _pools.values():
        for slot in pool.slots:
            slot.close()


_stats = Counter()
_stats_lock = threading.Lock()


def stats() -> dict[str, int]:
    with _stats_lock:
        return dict(_stats)


def record(mode: str, nbytes: int, *, reason: str = "") -> None:
    with _stats_lock:
        _stats[mode + "_bytes"] += nbytes
        _stats[mode + "_count"] += 1
        if reason:
            _stats["fallback_" + reason] += 1


def _validate_identity(offer: dict, mode: str, ids: list[str], offset: int) -> None:
    if (
        not isinstance(offer, dict)
        or offer.get("mode") != mode
        or offer.get("ids") != ids
        or offer.get("offset") != offset
        or not isinstance(offer.get("lease"), str)
        or uuid.UUID(offer["lease"]).hex != offer["lease"]
    ):
        raise Unavailable("Invalid descriptor identity")


def _validate_metadata(
    offer: dict, peer: str, mode: str, ids: list[str], offset: int
) -> list:
    specs = offer.get("specs")
    if not isinstance(specs, list) or len(specs) != len(ids):
        raise Unavailable("Invalid descriptor count")
    total = 0
    shapes = []
    for name, shape in specs:
        dtype = DTYPES.get(name)
        if (
            dtype is None
            or not isinstance(shape, list)
            or len(shape) > 64
            or any(type(dim) is not int or not 0 <= dim < 2**63 for dim in shape)
        ):
            raise Unavailable("Invalid tensor metadata")
        total += math.prod(shape) * dtype.itemsize
        shapes.append((dtype, shape))
    length = offer.get("length")
    if total > _limit("MAX_BATCH_MIB", 16384, 1048576) * 1024**2:
        raise MemoryError("RTensor batch exceeds configured limit")
    if (
        type(length) is not int
        or length < 0
        or length > _capacity()
        or offset + length > total
        or (length == 0 and total != 0)
    ):
        raise Unavailable("Invalid tensor byte budget")
    if length and mode == "rdma":
        endpoint, address = offer.get("endpoint"), offer.get("address")
        if (
            not isinstance(endpoint, str)
            or type(address) is not int
            or not 0 < address < 2**64 - length
        ):
            raise Unavailable("Invalid registration")
        host, port = split_hostport(endpoint)
        if host != peer or not 0 < port < 65536:
            raise Unavailable("Wrong RDMA peer")
    return shapes


def _consume(offer: dict, tensors: list[torch.Tensor]) -> tuple[float, float, float]:
    length = offer["length"]
    if not length:
        return 0.0, 0.0, 0.0

    def copy(region):
        start = time.monotonic()
        if zlib.crc32(memoryview(region)[:length]) != offer["crc"]:
            raise Unavailable("Window checksum mismatch")
        checked = time.monotonic()
        _copy_window(region, tensors, offer["offset"], length, to_region=False)
        return checked - start, time.monotonic() - checked

    if offer["mode"] == "shm":
        fd = os.open(_shm_path(offer["lease"]), os.O_RDONLY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_size != length or info.st_uid != os.geteuid():
                raise Unavailable("Invalid SHM object")
            with mmap.mmap(fd, length, access=mmap.ACCESS_READ) as region:
                return 0.0, *copy(region)
        finally:
            os.close(fd)
    with _pool("import").borrow() as slot:
        start = time.monotonic()
        slot.read(offer["endpoint"], offer["address"], length)
        return time.monotonic() - start, *copy(slot.region)


async def _release(session, url, headers, lease) -> bool:
    for attempt in range(3):
        try:
            async with session.post(
                url + "/release",
                json={"lease": lease},
                headers=headers,
                timeout=min(3, _timeout()),
                allow_redirects=False,
            ) as response:
                if response.status == 200:
                    return True
        except (aiohttp.ClientError, TimeoutError, OSError):
            pass
        if attempt < 2:
            await asyncio.sleep(0.05 * (attempt + 1))
    logger.warning("RTENSOR_ACK_LOST peer=%s", url)
    record("ack_lost", 0)
    return False


async def fetch(
    session: aiohttp.ClientSession, node_addr: str, ids: list[str]
) -> list[torch.Tensor]:
    peer, _ = split_hostport(node_addr)
    mode = "shm" if peer == local_ip() else "rdma"
    async with inflight_limit(mode):
        return await _fetch_admitted(session, node_addr, ids, peer, mode)


async def _fetch_admitted(
    session: aiohttp.ClientSession, node_addr: str, ids: list[str], peer: str, mode: str
) -> list[torch.Tensor]:
    if sys.byteorder != "little":
        raise Unavailable("Unsupported host byte order")
    headers = {AUTH_HEADER: job_token()}
    url = f"http://{node_addr}/data/rdma"
    unique = list(dict.fromkeys(ids))
    offset = 0
    tensors = None
    versions = None
    rounds = 0
    resolve_s = read_s = crc_s = copy_s = ack_s = 0.0
    started = time.monotonic()
    while True:
        resolved = time.monotonic()
        payload = dict(shard_ids=unique, mode=mode, offset=offset, capacity=_capacity())
        if versions is not None:
            payload["versions"] = versions
        async with session.post(
            url + "/resolve",
            json=payload,
            headers=headers,
            timeout=_timeout() * 2 + 1,
            allow_redirects=False,
        ) as response:
            if response.status != 200:
                raise Unavailable(f"resolve_{response.status}")
            offer = await response.json()
        resolve_s += time.monotonic() - resolved
        _validate_identity(offer, mode, unique, offset)
        try:
            shapes = _validate_metadata(offer, peer, mode, unique, offset)
            if tensors is None:
                versions = offer.get("versions")
                sizes = {
                    sid: math.prod(shape) * dtype.itemsize
                    for sid, (dtype, shape) in zip(unique, shapes, strict=True)
                }
                if offer["length"] < sum(sizes.values()) and (
                    not isinstance(versions, list)
                    or len(versions) != len(unique)
                    or not all(isinstance(v, str) and v for v in versions)
                ):
                    raise Unavailable("Unversioned multi-window transfer")
                if (
                    sum(sizes[sid] for sid in ids)
                    > _limit("MAX_BATCH_MIB", 16384, 1048576) * 1024**2
                ):
                    raise MemoryError(
                        "RTensor output exceeds the configured group budget"
                    )
                tensors = [
                    torch.empty(shape, dtype=dtype, device="cpu")
                    for dtype, shape in shapes
                ]
                total = sum(t.nbytes for t in tensors)
            elif versions != offer.get("versions"):
                raise Unavailable("Shard version changed during transfer")
            elif shapes != [(t.dtype, list(t.shape)) for t in tensors]:
                raise Unavailable("Metadata changed during transfer")
        except Exception:
            # This request owns the lease and no READ was issued.
            await _release(session, url, headers, offer["lease"])
            raise
        try:
            native, checksum, copied = await asyncio.to_thread(_consume, offer, tensors)
        except Exception:
            # SHM access has returned. A failed native READ may still be in
            # flight, so leave it (and cancelled reads) to expiry/quarantine.
            if mode == "shm":
                await _release(session, url, headers, offer["lease"])
            raise
        read_s += native
        crc_s += checksum
        copy_s += copied
        ack_started = time.monotonic()
        if await _release(session, url, headers, offer["lease"]):
            record("ack", 0)
        ack_s += time.monotonic() - ack_started
        rounds += 1
        offset += offer["length"]
        record(mode, offer["length"])
        if offset == total:
            break
    logger.info(
        "RTENSOR_TRANSFER mode=%s peer=%s bytes=%d rounds=%d elapsed_s=%.4f "
        "resolve_s=%.4f read_s=%.4f crc_s=%.4f copy_s=%.4f ack_s=%.4f",
        mode,
        node_addr,
        total,
        rounds,
        time.monotonic() - started,
        resolve_s,
        read_s,
        crc_s,
        copy_s,
        ack_s,
    )
    # Alias-aware localize() deduplicates before calling the backend. For
    # ordinary fetches each repeated occurrence still owns independent storage.
    result = []
    received = dict(zip(unique, tensors, strict=True))
    used = set()
    for sid in ids:
        value = received[sid]
        result.append(value.clone() if sid in used else value)
        used.add(sid)
    return result


# Bound producer requests separately from native slots. Resolve and ACK
# can overlap reads from other peers. The import pool still limits pinned
# memory. SHM and legacy fallback each have a separate admission budget.
_admission = {
    "rdma": threading.BoundedSemaphore(6),
    "shm": threading.BoundedSemaphore(2),
    "http": threading.BoundedSemaphore(2),
}


@asynccontextmanager
async def inflight_limit(mode: str):
    limit = _admission[mode]
    while not limit.acquire(blocking=False):
        await asyncio.sleep(0.01)
    try:
        yield
    finally:
        limit.release()
