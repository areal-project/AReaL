# SPDX-License-Identifier: Apache-2.0
"""CPU RTensor transport. HTTP exchanges leases for each transfer window.

Set AREAL_RTENSOR_TRANSPORT=rdma on trusted Linux peers. Set
AREAL_RTENSOR_RDMA_TOKEN_FILE to a private file containing the same random
ASCII token on each worker. Control requests carry it over plaintext HTTP.
Remote hosts need Mooncake TransferEngine and accessible RDMA devices. Local
workers need a shared /dev/shm mount. HTTP remains the default. In RDMA mode
only local SHM transfers may fall back to bounded HTTP.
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
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import Future
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from ipaddress import ip_address
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict, cast

import aiohttp
import numpy as np
import torch

from areal.utils import logging
from areal.utils.network import format_hostport, gethostip, split_hostport

logger = logging.getLogger("RTensorTransport")
AUTH_HEADER = "X-AReaL-RTensor-Job"
MAX_SHARDS = 32
MAX_WINDOW_READERS = 32  # Bound the number of independent ACK timers per slot.
MAX_BATCH_BYTES = 16384 * 1024**2
HTTP_MAX_BYTES = 1024 * 1024**2
BUFFER_BYTES = 512 * 1024**2
BUFFER_COUNT = 2
TIMEOUT_S = 30

Mode = Literal["shm", "rdma"]


class WindowOffer(TypedDict, total=False):
    ids: list[str]
    versions: list[str]
    mode: Mode
    lease: str
    offset: int
    length: int
    specs: list[list[str | list[int]]]
    crc: int
    address: int
    endpoint: str


class ReadTimings(NamedTuple):
    native: float
    checksum: float
    copied: float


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


class RTensorTransportUnavailableError(Exception):
    """The requested transfer window is unavailable or invalid."""


class SharedMemoryTransferError(RTensorTransportUnavailableError):
    """Only confirmed same-host transfers can fall back to HTTP."""


class ExportBusy(RTensorTransportUnavailableError):
    """Producer admission failed. No lease was issued."""


class ReadUncertain(Exception):
    """A native read may still be accessing the producer."""


def transfer_error_reason(exc: Exception) -> str:
    """Avoid exposing paths or request details from OS and HTTP exceptions."""
    return (
        str(exc)
        if isinstance(exc, RTensorTransportUnavailableError)
        else type(exc).__name__
    )


@dataclass(frozen=True)
class WorkerSettings:
    """Read once per worker, after its job environment has been installed."""

    mode: Literal["http", "rdma"]
    device: str | None
    token_file: str | None

    def require_device(self) -> str:
        if not self.device or not self.device.strip():
            raise RTensorTransportUnavailableError(
                "Cross-host RTensor RDMA requires AREAL_RTENSOR_RDMA_DEVICE"
            )
        return self.device


def enabled() -> bool:
    return runtime.settings.mode == "rdma"


def job_token() -> str:
    return runtime.token


def _token(path: str | None) -> str:
    if not path:
        raise RTensorTransportUnavailableError("Missing RTensor job token file")
    try:
        value = Path(path).read_text().strip()
    except (OSError, UnicodeError) as exc:
        raise RTensorTransportUnavailableError("Cannot read RTensor job token") from exc
    if not value or not value.isascii() or not value.isprintable():
        raise RTensorTransportUnavailableError("invalid job token")
    return value


def authorized(token: str) -> bool:
    try:
        return bool(
            enabled()
            and token
            and token.isascii()
            and hmac.compare_digest(token, job_token())
        )
    except RTensorTransportUnavailableError:
        return False


@lru_cache(maxsize=1)
def local_ip() -> str:
    try:
        return gethostip()
    except RuntimeError as exc:
        raise RTensorTransportUnavailableError("Cannot determine local IP") from exc


def _valid_lease(lease: object) -> bool:
    return (
        isinstance(lease, str)
        and len(lease) == 32
        and all(c in "0123456789abcdef" for c in lease)
    )


def _shm_path(lease: str) -> Path:
    if not _valid_lease(lease):
        raise RTensorTransportUnavailableError("Invalid SHM lease")
    # Only open this job's private, unguessable tmpfs file, never a peer-supplied path.
    name = hmac.new(job_token().encode(), lease.encode(), hashlib.sha256).hexdigest()
    return Path("/dev/shm") / f"areal-rtensor-{name}"


class RegisteredBuffer:
    """One killable native engine. Quarantine its slot until wait() succeeds."""

    def __init__(self, capacity: int = BUFFER_BYTES) -> None:
        self.capacity = capacity
        self.region = None
        self.process = None
        self.channel = None
        self.address = None
        self.endpoint = None

    def _reply(self) -> list[int] | int:
        reply = self.channel.recv(4096)
        if not reply:
            raise RTensorTransportUnavailableError("RDMA helper exited")
        try:
            result = json.loads(reply)
        except ValueError as exc:
            raise RTensorTransportUnavailableError(
                "Invalid RDMA helper response"
            ) from exc
        if isinstance(result, dict):
            raise RTensorTransportUnavailableError(
                f"RDMA helper failed: {result.get('error')}"
            )
        if type(result) is not int and not (
            isinstance(result, list)
            and len(result) == 2
            and all(type(i) is int for i in result)
        ):
            raise RTensorTransportUnavailableError("Invalid RDMA helper reply")
        return result

    def start(self) -> None:
        if self.process is not None:
            if self.process.poll() is None and self.channel is not None:
                return
            self.close()
        device = runtime.settings.require_device()
        worker = Path(__file__).with_name("_rdma_worker.py")
        ip = local_ip()
        fd = os.memfd_create("rtensor")
        try:
            os.posix_fallocate(fd, 0, self.capacity)
            self.region = mmap.mmap(fd, 0)
            self.channel, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
            self.channel.settimeout(TIMEOUT_S)
            with child:
                self.process = subprocess.Popen(
                    [
                        sys.executable,
                        str(worker),
                        str(child.fileno()),
                        str(fd),
                        ip,
                        device,
                        str(TIMEOUT_S),
                    ],
                    pass_fds=(child.fileno(), fd),
                )
            reply = self._reply()
            if not isinstance(reply, list):
                raise RTensorTransportUnavailableError("Invalid RDMA registration")
            port, self.address = reply
            self.endpoint = format_hostport(ip, port)
        except BaseException:
            self.close()
            raise
        finally:
            os.close(fd)

    def read(self, endpoint: str, address: int, length: int) -> None:
        try:
            self.channel.sendall(json.dumps([endpoint, address, length]).encode())
            if self._reply() != 0:
                raise RTensorTransportUnavailableError("RDMA READ failed")
        except BaseException:
            self.close()
            raise

    def close(self, *, graceful: bool = False) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None
        if self.process is not None:
            # On shutdown, EOF lets the helper unregister its memory before exit.
            # Failed reads and expired leases still need immediate termination.
            if graceful:
                with suppress(subprocess.TimeoutExpired):
                    self.process.wait(timeout=TIMEOUT_S)
            if self.process.poll() is None:
                self.process.kill()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired as exc:
                # Keep the mapping and process attached. start() must retry reap.
                raise RTensorTransportUnavailableError(
                    "RDMA helper still draining"
                ) from exc
            self.process = None
        if self.region is not None:
            self.region.close()
            self.region = None


class SlotPool:
    """Bound both posted offers and native registrations per worker role."""

    def __init__(self, capacity: int, count: int) -> None:
        self.capacity = capacity
        self.free = [RegisteredBuffer(capacity) for _ in range(count)]
        self.slots = tuple(self.free)
        self.condition = threading.Condition()

    def take(self, *, wait: bool = True) -> RegisteredBuffer:
        with self.condition:
            if not wait and not self.free:
                raise ExportBusy("RDMA export busy")
            if wait and not self.condition.wait_for(
                lambda: self.free, timeout=TIMEOUT_S
            ):
                raise RTensorTransportUnavailableError("slot wait timeout")
            return self.free.pop()

    def put(self, slot: RegisteredBuffer) -> None:
        with self.condition:
            self.free.append(slot)
            self.condition.notify()

    @contextmanager
    def borrow(self) -> Iterator[RegisteredBuffer]:
        slot = self.take()
        try:
            yield slot
        finally:
            self.put(slot)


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
        raise RTensorTransportUnavailableError("Incomplete tensor window")


@dataclass
class _SharedWindow:
    key: tuple[tuple[str, ...], int, int]
    readers: int = 1
    expired: bool = False
    crc: Future[int] = field(default_factory=Future)


class ExportLease(NamedTuple):
    slot: RegisteredBuffer | None
    path: Path | None
    timer: threading.Timer
    mode: Mode


class RTensorExportManager:
    """Keep leases until ACK. An orphan's registration is destroyed before reuse."""

    def __init__(self, capacity: int, count: int) -> None:
        self.lock = threading.Lock()
        self.live: dict[str, ExportLease] = {}
        self.released: deque[str] = deque(maxlen=1024)
        self._shared: dict[RegisteredBuffer, _SharedWindow] = {}
        # Never wait for a free slot. ACKs share the executor with resolve.
        self.rdma = SlotPool(capacity // 2, count)
        self.shm = threading.BoundedSemaphore(count)

    def _reserve(
        self, mode: Mode, versions: tuple[str, ...] | None, offset: int, length: int
    ) -> tuple[RegisteredBuffer | None, _SharedWindow | None, bool]:
        if mode == "shm":
            if not self.shm.acquire(blocking=False):
                raise ExportBusy("SHM export busy")
            return None, None, False
        if not versions or not length:
            return self.rdma.take(wait=False), None, True

        # Ordered generations come from fetch_versioned, never from the client.
        key = (versions, offset, length)
        with self.lock:
            for slot, window in self._shared.items():
                if window.key == key and not window.expired:
                    if window.readers >= MAX_WINDOW_READERS:
                        raise ExportBusy("RDMA window busy")
                    window.readers += 1
                    return slot, window, False
            slot = self.rdma.take(wait=False)
            window = self._shared[slot] = _SharedWindow(key)
            return slot, window, True

    def _return(self, slot: RegisteredBuffer | None, *, expired: bool = False) -> None:
        if slot is None:
            self.shm.release()
            return
        with self.lock:
            window = self._shared.get(slot)
            if window is not None:
                window.readers -= 1
                if window.readers:
                    return
                del self._shared[slot]
                expired = window.expired
        try:
            # An uncertain read poisons the registration, but other readers
            # must finish before the helper can be destroyed.
            if expired:
                slot.close()
        finally:
            self.rdma.put(slot)

    def offer(
        self,
        tensors: list[torch.Tensor],
        mode: Mode,
        offset: int,
        capacity: int,
        *,
        versions: tuple[str, ...] | None = None,
    ) -> WindowOffer:
        if mode not in ("shm", "rdma") or sys.byteorder != "little":
            raise RTensorTransportUnavailableError("Unsupported mode")
        if not all(
            t.device.type == "cpu"
            and t.layout == torch.strided
            and str(t.dtype) in DTYPES
            and not t.is_conj()
            and not t.is_neg()
            for t in tensors
        ):
            raise RTensorTransportUnavailableError("Unsupported tensor")
        total = sum(t.nbytes for t in tensors)
        if (
            type(offset) is not int
            or offset < 0
            or offset >= max(1, total)
            or type(capacity) is not int
            or capacity < 1
        ):
            raise ValueError("Invalid requested window")
        length = min(total - offset, self.rdma.capacity, capacity)
        lease = uuid.uuid4().hex
        offer = WindowOffer(
            lease=lease,
            mode=mode,
            offset=offset,
            length=length,
            specs=[[str(t.dtype), list(t.shape)] for t in tensors],
        )
        slot, window, writer = self._reserve(mode, versions, offset, length)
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
                assert slot is not None
                # Only the writer stages bytes. Followers wait for the copy,
                # never for another reader's ACK or while holding the pool lock.
                if writer:
                    slot.start()
                    _copy_window(slot.region, tensors, offset, length, to_region=True)
                    crc = zlib.crc32(memoryview(slot.region)[:length])
                    if window is not None:
                        window.crc.set_result(crc)
                else:
                    assert window is not None
                    crc = window.crc.result(timeout=TIMEOUT_S)
                offer.update(endpoint=slot.endpoint, address=slot.address, crc=crc)
            timer = threading.Timer(
                TIMEOUT_S * 3, self.release, args=(lease,), kwargs={"expired": True}
            )
            timer.daemon = True
            with self.lock:
                self.live[lease] = ExportLease(slot, path, timer, mode)
                timer.start()
            return offer
        except BaseException as exc:
            if writer and window is not None and not window.crc.done():
                window.crc.set_exception(exc)
            with self.lock:
                self.live.pop(lease, None)
            self._return(slot)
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
            elif record.slot is not None and record.slot in self._shared:
                self._shared[record.slot].expired = True
        slot, path, timer, mode = record
        timer.cancel()
        try:
            if path is not None:
                path.unlink(missing_ok=True)
            if expired:
                logger.warning("RTENSOR_LEASE_EXPIRED mode=%s", mode)
        finally:
            self._return(slot, expired=expired)
        return True


class RTensorTransport:
    """Process-local native resources, admission limits and transfer counters."""

    def __init__(self, capacity: int = BUFFER_BYTES, count: int = BUFFER_COUNT) -> None:
        self.exports = RTensorExportManager(capacity, count)
        self.imports = SlotPool(capacity, count)
        self.admission = {
            name: threading.BoundedSemaphore(limit)
            for name, limit in (("rdma", 6), ("shm", 2), ("http", 2))
        }
        self._stats: Counter[str] = Counter()
        self._stats_lock = threading.Lock()

    @cached_property
    def settings(self) -> WorkerSettings:
        mode = os.environ.get("AREAL_RTENSOR_TRANSPORT", "http")
        if mode not in ("http", "rdma"):
            raise ValueError("AREAL_RTENSOR_TRANSPORT must be http or rdma")
        return WorkerSettings(
            mode,
            os.environ.get("AREAL_RTENSOR_RDMA_DEVICE"),
            os.environ.get("AREAL_RTENSOR_RDMA_TOKEN_FILE"),
        )

    @cached_property
    def token(self) -> str:
        return _token(self.settings.token_file)

    def shutdown(self) -> None:
        with self.exports.lock:
            leases = list(self.exports.live)
        for lease in leases:
            try:
                self.exports.release(lease, expired=True)
            except Exception:
                logger.exception("Failed to reclaim RTensor export")
        for slot in (*self.imports.slots, *self.exports.rdma.slots):
            try:
                slot.close(graceful=True)
            except Exception:
                logger.exception("Failed to close RTensor buffer")

    def stats(self) -> dict[str, int]:
        with self._stats_lock:
            return dict(self._stats)

    def record(self, mode: str, nbytes: int, *, reason: str = "") -> None:
        with self._stats_lock:
            self._stats[mode + "_bytes"] += nbytes
            self._stats[mode + "_count"] += 1
            if reason:
                self._stats["fallback_" + reason] += 1

    @asynccontextmanager
    async def inflight_limit(self, mode: str) -> AsyncIterator[None]:
        limit = self.admission[mode]
        while not limit.acquire(blocking=False):
            await asyncio.sleep(0.01)
        try:
            yield
        finally:
            limit.release()


runtime = RTensorTransport()
atexit.register(runtime.shutdown)


def _host_port(address: str) -> tuple[str, int]:
    try:
        return split_hostport(address)
    except ValueError as exc:
        raise RTensorTransportUnavailableError("Invalid peer address") from exc


def _mode(peer: str) -> Mode:
    if peer.lower() == "localhost":
        return "shm"
    try:
        if ip_address(peer).is_loopback:
            return "shm"
    except ValueError:
        pass
    return "shm" if peer == local_ip() else "rdma"


def _validate_identity(
    offer: WindowOffer, mode: str, ids: list[str], offset: int
) -> None:
    if (
        not isinstance(offer, dict)
        or offer.get("mode") != mode
        or offer.get("ids") != ids
        or offer.get("offset") != offset
        or type(offer.get("offset")) is not int
        or not _valid_lease(offer.get("lease"))
    ):
        raise RTensorTransportUnavailableError("Invalid descriptor identity")


def _validate_metadata(
    offer: WindowOffer, peer: str, mode: str, ids: list[str], offset: int
) -> list[tuple[torch.dtype, list[int]]]:
    specs = offer.get("specs")
    if not isinstance(specs, list) or len(specs) != len(ids):
        raise RTensorTransportUnavailableError("Invalid descriptor count")
    total = 0
    shapes = []
    for spec in specs:
        if not isinstance(spec, list) or len(spec) != 2 or not isinstance(spec[0], str):
            raise RTensorTransportUnavailableError("Invalid tensor descriptor")
        name, shape = spec
        dtype = DTYPES.get(name)
        if (
            dtype is None
            or not isinstance(shape, list)
            or len(shape) > 64
            or any(type(dim) is not int or not 0 <= dim < 2**63 for dim in shape)
        ):
            raise RTensorTransportUnavailableError("Invalid tensor metadata")
        total += math.prod(shape) * dtype.itemsize
        shapes.append((dtype, shape))
    length = offer.get("length")
    if total > MAX_BATCH_BYTES:
        raise MemoryError("RTensor batch exceeds configured limit")
    if (
        type(length) is not int
        or length < 0
        or length > runtime.imports.capacity
        or offset + length > total
        or (length == 0 and total != 0)
    ):
        raise RTensorTransportUnavailableError("Invalid tensor byte budget")
    if length and (type(offer.get("crc")) is not int or not 0 <= offer["crc"] < 2**32):
        raise RTensorTransportUnavailableError("Invalid window CRC")
    if length and mode == "rdma":
        endpoint, address = offer.get("endpoint"), offer.get("address")
        if (
            not isinstance(endpoint, str)
            or type(address) is not int
            or not 0 < address < 2**64 - length
        ):
            raise RTensorTransportUnavailableError("Invalid registration")
        host, port = _host_port(endpoint)
        if host != peer or not 0 < port < 65536:
            raise RTensorTransportUnavailableError("Wrong RDMA peer")
    return shapes


def _consume(offer: WindowOffer, tensors: list[torch.Tensor]) -> ReadTimings:
    length = offer["length"]
    if not length:
        return ReadTimings(0.0, 0.0, 0.0)

    def copy(region: mmap.mmap) -> tuple[float, float]:
        start = time.monotonic()
        if zlib.crc32(memoryview(region)[:length]) != offer["crc"]:
            raise RTensorTransportUnavailableError("Window checksum mismatch")
        checked = time.monotonic()
        _copy_window(region, tensors, offer["offset"], length, to_region=False)
        return checked - start, time.monotonic() - checked

    if offer["mode"] == "shm":
        fd = os.open(_shm_path(offer["lease"]), os.O_RDONLY | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if info.st_size != length or info.st_uid != os.geteuid():
                raise RTensorTransportUnavailableError("Invalid SHM object")
            with mmap.mmap(fd, length, access=mmap.ACCESS_READ) as region:
                return ReadTimings(0.0, *copy(region))
        finally:
            os.close(fd)
    with runtime.imports.borrow() as slot:
        start = time.monotonic()
        slot.start()
        try:
            slot.read(offer["endpoint"], offer["address"], length)
        except Exception as exc:
            # Completion cannot be inferred from a broken helper connection.
            raise ReadUncertain("RDMA read completion unknown") from exc
        return ReadTimings(time.monotonic() - start, *copy(slot.region))


async def _release(
    session: aiohttp.ClientSession, url: str, headers: dict[str, str], lease: str
) -> bool:
    for attempt in range(3):
        try:
            async with session.post(
                url + "/release",
                json={"lease": lease},
                headers=headers,
                timeout=min(3, TIMEOUT_S),
                allow_redirects=False,
            ) as response:
                if response.status == 200:
                    return True
        except (aiohttp.ClientError, TimeoutError, OSError):
            pass
        if attempt < 2:
            await asyncio.sleep(0.05 * (attempt + 1))
    logger.warning("RTENSOR_ACK_LOST peer=%s", url)
    runtime.record("ack_lost", 0)
    return False


async def fetch(
    session: aiohttp.ClientSession, node_addr: str, ids: list[str]
) -> list[torch.Tensor]:
    peer, _ = _host_port(node_addr)
    mode = _mode(peer)
    try:
        if mode == "rdma":
            runtime.settings.require_device()
        async with runtime.inflight_limit(mode):
            return await _fetch_admitted(session, node_addr, ids, peer, mode)
    except (OSError, aiohttp.ClientError, RTensorTransportUnavailableError) as exc:
        reason = transfer_error_reason(exc)
        if mode == "shm":
            raise SharedMemoryTransferError(reason) from exc
        raise RuntimeError(
            f"RTensor RDMA transfer from {node_addr} failed ({reason}). "
            "Check Mooncake, AREAL_RTENSOR_RDMA_DEVICE and device access on both peers."
        ) from exc


@dataclass
class Batch:
    versions: list[str] | None
    tensors: list[torch.Tensor]
    total: int

    @classmethod
    def allocate(
        cls,
        ids: list[str],
        unique: list[str],
        shapes: list[tuple[torch.dtype, list[int]]],
        offer: WindowOffer,
    ) -> Batch:
        sizes = {
            sid: math.prod(shape) * dtype.itemsize
            for sid, (dtype, shape) in zip(unique, shapes, strict=True)
        }
        total = sum(sizes.values())
        versions = offer.get("versions")
        if offer["length"] < total and (
            not isinstance(versions, list)
            or len(versions) != len(unique)
            or not all(isinstance(v, str) and v for v in versions)
        ):
            raise RTensorTransportUnavailableError("Unversioned multi-window transfer")
        if sum(sizes[sid] for sid in ids) > MAX_BATCH_BYTES:
            raise MemoryError("RTensor output exceeds the configured group budget")
        tensors = [
            torch.empty(shape, dtype=dtype, device="cpu") for dtype, shape in shapes
        ]
        return cls(versions, tensors, total)

    def validate(
        self, offer: WindowOffer, shapes: list[tuple[torch.dtype, list[int]]]
    ) -> None:
        if self.versions != offer.get("versions"):
            raise RTensorTransportUnavailableError(
                "Shard version changed during transfer"
            )
        if shapes != [(t.dtype, list(t.shape)) for t in self.tensors]:
            raise RTensorTransportUnavailableError("Metadata changed during transfer")

    def restore(self, ids: list[str], unique: list[str]) -> list[torch.Tensor]:
        # Ordinary fetches must preserve independent storage for duplicate IDs.
        received = dict(zip(unique, self.tensors, strict=True))
        used = set()
        result = []
        for sid in ids:
            value = received[sid]
            result.append(value.clone() if sid in used else value)
            used.add(sid)
        return result


@dataclass
class WindowClient:
    session: aiohttp.ClientSession
    url: str
    headers: dict[str, str]
    peer: str
    mode: Mode
    ids: list[str]
    unique: list[str]

    async def resolve(self, offset: int, batch: Batch | None) -> WindowOffer:
        payload: dict[str, object] = dict(
            shard_ids=self.unique,
            mode=self.mode,
            offset=offset,
            capacity=runtime.imports.capacity,
        )
        if batch is not None:
            payload["versions"] = batch.versions
        # Back off on the client so a busy producer can still serve ACKs.
        deadline = time.monotonic() + TIMEOUT_S
        delay = 0.01
        while True:
            async with self.session.post(
                self.url + "/resolve",
                json=payload,
                headers=self.headers,
                timeout=TIMEOUT_S * 2 + 1,
                allow_redirects=False,
            ) as response:
                if response.status == 200:
                    try:
                        offer = cast(WindowOffer, await response.json())
                    except ValueError as exc:
                        raise RTensorTransportUnavailableError(
                            "Invalid resolve response"
                        ) from exc
                    _validate_identity(offer, self.mode, self.unique, offset)
                    return offer
                if (
                    response.status != 503
                    or "Retry-After" not in response.headers
                    or time.monotonic() >= deadline
                ):
                    raise RTensorTransportUnavailableError(f"resolve_{response.status}")
            await asyncio.sleep(delay)
            delay = min(0.25, delay * 2)

    async def receive(
        self, offer: WindowOffer, offset: int, batch: Batch | None
    ) -> tuple[Batch, ReadTimings]:
        try:
            shapes = _validate_metadata(
                offer, self.peer, self.mode, self.unique, offset
            )
            if batch is None:
                batch = Batch.allocate(self.ids, self.unique, shapes, offer)
            else:
                batch.validate(offer, shapes)
            timings = await asyncio.to_thread(_consume, offer, batch.tensors)
        except ReadUncertain as exc:
            # Quarantine the remote window even for unexpected helper bugs.
            cause = exc.__cause__
            if cause is not None:
                raise cause from None
            raise
        except Exception:
            # Validation, registration or copy failed with no outstanding READ.
            # Cancellation escapes too: to_thread may still be using the lease.
            await _release(self.session, self.url, self.headers, offer["lease"])
            raise
        return batch, timings


async def _fetch_admitted(
    session: aiohttp.ClientSession,
    node_addr: str,
    ids: list[str],
    peer: str,
    mode: Mode,
) -> list[torch.Tensor]:
    if sys.byteorder != "little":
        raise RTensorTransportUnavailableError("Unsupported host byte order")
    client = WindowClient(
        session,
        f"http://{node_addr}/data/rdma",
        {AUTH_HEADER: job_token()},
        peer,
        mode,
        ids,
        list(dict.fromkeys(ids)),
    )
    offset = rounds = 0
    batch = None
    resolve_s = read_s = crc_s = copy_s = ack_s = 0.0
    started = time.monotonic()
    while True:
        resolved = time.monotonic()
        offer = await client.resolve(offset, batch)
        resolve_s += time.monotonic() - resolved
        batch, timings = await client.receive(offer, offset, batch)
        read_s += timings.native
        crc_s += timings.checksum
        copy_s += timings.copied
        ack_started = time.monotonic()
        if await _release(session, client.url, client.headers, offer["lease"]):
            runtime.record("ack", 0)
        ack_s += time.monotonic() - ack_started
        rounds += 1
        offset += offer["length"]
        runtime.record(mode, offer["length"])
        if offset == batch.total:
            break
    logger.info(
        "RTENSOR_TRANSFER mode=%s peer=%s bytes=%d rounds=%d elapsed_s=%.4f "
        "resolve_s=%.4f read_s=%.4f crc_s=%.4f copy_s=%.4f ack_s=%.4f",
        mode,
        node_addr,
        batch.total,
        rounds,
        time.monotonic() - started,
        resolve_s,
        read_s,
        crc_s,
        copy_s,
        ack_s,
    )
    return batch.restore(ids, client.unique)
