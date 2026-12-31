# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the Daytona v2 API (``AsyncDaytona().v2``)."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import uuid
from collections.abc import Coroutine, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from areal.utils import logging

if TYPE_CHECKING:
    from daytona.v2 import (
        AsyncSandbox,
        ImageBuilder,
        InterpreterError,
        InterpreterResult,
        Resources,
    )

logger = logging.getLogger("DaytonaSandbox")

# Exit code reported for runs that exceed their timeout (matches coreutils `timeout`).
TIMEOUT_EXIT_CODE = 124
# Non-persistent v2 sandboxes are deleted after a wall-clock lifetime (300 s unless
# the project overrides it), independent of activity. AReaL always sets it explicitly.
DEFAULT_SANDBOX_LIFETIME_SECONDS = 3600
# SDK 2.x has no unbounded HTTP pool (the v0 `None` setting); its default is 100
# connections per client, shared by every sandbox of that client.
DEFAULT_CONNECTION_POOL_MAXSIZE = 1024

_CREATE_ATTEMPTS = 3
_CREATE_RETRY_MAX_DELAY_SECONDS = 10.0
# Bounds the cleanup of a sandbox that did not start, so a stuck delete cannot hang
# the caller.
_CLEANUP_TIMEOUT_SECONDS = 10.0
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_IPYTHON_RULE = re.compile(r"-{10,}")
_IPYTHON_HEADER = re.compile(r"\S+\s+Traceback \(most recent call last\)")
# Image references resolved in this process, keyed by (kind, source, region).
_IMAGE_IDS: dict[tuple[str, str, str | None], str] = {}


def load_daytona_v2() -> ModuleType:
    """Import ``daytona.v2`` lazily with an actionable error message."""
    try:
        import daytona.v2 as daytona_v2
        from daytona.v2 import QueueTimeoutError  # noqa: F401  # new in SDK 2.20
    except ImportError as exc:
        raise ImportError(
            "The Daytona sandbox backend requires the optional 'daytona>=2.20,<3' "
            "dependency. Install it with `uv sync --extra sandbox`."
        ) from exc
    return daytona_v2


def _hash_file_contents(path: Path, hasher: Any) -> None:
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)


def _hash_local_source(path: Path, kind: str) -> str:
    """Hash a builder local source by path and current contents."""
    hasher = hashlib.sha256()
    hasher.update(kind.encode())
    hasher.update(b"\0")
    hasher.update(os.fsencode(path))
    hasher.update(b"\0")
    if kind == "file" or path.is_file():
        target = path.resolve()
        hasher.update(b"F")
        _hash_file_contents(target, hasher)
        return hasher.hexdigest()

    root = path.resolve()
    hasher.update(b"D")
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        relative_dir = Path(dirpath).relative_to(root).as_posix()
        hasher.update(relative_dir.encode())
        hasher.update(b"\0")
        for name in sorted(filenames):
            file_path = Path(dirpath) / name
            relative = name if relative_dir == "." else f"{relative_dir}/{name}"
            hasher.update(relative.encode())
            hasher.update(b"\0")
            if file_path.is_symlink():
                hasher.update(b"L")
                hasher.update(os.fsencode(os.readlink(file_path)))
            elif file_path.is_file():
                hasher.update(b"F")
                _hash_file_contents(file_path, hasher)
            hasher.update(b"\0")
    return hasher.hexdigest()


def _builder_cache_source(image: ImageBuilder) -> str:
    """Dockerfile plus local context paths and content hashes.

    v2 renders index-based COPY sources (``.daytona-context/<n>``), so distinct
    local files or directories can share a Dockerfile. Hash the recorded local
    sources so those builders do not collide in ``_IMAGE_IDS``.
    """
    dockerfile = image.to_dockerfile()
    sources = getattr(image, "_local_sources", ())
    if not sources:
        return dockerfile
    fingerprints = [
        f"{source.kind}:{source.path}:{_hash_local_source(Path(source.path), source.kind)}"
        for source in sources
    ]
    return dockerfile + "\n" + "\n".join(fingerprints)


def _cache_key(
    image: str | ImageBuilder, region: str | None
) -> tuple[str, str, str | None]:
    if isinstance(image, str):
        return ("registry", image, region)
    return ("build", _builder_cache_source(image), region)


async def aresolve_image(
    daytona: Any,
    *,
    image: str | ImageBuilder | None,
    snapshot: str | None,
    region: str | None = None,
    timeout: float | None = None,
) -> str | None:
    """Return the v2 image name or id that ``daytona.create`` accepts.

    - ``snapshot``: the name or ``img_`` id of an image registered on v2 (pulled,
      built or captured there), used as is. Snapshots copied from v0 could not be
      started yet.
    - ``image`` string: a registry reference (e.g. ``python:3.12``), imported once
      per process with ``images.pull``.
    - ``image`` builder: a ``daytona.v2.ImageBuilder``, built once per process with
      ``images.build``.
    - neither: ``None``, which boots the platform default image.

    Pulled and built images are anonymous, so Daytona removes them after their
    idle-retention window.
    """
    if snapshot is not None:
        return snapshot
    if image is None:
        return None
    if isinstance(image, str) and image.startswith("img_"):
        return image

    # Hashes the builder's local files, which can take a while.
    key = await asyncio.to_thread(_cache_key, image, region)
    cached = _IMAGE_IDS.get(key)
    if cached is not None:
        return cached

    images = daytona.images
    if isinstance(image, str):
        pulled = await images.pull(image, region=region, timeout=timeout)
    else:
        submitted = await images.build(image, region=region)
        pulled = await images.get(submitted.id, wait="ready", timeout=timeout)
    if pulled.status != "ready":
        raise load_daytona_v2().DaytonaError(
            f"Daytona image {pulled.id} is {pulled.status}: {pulled.error or 'unknown error'}"
        )
    _IMAGE_IDS[key] = pulled.id
    logger.debug("Resolved Daytona image %s for %s", pulled.id, key[0])
    return pulled.id


def _is_retryable_create_error(exc: BaseException, sdk: ModuleType) -> bool:
    if isinstance(exc, (sdk.LimitExceededError, sdk.NotSupportedError)):
        return False
    if isinstance(
        exc,
        (
            sdk.SandboxCreateConnectionError,
            sdk.SandboxCreateRequestTimeoutError,
            sdk.RateLimitError,
            sdk.ServiceUnavailableError,
        ),
    ):
        return True
    return isinstance(exc, sdk.DaytonaError) and exc.status_code in (500, 502, 503, 504)


async def acreate_sandbox(
    daytona: Any,
    *,
    image: str | None,
    resources: Resources | None,
    env: Mapping[str, str] | None,
    labels: Mapping[str, str] | None,
    network_block_all: bool,
    lifetime_seconds: int,
    persistent: bool,
    region: str | None,
    create_timeout: float,
) -> AsyncSandbox:
    """Create a v2 sandbox and wait until it is started.

    Without free capacity Daytona queues the create. ``create_timeout`` bounds the
    queue and our own wait. A sandbox that has not started by then is deleted, so it
    cannot start unnoticed later, and ``QueueTimeoutError`` is raised if it never
    left the queue. A cancelled caller leaves no sandbox behind either.

    Transient create failures are retried with one idempotency key, so an
    ambiguous failure (the API committed the sandbox but the response was lost)
    cannot create a second sandbox. Every call uses a new key, because Daytona
    returns a failed sandbox again for its old key.
    """
    sdk = load_daytona_v2()
    # Whole seconds for the API; at least 1, because the SDK reads 0 as no limit.
    start_timeout = max(1, math.ceil(create_timeout))
    lifecycle_policy = {
        "timeout_seconds": lifetime_seconds,
        "on_timeout": "stop" if persistent else "delete",
    }
    kwargs: dict[str, Any] = {
        "env": dict(env) if env else None,
        "labels": dict(labels) if labels else None,
        "resources": resources,
        "persistent": persistent,
        "lifecycle_policy": lifecycle_policy,
        "region": region,
        "idempotency_key": uuid.uuid4().hex,
        # Return at once: a cancelled caller needs the id to delete the sandbox.
        "wait_seconds": 0,
        "create_timeout_seconds": start_timeout,
    }
    if network_block_all:
        kwargs["network_policy"] = {"block_all": True}

    try:
        for attempt in range(1, _CREATE_ATTEMPTS + 1):
            # Shielded, because a cancelled request may still create a sandbox and
            # only the response says which one to delete.
            create = asyncio.ensure_future(daytona.create(image, **kwargs))
            try:
                sandbox = await asyncio.shield(create)
                break
            except Exception as exc:
                if attempt == _CREATE_ATTEMPTS or not _is_retryable_create_error(
                    exc, sdk
                ):
                    raise
                delay = getattr(exc, "retry_after_seconds", None) or 2**attempt
                logger.warning(
                    "Daytona sandbox create failed (%s); retrying in %ss", exc, delay
                )
                await asyncio.sleep(min(delay, _CREATE_RETRY_MAX_DELAY_SECONDS))
        await _await_started(sandbox, start_timeout, sdk)
    except (Exception, asyncio.CancelledError):
        await _afinish(_adelete_created(daytona, create))
        raise
    return sandbox


async def _await_started(sandbox: Any, timeout: int, sdk: ModuleType) -> None:
    """Wait until ``sandbox`` is started; raise ``QueueTimeoutError`` if never placed.

    ``create()`` raises that error itself, but ``wait()`` raises the same errors for a
    sandbox that never left the queue as for one that did not boot.
    """
    try:
        await sandbox.wait(until="started", timeout=timeout)
    except (sdk.RequestTimeoutError, sdk.SandboxTerminalStateError) as exc:
        never_placed = (
            sandbox.state == "queued"
            or getattr(exc, "reason", None) == "queue_timed_out"
        )
        if not never_placed:
            raise
        raise sdk.QueueTimeoutError(
            sandbox.id, "error", reason="queue_timed_out", operation="create"
        ) from exc


async def _adelete_created(daytona: Any, create: asyncio.Future) -> None:
    """Delete the sandbox that ``create`` made, if it made one."""
    sandbox_id = None
    try:
        async with asyncio.timeout(_CLEANUP_TIMEOUT_SECONDS):
            try:
                sandbox_id = (await create).id
            except Exception as exc:
                # Only a create that was accepted and then failed names a sandbox.
                sandbox_id = getattr(exc, "sandbox_id", None)
            if sandbox_id is not None:
                await daytona.delete(sandbox_id)
    except Exception as exc:
        logger.warning(
            "Failed to delete Daytona sandbox %s: %r", sandbox_id or "(unknown id)", exc
        )


async def _afinish(cleanup: Coroutine[Any, Any, None]) -> None:
    """Run ``cleanup`` to its end, even if the caller is cancelled meanwhile."""
    task = asyncio.ensure_future(cleanup)
    cancelled = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled


def strip_ansi(text: str) -> str:
    return _ANSI_ESCAPE.sub("", text)


def format_interpreter_error(error: InterpreterError) -> str:
    """Render a v2 interpreter (IPython) error as a plain-text Python traceback."""
    lines = strip_ansi("\n".join(error.traceback)).strip().splitlines()
    # Drop IPython's banner: a dashed rule and "<Name>   Traceback (most recent ...)".
    lines = [
        line
        for line in lines
        if not _IPYTHON_RULE.fullmatch(line.strip())
        and not _IPYTHON_HEADER.fullmatch(line.strip())
    ]
    if not lines or not lines[-1].startswith(f"{error.name}:"):
        lines.append(f"{error.name}: {error.value}")
    if not lines[0].startswith("Traceback"):
        lines.insert(0, "Traceback (most recent call last):")
    return "\n".join(lines)


def drop_keyboard_interrupt(text: str) -> str:
    """Remove the ``KeyboardInterrupt`` line a timeout interrupt leaves in stderr."""
    lines = [line for line in text.splitlines() if line.strip() != "KeyboardInterrupt"]
    return "\n".join(lines).strip("\n")


def is_timed_out(
    result: InterpreterResult, *, elapsed: float, timeout: float | None
) -> bool:
    """Whether a run ended because its client-side ``timeout`` expired.

    The SDK interrupts the kernel when the budget runs out and returns the
    interrupted run. It reports ``KeyboardInterrupt`` rather than a timeout, or only
    that it was signaled if the kernel was still starting.
    """
    if result.process.reason == "timed_out":
        return True
    if not timeout:
        return False
    interrupted = (
        result.process.reason == "signaled"
        or (result.error is not None and result.error.name == "KeyboardInterrupt")
        or "KeyboardInterrupt" in result.logs.stderr
    )
    return interrupted and elapsed >= timeout
