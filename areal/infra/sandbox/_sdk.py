# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the Daytona v2 API (``AsyncDaytona().v2``)."""

from __future__ import annotations

import asyncio
import hashlib
import math
import os
import re
import uuid
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from areal.utils import logging

if TYPE_CHECKING:
    from daytona.v2 import ImageBuilder, InterpreterError, InterpreterResult, Resources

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
# Cleanup after a cancelled start wait must finish even though the caller is
# already cancelled; bound it so a stuck delete cannot hang the waiter.
_CANCELLED_DELETE_TIMEOUT_SECONDS = 10.0
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_IPYTHON_RULE = re.compile(r"-{10,}")
_IPYTHON_HEADER = re.compile(r"\S+\s+Traceback \(most recent call last\)")
# Image references resolved in this process, keyed by (kind, source, region).
_IMAGE_IDS: dict[tuple[str, str, str | None], str] = {}


def load_daytona_v2() -> ModuleType:
    """Import ``daytona.v2`` lazily with an actionable error message."""
    try:
        import daytona.v2 as daytona_v2
    except ImportError as exc:
        raise ImportError(
            "The Daytona sandbox backend requires the optional 'daytona>=2.13' "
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

    - ``snapshot``: a registered v2 image name or ``img_`` id (v0 snapshots are
      available as v2 images), used as is.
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

    key = _cache_key(image, region)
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
):
    """Create a v2 sandbox and wait until it is started.

    Transient create failures are retried with one idempotency key, so an
    ambiguous failure (the API committed the sandbox but the response was lost)
    cannot create a second sandbox. A sandbox that does not start is deleted,
    including when the waiter is cancelled before the caller records its id.
    """
    sdk = load_daytona_v2()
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
        "wait_seconds": 0,
        "create_timeout_seconds": max(1, math.ceil(create_timeout)),
    }
    if network_block_all:
        kwargs["network_policy"] = {"block_all": True}
        if image is None:
            logger.warning(
                "network_block_all with the platform default image: the code "
                "interpreter installs ipykernel from PyPI on first use and will fail. "
                "Use an image that ships ipykernel."
            )

    for attempt in range(1, _CREATE_ATTEMPTS + 1):
        try:
            sandbox = await daytona.create(image, **kwargs)
            break
        except Exception as exc:
            if attempt == _CREATE_ATTEMPTS or not _is_retryable_create_error(exc, sdk):
                raise
            delay = getattr(exc, "retry_after_seconds", None) or 2**attempt
            logger.warning(
                "Daytona sandbox create failed (%s); retrying in %ss", exc, delay
            )
            await asyncio.sleep(min(delay, _CREATE_RETRY_MAX_DELAY_SECONDS))

    try:
        await sandbox.wait(until="started", timeout=create_timeout)
    except asyncio.CancelledError:
        await _adelete_sandbox_after_cancel(sandbox)
        raise
    except Exception:
        try:
            await sandbox.delete(timeout=create_timeout)
        except Exception as exc:
            logger.warning("Failed to delete Daytona sandbox %s: %s", sandbox.id, exc)
        raise
    return sandbox


async def _adelete_sandbox_after_cancel(sandbox: Any) -> None:
    """Delete ``sandbox`` while the current task is being cancelled.

    ``asyncio.shield`` keeps the delete running if this waiter is cancelled
    again; the wait is bounded so cleanup cannot hang indefinitely.
    """
    timeout = _CANCELLED_DELETE_TIMEOUT_SECONDS
    delete_task = asyncio.create_task(sandbox.delete(timeout=timeout))
    try:
        await asyncio.wait_for(asyncio.shield(delete_task), timeout=timeout)
    except TimeoutError:
        delete_task.cancel()
        logger.warning(
            "Timed out deleting Daytona sandbox %s after start was cancelled",
            sandbox.id,
        )
    except Exception as exc:
        logger.warning("Failed to delete Daytona sandbox %s: %s", sandbox.id, exc)
    except asyncio.CancelledError:
        try:
            await asyncio.wait_for(asyncio.shield(delete_task), timeout=timeout)
        except TimeoutError:
            if not delete_task.done():
                delete_task.cancel()
            logger.warning(
                "Timed out deleting Daytona sandbox %s after start was cancelled",
                sandbox.id,
            )
        except Exception as exc:
            logger.warning("Failed to delete Daytona sandbox %s: %s", sandbox.id, exc)
        raise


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
    interrupted run, which reports ``KeyboardInterrupt`` rather than a timeout.
    """
    if result.process.reason == "timed_out":
        return True
    if not timeout:
        return False
    interrupted = (
        result.error is not None and result.error.name == "KeyboardInterrupt"
    ) or "KeyboardInterrupt" in result.logs.stderr
    return interrupted and elapsed >= timeout
