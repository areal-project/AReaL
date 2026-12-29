# SPDX-License-Identifier: Apache-2.0

"""Process-live Arena circuit breaker shared by rollout workers on the run filesystem."""

import asyncio
import fcntl
import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any
from urllib.parse import urlsplit
from uuid import uuid4

import aiohttp
import httpx

from examples.arena.arena_client import (
    ArenaAPIError,
    ArenaConfigurationError,
    ArenaNotFound,
    ArenaOpenAPIClient,
)

from areal.infra import workflow_context
from areal.infra.group_recovery import (
    CALLBACK_CLOCK,
    GroupRecoveryPolicy,
    replay_progress_path,
    retry_stale_recovery_io,
)
from areal.infra.workflow_executor import WorkflowContractError
from areal.utils import logging

logger = logging.getLogger("ArenaRecovery")


@contextmanager
def training_kwargs(fileroot: str, kwargs: dict[str, Any]) -> Iterator[dict[str, Any]]:
    provided = kwargs.get("recovery_directory")
    if provided:
        directory = Path(provided).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        yield {
            **kwargs,
            CALLBACK_CLOCK: str(directory / "state"),
            "recovery_directory": str(directory),
        }
        return
    root = Path(fileroot).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".arena-service-", dir=root) as directory:
        yield {
            **kwargs,
            CALLBACK_CLOCK: str(Path(directory) / "state"),
            "recovery_directory": directory,
        }


class ArenaUnavailable(Exception):
    """The entire attempt has lost its service generation."""


class ArenaRecovery(GroupRecoveryPolicy):
    # Each trainer creates a fresh directory. No state is inherited on restart.
    interval = 1.0
    max_backoff = 60.0
    confirmation_delay = 5.0

    def __init__(
        self,
        directory: str | Path,
        client: ArenaOpenAPIClient,
        *,
        stream_ids: dict[str, str] | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.client = client
        client.check_result_service = self.check_result_service
        client.on_result_read = self.note_replay_progress
        self._progress: ContextVar[Path | None] = ContextVar(
            "replay_progress", default=None
        )
        self.stream_ids = dict(stream_ids or {})
        self._slot_data: ContextVar[dict] = ContextVar("arena_recovery_slot_data")

    def state(self) -> tuple[int, float, float, str, str]:
        try:
            record = json.loads(
                retry_stale_recovery_io((self.directory / "state").read_text)
            )
        except FileNotFoundError:
            return 0, 0, 0, "", ""
        if record["fatal"]:
            raise WorkflowContractError(record["fatal"])
        return (
            record["generation"],
            record["delay"],
            record["due"],
            record["revision"],
            record["reference"],
        )

    def publish(
        self, epoch: int, delay: float, fatal: str = "", reference: str = ""
    ) -> None:
        tmp = self.directory / uuid4().hex
        payload = json.dumps(
            {
                "generation": epoch,
                "paused": bool(delay),
                "delay": delay,
                "due": time.time() + delay,
                "fatal": fatal,
                "revision": uuid4().hex,
                "reference": reference,
            }
        )

        def write_and_replace() -> None:
            tmp.write_text(payload)
            os.replace(tmp, self.directory / "state")

        retry_stale_recovery_io(write_and_replace)

    async def _publish_locked(
        self, epoch: int, delay: float, fatal: str = "", reference: str = ""
    ) -> None:
        # Cancellation must not unlock the lease while a background rename is in flight.
        write = asyncio.create_task(
            asyncio.to_thread(self.publish, epoch, delay, fatal, reference)
        )
        try:
            await asyncio.shield(write)
        finally:
            await write

    def _acquire_lease(self) -> IO | None:
        lock = (self.directory / "probe.lock").open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return None
        except OSError:
            lock.close()
            raise
        return lock

    @asynccontextmanager
    async def probe_lease(self) -> AsyncIterator[bool]:
        lock = await asyncio.to_thread(retry_stale_recovery_io, self._acquire_lease)
        try:
            yield lock is not None
        finally:
            if lock is not None:
                await asyncio.to_thread(lock.close)

    async def check_result_service(self) -> None:
        if not await self.diagnose(
            self._slot_data.get({}), reference=self.client.last_readable_result or ""
        ):
            raise ArenaUnavailable

    async def _probe_service(self, stream: str | None, reference: str) -> bool:
        if not await self.client.probe_stream(stream):
            return False
        if not reference:
            return True
        if reference.startswith("/openapi/v1/"):
            return await self.client.probe_route(reference)
        return await self.client.probe_known_result(reference)

    async def diagnose(
        self, data: dict, *, recovery: bool = False, reference: str = ""
    ) -> bool:
        initial = (await asyncio.to_thread(self.state))[3]
        # The OS releases the probe lease on cancellation/process death.
        while True:
            epoch, delay, due, revision, previous_reference = await asyncio.to_thread(
                self.state
            )
            if bool(delay) != recovery:
                return not delay
            if recovery and time.time() < due:
                await asyncio.sleep(min(self.interval, due - time.time()))
                continue
            async with self.probe_lease() as acquired:
                if acquired:
                    (
                        current,
                        wait,
                        current_due,
                        current_revision,
                        _,
                    ) = await asyncio.to_thread(self.state)
                    if (current, wait, current_due) != (epoch, delay, due):
                        continue
                    if not recovery and not reference and current_revision != initial:
                        return True
                    try:
                        stream = data.get("stream_id") or self.stream_ids.get(
                            data.get("arena_stream_name")
                        )
                        if not stream and len(self.stream_ids) == 1:
                            stream = next(iter(self.stream_ids.values()))
                        if recovery:
                            reference = previous_reference
                        healthy = await self._probe_service(stream, reference)
                        if not healthy and not recovery:
                            # Keep in-flight work in its generation during brief
                            # gateway failures. The lease serializes confirmation.
                            await asyncio.sleep(self.confirmation_delay)
                            healthy = await self._probe_service(stream, reference)
                            if healthy:
                                logger.info(
                                    "Arena service healthy on confirmation, generation=%d",
                                    epoch,
                                )
                    except WorkflowContractError as exc:
                        await self._publish_locked(epoch + 1, 0, str(exc))
                        raise
                    if healthy:
                        if recovery:
                            logger.info("Arena service recovered, generation=%d", epoch)
                        await self._publish_locked(epoch, 0)
                        return True
                    if not recovery:
                        logger.warning(
                            "Arena service unavailable, retiring generation=%d", epoch
                        )
                    await self._publish_locked(
                        epoch if recovery else epoch + 1,
                        min(self.max_backoff, max(self.interval, delay * 2)),
                        "",
                        reference,
                    )
                    return False
            await asyncio.sleep(self.interval)

    async def handle_slot_failure(self, error: Exception | None, data: dict) -> None:
        from examples.arena.arena_agent import _record_arena_metrics

        if isinstance(error, (ArenaUnavailable, WorkflowContractError)):
            raise error
        if isinstance(error, ArenaConfigurationError):
            raise WorkflowContractError(str(error)) from error
        if error is not None and not isinstance(
            error, (ArenaAPIError, httpx.RequestError, TimeoutError)
        ):
            raise WorkflowContractError("Fatal Arena workflow exception") from error
        reference = ""
        if isinstance(error, ArenaNotFound):
            cause = error.__cause__
            if isinstance(cause, httpx.HTTPStatusError) and urlsplit(
                str(cause.request.url)
            ).path.endswith("/result"):
                reference = self.client.last_readable_result or ""
            reference = reference or error.route_probe()
        if not await self.diagnose(data, reference=reference):
            raise ArenaUnavailable from error
        metric = (
            "arena/rejected_sample_404"
            if isinstance(error, ArenaNotFound)
            else "arena/rejected_sample_service_healthy"
        )
        _record_arena_metrics(**{metric: 1.0})

    async def note_replay_progress(self) -> None:
        path = self._progress.get()
        if path is not None:
            await asyncio.to_thread(retry_stale_recovery_io, partial(os.utime, path))

    async def run_slot(self, data: dict, episode: Awaitable[Any]) -> Any:
        token = self._slot_data.set(data)
        try:
            result = await episode
            await self.note_replay_progress()
            return result
        except (WorkflowContractError, ArenaUnavailable):
            raise
        except (aiohttp.ClientError, TimeoutError) as exc:
            # Session I/O can also fail during start/end/export, outside agent.run.
            if isinstance(exc, aiohttp.ClientResponseError) and exc.status in (
                401,
                403,
            ):
                raise WorkflowContractError(
                    "Rollout proxy authentication failed"
                ) from exc
            if not await self.diagnose(data):
                raise ArenaUnavailable from exc
            return None
        except Exception as exc:
            # The executor retries ordinary workflow exceptions with new prompts.
            # Programming and contract errors must reach the trainer instead.
            raise WorkflowContractError("Fatal error in Arena rollout") from exc
        finally:
            self._slot_data.reset(token)

    async def wait_ready(self, data: dict) -> int:
        while True:
            epoch, delay, _, _, _ = await asyncio.to_thread(self.state)
            if not delay:
                return epoch
            await self.diagnose(data, recovery=True)

    async def run_group(
        self, data: dict, run_attempt: Callable[[str], Awaitable[Any]]
    ) -> Any:
        ctx = workflow_context.get()
        progress = None
        token = self._progress.set(None)
        try:
            initial_generation, delay, *_ = await asyncio.to_thread(self.state)
            replaying = bool(delay)
            while True:
                epoch = await self.wait_ready(data)
                if (
                    replaying or epoch != initial_generation
                ) and ctx.task_id is not None:
                    progress = replay_progress_path(
                        str(self.directory / "state"), ctx.task_id, ctx.is_eval
                    )
                    await asyncio.to_thread(retry_stale_recovery_io, progress.touch)
                    self._progress.set(progress)
                accepted, value = await self._run_in_epoch(epoch, run_attempt)
                if accepted:
                    return value
                replaying = True
        except OSError as exc:
            logger.exception(
                "Arena recovery filesystem operation failed (errno=%s)", exc.errno
            )
            raise WorkflowContractError(
                f"Arena recovery coordination or cleanup failed (errno={exc.errno})"
            ) from exc
        finally:
            self._progress.reset(token)
            if progress is not None:
                await asyncio.to_thread(
                    retry_stale_recovery_io, partial(progress.unlink, missing_ok=True)
                )

    async def _run_in_epoch(
        self, epoch: int, run_attempt: Callable[[str], Awaitable[Any]]
    ) -> tuple[bool, Any]:
        work = asyncio.create_task(run_attempt(uuid4().hex))
        try:
            while not work.done():
                if (await asyncio.to_thread(self.state))[0] != epoch:
                    return False, None
                await asyncio.wait([work], timeout=self.interval)
            value = work.result()
            return (
                (True, value)
                if (await asyncio.to_thread(self.state))[0] == epoch
                else (False, None)
            )
        except ArenaUnavailable:
            return False, None
        finally:
            if not work.done():
                work.cancel()
            # Drain siblings and owner cleanup before admitting a replacement.
            try:
                await work
            except (ArenaUnavailable, asyncio.CancelledError):
                pass
            except WorkflowContractError:
                raise
            except Exception as exc:
                raise WorkflowContractError(
                    "Failed to complete or retire rollout attempt"
                ) from exc
