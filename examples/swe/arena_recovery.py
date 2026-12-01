# SPDX-License-Identifier: Apache-2.0

"""Process-live Arena circuit breaker shared by rollout workers on the run filesystem."""

import asyncio
import fcntl
import json
import logging
import os
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

import aiohttp

from areal.infra.workflow_executor import WorkflowContractError

logger = logging.getLogger(__name__)


def training_kwargs(fileroot, kwargs):
    root = Path(fileroot).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return {
        **(kwargs or {}),
        "recovery_directory": mkdtemp(prefix=".arena-service-", dir=root),
    }


class ArenaUnavailable(Exception):
    """The entire attempt has lost its service generation."""


class ArenaRecovery:
    # Each trainer creates a fresh directory. No state is inherited on restart.
    interval = 1.0
    max_backoff = 60.0

    def __init__(self, directory, client, *, stream_ids=None):
        self.directory = Path(directory)
        self.client = client
        self.stream_ids = dict(stream_ids or {})

    def state(self):
        try:
            epoch, delay, next_probe, fatal, revision = json.loads(
                (self.directory / "state").read_text()
            )
        except FileNotFoundError:
            return 0, 0, 0, ""
        if fatal:
            raise WorkflowContractError(fatal)
        return epoch, delay, next_probe, revision

    def publish(self, epoch, delay, fatal=""):
        tmp = self.directory / uuid4().hex
        tmp.write_text(
            json.dumps([epoch, delay, time.time() + delay, fatal, uuid4().hex])
        )
        os.replace(tmp, self.directory / "state")

    @contextmanager
    def probe_lease(self):
        with (self.directory / "probe.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
            else:
                yield True

    async def diagnose(self, data, *, recovery=False):
        initial = self.state()[3]
        # The OS releases the probe lease on cancellation/process death.
        while True:
            epoch, delay, due, revision = self.state()
            if bool(delay) != recovery:
                return not delay
            if recovery and time.time() < due:
                await asyncio.sleep(min(self.interval, due - time.time()))
                continue
            with self.probe_lease() as acquired:
                if acquired:
                    current, wait, current_due, current_revision = self.state()
                    if (current, wait, current_due) != (epoch, delay, due):
                        continue
                    if not recovery and current_revision != initial:
                        return True
                    try:
                        stream = data.get("stream_id") or self.stream_ids.get(
                            data.get("arena_stream_name")
                        )
                        if not stream and len(self.stream_ids) == 1:
                            stream = next(iter(self.stream_ids.values()))
                        healthy = await self.client.probe_stream(stream)
                    except WorkflowContractError as exc:
                        self.publish(epoch + 1, 0, str(exc))
                        raise
                    if healthy:
                        if recovery:
                            logger.info("Arena service recovered, generation=%d", epoch)
                        self.publish(epoch, 0)
                        return True
                    if not recovery:
                        logger.warning(
                            "Arena service unavailable, retiring generation=%d", epoch
                        )
                    self.publish(
                        epoch if recovery else epoch + 1,
                        min(self.max_backoff, max(self.interval, delay * 2)),
                    )
                    return False
            await asyncio.sleep(self.interval)

    async def run_slot(self, data, episode):
        try:
            return await episode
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

    async def wait_ready(self, data):
        while True:
            epoch, delay, _, _ = self.state()
            if not delay:
                return epoch
            await self.diagnose(data, recovery=True)

    async def run_group(self, data, run_attempt):
        while True:
            try:
                epoch = await self.wait_ready(data)
                accepted, value = await self._run_in_epoch(epoch, run_attempt)
            except OSError as exc:
                raise WorkflowContractError(
                    "Arena recovery coordination or cleanup failed"
                ) from exc
            if accepted:
                return value

    async def _run_in_epoch(self, epoch, run_attempt):
        work = asyncio.create_task(run_attempt(uuid4().hex))
        try:
            while not work.done():
                if self.state()[0] != epoch:
                    return False, None
                await asyncio.wait([work], timeout=self.interval)
            value = work.result()
            return (True, value) if self.state()[0] == epoch else (False, None)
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
