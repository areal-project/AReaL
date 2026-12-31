# SPDX-License-Identifier: Apache-2.0

"""Synchronous Daytona sandbox runner for non-async user code."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from areal.utils import logging

from ._client import DaytonaClientManager
from ._client import _load_daytona_sdk as _load_daytona_client_sdk
from ._sdk import (
    DEFAULT_SANDBOX_LIFETIME_SECONDS,
    TIMEOUT_EXIT_CODE,
    acreate_sandbox,
    aresolve_image,
    drop_keyboard_interrupt,
    format_interpreter_error,
    is_timed_out,
    load_daytona_v2,
)

if TYPE_CHECKING:
    from daytona.v2 import ImageBuilder, InterpreterOutput, Resources

logger = logging.getLogger("DaytonaRunner")


def _load_daytona_sdk():
    return load_daytona_v2()


def _last_non_empty_line(text: str) -> str | None:
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped:
            return stripped
    return None


@dataclass
class DaytonaRunResult:
    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    # Image outputs of the run (e.g. matplotlib figures). Each item is a
    # ``daytona.v2.InterpreterOutput``; ``.png`` holds the base64-encoded PNG.
    charts: list[InterpreterOutput] = field(default_factory=list)
    error: str | None = None


class DaytonaRunner:
    """Run code in one Daytona v2 sandbox from synchronous code.

    Each runner creates one sandbox on first use and keeps it warm across
    ``run()`` calls. Every ``run()`` executes in a fresh interpreter context, so
    no state leaks between calls.

    Args:
        snapshot: Name or ``img_`` id of an image registered on Daytona v2 (pulled,
            built or captured there). Snapshots copied from v0 could not be started
            yet; pull or build the image on v2 instead.
        image: Registry reference (e.g. ``"python:3.12"``) or a
            ``daytona.v2.ImageBuilder``. Imported or built once per process.
        resources: ``daytona.v2.Resources``; ``cpu`` is in cores (1 core = 2 vCPUs),
            ``memory_mib`` and ``disk_mib`` in MiB.
        env_vars: Environment variables of the sandbox.
        network_block_all: Block all outbound traffic. The code interpreter
            works out of the box on stock images.
        labels: Sandbox labels.
        create_timeout: Seconds to wait for the image, and then for the sandbox to
            start. Without free capacity the sandbox waits in Daytona's queue. If it
            has not started in time it is deleted, and ``start()`` raises
            ``daytona.v2.QueueTimeoutError`` if it never left the queue.
        default_timeout: Default ``run()`` timeout in seconds.
        language: ``"python"``, ``"typescript"`` or ``"javascript"``.
        ephemeral: Delete the sandbox when its lifetime ends. ``False`` creates a
            persistent sandbox that is stopped instead.
        lifetime_seconds: Wall-clock lifetime of the sandbox, independent of
            activity. ``close()`` deletes it earlier.
        region: Daytona region of the sandbox; the project default if omitted.
    """

    def __init__(
        self,
        *,
        snapshot: str | None = None,
        image: str | ImageBuilder | None = None,
        resources: Resources | None = None,
        env_vars: dict[str, str] | None = None,
        network_block_all: bool = False,
        labels: dict[str, str] | None = None,
        create_timeout: float = 60.0,
        default_timeout: int = 30,
        language: str = "python",
        ephemeral: bool = True,
        lifetime_seconds: int = DEFAULT_SANDBOX_LIFETIME_SECONDS,
        region: str | None = None,
    ):
        self._sdk = _load_daytona_sdk()
        if image is not None and snapshot is not None:
            raise ValueError("Pass either snapshot or image, not both")
        if lifetime_seconds < 1:
            raise ValueError("lifetime_seconds must be at least 1")

        self.snapshot = snapshot
        self.image = image
        self.resources = resources
        self.env_vars = dict(env_vars or {})
        self.network_block_all = network_block_all
        self.labels = dict(labels or {})
        self.create_timeout = create_timeout
        self.default_timeout = default_timeout
        self.language = language
        self.ephemeral = ephemeral
        self.lifetime_seconds = lifetime_seconds
        self.region = region
        self._sandbox_id: str | None = None
        self._sandbox = None
        self._client = None
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._loop_lock = threading.Lock()
        self._sandbox_lock = asyncio.Lock()

    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        if self._closed:
            raise RuntimeError("DaytonaRunner is closed")

        with self._loop_lock:
            if self._loop is not None:
                return self._loop

            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def run_loop() -> None:
                asyncio.set_event_loop(loop)
                ready.set()
                loop.run_forever()
                loop.run_until_complete(loop.shutdown_asyncgens())
                loop.close()

            self._loop = loop
            self._thread = threading.Thread(
                target=run_loop,
                name="DaytonaRunnerLoop",
                daemon=True,
            )
            self._thread.start()
            ready.wait()
            return loop

    def _run(self, coro):
        try:
            loop = self._ensure_loop()
        except BaseException:
            coro.close()
            raise

        future = asyncio.run_coroutine_threadsafe(coro, loop)
        try:
            return future.result()
        except BaseException:
            future.cancel()
            raise

    async def _aget_client(self):
        if self._client is None:
            async_daytona_cls, daytona_config_cls = _load_daytona_client_sdk()
            config = daytona_config_cls(**DaytonaClientManager.client_config_kwargs())
            self._client = async_daytona_cls(config)
            logger.debug("Initialized DaytonaRunner AsyncDaytona client")
        return self._client

    async def _acreate(self):
        client = await self._aget_client()
        image = await aresolve_image(
            client.v2,
            image=self.image,
            snapshot=self.snapshot,
            region=self.region,
            timeout=self.create_timeout,
        )
        sandbox = await acreate_sandbox(
            client.v2,
            image=image,
            resources=self.resources,
            env=self.env_vars,
            labels=self.labels,
            network_block_all=self.network_block_all,
            lifetime_seconds=self.lifetime_seconds,
            persistent=not self.ephemeral,
            region=self.region,
            create_timeout=self.create_timeout,
        )
        self._sandbox_id = sandbox.id
        self._sandbox = sandbox
        logger.debug("Created Daytona sandbox %s", self._sandbox_id)
        return sandbox

    async def _aget_sandbox(self):
        if self._sandbox is not None:
            return self._sandbox
        async with self._sandbox_lock:
            if self._sandbox is not None:
                return self._sandbox
            return await self._acreate()

    def start(self) -> DaytonaRunner:
        try:
            self._run(self._aget_sandbox())
            return self
        except BaseException:
            self.close()
            raise

    def run(
        self,
        code: str,
        *,
        timeout: int | None = None,
        on_stdout: Callable[[str], None] | None = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> DaytonaRunResult:
        return self._run(
            self._arun(code, timeout=timeout, on_stdout=on_stdout, on_stderr=on_stderr)
        )

    async def _arun(
        self,
        code: str,
        *,
        timeout: int | None = None,
        on_stdout: Callable[[str], None] | None = None,
        on_stderr: Callable[[str], None] | None = None,
    ) -> DaytonaRunResult:
        timeout = timeout if timeout is not None else self.default_timeout

        def failed(error: str, exit_code: int) -> DaytonaRunResult:
            if on_stderr is not None:
                on_stderr(error)
            return DaytonaRunResult(
                stderr=error, exit_code=exit_code, charts=[], error=error
            )

        try:
            sandbox = await self._aget_sandbox()
            started = time.monotonic()
            response = await sandbox.run_code(
                code, language=self.language, isolated=True, timeout=timeout
            )
            elapsed = time.monotonic() - started
        except self._sdk.DaytonaError as exc:
            # Timeouts of the setup requests are reported like run timeouts.
            timed_out = exc.status_code == 408 or isinstance(
                exc, self._sdk.QueueTimeoutError
            )
            return failed(str(exc), TIMEOUT_EXIT_CODE if timed_out else 1)

        return self._to_result(
            response,
            timed_out=is_timed_out(response, elapsed=elapsed, timeout=timeout),
            timeout=timeout,
            on_stdout=on_stdout,
            on_stderr=on_stderr,
        )

    @staticmethod
    def _to_result(
        response,
        *,
        timed_out: bool,
        timeout: float,
        on_stdout: Callable[[str], None] | None,
        on_stderr: Callable[[str], None] | None,
    ) -> DaytonaRunResult:
        stdout = response.logs.stdout
        stderr = response.logs.stderr
        charts = [output for output in response.results if output.png or output.svg]
        process = response.process
        error: str | None = None

        if timed_out:
            exit_code = TIMEOUT_EXIT_CODE
            error = f"Execution timed out after {timeout} seconds"
            stderr = f"{drop_keyboard_interrupt(stderr)}\n{error}".lstrip()
        elif response.error is not None and response.error.name == "SystemExit":
            # The kernel survives sys.exit(); report its status like a process would.
            value = response.error.value.strip()
            if value.lstrip("-").isdigit():
                exit_code = int(value)
            else:
                exit_code = 0 if value in ("", "None") else 1
            if exit_code:
                error = f"SystemExit: {value}"
        elif response.error is not None:
            exit_code = process.exit_code or 1
            traceback_text = format_interpreter_error(response.error)
            stderr = f"{stderr.rstrip()}\n{traceback_text}".lstrip()
            error = f"{response.error.name}: {response.error.value}"
        elif process.reason == "exited" and not process.exit_code:
            exit_code = 0
        else:
            exit_code = process.exit_code or 1
            error = (
                _last_non_empty_line(stderr)
                or f"Process ended ({process.raw_reason or process.reason}) "
                f"with code {process.exit_code}"
            )

        if on_stdout is not None and stdout:
            on_stdout(stdout)
        if on_stderr is not None and stderr:
            on_stderr(stderr)
        return DaytonaRunResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            charts=charts,
            error=error,
        )

    def close(self) -> None:
        if self._loop is None:
            self._closed = True
            return

        try:
            self._run(self._aclose())
        finally:
            self._closed = True
            self._stop_loop()

    async def _aclose(self) -> None:
        # A start in flight (e.g. interrupted by Ctrl-C) holds the lock until its
        # sandbox is recorded or deleted, and it needs the open client for that.
        async with self._sandbox_lock:
            sandbox_id = self._sandbox_id
            self._sandbox_id = None
            self._sandbox = None

        try:
            if sandbox_id is not None:
                client = await self._aget_client()
                await client.v2.delete(sandbox_id, timeout=self.create_timeout)
        except self._sdk.NotFoundError:
            logger.debug("Daytona sandbox already deleted")
        finally:
            if self._client is not None:
                client = self._client
                self._client = None
                await client.close()
            # Let SDK background tasks (e.g. the sandbox events stream) finish
            # cancelling before the private loop stops.
            current = asyncio.current_task()
            pending = [task for task in asyncio.all_tasks() if task is not current]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    def _stop_loop(self) -> None:
        loop = self._loop
        thread = self._thread
        self._loop = None
        self._thread = None

        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive():
            thread.join()

    def __enter__(self) -> DaytonaRunner:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()
