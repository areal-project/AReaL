"""Daytona-backed Python tool for stateful TIR code execution."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING, Any

from areal.infra.sandbox import DaytonaClientManager
from areal.infra.sandbox._sdk import (
    DEFAULT_SANDBOX_LIFETIME_SECONDS,
    acreate_sandbox,
    aresolve_image,
    drop_keyboard_interrupt,
    format_interpreter_error,
    is_timed_out,
    load_daytona_v2,
)
from areal.utils import logging

from .base import BaseTool, ToolCallStatus, ToolDescription, ToolMarkers, ToolType
from .python_tool import extract_python_code

if TYPE_CHECKING:
    from daytona.v2 import ImageBuilder, Resources

logger = logging.getLogger("DaytonaPythonTool")


class DaytonaPythonTool(BaseTool):
    def __init__(
        self,
        timeout: int = 30,
        debug_mode: bool = False,
        *,
        snapshot: str | None = None,
        image: str | ImageBuilder | None = None,
        resources: Resources | None = None,
        env_vars: dict[str, str] | None = None,
        network_block_all: bool = False,
        labels: dict[str, str] | None = None,
        create_timeout: float = 60.0,
        lifetime_seconds: int = DEFAULT_SANDBOX_LIFETIME_SECONDS,
        region: str | None = None,
    ):
        super().__init__(timeout, debug_mode)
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
        self.lifetime_seconds = lifetime_seconds
        self.region = region
        self._sandbox_id: str | None = None
        self._sandbox = None
        self._sandbox_client = None
        self._sandbox_lock = asyncio.Lock()

    @property
    def tool_type(self) -> ToolType:
        return ToolType.DAYTONA_PYTHON

    @property
    def description(self) -> ToolDescription:
        return ToolDescription(
            name="daytona_python_executor",
            description="Execute Python code in a Daytona cloud sandbox with state preserved across calls.",
            parameters={"code": "The Python code string to execute"},
            parameter_prompt="Please provide the Python code to execute inside the Daytona sandbox.",
            example="```python\na=1\nb=1\nprint(f'The a+b result is {a+b}')\n```\n or \n<python>\na=1\nb=1\nprint(f'The a+b result is {a+b}')\n</python>",
        )

    @property
    def markers(self) -> ToolMarkers:
        return ToolMarkers(
            start_markers=["```python", "<python>"],
            end_markers=["```", "</python>"],
        )

    def parse_parameters(self, text: str) -> dict[str, Any]:
        return {"code": extract_python_code(text)}

    def execute(self, parameters: dict[str, Any]) -> tuple[str, ToolCallStatus]:
        raise NotImplementedError("DaytonaPythonTool is async-only; use aexecute().")

    async def _aget_sandbox(self):
        client = await DaytonaClientManager.get_client()

        async with self._sandbox_lock:
            if self._sandbox is not None and self._sandbox_client is client:
                return self._sandbox

            if self._sandbox_id is not None:
                # The shared client was recreated for another event loop.
                sandbox = await client.v2.get(self._sandbox_id)
            else:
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
                    persistent=False,
                    region=self.region,
                    create_timeout=self.create_timeout,
                )
                self._sandbox_id = sandbox.id
                logger.debug("Created Daytona sandbox %s", self._sandbox_id)

            self._sandbox = sandbox
            self._sandbox_client = client
            return sandbox

    async def aexecute(self, parameters: dict[str, Any]) -> tuple[str, ToolCallStatus]:
        code = parameters.get("code", "")
        if not code:
            return "Error: No code provided", ToolCallStatus.ERROR

        if self.debug_mode:
            logger.debug("[FAKE] Executing Daytona Python code: %s", code[:100])
            return "dummy python output", ToolCallStatus.SUCCESS

        sdk = load_daytona_v2()
        try:
            sandbox = await self._aget_sandbox()
            started = time.monotonic()
            # Runs without an explicit context share one Python kernel, so state
            # persists across tool calls within the trajectory.
            result = await sandbox.run_code(
                code, language="python", timeout=self.timeout
            )
            elapsed = time.monotonic() - started
        except sdk.DaytonaError as exc:
            return str(exc), ToolCallStatus.ERROR

        output_parts = [
            part.rstrip()
            for part in (result.logs.stdout, result.logs.stderr)
            if part and part.rstrip()
        ]

        if is_timed_out(result, elapsed=elapsed, timeout=self.timeout):
            output_parts = [
                part
                for part in (
                    result.logs.stdout.rstrip(),
                    drop_keyboard_interrupt(result.logs.stderr).rstrip(),
                    f"Timeout Error: execution exceeded {self.timeout} seconds",
                )
                if part
            ]
            return "\n".join(output_parts), ToolCallStatus.ERROR

        if result.error is not None:
            output_parts.append(format_interpreter_error(result.error))
            return "\n".join(output_parts), ToolCallStatus.ERROR

        process = result.process
        if process.reason != "exited" or process.exit_code:
            # E.g. the kernel ran out of memory: killed, so there is no Python error.
            output_parts.append(
                f"Error: process ended ({process.reason}) with code {process.exit_code}"
            )
            return "\n".join(output_parts), ToolCallStatus.ERROR

        return "\n".join(output_parts), ToolCallStatus.SUCCESS

    async def _aclose(self) -> None:
        if self._sandbox_id is None:
            return

        sandbox_id = self._sandbox_id
        self._sandbox_id = None
        self._sandbox = None
        self._sandbox_client = None

        sdk = load_daytona_v2()
        try:
            client = await DaytonaClientManager.get_client()
            await client.v2.delete(sandbox_id, timeout=self.create_timeout)
        except sdk.NotFoundError:
            logger.debug("Daytona sandbox already deleted")
        except Exception as exc:
            logger.warning("DaytonaPythonTool cleanup error: %s", exc)

    async def aclose(self) -> None:
        await self._aclose()

    def close(self) -> None:
        if self._sandbox_id is None:
            return

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            loop = DaytonaClientManager.active_loop()
            if loop is not None:
                asyncio.run_coroutine_threadsafe(self._aclose(), loop).result()
                return

            try:
                asyncio.run(self._aclose())
            finally:
                asyncio.run(DaytonaClientManager.close())
            return

        logger.warning(
            "DaytonaPythonTool.close() was called from an active event loop; use asyncio.to_thread(tool.close)."
        )
