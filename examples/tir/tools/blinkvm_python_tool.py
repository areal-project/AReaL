"""BlinkVM-backed Python tool for stateful TIR code execution."""

from __future__ import annotations

import asyncio
from typing import Any

from areal.utils import logging

from .base import BaseTool, ToolCallStatus, ToolDescription, ToolMarkers, ToolType
from .python_tool import extract_python_code

logger = logging.getLogger("BlinkVMPythonTool")

DEFAULT_TEMPLATE = "code-interpreter-v1"

AsyncSandbox = None
SandboxError = None


def _load_blinkvm_sdk() -> dict[str, Any]:
    global AsyncSandbox
    global SandboxError

    if AsyncSandbox is not None and SandboxError is not None:
        return {"AsyncSandbox": AsyncSandbox, "SandboxError": SandboxError}

    try:
        from blinkvm import AsyncSandbox as ImportedAsyncSandbox
        from blinkvm import SandboxError as ImportedSandboxError
    except ImportError as exc:
        raise ImportError(
            "BlinkVMPythonTool requires the optional 'blinkvm' dependency. Install it with `uv pip install blinkvm`."
        ) from exc

    AsyncSandbox = ImportedAsyncSandbox
    SandboxError = ImportedSandboxError
    return {"AsyncSandbox": AsyncSandbox, "SandboxError": SandboxError}


class BlinkVMPythonTool(BaseTool):
    """Runs Python cells in one BlinkVM sandbox per tool instance.

    The sandbox runs the ``code-interpreter-v1`` template, so variables and
    imports persist across calls within one trajectory. The SDK reads the API
    key from ``BLINK_SANDBOX_API_KEY``.
    """

    def __init__(
        self,
        timeout: int = 30,
        debug_mode: bool = False,
        *,
        template: str = DEFAULT_TEMPLATE,
        envs: dict[str, str] | None = None,
        metadata: dict[str, str] | None = None,
        allow_internet_access: bool = True,
        sandbox_timeout: float = 600.0,
    ):
        super().__init__(timeout, debug_mode)
        self.template = template
        self.envs = dict(envs or {})
        self.metadata = dict(metadata or {})
        self.allow_internet_access = allow_internet_access
        self.sandbox_timeout = sandbox_timeout
        self._sandbox = None
        self._sandbox_lock = asyncio.Lock()

    @property
    def tool_type(self) -> ToolType:
        return ToolType.BLINKVM_PYTHON

    @property
    def description(self) -> ToolDescription:
        return ToolDescription(
            name="blinkvm_python_executor",
            description="Execute Python code in a BlinkVM cloud sandbox with state preserved across calls.",
            parameters={"code": "The Python code string to execute"},
            parameter_prompt="Please provide the Python code to execute inside the BlinkVM sandbox.",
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
        raise NotImplementedError("BlinkVMPythonTool is async-only; use aexecute().")

    async def _aget_sandbox(self):
        if self._sandbox is not None:
            return self._sandbox

        async with self._sandbox_lock:
            if self._sandbox is not None:
                return self._sandbox

            sdk = _load_blinkvm_sdk()
            self._sandbox = await sdk["AsyncSandbox"].create(
                self.template,
                timeout=self.sandbox_timeout,
                envs=self.envs or None,
                metadata=self.metadata or None,
                allow_internet_access=self.allow_internet_access,
            )
            logger.debug("Created BlinkVM sandbox %s", self._sandbox.sandbox_id)
            return self._sandbox

    async def aexecute(self, parameters: dict[str, Any]) -> tuple[str, ToolCallStatus]:
        code = parameters.get("code", "")
        if not code:
            return "Error: No code provided", ToolCallStatus.ERROR

        if self.debug_mode:
            logger.debug("[FAKE] Executing BlinkVM Python code: %s", code[:100])
            return "dummy python output", ToolCallStatus.SUCCESS

        try:
            sandbox = await self._aget_sandbox()
            execution = await sandbox.run_code(code, timeout=self.timeout)
        except Exception as exc:
            if isinstance(exc, _load_blinkvm_sdk()["SandboxError"]):
                return str(exc), ToolCallStatus.ERROR
            raise

        stdout = "".join(execution.logs.stdout)
        stderr = "".join(execution.logs.stderr)

        if execution.error is not None:
            error_lines = []
            if stdout.strip():
                error_lines.append(stdout.strip())
            if stderr.strip():
                error_lines.append(stderr.strip())
            traceback_text = execution.error.traceback.strip()
            if traceback_text:
                if not traceback_text.startswith("Traceback"):
                    error_lines.append("Traceback (most recent call last):")
                error_lines.append(traceback_text)
            else:
                error_lines.append("Traceback (most recent call last):")
                error_lines.append(f"{execution.error.name}: {execution.error.value}")

            return "\n".join(error_lines), ToolCallStatus.ERROR

        parts = [stdout, stderr]
        # Like a notebook, a cell's last expression is its result.
        if execution.text is not None:
            parts.append(execution.text)
        output = "\n".join(part.rstrip() for part in parts if part and part.rstrip())
        return output, ToolCallStatus.SUCCESS

    async def _aclose(self) -> None:
        if self._sandbox is None:
            return

        sandbox_id = self._sandbox.sandbox_id
        self._sandbox = None

        try:
            await _load_blinkvm_sdk()["AsyncSandbox"].kill(sandbox_id)
        except Exception as exc:
            logger.warning("BlinkVMPythonTool cleanup error: %s", exc)

    async def aclose(self) -> None:
        await self._aclose()

    def close(self) -> None:
        if self._sandbox is None:
            return

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(self._aclose())
            return

        logger.warning(
            "BlinkVMPythonTool.close() was called from an active event loop; use asyncio.to_thread(tool.close)."
        )
