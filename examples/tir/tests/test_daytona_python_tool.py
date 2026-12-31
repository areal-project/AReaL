# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import importlib.util
import os
from types import SimpleNamespace

import pytest
from tool_manager import ToolRegistry
from tools import ToolCallStatus, ToolType
from tools.daytona_python_tool import DaytonaPythonTool


def _has_daytona_sdk() -> bool:
    # daytona 0.x is still importable as ``daytona`` but has no v2 API.
    if importlib.util.find_spec("daytona") is None:
        return False
    try:
        return importlib.util.find_spec("daytona.v2") is not None
    except ModuleNotFoundError:
        return False


def _has_daytona_credentials() -> bool:
    return _has_daytona_sdk() and bool(os.environ.get("DAYTONA_API_KEY"))


requires_daytona_sdk = pytest.mark.skipif(
    not _has_daytona_sdk(), reason="daytona package is required"
)


@pytest.fixture
def fake_daytona(monkeypatch):
    """Route DaytonaClientManager to an in-memory Daytona v2 client."""
    import daytona

    from tests.infra.sandbox.daytona_fakes import FakeAsyncDaytona, FakeV2Client

    import areal.infra.sandbox._client as client_module
    from areal.infra.sandbox import DaytonaClientManager

    v2_client = FakeV2Client()
    monkeypatch.setattr(FakeAsyncDaytona, "v2_client", v2_client)
    monkeypatch.setattr(client_module, "AsyncDaytona", FakeAsyncDaytona)
    monkeypatch.setattr(client_module, "DaytonaConfig", daytona.DaytonaConfig)
    monkeypatch.setattr(DaytonaClientManager, "_client", None)
    monkeypatch.setattr(DaytonaClientManager, "_loop", None)
    monkeypatch.setattr(DaytonaClientManager, "_config_overrides", {})
    monkeypatch.setattr(DaytonaClientManager, "_atexit_registered", True)
    return v2_client


def test_daytona_python_tool_execute_raises_not_implemented():
    tool = DaytonaPythonTool(debug_mode=True)

    with pytest.raises(NotImplementedError, match="aexecute"):
        tool.execute({"code": "print(1)"})


@requires_daytona_sdk
@pytest.mark.asyncio
async def test_daytona_python_tool_reuses_sandbox_and_kernel(fake_daytona):
    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.extend(
        [interpreter_result(), interpreter_result(stdout="5\n")]
    )
    tool = DaytonaPythonTool(
        timeout=7,
        network_block_all=True,
        labels={"purpose": "test"},
        lifetime_seconds=600,
    )

    first = await tool.aexecute({"code": "x = 5"})
    second = await tool.aexecute({"code": "print(x)"})
    await tool.aclose()

    assert first == ("", ToolCallStatus.SUCCESS)
    assert second == ("5", ToolCallStatus.SUCCESS)
    assert len(fake_daytona.create_calls) == 1
    _, create_kwargs = fake_daytona.create_calls[0]
    assert create_kwargs["network_policy"] == {"block_all": True}
    assert create_kwargs["lifecycle_policy"] == {
        "timeout_seconds": 600,
        "on_timeout": "delete",
    }
    assert create_kwargs["labels"] == {"purpose": "test"}
    # Runs without a context share the sandbox's default Python kernel.
    assert [kwargs for _, kwargs in fake_daytona.created[0].run_calls] == [
        {"language": "python", "timeout": 7},
        {"language": "python", "timeout": 7},
    ]
    assert fake_daytona.deleted == ["sbx_fake1"]


@requires_daytona_sdk
@pytest.mark.asyncio
async def test_daytona_python_tool_formats_interpreter_error(fake_daytona):
    from daytona.v2 import InterpreterError

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.append(
        interpreter_result(
            stdout="before\n",
            error=InterpreterError(
                name="ZeroDivisionError",
                value="division by zero",
                traceback=(
                    "\x1b[31m" + "-" * 75 + "\x1b[39m",
                    "\x1b[31mZeroDivisionError\x1b[39m   Traceback (most recent call last)",
                    "Cell In[1], line 2\n----> 2 1/0",
                    "\x1b[31mZeroDivisionError\x1b[39m: division by zero",
                ),
            ),
        )
    )
    tool = DaytonaPythonTool()

    result, status = await tool.aexecute({"code": "print('before')\n1/0"})
    await tool.aclose()

    assert status == ToolCallStatus.ERROR
    assert result == (
        "before\n"
        "Traceback (most recent call last):\n"
        "Cell In[1], line 2\n"
        "----> 2 1/0\n"
        "ZeroDivisionError: division by zero"
    )


@requires_daytona_sdk
@pytest.mark.asyncio
async def test_daytona_python_tool_reports_timeout(fake_daytona, monkeypatch):
    import tools.daytona_python_tool as tool_module

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    clock = iter([0.0, 0.5, 10.0, 12.0, 20.0, 21.0])
    monkeypatch.setattr(
        tool_module, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )

    fake_daytona.results.extend(
        [
            interpreter_result(reason="timed_out", exit_code=None),
            interpreter_result(
                stdout="start\n", stderr="\nKeyboardInterrupt\n\n", exit_code=1
            ),
            interpreter_result(reason="signaled", exit_code=None),
        ]
    )
    # The SDK interrupts the last two runs. The second only reports KeyboardInterrupt,
    # and the third not even that, because its kernel was still starting.
    tool = DaytonaPythonTool(timeout=1)

    queued = await tool.aexecute({"code": "while True: pass"})
    interrupted = await tool.aexecute({"code": "print('start'); time.sleep(5)"})
    not_started = await tool.aexecute({"code": "time.sleep(5)"})
    await tool.aclose()

    assert queued == (
        "Timeout Error: execution exceeded 1 seconds",
        ToolCallStatus.ERROR,
    )
    assert interrupted == (
        "start\nTimeout Error: execution exceeded 1 seconds",
        ToolCallStatus.ERROR,
    )
    assert not_started == queued


@requires_daytona_sdk
@pytest.mark.asyncio
async def test_daytona_python_tool_reports_killed_kernel(fake_daytona):
    from tests.infra.sandbox.daytona_fakes import interpreter_result

    # A killed kernel (e.g. out of memory) ends the run without a Python error.
    fake_daytona.results.append(interpreter_result(reason="lost", exit_code=None))
    tool = DaytonaPythonTool()

    result = await tool.aexecute({"code": "x = [0] * 10**12"})
    await tool.aclose()

    assert result == (
        "Error: process ended (lost) with code None",
        ToolCallStatus.ERROR,
    )


@requires_daytona_sdk
def test_format_interpreter_error_does_not_repeat_summary():
    from daytona.v2 import InterpreterError

    from areal.infra.sandbox._sdk import format_interpreter_error

    error = InterpreterError(
        name="SyntaxError",
        value="invalid syntax (3754142571.py, line 1)",
        traceback=(
            "  \x1b[36mCell\x1b[39m In[3], line 1\n    def f(: pass\n          ^",
            "\x1b[31mSyntaxError\x1b[39m: invalid syntax\n",
        ),
    )

    assert format_interpreter_error(error) == (
        "Traceback (most recent call last):\n"
        "Cell In[3], line 1\n"
        "    def f(: pass\n"
        "          ^\n"
        "SyntaxError: invalid syntax"
    )


@requires_daytona_sdk
@pytest.mark.asyncio
async def test_daytona_python_tool_returns_sdk_errors(fake_daytona):
    from daytona.v2 import KernelUnavailableError

    fake_daytona.results.append(
        KernelUnavailableError("kernel unavailable", status_code=503)
    )
    tool = DaytonaPythonTool()

    result, status = await tool.aexecute({"code": "print(1)"})
    await tool.aclose()

    assert status == ToolCallStatus.ERROR
    assert "kernel unavailable" in result


@requires_daytona_sdk
@pytest.mark.asyncio
async def test_daytona_python_tool_starts_new_sandbox_after_queue_timeout(fake_daytona):
    from daytona.v2 import RequestTimeoutError

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.sandbox_state = "queued"
    fake_daytona.wait_error = RequestTimeoutError("not started", status_code=408)
    fake_daytona.results.append(interpreter_result(stdout="1\n"))
    tool = DaytonaPythonTool()

    queued_result, queued_status = await tool.aexecute({"code": "print(1)"})
    fake_daytona.wait_error = None
    started = await tool.aexecute({"code": "print(1)"})
    await tool.aclose()

    assert queued_status == ToolCallStatus.ERROR
    assert "timed out in the queue" in queued_result
    assert started == ("1", ToolCallStatus.SUCCESS)
    keys = [kwargs["idempotency_key"] for _, kwargs in fake_daytona.create_calls]
    assert len(set(keys)) == len(keys) == 2
    assert fake_daytona.deleted == ["sbx_fake1", "sbx_fake2"]


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
@pytest.mark.asyncio
async def test_daytona_python_tool_simple_run():
    tool = DaytonaPythonTool()

    try:
        result, status = await tool.aexecute({"code": "print(2 + 2)"})
    finally:
        await asyncio.to_thread(tool.close)

    assert status == ToolCallStatus.SUCCESS
    assert "4" in result


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
@pytest.mark.asyncio
async def test_daytona_python_tool_preserves_state():
    tool = DaytonaPythonTool()

    try:
        first_result, first_status = await tool.aexecute({"code": "x = 5"})
        second_result, second_status = await tool.aexecute({"code": "print(x)"})
    finally:
        await asyncio.to_thread(tool.close)

    assert first_status == ToolCallStatus.SUCCESS
    assert first_result == ""
    assert second_status == ToolCallStatus.SUCCESS
    assert "5" in second_result


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
@pytest.mark.asyncio
async def test_daytona_python_tool_syntax_error():
    tool = DaytonaPythonTool()

    try:
        result, status = await tool.aexecute({"code": "def f(: pass"})
    finally:
        await asyncio.to_thread(tool.close)

    assert status == ToolCallStatus.ERROR
    assert "Traceback" in result
    assert "SyntaxError" in result


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
@pytest.mark.asyncio
async def test_daytona_python_tool_timeout():
    tool = DaytonaPythonTool(timeout=2)

    try:
        result, status = await tool.aexecute({"code": "import time; time.sleep(10)"})
    finally:
        await asyncio.to_thread(tool.close)

    assert status == ToolCallStatus.ERROR
    assert "Timeout Error" in result


@pytest.mark.skipif(not _has_daytona_sdk(), reason="daytona package is required")
def test_tool_registry_enables_daytona_python():
    registry = ToolRegistry(enabled_tools="daytona_python", debug_mode=True)

    assert registry.get_enabled_tools() == [ToolType.DAYTONA_PYTHON]
    assert ToolType.DAYTONA_PYTHON in registry.get_tool_markers()
