# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import importlib.util
import os
from types import SimpleNamespace

import pytest
from tool_manager import ToolRegistry
from tools import ToolCallStatus, ToolType
from tools import blinkvm_python_tool as blinkvm_module
from tools.blinkvm_python_tool import BlinkVMPythonTool


def _has_blinkvm_sdk() -> bool:
    return importlib.util.find_spec("blinkvm") is not None


def _has_blinkvm_credentials() -> bool:
    return _has_blinkvm_sdk() and bool(os.environ.get("BLINK_SANDBOX_API_KEY"))


class FakeSandboxError(Exception):
    pass


def _execution(stdout=(), stderr=(), text=None, error=None):
    return SimpleNamespace(
        logs=SimpleNamespace(stdout=list(stdout), stderr=list(stderr)),
        text=text,
        error=error,
    )


class FakeSandbox:
    created: list[dict] = []
    killed: list[str] = []

    def __init__(self, executions):
        self.sandbox_id = f"sbx-{len(FakeSandbox.created) - 1}"
        self._executions = list(executions)
        self.codes: list[str] = []

    @classmethod
    def reset(cls, executions):
        cls.created = []
        cls.killed = []
        cls.executions = executions

    @classmethod
    async def create(cls, template, **kwargs):
        cls.created.append({"template": template, **kwargs})
        return cls(cls.executions)

    @staticmethod
    async def kill(sandbox_id):
        FakeSandbox.killed.append(sandbox_id)
        return True

    async def run_code(self, code, timeout=None):
        self.codes.append(code)
        result = self._executions.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


@pytest.fixture
def fake_sdk(monkeypatch):
    def install(executions):
        FakeSandbox.reset(executions)
        monkeypatch.setattr(blinkvm_module, "AsyncSandbox", FakeSandbox)
        monkeypatch.setattr(blinkvm_module, "SandboxError", FakeSandboxError)

    return install


def test_blinkvm_python_tool_execute_raises_not_implemented():
    tool = BlinkVMPythonTool(debug_mode=True)

    with pytest.raises(NotImplementedError, match="aexecute"):
        tool.execute({"code": "print(1)"})


@pytest.mark.asyncio
async def test_blinkvm_python_tool_reuses_one_sandbox(fake_sdk):
    fake_sdk([_execution(), _execution(stdout=["5\n"])])
    tool = BlinkVMPythonTool(timeout=12)

    first = await tool.aexecute({"code": "x = 5"})
    second = await tool.aexecute({"code": "print(x)"})
    await tool.aclose()

    assert first == ("", ToolCallStatus.SUCCESS)
    assert second == ("5", ToolCallStatus.SUCCESS)
    assert len(FakeSandbox.created) == 1
    assert FakeSandbox.created[0]["template"] == "code-interpreter-v1"
    assert FakeSandbox.killed == ["sbx-0"]


@pytest.mark.asyncio
async def test_blinkvm_python_tool_returns_last_expression(fake_sdk):
    fake_sdk([_execution(stdout=["hi\n"], text="4")])
    tool = BlinkVMPythonTool()

    result, status = await tool.aexecute({"code": "print('hi')\n2 + 2"})
    await tool.aclose()

    assert status == ToolCallStatus.SUCCESS
    assert result == "hi\n4"


@pytest.mark.asyncio
async def test_blinkvm_python_tool_formats_runtime_error(fake_sdk):
    error = SimpleNamespace(
        name="ZeroDivisionError",
        value="division by zero",
        traceback="ZeroDivisionError: division by zero",
    )
    fake_sdk([_execution(stdout=["before\n"], error=error)])
    tool = BlinkVMPythonTool()

    result, status = await tool.aexecute({"code": "print('before')\n1 / 0"})
    await tool.aclose()

    assert status == ToolCallStatus.ERROR
    assert result.splitlines() == [
        "before",
        "Traceback (most recent call last):",
        "ZeroDivisionError: division by zero",
    ]


@pytest.mark.asyncio
async def test_blinkvm_python_tool_returns_sdk_errors(fake_sdk):
    fake_sdk([FakeSandboxError("sandbox is gone")])
    tool = BlinkVMPythonTool()

    result, status = await tool.aexecute({"code": "print(1)"})
    await tool.aclose()

    assert status == ToolCallStatus.ERROR
    assert result == "sandbox is gone"


def test_blinkvm_python_tool_close_without_loop(fake_sdk):
    fake_sdk([_execution(stdout=["1\n"])])
    tool = BlinkVMPythonTool()

    asyncio.run(tool.aexecute({"code": "print(1)"}))
    tool.close()

    assert FakeSandbox.killed == ["sbx-0"]


@pytest.mark.asyncio
async def test_blinkvm_python_tool_debug_mode_creates_no_sandbox(fake_sdk):
    fake_sdk([])
    tool = BlinkVMPythonTool(debug_mode=True)

    result, status = await tool.aexecute({"code": "print(1)"})
    await tool.aclose()

    assert (result, status) == ("dummy python output", ToolCallStatus.SUCCESS)
    assert FakeSandbox.created == []


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_blinkvm_credentials(), reason="BLINK_SANDBOX_API_KEY is required"
)
@pytest.mark.asyncio
async def test_blinkvm_python_tool_live_state_and_errors():
    tool = BlinkVMPythonTool()

    try:
        first_result, first_status = await tool.aexecute({"code": "x = 5"})
        second_result, second_status = await tool.aexecute({"code": "print(x)"})
        error_result, error_status = await tool.aexecute({"code": "1 / 0"})
    finally:
        await asyncio.to_thread(tool.close)

    assert first_status == ToolCallStatus.SUCCESS
    assert first_result == ""
    assert second_status == ToolCallStatus.SUCCESS
    assert "5" in second_result
    assert error_status == ToolCallStatus.ERROR
    assert "ZeroDivisionError" in error_result


@pytest.mark.skipif(not _has_blinkvm_sdk(), reason="blinkvm package is required")
def test_tool_registry_enables_blinkvm_python():
    registry = ToolRegistry(enabled_tools="blinkvm_python", debug_mode=True)

    assert registry.get_enabled_tools() == [ToolType.BLINKVM_PYTHON]
    assert ToolType.BLINKVM_PYTHON in registry.get_tool_markers()


def test_tool_registry_rejects_blinkvm_with_local_python():
    with pytest.raises(ValueError, match="enable only one Python backend"):
        ToolRegistry(enabled_tools="python;blinkvm_python", debug_mode=True)
