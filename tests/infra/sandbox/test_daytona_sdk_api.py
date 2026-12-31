# SPDX-License-Identifier: Apache-2.0

"""Check the installed Daytona SDK still provides the v2 API AReaL calls.

These tests import the real ``daytona`` package and make no network calls, so a
dependency update that removes or renames an API used by the sandbox backend
fails here instead of at runtime.
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest

from areal.infra.sandbox._sdk import load_daytona_v2

daytona = pytest.importorskip("daytona")
sdk = pytest.importorskip("daytona.v2")


def _parameters(function) -> set[str]:
    return set(inspect.signature(function).parameters)


def test_root_exports_client_config_and_shared_errors():
    for name in (
        "AsyncDaytona",
        "DaytonaConfig",
        "DaytonaError",
        "DaytonaNotFoundError",
        "DaytonaTimeoutError",
    ):
        assert hasattr(daytona, name), name

    fields = {field.name for field in dataclasses.fields(daytona.DaytonaConfig)}
    assert {"api_key", "request_timeout", "connection_pool_maxsize"} <= fields


def test_v2_exports_types_and_errors_used_by_areal():
    for name in (
        "AsyncSandbox",
        "ImageBuilder",
        "Resources",
        "InterpreterResult",
        "InterpreterOutput",
        "InterpreterError",
        "DaytonaError",
        "NotFoundError",
        "RateLimitError",
        "LimitExceededError",
        "ServiceUnavailableError",
        "NotSupportedError",
        "RequestTimeoutError",
        "SandboxCreateConnectionError",
        "SandboxCreateRequestTimeoutError",
        "SandboxTerminalStateError",
        "QueueTimeoutError",
    ):
        assert hasattr(sdk, name), name

    assert issubclass(sdk.NotFoundError, daytona.DaytonaNotFoundError)
    assert issubclass(sdk.ClientTimeoutError, daytona.DaytonaTimeoutError)
    assert issubclass(sdk.RequestTimeoutError, daytona.DaytonaTimeoutError)
    assert {"cpu", "memory_mib", "disk_mib"} <= {
        field.name for field in dataclasses.fields(sdk.Resources)
    }


def test_queue_timeout_error_is_a_timeout_that_names_the_sandbox():
    error = sdk.QueueTimeoutError(
        "sbx_1", "error", reason="queue_timed_out", operation="create"
    )

    assert isinstance(error, daytona.DaytonaTimeoutError)
    assert isinstance(error, sdk.SandboxTerminalStateError)
    assert (error.sandbox_id, error.reason) == ("sbx_1", "queue_timed_out")


def test_load_daytona_v2_rejects_sdk_without_queue_timeouts(monkeypatch):
    # SDK 2.0 to 2.19 have the v2 namespace but do not handle queued sandboxes.
    monkeypatch.delattr(sdk, "QueueTimeoutError")

    with pytest.raises(ImportError, match="daytona>=2.20,<3"):
        load_daytona_v2()


@pytest.mark.asyncio
async def test_v2_client_methods_take_areal_arguments():
    root = daytona.AsyncDaytona(daytona.DaytonaConfig(api_key="dtn_fake"))
    try:
        _assert_v2_client_methods(root.v2)
    finally:
        await root.close()


def _assert_v2_client_methods(v2_client) -> None:
    assert {
        "env",
        "labels",
        "resources",
        "persistent",
        "lifecycle_policy",
        "network_policy",
        "region",
        "idempotency_key",
        "wait_seconds",
        "create_timeout_seconds",
    } <= _parameters(v2_client.create)
    assert {"timeout"} <= _parameters(v2_client.delete)
    assert callable(v2_client.get)
    assert {"name", "region", "timeout"} <= _parameters(v2_client.images.pull)
    assert {"name", "region"} <= _parameters(v2_client.images.build)
    assert {"wait", "timeout"} <= _parameters(v2_client.images.get)


def test_sandbox_and_interpreter_result_shapes():
    assert {"language", "isolated", "timeout", "env"} <= _parameters(
        sdk.AsyncSandbox.run_code
    )
    assert {"until", "timeout"} <= _parameters(sdk.AsyncSandbox.wait)

    result_fields = {field.name for field in dataclasses.fields(sdk.InterpreterResult)}
    assert {"process", "results", "logs", "error"} <= result_fields
    assert {"reason", "exit_code"} <= {
        field.name for field in dataclasses.fields(sdk.InterpreterProcess)
    }
    assert {"stdout", "stderr"} <= {
        field.name for field in dataclasses.fields(sdk.InterpreterLogs)
    }
    assert {"name", "value", "traceback"} <= {
        field.name for field in dataclasses.fields(sdk.InterpreterError)
    }
    assert {"data", "png", "svg", "text"} <= {
        field.name for field in dataclasses.fields(sdk.InterpreterOutput)
    }


def test_image_builder_renders_dockerfile():
    builder = sdk.ImageBuilder.debian_slim("3.12").pip_install("matplotlib")

    assert "matplotlib" in builder.to_dockerfile()
