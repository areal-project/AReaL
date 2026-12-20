# SPDX-License-Identifier: Apache-2.0

"""In-memory fakes of the Daytona v2 SDK surface used by AReaL.

Every fake method binds its arguments against the real SDK signature, so a test
fails if AReaL calls the SDK with a parameter the installed version does not take.
Results use the real ``daytona.v2`` dataclasses.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import daytona
import daytona.v2 as sdk


@cache
def real_v2_classes() -> dict[str, type]:
    root = daytona.AsyncDaytona(daytona.DaytonaConfig(api_key="dtn_fake"))
    try:
        v2 = root.v2
        return {
            "client": type(v2),
            "images": type(v2.images),
            "sandbox": sdk.AsyncSandbox,
        }
    finally:
        # May be called from a running event loop; close on a private one.
        closer = threading.Thread(target=asyncio.run, args=(root.close(),))
        closer.start()
        closer.join()


def _bind(kind: str, method: str, *args: Any, **kwargs: Any) -> None:
    signature = inspect.signature(getattr(real_v2_classes()[kind], method))
    signature.bind(None, *args, **kwargs)


def interpreter_result(
    *,
    stdout: str = "",
    stderr: str = "",
    reason: str = "exited",
    exit_code: int | None = 0,
    error: sdk.InterpreterError | None = None,
    results: tuple[sdk.InterpreterOutput, ...] = (),
) -> sdk.InterpreterResult:
    return sdk.InterpreterResult(
        process=sdk.InterpreterProcess(
            reason=reason, exit_code=exit_code, process_id="p_fake"
        ),
        results=results,
        logs=sdk.InterpreterLogs(stdout=stdout, stderr=stderr),
        error=error,
    )


@dataclass
class FakeImage:
    id: str
    status: str = "ready"
    error: str | None = None


@dataclass
class FakeImages:
    pulls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    builds: list[tuple[Any, dict[str, Any]]] = field(default_factory=list)
    gets: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    async def pull(self, image: str, /, **kwargs: Any) -> FakeImage:
        _bind("images", "pull", image, **kwargs)
        self.pulls.append((image, kwargs))
        return FakeImage(id=f"img_pulled{len(self.pulls)}")

    async def build(self, builder: Any, /, **kwargs: Any) -> FakeImage:
        _bind("images", "build", builder, **kwargs)
        self.builds.append((builder, kwargs))
        return FakeImage(id=f"img_built{len(self.builds)}", status="building")

    async def get(self, image_id: str, /, **kwargs: Any) -> FakeImage:
        _bind("images", "get", image_id, **kwargs)
        self.gets.append((image_id, kwargs))
        return FakeImage(id=image_id)


class FakeSandbox:
    def __init__(self, sandbox_id: str, results: list[Any]):
        self.id = sandbox_id
        self.state = "started"
        self._results = results
        self.run_calls: list[tuple[str, dict[str, Any]]] = []
        self.wait_calls: list[dict[str, Any]] = []
        self.wait_error: BaseException | None = None
        self.wait_started = asyncio.Event()
        self.hang_on_wait = False
        self.deleted = False

    async def run_code(self, code: str, /, **kwargs: Any) -> sdk.InterpreterResult:
        _bind("sandbox", "run_code", code, **kwargs)
        self.run_calls.append((code, kwargs))
        result = self._results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    async def wait(self, **kwargs: Any) -> FakeSandbox:
        _bind("sandbox", "wait", **kwargs)
        self.wait_calls.append(kwargs)
        self.wait_started.set()
        if self.hang_on_wait:
            await asyncio.Future()
        if self.wait_error is not None:
            raise self.wait_error
        return self

    async def delete(self, **kwargs: Any) -> None:
        _bind("sandbox", "delete", **kwargs)
        self.deleted = True


class FakeV2Client:
    def __init__(self, results: list[Any] | None = None):
        self.images = FakeImages()
        self.results = results if results is not None else []
        self.create_calls: list[tuple[str | None, dict[str, Any]]] = []
        self.create_errors: list[BaseException] = []
        self.deleted: list[str] = []
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.created: list[FakeSandbox] = []
        self.wait_error: BaseException | None = None
        self.hang_on_wait = False

    async def create(self, image: str | None = None, /, **kwargs: Any) -> FakeSandbox:
        _bind("client", "create", image, **kwargs)
        self.create_calls.append((image, kwargs))
        if self.create_errors:
            raise self.create_errors.pop(0)
        sandbox = FakeSandbox(f"sbx_fake{len(self.sandboxes) + 1}", self.results)
        sandbox.wait_error = self.wait_error
        sandbox.hang_on_wait = self.hang_on_wait
        self.sandboxes[sandbox.id] = sandbox
        self.created.append(sandbox)
        return sandbox

    async def get(self, sandbox_id: str, /, **kwargs: Any) -> FakeSandbox:
        _bind("client", "get", sandbox_id, **kwargs)
        return self.sandboxes[sandbox_id]

    async def delete(self, sandbox: Any, /, **kwargs: Any) -> None:
        _bind("client", "delete", sandbox, **kwargs)
        sandbox_id = sandbox if isinstance(sandbox, str) else sandbox.id
        if sandbox_id not in self.sandboxes:
            raise sdk.NotFoundError("not found", status_code=404, code="NOT_FOUND")
        self.deleted.append(sandbox_id)
        self.sandboxes.pop(sandbox_id).deleted = True


class FakeAsyncDaytona:
    """Stands in for ``daytona.AsyncDaytona``; ``.v2`` is shared per test."""

    v2_client: FakeV2Client | None = None

    def __init__(self, config: Any = None):
        self.config = config
        self.v2 = FakeAsyncDaytona.v2_client or FakeV2Client()
        self.close_calls = 0

    async def close(self) -> None:
        self.close_calls += 1
