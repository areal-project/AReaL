# SPDX-License-Identifier: Apache-2.0

"""Integration and unit tests for the synchronous Daytona runner."""

from __future__ import annotations

import asyncio
import importlib.util
import os
from types import SimpleNamespace

import pytest

import areal.infra.sandbox._client as client_module
import areal.infra.sandbox._sdk as sdk_module
import areal.infra.sandbox.runner as runner_module
from areal.infra.sandbox import DaytonaRunner, DaytonaRunResult


def _has_daytona_sdk() -> bool:
    # daytona 0.x is still a top-level package (CI images pin 0.169.0) but has
    # no v2 API. Require daytona.v2 so those environments skip instead of failing.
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
    """Route DaytonaRunner to an in-memory Daytona v2 client."""
    import daytona

    from tests.infra.sandbox.daytona_fakes import FakeAsyncDaytona, FakeV2Client

    v2_client = FakeV2Client()
    monkeypatch.setattr(FakeAsyncDaytona, "v2_client", v2_client)
    monkeypatch.setattr(client_module, "AsyncDaytona", FakeAsyncDaytona)
    monkeypatch.setattr(client_module, "DaytonaConfig", daytona.DaytonaConfig)
    monkeypatch.setattr(sdk_module, "_IMAGE_IDS", {})
    return v2_client


def test_run_result_fields_round_trip():
    result = DaytonaRunResult(
        stdout="x",
        stderr="",
        exit_code=0,
        charts=[],
        error=None,
    )

    assert result.stdout == "x"
    assert result.stderr == ""
    assert result.exit_code == 0
    assert result.charts == []
    assert result.error is None


def test_runner_raises_clear_error_when_daytona_missing(monkeypatch):
    def raise_import_error():
        raise ImportError("daytona is not installed")

    monkeypatch.setattr(runner_module, "_load_daytona_sdk", raise_import_error)

    with pytest.raises(ImportError, match="daytona"):
        DaytonaRunner()


@requires_daytona_sdk
def test_runner_rejects_snapshot_and_image():
    with pytest.raises(ValueError, match="either snapshot or image"):
        DaytonaRunner(snapshot="my-image", image="python:3.12")


@requires_daytona_sdk
def test_runner_creates_v2_sandbox_with_lifecycle_and_network_policy(fake_daytona):
    from daytona.v2 import Resources

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.append(interpreter_result(stdout="hello\n"))
    resources = Resources(cpu=1, memory_mib=2048)

    with DaytonaRunner(
        snapshot="my-image",
        resources=resources,
        env_vars={"A": "1"},
        network_block_all=True,
        labels={"purpose": "test"},
        lifetime_seconds=7200,
        region="us",
    ) as runner:
        result = runner.run("print('hello')", timeout=5)

    image, kwargs = fake_daytona.create_calls[0]
    assert image == "my-image"
    assert kwargs["resources"] is resources
    assert kwargs["env"] == {"A": "1"}
    assert kwargs["labels"] == {"purpose": "test"}
    assert kwargs["network_policy"] == {"block_all": True}
    assert kwargs["lifecycle_policy"] == {
        "timeout_seconds": 7200,
        "on_timeout": "delete",
    }
    assert kwargs["persistent"] is False
    assert kwargs["region"] == "us"
    assert kwargs["idempotency_key"]
    assert result == DaytonaRunResult(stdout="hello\n", exit_code=0)
    assert fake_daytona.deleted == ["sbx_fake1"]


@requires_daytona_sdk
def test_runner_runs_each_call_in_isolated_context(fake_daytona):
    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.extend(
        [interpreter_result(stdout="1\n"), interpreter_result(stdout="2\n")]
    )

    with DaytonaRunner(language="javascript") as runner:
        runner.run("console.log(1)")
        runner.run("console.log(2)", timeout=3)

    assert len(fake_daytona.create_calls) == 1
    image, kwargs = fake_daytona.create_calls[0]
    assert image is None
    assert "network_policy" not in kwargs
    assert [kwargs for _, kwargs in fake_daytona.created[0].run_calls] == [
        {"language": "javascript", "isolated": True, "timeout": 30},
        {"language": "javascript", "isolated": True, "timeout": 3},
    ]
    assert fake_daytona.deleted == ["sbx_fake1"]


@requires_daytona_sdk
def test_runner_pulls_registry_image_once(fake_daytona):
    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.extend([interpreter_result(), interpreter_result()])

    for _ in range(2):
        with DaytonaRunner(image="python:3.12") as runner:
            runner.run("pass")

    assert [pull[0] for pull in fake_daytona.images.pulls] == ["python:3.12"]
    assert [call[0] for call in fake_daytona.create_calls] == [
        "img_pulled1",
        "img_pulled1",
    ]


@requires_daytona_sdk
def test_runner_builds_image_builder_and_waits_until_ready(fake_daytona):
    from daytona.v2 import ImageBuilder

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.append(interpreter_result())
    builder = ImageBuilder.debian_slim("3.12").pip_install("matplotlib")

    with DaytonaRunner(image=builder) as runner:
        runner.run("pass")

    assert fake_daytona.images.builds[0][0] is builder
    assert fake_daytona.images.gets[0][0] == "img_built1"
    assert fake_daytona.images.gets[0][1]["wait"] == "ready"
    assert fake_daytona.create_calls[0][0] == "img_built1"


def test_has_daytona_sdk_requires_v2_api(monkeypatch):
    real_find_spec = importlib.util.find_spec

    def find_spec_without_v2(name, *args, **kwargs):
        if name == "daytona.v2":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec_without_v2)

    assert _has_daytona_sdk() is False


@requires_daytona_sdk
def test_runner_rebuilds_image_when_local_dir_contents_differ(fake_daytona, tmp_path):
    from daytona.v2 import ImageBuilder

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    (first_dir / "app.py").write_text("print(1)\n")
    (second_dir / "app.py").write_text("print(2)\n")
    first = ImageBuilder.from_registry("python:3.12").add_local_dir(first_dir, "/app")
    second = ImageBuilder.from_registry("python:3.12").add_local_dir(second_dir, "/app")
    assert first.to_dockerfile() == second.to_dockerfile()

    fake_daytona.results.extend([interpreter_result(), interpreter_result()])
    with DaytonaRunner(image=first) as runner:
        runner.run("pass")
    with DaytonaRunner(image=second) as runner:
        runner.run("pass")

    assert len(fake_daytona.images.builds) == 2
    assert [call[0] for call in fake_daytona.create_calls] == [
        "img_built1",
        "img_built2",
    ]


@requires_daytona_sdk
def test_runner_rebuilds_image_when_local_file_contents_change(fake_daytona, tmp_path):
    from daytona.v2 import ImageBuilder

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    source = tmp_path / "data.txt"
    source.write_text("one\n")
    builder = ImageBuilder.from_registry("python:3.12").add_local_file(
        source, "/app/data.txt"
    )

    fake_daytona.results.extend(
        [interpreter_result(), interpreter_result(), interpreter_result()]
    )
    with DaytonaRunner(image=builder) as runner:
        runner.run("pass")
    with DaytonaRunner(image=builder) as runner:
        runner.run("pass")

    source.write_text("two\n")
    rebuilt = ImageBuilder.from_registry("python:3.12").add_local_file(
        source, "/app/data.txt"
    )
    with DaytonaRunner(image=rebuilt) as runner:
        runner.run("pass")

    assert len(fake_daytona.images.builds) == 2
    assert [call[0] for call in fake_daytona.create_calls] == [
        "img_built1",
        "img_built1",
        "img_built2",
    ]


@requires_daytona_sdk
def test_runner_rebuilds_image_when_requirements_files_differ(fake_daytona, tmp_path):
    from daytona.v2 import ImageBuilder

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    first_req = tmp_path / "a" / "requirements.txt"
    second_req = tmp_path / "b" / "requirements.txt"
    first_req.parent.mkdir()
    second_req.parent.mkdir()
    first_req.write_text("numpy\n")
    second_req.write_text("pandas\n")
    first = ImageBuilder.from_registry("python:3.12").pip_install_from_requirements(
        first_req
    )
    second = ImageBuilder.from_registry("python:3.12").pip_install_from_requirements(
        second_req
    )
    assert first.to_dockerfile() == second.to_dockerfile()

    fake_daytona.results.extend([interpreter_result(), interpreter_result()])
    with DaytonaRunner(image=first) as runner:
        runner.run("pass")
    with DaytonaRunner(image=second) as runner:
        runner.run("pass")

    assert len(fake_daytona.images.builds) == 2


@requires_daytona_sdk
def test_runner_maps_interpreter_error(fake_daytona):
    from daytona.v2 import InterpreterError

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.append(
        interpreter_result(
            stdout="before\n",
            exit_code=1,
            error=InterpreterError(
                name="ValueError",
                value="x",
                traceback=(
                    "\x1b[31m" + "-" * 75 + "\x1b[39m",
                    "\x1b[31mValueError\x1b[39m    Traceback (most recent call last)",
                    "Cell In[1], line 1\n----> 1 raise ValueError('x')",
                    "\x1b[31mValueError\x1b[39m: x",
                ),
            ),
        )
    )
    stderr_chunks: list[str] = []

    with DaytonaRunner() as runner:
        result = runner.run("raise ValueError('x')", on_stderr=stderr_chunks.append)

    assert result.exit_code == 1
    assert result.error == "ValueError: x"
    assert result.stdout == "before\n"
    assert result.stderr == (
        "Traceback (most recent call last):\n"
        "Cell In[1], line 1\n"
        "----> 1 raise ValueError('x')\n"
        "ValueError: x"
    )
    assert stderr_chunks == [result.stderr]


@requires_daytona_sdk
def test_runner_maps_interrupted_run_to_timeout_exit_code(fake_daytona, monkeypatch):
    from tests.infra.sandbox.daytona_fakes import interpreter_result

    clock = iter([100.0, 102.5])
    monkeypatch.setattr(
        runner_module, "time", SimpleNamespace(monotonic=lambda: next(clock))
    )
    fake_daytona.results.append(
        interpreter_result(stderr="\nKeyboardInterrupt\n\n", exit_code=1)
    )

    with DaytonaRunner() as runner:
        result = runner.run("import time; time.sleep(10)", timeout=2)

    assert result.exit_code == 124
    assert result.error == "Execution timed out after 2 seconds"
    assert result.stderr == "Execution timed out after 2 seconds"


@requires_daytona_sdk
@pytest.mark.parametrize(
    ("value", "exit_code", "error"),
    [("3", 3, "SystemExit: 3"), ("0", 0, None), ("None", 0, None)],
)
def test_runner_maps_system_exit_to_exit_code(fake_daytona, value, exit_code, error):
    from daytona.v2 import InterpreterError

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.append(
        interpreter_result(
            exit_code=1, error=InterpreterError(name="SystemExit", value=value)
        )
    )

    with DaytonaRunner() as runner:
        result = runner.run("import sys; sys.exit()")

    assert result.exit_code == exit_code
    assert result.error == error


@requires_daytona_sdk
def test_runner_maps_queued_timeout_to_timeout_exit_code(fake_daytona):
    from tests.infra.sandbox.daytona_fakes import interpreter_result

    fake_daytona.results.append(interpreter_result(reason="timed_out", exit_code=None))

    with DaytonaRunner() as runner:
        result = runner.run("pass", timeout=1)

    assert result.exit_code == 124


@requires_daytona_sdk
def test_runner_maps_sdk_errors(fake_daytona):
    from daytona.v2 import ClientTimeoutError, KernelUnavailableError

    fake_daytona.results.extend(
        [
            KernelUnavailableError("kernel unavailable", status_code=503),
            ClientTimeoutError("client timeout"),
        ]
    )

    with DaytonaRunner() as runner:
        unavailable = runner.run("pass")
        timed_out = runner.run("pass")

    assert unavailable.exit_code == 1
    assert "kernel unavailable" in unavailable.error
    assert timed_out.exit_code == 124


@requires_daytona_sdk
def test_runner_returns_image_outputs_as_charts(fake_daytona):
    from daytona.v2 import InterpreterOutput

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    chart = InterpreterOutput(
        data={"image/png": "iVBORw0KGgo=", "text/plain": "<Figure>"},
        is_main_result=False,
        png="iVBORw0KGgo=",
        text="<Figure>",
    )
    text = InterpreterOutput(data={"text/plain": "42"}, is_main_result=True, text="42")
    fake_daytona.results.append(interpreter_result(results=(chart, text)))

    with DaytonaRunner() as runner:
        result = runner.run("plt.show()")

    assert result.charts == [chart]
    assert result.charts[0].png == "iVBORw0KGgo="


@requires_daytona_sdk
def test_runner_retries_transient_create_with_same_idempotency_key(
    fake_daytona, monkeypatch
):
    from daytona.v2 import ServiceUnavailableError

    from tests.infra.sandbox.daytona_fakes import interpreter_result

    monkeypatch.setattr(sdk_module, "_CREATE_RETRY_MAX_DELAY_SECONDS", 0.0)
    fake_daytona.create_errors.append(
        ServiceUnavailableError("unavailable", status_code=503)
    )
    fake_daytona.results.append(interpreter_result())

    with DaytonaRunner() as runner:
        runner.run("pass")

    keys = [call[1]["idempotency_key"] for call in fake_daytona.create_calls]
    assert len(keys) == 2
    assert keys[0] == keys[1]


@requires_daytona_sdk
def test_runner_deletes_sandbox_that_fails_to_start(fake_daytona):
    from daytona.v2 import RequestTimeoutError

    fake_daytona.wait_error = RequestTimeoutError("not started", status_code=408)
    runner = DaytonaRunner()

    with pytest.raises(RequestTimeoutError):
        runner.start()

    assert fake_daytona.created[0].deleted
    assert fake_daytona.deleted == []


@requires_daytona_sdk
@pytest.mark.asyncio
async def test_acreate_sandbox_deletes_sandbox_when_wait_is_cancelled(fake_daytona):
    fake_daytona.hang_on_wait = True
    task = asyncio.create_task(
        sdk_module.acreate_sandbox(
            fake_daytona,
            image=None,
            resources=None,
            env=None,
            labels=None,
            network_block_all=False,
            lifetime_seconds=60,
            persistent=False,
            region=None,
            create_timeout=5,
        )
    )

    while not fake_daytona.created:
        await asyncio.sleep(0)
    await fake_daytona.created[0].wait_started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert fake_daytona.created[0].deleted


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
def test_runner_runs_python_code():
    runner = DaytonaRunner()

    try:
        result = runner.run("print('hello')")
    finally:
        runner.close()

    assert result.exit_code == 0
    assert "hello" in result.stdout

    runner.close()


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
def test_runner_context_manager_cleans_up():
    with DaytonaRunner() as runner:
        result = runner.run("print('context manager')")

    assert result.exit_code == 0
    assert "context manager" in result.stdout


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
def test_runner_captures_runtime_error():
    with DaytonaRunner() as runner:
        result = runner.run("raise ValueError('x')")

    assert result.exit_code != 0
    assert result.error == "ValueError: x"


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
def test_runner_extracts_matplotlib_charts():
    from daytona.v2 import ImageBuilder

    code = """
import matplotlib.pyplot as plt
plt.plot([1, 2, 3], [3, 2, 1])
plt.title('chart')
plt.show()
"""
    # The platform default image does not ship matplotlib.
    image = ImageBuilder.debian_slim("3.12").pip_install("ipykernel", "matplotlib")

    with DaytonaRunner(image=image, create_timeout=300) as runner:
        result = runner.run(code)

    assert result.charts
    assert result.charts[0].png


@pytest.mark.integration
@pytest.mark.skipif(
    not _has_daytona_credentials(), reason="DAYTONA_API_KEY is required"
)
def test_runner_timeout_surfaces_as_error():
    with DaytonaRunner() as runner:
        result = runner.run("import time; time.sleep(10)", timeout=1)

    assert result.exit_code == 124
    assert result.error
