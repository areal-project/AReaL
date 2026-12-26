from __future__ import annotations

import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from areal.infra.utils.proc import (
    build_streaming_log_cmd,
    build_supervised_cmd,
    run_with_streaming_logs,
)

MODULE = "areal.infra.utils.proc"


def test_supervised_command_quotes_arguments_without_importing_framework(tmp_path):
    # A package that cannot be imported verifies the lightweight bootstrap path.
    package = tmp_path / "areal"
    supervisor = package / "infra/utils/process_supervisor.py"
    supervisor.parent.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('framework imported')")
    shutil.copyfile(
        Path(__file__).resolve().parents[2] / "areal/infra/utils/process_supervisor.py",
        supervisor,
    )
    command = build_supervised_cmd(
        [
            sys.executable,
            "-c",
            "import sys; sys.stdout.write(sys.argv[1]); sys.exit(9)",
            "spaces ' and $(literal)",
        ],
        sys.executable,
    )
    result = subprocess.run(
        ["bash", "-c", command],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(tmp_path)),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 9, result.stderr
    assert result.stdout == "spaces ' and $(literal)"
    assert result.stderr == ""


def _target_command(shell_command: str) -> str:
    return shell_command.removeprefix("set -o pipefail; ").split(" 2>&1", maxsplit=1)[0]


def test_build_streaming_log_cmd_regular_env_uses_target_stdbuf(monkeypatch):
    """Regular targets retain line buffering and quote environment values."""
    monkeypatch.delenv("LD_PRELOAD", raising=False)

    with patch(f"{MODULE}.shutil.which", return_value="/usr/bin/stdbuf"):
        command = build_streaming_log_cmd(
            ["python", "worker.py"],
            "/tmp/worker.log",
            "/tmp/merged.log",
            "actor",
            env_vars={"WORKER_LABEL": "actor one"},
        )

    assert (
        _target_command(command)
        == "WORKER_LABEL='actor one' stdbuf -oL python worker.py"
    )
    assert "stdbuf -oL sed" in command


def test_build_streaming_log_cmd_command_preload_skips_target_stdbuf(monkeypatch):
    """A command-prefixed preload reaches the target without libstdbuf."""
    monkeypatch.delenv("LD_PRELOAD", raising=False)

    with patch(f"{MODULE}.shutil.which", return_value="/usr/bin/stdbuf"):
        command = build_streaming_log_cmd(
            ["python", "worker.py"],
            "/tmp/worker.log",
            "/tmp/merged.log",
            "actor",
            env_vars={
                "LD_PRELOAD": "/opt/tms hooks/tms preload.so",
                "WORKER_LABEL": "actor one",
            },
        )

    assert _target_command(command) == (
        "LD_PRELOAD='/opt/tms hooks/tms preload.so' "
        "WORKER_LABEL='actor one' python worker.py"
    )
    assert "stdbuf -oL sed" in command


def test_build_streaming_log_cmd_empty_preload_still_skips_target_stdbuf(
    monkeypatch,
):
    """An explicitly empty preload is still treated as caller-owned state."""
    monkeypatch.delenv("LD_PRELOAD", raising=False)

    with patch(f"{MODULE}.shutil.which", return_value="/usr/bin/stdbuf"):
        command = build_streaming_log_cmd(
            ["python", "worker.py"],
            "/tmp/worker.log",
            "/tmp/merged.log",
            "actor",
            env_vars={"LD_PRELOAD": ""},
        )

    assert _target_command(command) == "LD_PRELOAD='' python worker.py"
    assert "stdbuf -oL sed" in command


def test_run_with_streaming_logs_popen_preload_skips_target_stdbuf(monkeypatch):
    """A preload supplied through Popen's environment is preserved unchanged."""
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    child_env = {
        "LD_PRELOAD": "/opt/tms/torch_memory_saver.so",
        "WORKER_LABEL": "actor",
    }

    with (
        patch(f"{MODULE}.shutil.which", return_value="/usr/bin/stdbuf"),
        patch(f"{MODULE}.subprocess.Popen", return_value=Mock()) as mock_popen,
    ):
        run_with_streaming_logs(
            ["python", "worker.py"],
            "/tmp/worker.log",
            "/tmp/merged.log",
            "actor",
            env=child_env,
        )

    command = mock_popen.call_args.args[0]
    assert _target_command(command) == "python worker.py"
    assert "stdbuf -oL sed" in command
    assert mock_popen.call_args.kwargs["env"] is child_env


def test_run_with_streaming_logs_command_preload_skips_target_stdbuf(monkeypatch):
    """A LocalScheduler-style command preload reaches the target unchanged."""
    monkeypatch.delenv("LD_PRELOAD", raising=False)
    command_env = {"LD_PRELOAD": "/opt/tms/torch_memory_saver.so"}

    with (
        patch(f"{MODULE}.shutil.which", return_value="/usr/bin/stdbuf"),
        patch(f"{MODULE}.subprocess.Popen", return_value=Mock()) as mock_popen,
    ):
        run_with_streaming_logs(
            ["python", "worker.py"],
            "/tmp/worker.log",
            "/tmp/merged.log",
            "actor",
            env_vars_in_cmd=command_env,
        )

    command = mock_popen.call_args.args[0]
    assert _target_command(command) == (
        "LD_PRELOAD=/opt/tms/torch_memory_saver.so python worker.py"
    )
    assert "stdbuf -oL sed" in command
    assert mock_popen.call_args.kwargs["env"] is None


def test_run_with_streaming_logs_inherited_preload_skips_target_stdbuf(
    monkeypatch,
):
    """A default Popen environment accounts for the parent's preload."""
    monkeypatch.setenv("LD_PRELOAD", "/opt/tms/torch_memory_saver.so")

    with (
        patch(f"{MODULE}.shutil.which", return_value="/usr/bin/stdbuf"),
        patch(f"{MODULE}.subprocess.Popen", return_value=Mock()) as mock_popen,
    ):
        run_with_streaming_logs(
            ["python", "worker.py"],
            "/tmp/worker.log",
            "/tmp/merged.log",
            "actor",
        )

    command = mock_popen.call_args.args[0]
    assert _target_command(command) == "python worker.py"
    assert "stdbuf -oL sed" in command
    assert mock_popen.call_args.kwargs["env"] is None


def test_run_with_streaming_logs_empty_env_does_not_inherit_parent_preload(
    monkeypatch,
):
    """An explicit empty Popen environment remains isolated from its parent."""
    monkeypatch.setenv("LD_PRELOAD", "/opt/tms/torch_memory_saver.so")
    child_env: dict[str, str] = {}

    with (
        patch(f"{MODULE}.shutil.which", return_value="/usr/bin/stdbuf"),
        patch(f"{MODULE}.subprocess.Popen", return_value=Mock()) as mock_popen,
    ):
        run_with_streaming_logs(
            ["python", "worker.py"],
            "/tmp/worker.log",
            "/tmp/merged.log",
            "actor",
            env=child_env,
        )

    command = mock_popen.call_args.args[0]
    assert _target_command(command) == "stdbuf -oL python worker.py"
    assert "stdbuf -oL sed" in command
    assert mock_popen.call_args.kwargs["env"] is child_env


def test_build_streaming_log_cmd_without_stdbuf_preserves_fallback(monkeypatch):
    """Systems without stdbuf retain the existing unbuffered shell pipeline."""
    monkeypatch.delenv("LD_PRELOAD", raising=False)

    with patch(f"{MODULE}.shutil.which", return_value=None):
        command = build_streaming_log_cmd(
            ["python", "worker.py"],
            "/tmp/worker.log",
            "/tmp/merged.log",
            "actor",
        )

    assert _target_command(command) == "python worker.py"
    assert "stdbuf" not in command


def test_streaming_logs_preserves_worker_failure_exit_code(tmp_path):
    with (tmp_path / "stdout").open("w") as output:
        process = run_with_streaming_logs(
            [sys.executable, "-c", "raise SystemExit(7)"],
            tmp_path / "worker.log",
            tmp_path / "merged.log",
            "rollout",
            stdout=output,
        )
        assert process.wait(timeout=5) == 7


@pytest.mark.skipif(sys.platform != "linux", reason="Linux process supervision")
def test_guard_exit_reported_while_descendant_holds_log_pipe(tmp_path):
    target = tmp_path / "pid"
    cmd = [
        sys.executable,
        "-c",
        """
import os, signal, subprocess, sys, time
from pathlib import Path
subprocess.Popen([sys.executable, "-c", "import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)"])
Path(sys.argv[1]).write_text(str(os.getpid()))
time.sleep(30)
""",
        str(target),
    ]
    role_log = tmp_path / "role.log"
    with tempfile.TemporaryFile() as status, tempfile.TemporaryFile() as output:
        process = run_with_streaming_logs(
            cmd,
            role_log,
            tmp_path / "merged.log",
            "rollout",
            stdout=output,
            status_fd=status.fileno(),
        )
        try:
            deadline = time.monotonic() + 10
            while not (
                target.exists()
                and role_log.exists()
                and "ready" in role_log.read_text()
            ):
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.01)
            pid = int(target.read_text())
            os.kill(pid, signal.SIGKILL)
            while not (record := os.pread(status.fileno(), 8, 0)):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert struct.unpack("=ii", record) == (pid, -signal.SIGKILL)
            assert process.poll() is None
        finally:
            assert process.wait(timeout=10) == 128 + signal.SIGKILL
