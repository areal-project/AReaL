# SPDX-License-Identifier: Apache-2.0

import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil
import pytest

SUPERVISOR = (
    Path(__file__).resolve().parents[2] / "areal/infra/utils/process_supervisor.py"
)
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux subreaper")

# Double-fork and setsid reproduce workers that escape process-group cleanup.
WORKER = """
import json, os, signal, sys, time
from pathlib import Path
path, mode = sys.argv[1:]
if os.fork() == 0:
    os.setsid()
    if os.fork() != 0:
        os._exit(0)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    Path(path).write_text(json.dumps({'worker': int(os.environ['WORKER_PID']), 'orphan': os.getpid()}))
    while True:
        signal.pause()
os.wait()
while not Path(path).exists():
    time.sleep(0.01)
if mode == 'exit':
    sys.exit(7)
while True:
    signal.pause()
"""


def _wait_for_file(path):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError:
                pass
        time.sleep(0.01)
    raise AssertionError("worker did not publish its PID")


@pytest.mark.parametrize("stopping", [False, True])
def test_supervisor_reaps_worker_tree_when_launcher_is_killed(tmp_path, stopping):
    pid_file = tmp_path / "pids.json"
    worker = "import os; os.environ['WORKER_PID'] = str(os.getpid());\n" + WORKER
    launcher = """
import os, subprocess, sys, time
owner_read, owner_write = os.pipe()
command = [sys.executable, sys.argv[1], "--owner-fd", str(owner_read), "--",
           sys.executable, "-c", sys.argv[2], sys.argv[3], "wait"]
supervisor = subprocess.Popen(command, pass_fds=(owner_read,))
os.close(owner_read)
print(supervisor.pid, flush=True)
time.sleep(30)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", launcher, str(SUPERVISOR), worker, str(pid_file)],
        stdout=subprocess.PIPE,
        text=True,
    )
    pids = {}
    supervisor = None
    try:
        pids = _wait_for_file(pid_file)
        supervisor = psutil.Process(int(process.stdout.readline()))
        assert process.poll() is None
        if stopping:
            supervisor.terminate()
            time.sleep(1.2)
            # A live launcher still gets the normal graceful timeout.
            assert psutil.pid_exists(pids["orphan"])
        process.kill()
        assert process.wait(timeout=5) == -signal.SIGKILL
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline and any(
            psutil.pid_exists(pid) for pid in pids.values()
        ):
            time.sleep(0.02)
        assert not psutil.pid_exists(pids["orphan"])
        assert not psutil.pid_exists(pids["worker"])
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        if supervisor is not None:
            try:
                supervisor.terminate()
            except psutil.NoSuchProcess:
                pass
        for pid in pids.values():
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass


def test_supervisor_skips_launch_when_owner_pipe_is_already_closed(tmp_path):
    owner_read, owner_write = os.pipe()
    os.close(owner_write)
    marker = tmp_path / "started"
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SUPERVISOR),
                "--owner-fd",
                str(owner_read),
                "--",
                sys.executable,
                "-c",
                "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()",
                str(marker),
            ],
            pass_fds=(owner_read,),
            timeout=5,
        )
    finally:
        os.close(owner_read)
    assert result.returncode == 128 + signal.SIGTERM
    assert not marker.exists()


@pytest.mark.parametrize("shutdown", ["exit", "worker_kill", "term", "int", "hup"])
def test_supervisor_cleans_daemonized_descendants_and_preserves_status(
    tmp_path, shutdown
):
    """Detached TERM-resistant descendants are killed and reaped on every exit."""
    pid_file = tmp_path / "pids.json"
    worker = "import os; os.environ['WORKER_PID'] = str(os.getpid());\n" + WORKER
    mode = "exit" if shutdown == "exit" else "wait"
    # Matching Slurm environments must not cause an unrelated process to be killed.
    env = dict(os.environ, SLURM_JOB_ID="supervisor-test")
    outsider = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(30)"], env=env
    )
    process = subprocess.Popen(
        [
            sys.executable,
            str(SUPERVISOR),
            "--shutdown-timeout",
            "0.2",
            "--",
            sys.executable,
            "-c",
            worker,
            str(pid_file),
            mode,
        ],
        env=env,
    )
    pids = {}
    try:
        pids = _wait_for_file(pid_file)
        if shutdown == "worker_kill":
            os.kill(pids["worker"], signal.SIGKILL)
            expected = 137
        elif shutdown == "exit":
            expected = 7
        else:
            signum = {
                "term": signal.SIGTERM,
                "int": signal.SIGINT,
                "hup": signal.SIGHUP,
            }[shutdown]
            process.send_signal(signum)
            expected = 128 + signum
        assert process.wait(timeout=5) == expected
        assert not psutil.pid_exists(pids["orphan"])
        assert not psutil.pid_exists(pids["worker"])
        assert outsider.poll() is None
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        for pid in pids.values():
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass
        outsider.terminate()
        outsider.wait(timeout=5)


def test_supervisor_cleans_children_created_during_shutdown(tmp_path):
    """A TERM handler cannot leave a newly created, detached child behind."""
    pid_file = tmp_path / "pids.json"
    ready_file = tmp_path / "ready.json"
    worker = """
import json, os, signal, sys
from pathlib import Path
def on_term(signum, frame):
    if os.fork() == 0:
        os.setsid()
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        Path(sys.argv[1]).write_text(json.dumps({'orphan': os.getpid()}))
        while True:
            signal.pause()
    sys.exit(0)
signal.signal(signal.SIGTERM, on_term)
Path(sys.argv[2]).write_text('{}')
while True:
    signal.pause()
"""
    process = subprocess.Popen(
        [
            sys.executable,
            str(SUPERVISOR),
            "--shutdown-timeout",
            "0.3",
            "--",
            sys.executable,
            "-c",
            worker,
            str(pid_file),
            str(ready_file),
        ]
    )
    pids = {}
    try:
        _wait_for_file(ready_file)
        process.terminate()
        pids = _wait_for_file(pid_file)
        assert process.wait(timeout=5) == 143
        assert not psutil.pid_exists(pids["orphan"])
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
        for pid in pids.values():
            try:
                psutil.Process(pid).kill()
            except psutil.NoSuchProcess:
                pass


def test_supervisor_preserves_output_environment_and_success():
    result = subprocess.run(
        [
            sys.executable,
            str(SUPERVISOR),
            "--",
            sys.executable,
            "-c",
            "import os,sys; sys.stdout.write(os.environ['SUPERVISOR_VALUE']); sys.stderr.write('error-stream')",
        ],
        env=dict(os.environ, SUPERVISOR_VALUE="space ' quote"),
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0
    assert result.stdout == "space ' quote"
    assert result.stderr == "error-stream"


def test_supervised_streaming_preserves_worker_failure(tmp_path):
    from areal.infra.utils.proc import run_with_streaming_logs

    log = tmp_path / "worker.log"
    reader, writer = os.pipe()
    try:
        process = run_with_streaming_logs(
            [sys.executable, "-c", "print('worker failed'); raise SystemExit(7)"],
            log,
            tmp_path / "merged.log",
            "actor",
            owner_fd=reader,
            stdout=subprocess.DEVNULL,
        )
        assert process.wait(timeout=5) == 7
        assert "worker failed" in log.read_text()
    finally:
        os.close(reader)
        os.close(writer)


def test_guard_exit_reported_while_descendant_holds_log_pipe(tmp_path):
    from areal.infra.utils.proc import run_with_streaming_logs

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
