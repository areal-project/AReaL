# SPDX-License-Identifier: Apache-2.0
"""Local worker startup and readiness without subprocesses or GPUs."""

from unittest.mock import Mock, patch

import pytest

from areal.api import Job
from areal.infra.scheduler import local
from areal.infra.scheduler.exceptions import WorkerFailedError, WorkerTimeoutError


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    scheduler = local.LocalScheduler(
        gpu_devices=[0], log_dir=str(tmp_path), nfs_record_root=str(tmp_path)
    )
    ports = iter([[8000, 8001], [8002, 8003]])
    monkeypatch.setattr(local, "find_free_ports", lambda *a, **kw: next(ports))
    monkeypatch.setattr(local, "gethostip", lambda: "127.0.0.1")
    monkeypatch.setattr(local, "kill_process_tree", Mock())
    monkeypatch.setattr(local, "time", Mock())
    local.time.monotonic.return_value = 0.0
    local.time.time = local.time.monotonic

    def advance(delay):
        local.time.monotonic.return_value += delay
        if local.time.monotonic.return_value > 2:
            pytest.fail("readiness loop did not stop")

    local.time.sleep.side_effect = advance
    monkeypatch.setattr(
        local,
        "run_with_streaming_logs",
        Mock(
            side_effect=[
                Mock(pid=pid, poll=Mock(return_value=None)) for pid in (101, 102)
            ]
        ),
    )
    yield scheduler
    scheduler.delete_workers()


def test_create_workers_exit_before_configuration_cleans_up(scheduler):
    scheduler.exp_config = Mock()

    def fail_probe(info, **kwargs):
        info.process.poll.return_value = 1
        info.process.returncode = 1
        return False

    with patch.object(scheduler, "_is_worker_ready", side_effect=fail_probe):
        with pytest.raises(WorkerFailedError) as exc:
            scheduler.create_workers(Job(role="actor", replicas=1))

    assert exc.value.worker_id == "actor/0"
    assert exc.value.exit_code == 1
    assert "actor" not in scheduler._workers
    assert not scheduler._allocated_ports
    local.kill_process_tree.assert_called_once()


def test_create_workers_readiness_timeout_cleans_up(scheduler):
    scheduler.exp_config = Mock()
    scheduler.startup_timeout = 0.5
    with patch.object(local.requests, "get", return_value=Mock(status_code=503)) as get:
        with pytest.raises(WorkerTimeoutError) as exc:
            scheduler.create_workers(Job(role="actor", replicas=1))

    assert exc.value.timeout == 0.5
    assert get.call_args_list[0].kwargs["timeout"] == 0.5
    assert "actor" not in scheduler._workers
    assert not scheduler._allocated_ports


def test_get_workers_detects_ready_worker_exit_during_last_probe(scheduler):
    scheduler.create_workers(Job(role="actor", replicas=2))
    first, second = scheduler._workers["actor"]

    attempts = 0

    def probe(info, **kwargs):
        nonlocal attempts
        if info is second:
            attempts += 1
            if attempts == 1:
                return False
            first.process.poll.return_value = 1
        return True

    with patch.object(scheduler, "_is_worker_ready", side_effect=probe):
        with pytest.raises(WorkerFailedError) as exc:
            scheduler.get_workers("actor")

    assert exc.value.worker_id == "actor/0"


def test_get_workers_only_retries_pending_probes(scheduler):
    scheduler.create_workers(Job(role="actor", replicas=2))
    first, second = scheduler._workers["actor"]
    with patch.object(
        scheduler, "_is_worker_ready", side_effect=[True, False, True]
    ) as probe:
        assert scheduler.get_workers("actor") == [first.worker, second.worker]
    assert [call.args[0] for call in probe.call_args_list] == [first, second, second]
