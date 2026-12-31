import subprocess
from unittest import mock

import pytest
import requests

from areal.infra.launcher import sglang_server, vllm_server

MODULES = [sglang_server, vllm_server]


class _Clock:
    def __init__(self):
        self.now = 0.0

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _refuse_connections(max_calls=100):
    calls = {"n": 0}

    def _get(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] > max_calls:
            raise AssertionError("wait_for_server kept polling")
        raise requests.exceptions.ConnectionError("connection refused")

    return _get


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.__name__)
def test_wait_for_server_raises_when_process_exits(module, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(module.time, "time", clock.time)
    monkeypatch.setattr(module.time, "sleep", clock.sleep)
    monkeypatch.setattr(module.requests, "get", _refuse_connections())

    process = mock.Mock(spec=subprocess.Popen)
    process.pid = 4242
    process.poll.return_value = 1
    process.returncode = 1

    with pytest.raises(RuntimeError, match="exited with code 1"):
        module.wait_for_server("http://127.0.0.1:30000", process=process)


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.__name__)
def test_wait_for_server_timeout_applies_when_connection_refused(module, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(module.time, "time", clock.time)
    monkeypatch.setattr(module.time, "sleep", clock.sleep)
    monkeypatch.setattr(module.requests, "get", _refuse_connections())

    with pytest.raises(TimeoutError):
        module.wait_for_server("http://127.0.0.1:30000", timeout=10)


@pytest.mark.parametrize("module", MODULES, ids=lambda m: m.__name__)
def test_wait_for_server_returns_when_ready(module, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(module.time, "time", clock.time)
    monkeypatch.setattr(module.time, "sleep", clock.sleep)
    responses = iter(
        [
            requests.exceptions.ConnectionError("connection refused"),
            mock.Mock(status_code=503),
            mock.Mock(status_code=200),
        ]
    )

    def _get(*args, **kwargs):
        item = next(responses)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(module.requests, "get", _get)
    process = mock.Mock(spec=subprocess.Popen)
    process.poll.return_value = None

    module.wait_for_server("http://127.0.0.1:30000", timeout=10, process=process)
