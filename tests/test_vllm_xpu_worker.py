# SPDX-License-Identifier: Apache-2.0
"""vLLM worker selection and device offset on XPU.

``launch_server`` is exercised with the command builder and ``Popen`` mocked.
``ArealXPUWorker`` is imported against a stub of vLLM's ``XPUWorker``, so no
vLLM XPU build, GPU or server is needed.
"""

import importlib
import sys
import types
from unittest.mock import MagicMock, Mock

import pytest

from areal.engine import vllm_remote

_WORKER_MODULE = "areal.engine.vllm_ext.xpu_worker"


def _launched_args(monkeypatch, device_type, server_args):
    monkeypatch.setattr(vllm_remote, "current_platform", Mock(device_type=device_type))
    build_cmd = MagicMock(return_value=["vllm-server"])
    monkeypatch.setattr(vllm_remote.vLLMConfig, "build_cmd_from_args", build_cmd)
    monkeypatch.setattr(vllm_remote.subprocess, "Popen", MagicMock())

    vllm_remote.VLLMBackend().launch_server(dict(server_args))

    return build_cmd.call_args.args[0]


def test_launch_server_selects_areal_xpu_worker_on_xpu(monkeypatch):
    """Test that an XPU vLLM server is launched with ArealXPUWorker."""
    launched = _launched_args(monkeypatch, "xpu", {"port": 19000})

    assert launched["worker_cls"] == f"{_WORKER_MODULE}.ArealXPUWorker"
    assert launched["port"] == 19000


def test_launch_server_keeps_explicit_worker_cls_on_xpu(monkeypatch):
    """Test that a user-configured worker_cls wins over ArealXPUWorker."""
    launched = _launched_args(
        monkeypatch, "xpu", {"port": 19000, "worker_cls": "my.Worker"}
    )

    assert launched["worker_cls"] == "my.Worker"


@pytest.mark.parametrize("device_type", ["cuda", "npu", "cpu"])
def test_launch_server_args_unchanged_off_xpu(monkeypatch, device_type):
    """Test that non-XPU launches pass the server args through unchanged."""
    server_args = {"port": 19000, "tensor_parallel_size": 2}

    launched = _launched_args(monkeypatch, device_type, server_args)

    assert launched == server_args


@pytest.fixture
def areal_xpu_worker_cls(monkeypatch):
    """Import ArealXPUWorker against a stub XPUWorker that records init_device."""

    class StubXPUWorker:
        def __init__(self, local_rank):
            self.local_rank = local_rank
            self.rank_at_parent_init = None

        def init_device(self):
            self.rank_at_parent_init = self.local_rank

    stub = types.ModuleType("vllm.v1.worker.xpu_worker")
    stub.XPUWorker = StubXPUWorker
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.xpu_worker", stub)
    monkeypatch.delitem(sys.modules, _WORKER_MODULE, raising=False)
    module = importlib.import_module(_WORKER_MODULE)
    yield module
    sys.modules.pop(_WORKER_MODULE, None)


@pytest.mark.parametrize(
    ("offset", "local_ranks", "expected_devices"),
    [(2, [0, 1], [2, 3]), (0, [0, 1], [0, 1])],
)
def test_areal_xpu_worker_offsets_local_rank_before_parent_init(
    monkeypatch, areal_xpu_worker_cls, offset, local_ranks, expected_devices
):
    """Test that worker-local ranks map to offset devices before XPUWorker init."""
    platform = Mock()
    platform.local_device_index.side_effect = lambda rank: rank + offset
    monkeypatch.setattr(areal_xpu_worker_cls, "current_platform", platform)

    devices = []
    for local_rank in local_ranks:
        worker = areal_xpu_worker_cls.ArealXPUWorker(local_rank)
        worker.init_device()
        devices.append(worker.rank_at_parent_init)

    assert devices == expected_devices
