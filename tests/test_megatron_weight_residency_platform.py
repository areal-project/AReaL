# SPDX-License-Identifier: Apache-2.0

"""Weight-residency memory calls must go through the device platform abstraction.

Regression test for the Ascend NPU path: the residency adapter used to call
``torch.cuda.synchronize()`` / ``torch.cuda.empty_cache()`` directly, which
raises on non-CUDA accelerators (``torch.cuda.synchronize()``) or silently does
nothing (``torch.cuda.empty_cache()`` leaves the NPU allocator cache in place).
"""

from unittest import mock

import pytest
import torch

from areal.engine.megatron_utils import weight_residency
from areal.engine.megatron_utils.weight_residency import MegatronWeightResidency


class _StubEngine:
    """Engine stand-in: residency offload paths return early on empty members."""

    model = None
    optimizer = None


class _PlatformSpy:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def synchronize(self) -> None:
        self.calls.append("synchronize")

    def clear_memory(self) -> None:
        self.calls.append("clear_memory")


def test_release_memory_delegates_to_platform():
    spy = _PlatformSpy()
    with mock.patch.object(weight_residency, "current_platform", spy):
        MegatronWeightResidency(_StubEngine()).release_memory(["weights"])

    assert spy.calls == ["clear_memory"]


def test_release_memory_syncs_through_platform_for_all_tags():
    """The full release path must sync via the platform too, never ``torch.cuda``."""
    spy = _PlatformSpy()
    with mock.patch.object(weight_residency, "current_platform", spy):
        MegatronWeightResidency(_StubEngine()).release_memory()

    assert "clear_memory" in spy.calls
    assert set(spy.calls) <= {"synchronize", "clear_memory"}


def test_resume_memory_delegates_to_platform():
    spy = _PlatformSpy()
    residency = MegatronWeightResidency(_StubEngine())
    residency._released_tags.update({"weights", "optimizer"})
    with mock.patch.object(weight_residency, "current_platform", spy):
        residency.resume_memory()

    assert spy.calls == ["synchronize"]


@pytest.mark.parametrize("shared", [False, True])
def test_preallocate_only_for_independent_parameter_storage(monkeypatch, shared):
    from megatron.core.distributed import DistributedDataParallel

    grad = torch.zeros(8)
    param = grad[4:] if shared else torch.zeros(4)
    buf = mock.Mock(param_data=param, grad_data=grad, param_data_cpu=None)
    chunk = mock.Mock(
        spec=DistributedDataParallel, buffers=[buf], expert_parallel_buffers=[]
    )
    engine = _StubEngine()
    engine.model = [chunk]
    monkeypatch.setattr(weight_residency, "current_platform", _PlatformSpy())
    with mock.patch.object(torch, "empty_like") as allocate:
        MegatronWeightResidency(engine)._offload_model_weights()
    buf.offload_to_cpu.assert_called_once_with(move_params=True)
    if shared:
        allocate.assert_not_called()
        assert buf.param_data_cpu is None
    else:
        allocate.assert_called_once_with(param, device="cpu", pin_memory=True)
        assert buf.param_data_cpu is allocate.return_value
