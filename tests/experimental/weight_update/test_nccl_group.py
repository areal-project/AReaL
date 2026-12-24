# SPDX-License-Identifier: Apache-2.0

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from areal.experimental.weight_update import nccl_group


def test_custom_group_torch_213_passes_backend_options(monkeypatch):
    """Multi-digit minor versions use the same keyword as PyTorch 2.6+."""
    monkeypatch.setattr(torch, "__version__", "2.13.0+cpu")
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "True")
    helper = Mock(return_value=(object(), None))
    monkeypatch.setattr(dist.distributed_c10d, "_new_process_group_helper", helper)
    monkeypatch.setattr(
        dist.distributed_c10d, "_world", SimpleNamespace(pg_group_ranks={})
    )
    options = object()

    nccl_group.init_custom_process_group(
        backend="hccl",
        store=dist.HashStore(),
        world_size=1,
        rank=0,
        group_name="test_weight_update",
        pg_options=options,
    )

    assert helper.call_args.kwargs["backend_options"] is options
    assert "pg_options" not in helper.call_args.kwargs


@pytest.mark.parametrize("override", [None, "nccl"])
def test_weight_update_default_uses_platform_backend(monkeypatch, override):
    """Select HCCL on Ascend while honoring explicit backend overrides."""
    platform = SimpleNamespace(
        communication_backend="hccl",
        device_control_env_var="ASCEND_RT_VISIBLE_DEVICES",
        current_device=lambda: 0,
    )
    monkeypatch.setattr(nccl_group, "current_platform", platform)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    options = SimpleNamespace()
    hccl = SimpleNamespace(Options=lambda: options)
    bindings = SimpleNamespace(ProcessGroupHCCL=hccl)
    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        SimpleNamespace(_C=SimpleNamespace(_distributed_c10d=bindings)),
    )
    init = Mock()
    monkeypatch.setattr(nccl_group, "init_custom_process_group", init)

    nccl_group.init_weights_update_group(
        "localhost", 1234, 0, 1, "test", backend=override
    )

    assert init.call_args.kwargs["backend"] == (override or "hccl")
    assert init.call_args.kwargs["pg_options"] is (None if override else options)
