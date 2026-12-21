# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from areal.utils import pkg_version
from areal.v2.inference_service.sglang.launch_server import (
    normalize_attention_backend,
    normalize_sm8x_attention_backend,
)


@pytest.mark.parametrize(
    (
        "hip_version",
        "sglang_ge_0520",
        "cuda_available",
        "capability",
        "configured",
        "expected",
        "changed",
    ),
    [
        (None, True, True, (8, 0), "fa3", "triton", True),
        (None, True, True, (8, 6), "fa3", "triton", True),
        (None, True, True, (8, 9), "fa3", "triton", True),
        (None, True, True, (9, 0), "fa3", "fa3", False),
        (None, True, True, (10, 0), "fa3", "fa3", False),
        (None, False, True, (8, 0), "fa3", "fa3", False),
        (None, True, False, (8, 0), "fa3", "fa3", False),
        (None, True, True, (8, 0), "flashinfer", "flashinfer", False),
        (None, True, True, (8, 0), "triton", "triton", False),
        (None, True, True, (8, 0), None, None, False),
        ("7.15.0", True, True, (8, 0), "fa3", "fa3", False),
    ],
)
def test_normalize_sm8x_attention_backend(
    monkeypatch,
    hip_version,
    sglang_ge_0520,
    cuda_available,
    capability,
    configured,
    expected,
    changed,
):
    monkeypatch.setattr(torch.version, "hip", hip_version, raising=False)
    monkeypatch.setattr(
        pkg_version,
        "is_version_greater_or_equal",
        lambda pkg, target: pkg == "sglang" and target == "0.5.20" and sglang_ge_0520,
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda device=0: capability
    )
    server_args = SimpleNamespace(
        attention_backend=configured,
        base_gpu_id=0,
    )

    assert normalize_sm8x_attention_backend(server_args) is changed
    assert server_args.attention_backend == expected


def test_normalize_sm8x_attention_backend_falls_back_to_device_zero(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(
        pkg_version, "is_version_greater_or_equal", lambda pkg, target: True
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def _get_capability(device=0):
        if device != 0:
            raise RuntimeError("invalid device ordinal")
        return (8, 0)

    monkeypatch.setattr(torch.cuda, "get_device_capability", _get_capability)
    server_args = SimpleNamespace(attention_backend="fa3", base_gpu_id=2)

    assert normalize_attention_backend(server_args) is True
    assert server_args.attention_backend == "triton"


@pytest.mark.sglang
def test_awex_entrypoint_replaces_fa3_on_sm80(monkeypatch):
    import runpy

    import sglang.srt.server_args as sglang_server_args
    import sglang.srt.utils as sglang_utils

    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(
        pkg_version, "is_version_greater_or_equal", lambda pkg, target: True
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=0: (8, 0))
    server_args = SimpleNamespace(
        attention_backend="fa3",
        base_gpu_id=0,
        enable_deterministic_inference=False,
        skip_server_warmup=True,
    )
    monkeypatch.setattr(
        sglang_server_args, "prepare_server_args", lambda argv: server_args
    )
    launched = []
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.entrypoints.http_server",
        SimpleNamespace(launch_server=lambda args, **kwargs: launched.append(args)),
    )
    monkeypatch.setattr(sglang_utils, "kill_process_tree", lambda *a, **k: None)
    monkeypatch.setattr("sys.argv", ["sglang_plugin"])

    runpy.run_module("areal.engine.awex.plugins.sglang_plugin", run_name="__main__")

    assert launched == [server_args]
    assert server_args.attention_backend == "triton"
