# SPDX-License-Identifier: Apache-2.0

from types import ModuleType
from unittest.mock import MagicMock

import pytest

from examples.arena.qwen38_flash_next import gdn_conv_autotune as conv

_SOURCE = """
@triton.autotune(key=["D", "W", "NB"])
def causal_conv1d_fwd_kernel(B, T, NB: tl.constexpr):
    return B * T

@triton.autotune(key=["D", "W", "NB"])
def causal_conv1d_bwd_kernel(B, T, NB: tl.constexpr):
    return B * T
"""


@pytest.fixture
def modules(monkeypatch):
    ops, kernels = ModuleType("ops"), ModuleType("kernels")
    for name in conv._NAMES:
        kernel = MagicMock()
        setattr(kernels, name, kernel)
        setattr(ops, name, kernel)
    monkeypatch.setattr(conv.inspect, "getsource", lambda _: _SOURCE)
    return ops, kernels


@pytest.mark.parametrize(
    "batch, length, key",
    [(1, 1, 1), (1, 32768, 32), (1, 32769, 33), (2, 20480, 33), (1, 40961, 34)],
)
def test_gdn_launch_preserves_actual_lengths_and_grid(modules, batch, length, key):
    ops, kernels = modules
    assert conv._install(ops, kernels)
    assert not conv._install(ops, kernels)
    grid, x, cu = object(), object(), object()
    for name in conv._NAMES:
        kernel = getattr(kernels, name)
        launch = kernel.__getitem__.return_value
        result = getattr(ops, name)[grid](
            x=x, cu_seqlens=cu, B=batch, T=length, NB=(batch * length + 1023) // 1024
        )
        kernel.__getitem__.assert_called_once_with(grid)
        launch.assert_called_once_with(x=x, cu_seqlens=cu, B=batch, T=length, NB=key)
        assert result is launch.return_value


def test_gdn_long_batches_reuse_two_keys(modules):
    ops, kernels = modules
    assert conv._install(ops, kernels)
    call = ops.causal_conv1d_fwd_kernel[None]
    lengths = [197120, 198592, 199232, 201728, 203328, 205040, 208112, 212288]
    for t in lengths:
        call(B=1, T=t, NB=(t + 1023) // 1024)
    launch = kernels.causal_conv1d_fwd_kernel.__getitem__.return_value
    assert [c.kwargs["NB"] for c in launch.call_args_list] == [53] * 5 + [54] * 3
    call(B=1, T=lengths[0], NB=1000)
    launch.assert_called_with(B=1, T=lengths[0], NB=1000)


@pytest.mark.parametrize(
    "source",
    [
        _SOURCE.replace(', "NB"', ""),
        _SOURCE.replace("return B * T", "return NB * T", 1),
        _SOURCE.replace("return B * T", 'return meta["NB"]'),
        _SOURCE.replace("tl.constexpr", "int"),
        _SOURCE.replace("bwd_kernel", "other_kernel"),
    ],
)
def test_gdn_incompatible_source_leaves_both_launchers_alone(
    modules, source, monkeypatch
):
    ops, kernels = modules
    monkeypatch.setattr(conv.inspect, "getsource", lambda _: source)
    assert not conv._install(ops, kernels)
    for name in conv._NAMES:
        assert getattr(ops, name) is getattr(kernels, name)


def test_gdn_does_not_overwrite_existing_wrapper(modules):
    ops, kernels = modules
    other = object()
    ops.causal_conv1d_bwd_kernel = other
    assert not conv._install(ops, kernels)
    assert ops.causal_conv1d_bwd_kernel is other
    assert ops.causal_conv1d_fwd_kernel is kernels.causal_conv1d_fwd_kernel
