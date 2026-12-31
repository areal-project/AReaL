"""Unit tests for ``warmup_process_groups``.

The collective warmup itself needs a distributed environment, but the
no-op short-circuits can be exercised with plain unit tests so we catch
regressions in the guard logic without requiring a GPU.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from areal.engine.core.distributed import warmup_process_groups


@pytest.fixture
def mock_all_reduce():
    with patch.object(dist, "all_reduce") as m:
        yield m


def test_noop_when_dist_uninitialized(mock_all_reduce):
    with patch.object(dist, "is_initialized", return_value=False):
        warmup_process_groups(object(), object())
    mock_all_reduce.assert_not_called()


def test_noop_on_cpu_platform(mock_all_reduce):
    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch("areal.infra.platforms.current_platform") as platform,
    ):
        platform.device_type = "cpu"
        warmup_process_groups(object(), object())
    mock_all_reduce.assert_not_called()


def test_noop_when_all_groups_are_none(mock_all_reduce):
    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch("areal.infra.platforms.current_platform") as platform,
    ):
        platform.device_type = "cuda"
        warmup_process_groups(None, None)
    mock_all_reduce.assert_not_called()


def test_noop_with_no_arguments(mock_all_reduce):
    warmup_process_groups()
    mock_all_reduce.assert_not_called()


def test_dedupes_repeated_groups(mock_all_reduce, monkeypatch):
    monkeypatch.setenv("LOCAL_RANK", "0")
    group = object()
    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch("areal.infra.platforms.current_platform") as platform,
        patch("torch.zeros") as zeros,
    ):
        platform.device_type = "cuda"
        platform.local_device_index.side_effect = lambda rank: rank
        zeros.return_value = object()
        warmup_process_groups(group, group, None, group)

    assert mock_all_reduce.call_count == 1
    platform.set_device.assert_called_once_with(0)
    kwargs = mock_all_reduce.call_args.kwargs
    assert kwargs["group"] is group


def test_offsets_local_rank_by_platform_device_index(mock_all_reduce, monkeypatch):
    """Test that set_device and the warmup tensor use the offset device index."""
    monkeypatch.setenv("LOCAL_RANK", "0")
    group_a, group_b = object(), object()
    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch("areal.infra.platforms.current_platform") as platform,
        patch("torch.zeros") as zeros,
    ):
        platform.device_type = "xpu"
        platform.local_device_index.side_effect = lambda rank: rank + 2
        zeros.return_value = object()
        warmup_process_groups(group_a, group_b, group_a, None, group_b)

    platform.local_device_index.assert_called_once_with(0)
    platform.set_device.assert_called_once_with(2)
    assert zeros.call_args.kwargs["device"] == torch.device("xpu", 2)
    assert [c.kwargs["group"] for c in mock_all_reduce.call_args_list] == [
        group_a,
        group_b,
    ]


def test_falls_back_to_current_device_without_local_rank(mock_all_reduce, monkeypatch):
    """When LOCAL_RANK is unset, the caller's current device is used."""
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    group = object()
    with (
        patch.object(dist, "is_initialized", return_value=True),
        patch("areal.infra.platforms.current_platform") as platform,
        patch("torch.zeros") as zeros,
    ):
        platform.device_type = "xpu"
        platform.current_device.return_value = 3
        platform.local_device_index.side_effect = lambda rank: rank + 2
        zeros.return_value = object()
        warmup_process_groups(group)

    platform.current_device.assert_called_once_with()
    platform.local_device_index.assert_not_called()
    platform.set_device.assert_not_called()
    assert zeros.call_args.kwargs["device"] == torch.device("xpu", 3)
    assert mock_all_reduce.call_count == 1
