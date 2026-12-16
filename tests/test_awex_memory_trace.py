# SPDX-License-Identifier: Apache-2.0

import json
from types import SimpleNamespace

import pytest
import torch

from areal.engine.awex import memory_trace as trace


def test_disabled_trace(monkeypatch):
    monkeypatch.delenv("AREAL_AWEX_MEMORY_DIR", raising=False)
    monkeypatch.setattr(
        torch.cuda, "is_initialized", lambda: pytest.fail("CUDA touched")
    )
    trace.trace_memory("actor", "before_publish")


@pytest.mark.parametrize("available", [True, False])
def test_process_trace(monkeypatch, tmp_path, available):
    monkeypatch.setenv("AREAL_AWEX_MEMORY_DIR", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid="test")
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (30, 100))
    monkeypatch.setattr(
        torch.cuda, "memory_stats", lambda _: {"reserved_bytes.all.current": 25}
    )

    def process_bytes(uuid, pid):
        if not available:
            raise OSError
        return 40

    monkeypatch.setattr(trace, "_process_bytes", process_bytes)
    trace.trace_memory("rollout", "received")
    row = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert (row["free"], row["reserved"], row["phase"]) == (30, 25, "received")
    if available:
        assert row["process"] == 40
    else:
        assert row["nvml_error"] == "OSError"


def test_first_cycle_only(monkeypatch, tmp_path):
    monkeypatch.setenv("AREAL_AWEX_MEMORY_STACK_RANKS", "0,16")
    monkeypatch.setattr(trace, "_history_started", False)
    monkeypatch.setattr(trace, "_history_finished", False)
    calls = []
    monkeypatch.setattr(
        torch.cuda.memory,
        "_record_memory_history",
        lambda **kw: calls.append(kw["enabled"]),
    )
    monkeypatch.setattr(
        torch.cuda.memory, "_dump_snapshot", lambda p: calls.append("snapshot")
    )
    for rank in [1, 16, 16]:
        for stage in ("after_offload", "stats_exported", "writer_returned"):
            trace._sample_live_allocations(tmp_path / "test.jsonl", rank, stage)
            if rank == 16 and stage == "stats_exported" and not trace._history_finished:
                assert calls == ["state"]
    assert calls == ["state", "snapshot", None]
