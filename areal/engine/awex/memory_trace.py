# SPDX-License-Identifier: Apache-2.0
"""Opt-in process and allocator snapshots at colocated memory transitions."""

import json
import logging
import os
import socket
import time
from functools import cache
from pathlib import Path

logger = logging.getLogger(__name__)


@cache
def _nvml_device(uuid: str):
    import pynvml

    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}")


def _process_bytes(uuid: str, pid: int) -> int | None:
    import pynvml

    for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(_nvml_device(uuid)):
        if proc.pid == pid:
            return proc.usedGpuMemory
    return None


def trace_memory(role: str, phase: str) -> None:
    """Record bytes without clearing caches or adding cross-rank barriers."""
    root = os.getenv("AREAL_AWEX_MEMORY_DIR")
    if not root:
        return
    try:
        import torch

        cuda = torch.cuda
        if not cuda.is_initialized():
            return
        device = cuda.current_device()
        uuid = str(cuda.get_device_properties(device).uuid)
        pid = os.getpid()
        free, total = cuda.mem_get_info(device)
        stats = cuda.memory_stats(device)
        row = dict(
            time=time.time(),
            role=role,
            phase=phase,
            pid=pid,
            host=socket.gethostname(),
            uuid=uuid,
            device=device,
            rank=torch.distributed.get_rank()
            if torch.distributed.is_initialized()
            else None,
            allocated=stats.get("allocated_bytes.all.current"),
            reserved=stats.get("reserved_bytes.all.current"),
            active=stats.get("active_bytes.all.current"),
            split=stats.get("inactive_split_bytes.all.current"),
            peak=stats.get("allocated_bytes.all.peak"),
            free=free,
            total=total,
        )
        try:
            row["process"] = _process_bytes(uuid, pid)
        except Exception as exc:
            row["nvml_error"] = type(exc).__name__
        path = Path(root) / f"{role}-{uuid}-{pid}.jsonl"
        with path.open("a") as out:
            print(json.dumps(row), file=out)
        if role == "actor":
            _sample_live_allocations(path, row["rank"], phase)
    except Exception:
        logger.warning("Failed to trace %s memory at %s", role, phase, exc_info=True)


# Keep only live allocation stacks during the first actor cycle on selected ranks.
_history_started = False
_history_finished = False


def _sample_live_allocations(path: Path, rank: int | None, phase: str) -> None:
    global _history_started, _history_finished
    if _history_finished or str(rank) not in os.getenv(
        "AREAL_AWEX_MEMORY_STACK_RANKS", ""
    ).split(","):
        return
    from torch.cuda import memory

    if phase == "after_offload" and not _history_started:
        memory._record_memory_history(enabled="state", context="state", stacks="python")
        _history_started = True
    elif phase == "writer_returned" and _history_started:
        try:
            memory._dump_snapshot(str(path.with_suffix(".pickle")))
        finally:
            memory._record_memory_history(enabled=None)
            _history_finished = True
