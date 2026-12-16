# SPDX-License-Identifier: Apache-2.0

"""Passive version audit, runs in the existing PPO loss, no gradient changes."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from areal.utils import stats_tracker
from areal.utils.stats_tracker import ReduceType


@dataclass
class Observer:
    directory: Path
    capture: bool
    capture_rows: list[torch.Tensor] = field(default_factory=list)


@torch.no_grad()
def collect(
    ctrl: Observer,
    data: dict[str, torch.Tensor],
    version: int,
    valid: torch.Tensor,
    old: torch.Tensor,
    new: torch.Tensor,
    h: torch.Tensor,
) -> None:
    versions = torch.roll(data["versions"].long(), shifts=-1, dims=-1)
    versions[..., -1] = -1
    valid = valid.bool()
    h = h.detach()
    gap = (old - new).abs().float()
    age = version - versions
    bad = (versions < 0) | (age < 0)
    buckets = {"current": age == 0, "one": age == 1, "two": age == 2, "older": age >= 3}
    masks = {k: v & ~bad for k, v in buckets.items()}
    masks["unknown"] = bad
    ones = torch.ones_like(gap)
    values = {"n": ones, "diff": gap, "entropy": h.float(), "tail": gap * (gap > 0.5)}
    for k, mask in masks.items():
        stats_tracker.stat_compact(
            valid & mask,
            ReduceType.SUM,
            **{"audit_" + k + "_" + metric: t for metric, t in values.items()},
        )
    if ctrl.capture:
        labels = torch.roll(data["input_ids"], shifts=-1, dims=-1)
        ix = torch.topk(
            gap.masked_fill(~valid, -1).flatten(), min(16, gap.numel())
        ).indices
        picked = [ix.float()] + [
            x.flatten().index_select(0, ix).float()
            for x in (valid, labels, versions, old, new, h)
        ]
        ctrl.capture_rows.append(torch.stack(picked, -1))


def start() -> Observer | None:
    """Enable optional Megatron diagnostics only for explicitly configured jobs."""
    output = os.getenv("AREAL_LOGP_AUDIT_DIR")
    if not output:
        return None
    from megatron.core import parallel_state as mpu

    capture = (
        mpu.is_pipeline_last_stage()
        and mpu.get_tensor_model_parallel_rank() == 0
        and mpu.get_context_parallel_rank() == 0
        and mpu.get_data_parallel_rank() == 0
    )
    return Observer(Path(output), capture)


def finish(ctrl: Observer, version: int) -> None:
    if ctrl.capture and ctrl.capture_rows:
        p = ctrl.directory
        p.mkdir(exist_ok=True, parents=True)
        tmp = p / f"v{version}.tmp"
        torch.save(
            {
                "version": version,
                "fields": [
                    "flat_index",
                    "valid",
                    "token_id",
                    "rollout_version",
                    "old_logp",
                    "new_logp",
                    "entropy",
                ],
                "microbatches": [x.cpu() for x in ctrl.capture_rows],
            },
            tmp,
        )
        tmp.replace(p / f"v{version}.pt")
    ctrl.capture_rows = []
