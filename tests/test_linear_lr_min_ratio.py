# SPDX-License-Identifier: Apache-2.0

"""The linear LR schedule must honor ``optimizer.min_lr_ratio``."""

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
from transformers import get_linear_schedule_with_warmup as hf_linear_schedule

from areal.api import FinetuneSpec
from areal.api.cli_args import OptimizerConfig
from areal.engine.fsdp_engine import FSDPEngine
from areal.engine.fsdp_utils import get_linear_schedule_with_warmup

LR = 1e-3
TOTAL_STEPS = 100


@pytest.fixture
def cpu_group(tmp_path: Path):
    dist.init_process_group(
        "gloo",
        init_method=(tmp_path / "rendezvous").as_uri(),
        rank=0,
        world_size=1,
        timeout=timedelta(seconds=30),
    )
    try:
        yield dist.group.WORLD
    finally:
        dist.destroy_process_group()


def _fsdp_engine(
    group: dist.ProcessGroup, min_lr_ratio: float, warmup_steps: int
) -> FSDPEngine:
    engine = FSDPEngine.__new__(FSDPEngine)
    engine._initialized = True
    engine._cpu_group = group
    engine.world_size = dist.get_world_size(group)
    engine.is_offload = False
    engine._per_layer_optim_wrapper = None
    engine.is_vision_model = False
    engine.config = SimpleNamespace(optimizer_dtype="float32")
    engine.optimizer_config = OptimizerConfig(
        lr=LR,
        weight_decay=0.0,
        lr_scheduler_type="linear",
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )
    engine.logger = Mock()
    engine.model = torch.nn.Linear(2, 1, bias=False, device="cpu")
    engine._create_optimizer(
        FinetuneSpec(total_train_epochs=1, dataset_size=TOTAL_STEPS, train_batch_size=1)
    )
    return engine


def _lrs(scheduler, optimizer, steps: int) -> list[float]:
    lrs = []
    for _ in range(steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    return lrs


@pytest.mark.parametrize("warmup_steps", [0, 10])
def test_fsdp_linear_schedule_decays_to_min_lr(cpu_group, warmup_steps):
    engine = _fsdp_engine(cpu_group, min_lr_ratio=0.1, warmup_steps=warmup_steps)
    lrs = _lrs(engine.lr_scheduler, engine.optimizer, TOTAL_STEPS + 5)

    assert max(lrs) == pytest.approx(LR)
    # After warmup the lr never drops below the configured floor and ends on it.
    assert min(lrs[warmup_steps:]) == pytest.approx(0.1 * LR)
    assert lrs[-1] == pytest.approx(0.1 * LR)
    # Halfway through the decay phase the lr is halfway between peak and floor.
    mid = warmup_steps + (TOTAL_STEPS - warmup_steps) // 2
    assert lrs[mid] == pytest.approx(0.55 * LR)


def test_fsdp_linear_schedule_without_floor_matches_transformers(cpu_group):
    engine = _fsdp_engine(cpu_group, min_lr_ratio=0.0, warmup_steps=10)
    lrs = _lrs(engine.lr_scheduler, engine.optimizer, TOTAL_STEPS + 5)

    param = torch.nn.Parameter(torch.zeros(1))
    reference_optimizer = torch.optim.SGD([param], lr=LR)
    reference = hf_linear_schedule(reference_optimizer, 10, TOTAL_STEPS)
    expected = _lrs(reference, reference_optimizer, TOTAL_STEPS + 5)

    assert lrs == pytest.approx(expected)


@pytest.mark.parametrize("min_lr_ratio", [0.0, 0.25, 1.0])
def test_linear_schedule_lambda(min_lr_ratio):
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=1.0)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 4, 12, min_lr_ratio=min_lr_ratio
    )
    lrs = _lrs(scheduler, optimizer, 16)

    assert lrs[:5] == pytest.approx([0.0, 0.25, 0.5, 0.75, 1.0])
    assert lrs[8] == pytest.approx(min_lr_ratio + (1 - min_lr_ratio) * 0.5)
    assert lrs[12:] == pytest.approx([min_lr_ratio] * 4)
