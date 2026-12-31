# SPDX-License-Identifier: Apache-2.0

"""Check Archon's clipping and nonfinite-step decisions across FSDP shards."""

import math
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import fully_shard

from areal.api.cli_args import OptimizerConfig, TrainEngineConfig
from areal.experimental.engine.archon_engine import ArchonEngine
from areal.experimental.engine.archon_utils import create_lr_scheduler, create_optimizer
from areal.experimental.models.archon import ArchonParallelDims
from areal.experimental.models.archon.ulysses import ulysses_gather_output


def check_cp_grad_norm() -> None:
    world = dist.get_world_size()
    dims = ArchonParallelDims(cp=2, world_size=world)
    # One row per FSDP shard. Each CP rank will see a different local norm.
    model = nn.Linear(1, world, bias=False, device="cuda")
    nn.init.zeros_(model.weight)
    fully_shard(model, mesh=dims.get_mesh("dp_shard_cp"))

    # Exercise the optimizer path without loading a checkpoint or tokenizer.
    engine = ArchonEngine.__new__(ArchonEngine)
    engine.parallel_dims = dims
    engine._tp_group = None
    engine.model_parts = [model]
    config = OptimizerConfig(
        type="sgd", lr=1.0, weight_decay=0.0, gradient_clipping=1.0
    )
    engine.config = TrainEngineConfig(optimizer=config)
    engine.optimizer_config = config
    engine.optimizer = create_optimizer(list(model.parameters()), config)
    engine.lr_scheduler = create_lr_scheduler(
        engine.optimizer, config, total_train_steps=3
    )

    reference = nn.Linear(1, world, bias=False, device="cuda")
    nn.init.zeros_(reference.weight)
    optimizer = torch.optim.SGD(reference.parameters(), lr=1.0)
    # Each CP rank processes one token, then the loss sees both tokens.
    x = torch.tensor([[0.5], [1.5]], device="cuda")
    x_local = x.chunk(dims.cp)[dims.get_mesh("cp").get_local_rank()]
    # Clip [3, 4] to norm 1, skip a step with one bad shard, then resume.
    for bad_shard in (False, True, False):
        engine.optimizer_zero_grad()
        optimizer.zero_grad()
        coeff = torch.arange(3, 3 + world, device="cuda", dtype=torch.float32)
        if bad_shard:
            coeff[-1] = torch.nan
        output = ulysses_gather_output(model(x_local), dims.get_group("cp"))
        (output.mean(dim=0) * coeff).sum().backward()
        (reference(x).mean(dim=0) * coeff).sum().backward()
        expected_norm = nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        if not bad_shard:
            optimizer.step()

        result = engine.optimizer_step()
        weight = model.weight.detach().full_tensor()
        torch.testing.assert_close(weight, reference.weight, atol=1e-6, rtol=1e-6)
        assert result["update_successful"] == float(not bad_shard)
        if bad_shard:
            assert not math.isfinite(result["grad_norm"])
        else:
            assert math.isclose(result["grad_norm"], expected_norm.item(), rel_tol=1e-6)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        check_cp_grad_norm()
    finally:
        dist.destroy_process_group()
