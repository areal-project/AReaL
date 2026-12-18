# SPDX-License-Identifier: Apache-2.0

"""Gloo round trip through AReaL's Megatron save and restore entry points."""

import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from megatron.core.dist_checkpointing.mapping import ShardedObject, ShardedTensor

from areal.engine.megatron_utils.checkpointer import (
    MegatronCheckpointManager,
    load_dist_checkpointing,
    mpu,
    save_dist_checkpointing,
)


def _state(tensors: dict[str, torch.Tensor], step: int) -> dict:
    rank, world = dist.get_rank(), dist.get_world_size()
    # Two views of each slab per rank share one DCP key, as in dp_reshardable.
    return {
        "model": ShardedTensor.from_rank_offsets(
            "model", tensors["param"].bfloat16(), (0, rank, world)
        ),
        "optimizer": {
            key: [
                ShardedTensor.from_rank_offsets(
                    f"optimizer.{key}", view, (0, 2 * rank + i, 2 * world)
                )
                for i, view in enumerate(slab)
            ]
            for key, slab in tensors.items()
        },
        "rng": ShardedObject("rng", torch.get_rng_state(), (world,), (rank,)),
        "scheduler": {"step": step},
    }


def _step(tensors: dict[str, torch.Tensor], step: int) -> None:
    param = tensors["param"]
    optimizer = torch.optim.AdamW([param], lr=1e-3)
    optimizer.state[param] = {
        "step": torch.tensor(float(step)),
        "exp_avg": tensors["exp_avg"],
        "exp_avg_sq": tensors["exp_avg_sq"],
    }
    param.grad = torch.randn_like(param)
    optimizer.step()


def run(root: Path) -> None:
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    # Simulate tensor parallel ranks with one local replica each. MCore's
    # synchronous writer uses CUDA for a status flag even on CPU-only saves.
    groups = [dist.new_group([r]) for r in range(dist.get_world_size())]
    with (
        patch.object(mpu, "get_data_parallel_group", return_value=groups[rank]),
        patch.object(torch.cuda, "current_device", return_value="cpu"),
        patch.object(torch.cuda, "synchronize"),
    ):
        torch.manual_seed(42 + rank)
        tensors = {
            "param": torch.randn(2, 1024),
            "exp_avg": torch.randn(2, 1024),
            "exp_avg_sq": torch.rand(2, 1024),
        }
        expected_rng = torch.get_rng_state()
        expected = {key: value.clone() for key, value in tensors.items()}
        _step(expected, 17)
        for writer in ("mcore", "streaming"):
            path = root / writer
            path.mkdir(exist_ok=True)
            torch.set_rng_state(expected_rng)
            save_dist_checkpointing(_state(tensors, 17), path, checkpoint_writer=writer)
            empty = {key: torch.zeros_like(value) for key, value in tensors.items()}
            torch.manual_seed(1)
            restored = load_dist_checkpointing(_state(empty, 0), path)
            assert torch.equal(restored["model"], tensors["param"].bfloat16())
            assert torch.equal(restored["rng"], expected_rng)
            assert restored["scheduler"]["step"] == 17
            loaded = {k: torch.stack(v) for k, v in restored["optimizer"].items()}
            for key, value in tensors.items():
                assert torch.equal(loaded[key], value)
            torch.set_rng_state(restored["rng"])
            _step(loaded, restored["scheduler"]["step"])
            for key, value in expected.items():
                assert torch.equal(loaded[key], value)

        # Only rank 1 fails. Rank 0 must not publish a partial recovery point.
        failed = root / "failed"
        failed.mkdir(exist_ok=True)
        manager = MegatronCheckpointManager(
            torch.nn.ModuleList(), None, None, checkpoint_writer="streaming"
        )
        publish = root / "published"
        error = (
            patch.object(
                dcp.FileSystemWriter, "write_data", side_effect=OSError("disk full")
            )
            if rank == 1
            else nullcontext()
        )
        with (
            patch.object(
                manager, "generate_state_dict", return_value=_state(tensors, 17)
            ),
            error,
            pytest.raises(dcp.CheckpointException, match="disk full"),
        ):
            manager.save_checkpoint(str(failed), finalize_fn=publish.touch)
        dist.barrier()
        assert not publish.exists()
        assert not (failed / ".metadata").exists()
    dist.destroy_process_group()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
