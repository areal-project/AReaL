# SPDX-License-Identifier: Apache-2.0

"""Tests for ``fsdp2_load_full_state_dict``."""

from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import areal.engine.fsdp_utils as fsdp_utils

BUFFERS = {
    "full_attention_inv_freq": 1.0,
    "sliding_attention_inv_freq": 2.0,
}


class _Model(torch.nn.Module):
    """Non-persistent, same-shaped buffers, registered in the given order."""

    def __init__(self, names):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2, bias=False)
        for name in names:
            buf = torch.full((4,), BUFFERS[name])
            self.register_buffer(name, buf, persistent=False)


def _load_on_rank(rank, init_file, result_dir):
    fsdp_utils.current_platform = SimpleNamespace(
        current_device=lambda: torch.device("cpu")
    )
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        # Ranks register the same buffers in opposite orders.
        model = _Model(sorted(BUFFERS, reverse=bool(rank)))
        full_state = model.state_dict() if rank == 0 else {}
        fsdp_utils.fsdp2_load_full_state_dict(model, full_state)
        torch.save(dict(model.named_buffers()), f"{result_dir}/rank{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_buffers_keep_their_names_when_registration_order_differs(tmp_path):
    mp.spawn(_load_on_rank, args=(tmp_path / "init", tmp_path), nprocs=2)

    for rank in range(2):
        buffers = torch.load(tmp_path / f"rank{rank}.pt")
        assert {name: buf[0].item() for name, buf in buffers.items()} == BUFFERS
