# SPDX-License-Identifier: Apache-2.0
"""Overlap stage-local TP communicator creation with elastic worker startup."""

import os
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path


def overlap_tp(args, gpu_id, tp_rank, pp_rank):
    if not (
        os.environ.get("AREAL_USE_FRONT_CHANNELS")
        and os.environ.get("AREAL_ELASTIC_LAZY_GRAPHS") == "1"
        and args.device == "cuda"
        and args.tp_size > 1
        and args.pp_size > 1
        and args.nnodes <= args.pp_size
        and not getattr(args, "enable_symm_mem", False)
    ):
        return

    import torch
    from sglang.srt.distributed import parallel_state
    from sglang.srt.distributed.device_communicators import pynccl
    from sglang.srt.distributed.utils import StatelessProcessGroup

    constructor = pynccl.PyNcclCommunicator
    original = parallel_state.init_model_parallel_group
    device = torch.device("cuda", gpu_id)
    size = args.tp_size
    timeout = float(os.environ["AREAL_FRONT_TIMEOUT"])
    executor = ThreadPoolExecutor(max_workers=1)

    def create():
        path = Path(os.environ["AREAL_FRONT_GROUP"]) / f"tp-{pp_rank}.store"
        with torch.cuda.device(device):
            store = torch.distributed.FileStore(str(path), size)
            store.set_timeout(timedelta(seconds=timeout))
            group = StatelessProcessGroup(rank=tp_rank, world_size=size, store=store)
            return constructor(group, device)

    future = executor.submit(create)

    def adopt(group, device, library_path=None, is_symmetric_memory_enabled=False):
        prepared = future.result(timeout=timeout)
        members = list(range(pp_rank * size, (pp_rank + 1) * size))
        if (
            torch.distributed.get_process_group_ranks(group) != members
            or torch.distributed.get_rank(group) != tp_rank
            or library_path is not None
            or is_symmetric_memory_enabled
            or not prepared.available
            or prepared.device != device
        ):
            return constructor(group, device, library_path, is_symmetric_memory_enabled)
        prepared.group = group
        return prepared

    def init(*a, **kw):
        if kw.get("group_name") != "tp":
            return original(*a, **kw)
        try:
            pynccl.PyNcclCommunicator = adopt
            return original(*a, **kw)
        finally:
            pynccl.PyNcclCommunicator = constructor
            parallel_state.init_model_parallel_group = original
            executor.shutdown(wait=False)

    parallel_state.init_model_parallel_group = init
