# SPDX-License-Identifier: Apache-2.0
"""Start homogeneous TP ranks alongside the per-replica control process."""

import argparse
import logging
import multiprocessing
import os
from contextlib import contextmanager
from importlib.metadata import version


def _rank(command):
    # Start the rank's normal imports after the scale decision. The parent resolves
    # SGLang arguments and creates this group's authenticated channels concurrently.
    import sglang  # noqa: F401
    import torch  # noqa: F401

    from areal.v2.inference_service.sglang.elastic_startup import prepare_rank_imports

    prepare_rank_imports()
    from sglang.srt.managers import scheduler  # noqa: F401

    from areal.v2.inference_service.sglang.scheduler import (
        areal_run_scheduler_process_0520,
    )

    with command:
        try:
            args, environment = command.recv()
        except EOFError:
            return
    os.environ.update(environment)
    areal_run_scheduler_process_0520(*args)


@contextmanager
def start_ranks():
    ranks = []
    if (
        os.environ.get("AREAL_FRONT_GROUP")
        and os.environ.get("AREAL_PEER_LOADER_DIR")
        and version("sglang") == "0.5.20"
    ):
        # Each rank is constrained to the fresh allocation's visible devices.
        devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        parser.add_argument("--tp-size", "--tensor-parallel-size", type=int, default=1)
        parser.add_argument(
            "--pp-size", "--pipeline-parallel-size", type=int, default=1
        )
        parser.add_argument("--nnodes", type=int, default=1)
        parser.add_argument("--dp-size", type=int, default=1)
        flags, _ = parser.parse_known_args()
        if (
            devices[0]
            and flags.tp_size == len(devices)
            and flags.pp_size == flags.dp_size == flags.nnodes == 1
        ):
            ctx = multiprocessing.get_context("spawn")
            try:
                for _ in devices:
                    reader, writer = ctx.Pipe(duplex=False)
                    proc = ctx.Process(target=_rank, args=(reader,))
                    proc.start()
                    reader.close()
                    ranks.append((proc, writer))
                yield ranks
            finally:
                for proc, writer in ranks:
                    writer.close()
                    if proc.is_alive():
                        proc.terminate()
                for proc, _ in ranks:
                    proc.join(3)
                    if proc.is_alive():
                        proc.kill()
                        proc.join()
            return
    yield ranks


def launch(ranks, args, ports):
    from sglang.srt.arg_groups.overrides import resolved_view
    from sglang.srt.entrypoints import engine

    cfg = resolved_view(args)
    if not (
        cfg.tp_size == len(ranks)
        and cfg.pp_size == cfg.dp_size == cfg.nnodes == 1
        and cfg.base_gpu_id == 0
        and cfg.gpu_id_step == 1
        and engine.get_exec().moe.ep_join_mode != "scale"
        and not cfg.enable_memory_saver
        and not getattr(cfg, "numa_node", None)
        and not engine.envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.get()
    ):
        logging.getLogger(__name__).info(
            "Using SGLang rank placement (NUMA v2=%s, single visible device=%s)",
            engine.envs.SGLANG_NUMA_BIND_V2.get(),
            engine.envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.get(),
        )
        return None
    # NUMA v2 may be enabled while no CPU/memory binding applies in the
    # container. Only fall back when SGLang actually wraps the interpreter.
    from multiprocessing.spawn import get_executable

    executable = get_executable()
    for gpu_id in range(len(ranks)):
        with engine.numa_utils.configure_subprocess(args, gpu_id):
            if get_executable() != executable:
                logging.getLogger(__name__).info(
                    "Using SGLang rank placement for GPU %d with NUMA binding", gpu_id
                )
                return None
    logging.getLogger(__name__).info(
        "Attaching %d TP processes started at scale-out", len(ranks)
    )
    readers = []
    processes = [proc for proc, _ in ranks]
    for tp_rank, (_, command) in enumerate(ranks):
        reader, writer = multiprocessing.Pipe(duplex=False)
        readers.append(reader)
        cp, dp, ep = engine._compute_parallelism_ranks(tp_rank)
        command.send(
            (
                (args, ports, tp_rank, tp_rank, cp, dp, ep, 0, None, writer),
                dict(os.environ),
            )
        )
        writer.close()
        command.close()
    infos = []

    def wait_for_ready():
        try:
            infos.extend(engine._wait_for_scheduler_ready(readers, processes))
        finally:
            for reader in readers:
                reader.close()

    def wait_for_exit():
        for proc in processes:
            proc.join()

    return (
        engine.SchedulerInitResult(
            scheduler_infos=infos,
            all_child_pids=[p.pid for p in processes],
            wait_for_ready=wait_for_ready,
            block_until_scheduler_exits=wait_for_exit,
        ),
        processes,
    )
