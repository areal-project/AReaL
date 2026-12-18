# SPDX-License-Identifier: Apache-2.0

"""Measure Megatron DP2×TP2 → DP4×TP2 → DP2×TP2 on eight local GPUs."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import socket
import subprocess
import sys
from contextlib import nullcontext, suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import TYPE_CHECKING
from unittest.mock import patch

if TYPE_CHECKING:
    import torch.distributed as dist

    from areal.engine.megatron_engine import MegatronEngine

SOURCE_RANKS = (0, 1, 2, 3)
# Put each retained DP rank first within its previous optimizer shard's half.
EXPANDED_RANKS = (0, 1, 4, 5, 2, 3, 6, 7)
DONORS = dict(zip(SOURCE_RANKS, range(4, 8), strict=True))
CACHE_KEYS = (
    "CUDA_CACHE_PATH",
    "TRITON_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
)


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def start_engine(model: str, rank: int) -> MegatronEngine:
    import torch

    from areal.api import FinetuneSpec
    from areal.api.alloc_mode import ModelAllocation
    from areal.api.cli_args import (
        MegatronEngineConfig,
        OptimizerConfig,
        TrainEngineConfig,
    )
    from areal.engine import MegatronEngine
    from areal.engine.megatron_utils.retained_workers import removable_ddp_hooks

    torch.cuda.set_device(rank)
    layout = "megatron:d2t2p1c1"
    config = TrainEngineConfig(
        backend=layout,
        path=model,
        experiment_name="elastic-actor-resize",
        trial_name="source" if rank in SOURCE_RANKS else "joining",
        dtype="bfloat16",
        gradient_checkpointing=True,
        disable_dropout=True,
        optimizer=OptimizerConfig(
            lr=3e-6, beta2=0.95, weight_decay=0.01, warmup_steps=2
        ),
        megatron=MegatronEngineConfig(
            bridge_type="megatron-bridge",
            enable_mtp=False,
            enable_fp32_lm_head=False,
            language_model_only=False,
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
        ),
    )
    engine = MegatronEngine(config)
    engine.create_process_group(
        parallel_strategy=ModelAllocation.from_str(layout).parallel
    )
    load_weights = (
        nullcontext()
        if rank in SOURCE_RANKS
        else patch.object(engine, "_load_model_from_hf", return_value=None)
    )
    with removable_ddp_hooks(), load_weights:
        engine.initialize(
            addr=None,
            ft_spec=FinetuneSpec(
                total_train_epochs=1, dataset_size=2048, train_batch_size=256
            ),
        )
    torch.cuda.synchronize()
    return engine


def update_actor(engine: MegatronEngine, step: int, *, remaining: float = 1.0) -> dict:
    """Drive native gradient reduce-scatter, Adam and parameter all-gather."""
    import torch

    start = monotonic()
    if remaining == 1.0:
        engine.optimizer_zero_grad()
    with torch.no_grad():
        for model in engine.model:
            for index, param in enumerate(model.module.parameters()):
                if param.requires_grad:
                    param.main_grad.add_((1 + (index + step) % 31) * 1e-6 * remaining)
            if model.ddp_config.overlap_grad_reduce:
                model.start_grad_sync()
            model.finish_grad_sync()
    stats = engine.optimizer_step()
    torch.cuda.synchronize()
    if not stats["update_successful"] or not 0 < stats["grad_norm"] < math.inf:
        raise RuntimeError(f"Invalid update at step {step}: {stats}")
    engine.lr_scheduler_step()
    engine.set_version(engine.get_version() + 1)
    if engine.lr_scheduler.num_steps != step + 1:
        raise RuntimeError(
            "The learning-rate scheduler did not resume at the expected step"
        )
    return {**stats, "version": engine.get_version(), "seconds": monotonic() - start}


def run_worker(model: str, output: Path, rank: int, port: int) -> None:
    import torch
    import torch.distributed as dist

    from areal.engine.megatron_utils.retained_workers import (
        TIMEOUT,
        initialize_adam_state,
        resize_actor,
    )

    store = dist.TCPStore("127.0.0.1", port, None, False, TIMEOUT)
    engine = start_engine(model, rank)
    initial_cpu = engine.cpu_group
    model_id = id(engine.model[0].module)
    device = torch.cuda.get_device_properties(engine.device)
    identity = {"pid": os.getpid(), "model": model_id, "device_uuid": str(device.uuid)}
    initial = {**identity, "device_name": device.name}
    if rank in SOURCE_RANKS:
        initialize_adam_state(engine)
        initial["step"] = update_actor(engine, 0)
    write_json(output / f"source-{rank}.json", initial)
    store.set(f"ready/{rank}", "1")

    midstep = store.get("expand") == b"midstep"

    def prefix(step: int, scale: float, *, check: bool = False) -> None:
        # Retiring ranks must contribute to the prefix before they leave.
        if not check:
            engine.optimizer_zero_grad()
        for i, param in enumerate(engine.model[0].module.parameters()):
            if not param.requires_grad or not param.numel():
                continue
            expected = (1 + (i + step) % 31) * scale
            if not check:
                param.main_grad.fill_(expected)
            elif not math.isclose(
                param.main_grad.flatten()[0].item(), expected, rel_tol=1e-5
            ):
                raise RuntimeError(
                    f"Invalid gradient at step {step}, rank {rank}, parameter {i}"
                )

    if midstep and rank in SOURCE_RANKS:
        prefix(1, 0.25e-6)
    expanded, row = resize_actor(
        engine,
        rank,
        store,
        "expand",
        SOURCE_RANKS,
        EXPANDED_RANKS,
        donors=DONORS,
        previous=None,
        preserve_grads=midstep,
    )
    if expanded is None:
        raise RuntimeError("Expansion excluded a participant")
    torch.cuda.empty_cache()
    if midstep:
        prefix(1, 0.5e-6 if rank in SOURCE_RANKS else 0.0, check=True)
    row["step"] = update_actor(engine, 1, remaining=0.75 if midstep else 1.0)
    write_json(output / f"expanded-{rank}.json", {**identity, **row})
    store.set(f"expanded/{rank}", "1")

    store.wait(["shrink"])
    if midstep:
        prefix(2, 0.125e-6 if rank in SOURCE_RANKS else 0.375e-6)
    shrunk, row = resize_actor(
        engine,
        rank,
        store,
        "shrink",
        EXPANDED_RANKS,
        SOURCE_RANKS,
        donors={},
        previous=expanded,
        preserve_grads=midstep,
    )
    expanded.close()
    if shrunk:
        torch.cuda.empty_cache()
        if midstep:
            prefix(2, 0.25e-6, check=True)
        row["step"] = update_actor(engine, 2, remaining=0.75 if midstep else 1.0)
        shrunk.close()
    write_json(output / f"shrunk-{rank}.json", {**identity, **row})
    engine._cpu_group = initial_cpu
    engine.destroy()


def spawn_workers(
    model: str,
    output: Path,
    ranks: tuple[int, ...],
    cache: Path,
    control_port: int,
    processes: dict[int, subprocess.Popen],
) -> None:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    for local_rank, rank in enumerate(ranks):
        env = (
            os.environ
            | {key: str(cache / key) for key in CACHE_KEYS}
            | {
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(port),
                "WORLD_SIZE": str(len(ranks)),
                "RANK": str(local_rank),
                "LOCAL_RANK": str(rank),
                "LOCAL_WORLD_SIZE": str(len(ranks)),
                "OMP_NUM_THREADS": "4",
                "TOKENIZERS_PARALLELISM": "false",
                "CUDA_CACHE_DISABLE": "0",
                "CUDA_CACHE_MAXSIZE": str(4 * 1024**3),
            }
        )
        with (output / f"rank-{rank}.log").open("w") as log:
            processes[rank] = subprocess.Popen(
                [
                    sys.executable,
                    "-Bu",
                    "-m",
                    "benchmark.elastic.run_actor_resize",
                    "--model",
                    model,
                    "--output",
                    str(output),
                    "--worker",
                    str(rank),
                    str(control_port),
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )


def wait_keys(
    store: dist.TCPStore, processes: dict[int, subprocess.Popen], keys: list[str]
) -> None:
    from areal.engine.megatron_utils.retained_workers import TIMEOUT

    deadline = monotonic() + TIMEOUT.total_seconds()
    while not store.check(keys):
        failures = {
            rank: proc.returncode
            for rank, proc in processes.items()
            if proc.poll() is not None
        }
        if failures:
            raise RuntimeError(
                f"Actor worker exited before {keys}: {failures}; see rank logs"
            )
        if monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for {keys}; see rank logs")
        sleep(0.05)


def stop_workers(processes: dict[int, subprocess.Popen]) -> None:
    for proc in processes.values():
        if proc.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
    for proc in processes.values():
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def summarize(output: Path, timings: dict[str, float]) -> dict:
    source, expanded, shrunk = (
        [json.loads((output / f"{phase}-{rank}.json").read_text()) for rank in range(8)]
        for phase in ("source", "expanded", "shrunk")
    )
    for a, b, c in zip(source, expanded, shrunk, strict=True):
        if a["pid"] != b["pid"] or a["pid"] != c["pid"]:
            raise RuntimeError("Actor workers were replaced during resize")
    if len({row["device_uuid"] for row in source}) != 8:
        raise RuntimeError("Actor workers must use eight distinct GPUs")
    for version, rows in enumerate((source[:4], expanded, shrunk[:4]), 1):
        steps = [row["step"] for row in rows]
        norms = [step["grad_norm"] for step in steps]
        if (
            any(step["version"] != version for step in steps)
            or max(norms) - min(norms) >= 1e-5
            or len({step["lr"] for step in steps}) != 1
        ):
            raise RuntimeError(f"Actor ranks disagree after update {version}")

    result = {"retained_pids": [row["pid"] for row in shrunk[:4]], **timings}
    for phase, rows in (("expand", expanded), ("shrink", shrunk)):
        start = timings[f"{phase}_cutover_at"]
        result[phase] = {
            **{
                f"{key}_s": max(r[key] for r in rows) - start
                for key in ("groups_ready", "buffers_ready", "state_ready")
            },
            **{
                key: sum(r[key] for r in rows)
                for key in (
                    "optimizer_sent_bytes",
                    "optimizer_local_bytes",
                    "model_sent_bytes",
                )
            },
            "next_update_s": max(r["step"]["seconds"] for r in rows if "step" in r),
        }
    result["expand_request_to_state_ready_s"] = (
        timings["expand_cutover_at"]
        - timings["expand_request_at"]
        + result["expand"]["state_ready_s"]
    )
    return result


def run(model: str, output: Path, midstep: bool = False) -> None:
    import torch
    import torch.distributed as dist

    from areal.engine.megatron_utils.retained_workers import TIMEOUT

    if torch.cuda.device_count() != 8:
        raise RuntimeError(
            "Expose exactly eight local GPUs to run the Actor resize benchmark"
        )
    output.mkdir(parents=True)
    processes = {}
    store = dist.TCPStore("127.0.0.1", 0, None, True, TIMEOUT, wait_for_workers=False)
    joining = tuple(DONORS.values())
    with TemporaryDirectory(prefix="areal-actor-resize-") as directory:
        source_cache, joining_cache = (
            Path(directory) / "source",
            Path(directory) / "joining",
        )
        for key in CACHE_KEYS:
            (source_cache / key).mkdir(parents=True)
        try:
            spawn_workers(
                model, output, SOURCE_RANKS, source_cache, store.port, processes
            )
            wait_keys(store, processes, [f"ready/{rank}" for rank in SOURCE_RANKS])
            timings = {"expand_request_at": monotonic()}
            shutil.copytree(
                source_cache,
                joining_cache,
                ignore=shutil.ignore_patterns("lock", "*.lock"),
            )
            timings["cache_copy_s"] = monotonic() - timings["expand_request_at"]
            spawn_workers(model, output, joining, joining_cache, store.port, processes)
            wait_keys(store, processes, [f"ready/{rank}" for rank in joining])
            timings["expand_cutover_at"] = monotonic()
            write_json(output / "phases.json", timings)
            store.set("expand", "midstep" if midstep else "1")
            wait_keys(store, processes, [f"expanded/{rank}" for rank in EXPANDED_RANKS])
            timings["shrink_cutover_at"] = monotonic()
            write_json(output / "phases.json", timings)
            store.set("shrink", "1")
            for rank, proc in processes.items():
                if proc.wait(timeout=TIMEOUT.total_seconds()):
                    raise RuntimeError(
                        f"Actor worker {rank} failed; see rank-{rank}.log"
                    )
            result = summarize(output, timings)
            result["midstep"] = midstep
            write_json(output / "result.json", result)
            print(json.dumps(result, indent=2))
        finally:
            stop_workers(processes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", required=True, help="Hugging Face model ID or checkpoint path"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for timing and rank logs",
    )
    parser.add_argument("--worker", type=int, nargs=2, help=argparse.SUPPRESS)
    parser.add_argument(
        "--midstep",
        action="store_true",
        help="Preserve synthetic gradients for both DP2 to DP4 and DP4 to DP2",
    )
    args = parser.parse_args()
    if args.worker is None:
        run(args.model, args.output.resolve(), args.midstep)
    else:
        run_worker(args.model, args.output, *args.worker)
