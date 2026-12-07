# SPDX-License-Identifier: Apache-2.0
"""One transient NCCL broadcast per (PP, TP) shard of a serving replica."""

import hashlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path
from uuid import UUID


def _shard_store(root, shard, participant, size, timeout):
    import torch.distributed as dist

    from areal.utils.network import gethostip

    endpoint = root / f"{shard}.endpoint.json"
    if participant == 0:
        host = (
            os.environ.get("AREAL_NODE_IP") or os.environ.get("POD_IP") or gethostip()
        )
        store = dist.TCPStore(host, 0, size, True, timeout, wait_for_workers=False)
        # Only the source publishes this shard's endpoint, after binding the port.
        temporary = endpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps({"host": host, "port": store.port}))
        temporary.replace(endpoint)
        return store

    deadline = time.monotonic() + timeout.total_seconds()
    while True:
        try:
            address = json.loads(endpoint.read_text())
            break
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Missing peer copy endpoint for shard {shard}")
            time.sleep(0.05)
    return dist.TCPStore(address["host"], address["port"], size, False, timeout)


def copy_shard(scheduler, ticket: str, participant: int) -> None:
    model = scheduler.tp_worker.model_runner.model
    # A separate draft runner also generates tokens with its own weights.
    models = [("target", model)]
    if getattr(scheduler, "draft_worker", None) is not None:
        from areal.v2.inference_service.sglang.mtp_weight_update_bridge import (
            _get_draft_runner,
        )

        draft = _get_draft_runner(scheduler)
        if draft is None:
            raise ValueError(
                "Cannot locate the speculative decoder's model for peer copy"
            )
        models.append(("draft", draft.model))
    transfer_models(
        models,
        scheduler.pp_rank,
        scheduler.tp_rank,
        scheduler.pp_size,
        scheduler.tp_size,
        ticket,
        participant,
    )


def transfer_models(models, pp_rank, tp_rank, pp_size, tp_size, ticket, participant):
    import torch
    import torch.distributed as dist

    from areal.engine.awex.transport.nccl_group import init_custom_process_group

    root = Path(os.environ["AREAL_ELASTIC_EVENT_DIR"]) / UUID(ticket).hex
    manifest = json.loads((root / "group.json").read_text())
    size = manifest["replicas"]
    if not 0 <= participant < size or (tp_size, pp_size) != (
        manifest["tp"],
        manifest["pp"],
    ):
        raise ValueError("Incompatible peer copy group")
    shard = f"{pp_rank}-{tp_rank}"
    timeout = timedelta(seconds=manifest["timeout"])
    store = _shard_store(root, shard, participant, size, timeout)
    if manifest.get("loader_copy"):
        # Model state is already allocated on the receiver. Runtime caches can
        # have different sizes after the source has served requests.
        tensors = [
            (f"{role}.{name}", tensor)
            for role, model in models
            for name, tensor in model.state_dict(keep_vars=True).items()
        ]
    else:
        tensors = [
            (f"{role}.{name}", tensor)
            for role, model in models
            for name, tensor in (*model.named_parameters(), *model.named_buffers())
        ]
    tensors.sort(key=lambda item: item[0])
    schema = [(name, tuple(t.shape), str(t.dtype)) for name, t in tensors]
    digest = hashlib.sha256(json.dumps(schema).encode()).digest()
    store.set(f"schema/{participant}", digest)
    if any(store.get(f"schema/{i}") != digest for i in range(size)):
        store.set(f"detail/{participant}", json.dumps(schema))
        local = {name: (shape, dtype) for name, shape, dtype in schema}
        remote = {
            name: (tuple(shape), dtype)
            for name, shape, dtype in json.loads(
                store.get(f"detail/{(participant + 1) % size}")
            )
        }
        names = [
            name
            for name in sorted(local.keys() | remote.keys())
            if local.get(name) != remote.get(name)
        ]
        raise ValueError(f"Peer model tensors differ in shard {shard}: {names[:8]}")
    device = torch.device("cuda", torch.cuda.current_device())
    pg = init_custom_process_group(
        backend="nccl",
        store=store,
        rank=participant,
        world_size=size,
        group_name=f"rollout-{ticket}-{shard}",
        timeout=timeout,
    )
    try:
        with torch.inference_mode():
            for _, t in tensors:
                if not t.numel():
                    continue
                data = t.detach().to(device).contiguous()
                dist.broadcast(data.reshape(-1).view(torch.uint8), src=0, group=pg)
                if participant and data.data_ptr() != t.data_ptr():
                    t.copy_(data)
            torch.cuda.synchronize(device)
    finally:
        dist.destroy_process_group(pg)
    del pg
    # Keep the TCPStore server alive until all receivers have released their group.
    if participant == 0:
        store.wait([f"released/{i}" for i in range(1, size)])
    else:
        store.set(f"released/{participant}", b"1")
    (root / f"{shard}.{participant}.done").touch()


def install_loader(module):
    """Receive live tensors after allocation and before the first warmup forward."""
    original = module.ModelRunner.maybe_precompile_model_kernels_after_loading

    def receive(runner):
        if type(runner.model).__name__ != "Qwen3_5ForConditionalGeneration" or getattr(
            runner.model_config, "quantization", None
        ):
            return original(runner)
        directory = Path(os.environ["AREAL_PEER_LOADER_DIR"])
        rank = runner.ps
        (directory / f"{rank.pp_rank}-{rank.tp_rank}.ready").touch()
        deadline = time.monotonic() + float(os.environ["AREAL_PEER_LOADER_TIMEOUT"])
        while not (directory / "transfer.json").is_file():
            if time.monotonic() >= deadline:
                raise TimeoutError("No source assigned to the new rollout replica")
            time.sleep(0.02)
        assignment = json.loads((directory / "transfer.json").read_text())
        transfer_models(
            [("target", runner.model)],
            rank.pp_rank,
            rank.tp_rank,
            rank.pp_size,
            rank.tp_size,
            assignment["ticket"],
            assignment["participant"],
        )
        # GemmaRMSNorm uses a non-persistent weight + 1 for inference.
        import torch
        from sglang.srt.layers.layernorm import GemmaRMSNorm

        with torch.no_grad():
            for layer in runner.model.modules():
                if isinstance(layer, GemmaRMSNorm):
                    torch.add(layer.weight, 1.0, out=layer.gemma_weight)
        module.ModelRunner.maybe_precompile_model_kernels_after_loading = original
        return original(runner)

    module.ModelRunner.maybe_precompile_model_kernels_after_loading = receive
