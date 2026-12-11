"""Export a BF16 Ling policy from row-sharded FSDP parameters on a shared filesystem."""

import json
import math
import os
import shutil
import struct
import uuid
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Shard


def _read_header(file):
    prefix = file.read(8)
    (length,) = struct.unpack("<Q", prefix)
    header = file.read(length)
    return prefix + header, json.loads(header)


def _prepare_checkpoint(source, staging, filenames, draft_names):
    staging.mkdir(parents=True)
    for file in source.iterdir():
        if file.is_file() and file.suffix != ".safetensors":
            shutil.copy2(file, staging / file.name)
    for filename in filenames:
        with (
            (source / filename).open("rb") as src,
            (staging / filename).open("wb") as dst,
        ):
            header_bytes, header = _read_header(src)
            dst.write(header_bytes)
            dst.truncate(os.fstat(src.fileno()).st_size)
            # The rollout MTP head has no corresponding parameter on the GRPO actor.
            for name in header.keys() & draft_names:
                start, end = header[name]["data_offsets"]
                offset = len(header_bytes) + start
                src.seek(offset)
                dst.seek(offset)
                remaining = end - start
                while remaining:
                    chunk = src.read(min(remaining, 8 * 1024**2))
                    if not chunk:
                        raise EOFError(f"Incomplete draft tensor {name}")
                    dst.write(chunk)
                    remaining -= len(chunk)


def _write_local_rows(file, tensor, info, data_start, rank):
    shape = tuple(info["shape"])
    if tuple(tensor.shape) != shape:
        raise ValueError(f"Expected shape {shape}, got {tuple(tensor.shape)}")
    dtype = {"BF16": torch.bfloat16, "F32": torch.float32}[info["dtype"]]
    offset = data_start + info["data_offsets"][0]
    if isinstance(tensor, DTensor):
        if tensor.placements != (Shard(0),):
            raise ValueError(
                f"Expected one row-sharded dimension, got {tensor.placements}"
            )
        mesh = tensor.device_mesh
        tensor = tensor.to_local()
        if tensor.numel() == 0:
            return
        start_row = math.ceil(shape[0] / mesh.size()) * mesh.get_local_rank()
        offset += start_row * math.prod(shape[1:]) * dtype.itemsize
    elif rank != 0:
        return
    raw = tensor.detach().to(device="cpu", dtype=dtype).contiguous().reshape(-1)
    view = memoryview(raw.view(torch.uint8).numpy()).cast("B")
    while view:
        written = os.pwrite(file.fileno(), view, offset)
        if written <= 0:
            raise OSError("Failed to write the local FSDP shard")
        view = view[written:]
        offset += written


@torch.no_grad()
def export(model, source, target, group, first_draft_layer):
    """Collectively create a new HF checkpoint using the source BF16 shard layout.

    All data-parallel ranks must call this function with a resharded model and
    the same shared paths. The destination becomes visible after all row writes.
    """
    source, target = Path(source), Path(target)
    rank = dist.get_rank()
    tensors = dict(model.named_parameters())
    for prefix, module in model.named_modules():
        for key, value in module.named_buffers(recurse=False):
            if key not in module._non_persistent_buffers_set:
                tensors[f"{prefix}.{key}".lstrip(".")] = value
    index = json.loads((source / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if tensors.keys() - index.keys():
        raise ValueError(
            "Trained parameters are missing from the source checkpoint index"
        )
    draft = index.keys() - tensors.keys()
    if any(not name.startswith(f"model.layers.{first_draft_layer}.") for name in draft):
        raise ValueError("A non-draft checkpoint tensor is missing from the actor")
    if target.exists():
        raise FileExistsError(target)
    token = [uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(token, src=0, group=group)
    staging = target.with_name(f"{target.name}.partial-{token[0]}")
    filenames = sorted(set(index.values()))
    if rank == 0:
        _prepare_checkpoint(source, staging, filenames, draft)
    dist.barrier(group=group)
    for filename in filenames:
        with (staging / filename).open("r+b", buffering=0) as file:
            header_bytes, header = _read_header(file)
            for name, info in header.items():
                if name in tensors:
                    _write_local_rows(
                        file, tensors[name], info, len(header_bytes), rank
                    )
    dist.barrier(group=group)
    if rank == 0:
        staging.rename(target)
    dist.barrier(group=group)
