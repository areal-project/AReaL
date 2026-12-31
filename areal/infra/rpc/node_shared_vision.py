# SPDX-License-Identifier: Apache-2.0

"""Node-shared, immutable CPU vision inputs for RL and SFT workers."""

from __future__ import annotations

import math
import mmap
import os
import socket
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from areal.infra.rpc import rdma_tensor_batch
from areal.infra.rpc.rtensor import RTensor, TensorShardInfo, get_backend
from areal.utils.environ import envs


@dataclass(frozen=True)
class _VisionRef:
    index: int


@dataclass(frozen=True)
class _VisionSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype
    shard: TensorShardInfo | None


_PIXEL_KEYS = ("pixel_values", "pixel_values_videos")


def _extract_vision(
    data: Any, *, pixels_only: bool = False
) -> tuple[Any, list[torch.Tensor | RTensor]]:
    tensors: list[torch.Tensor | RTensor] = []
    indices: dict[int | tuple[str, Any], int] = {}

    def vision_key(key):
        if pixels_only:
            return key in _PIXEL_KEYS
        return isinstance(key, str) and key.startswith("multi_modal_input")

    def visit(value, in_vision=False):
        if isinstance(value, torch.Tensor | RTensor):
            remote = isinstance(value, RTensor)
            tensor = value.data if remote else value
            if (
                in_vision
                and (tensor.is_meta if remote else tensor.device.type == "cpu")
                and (pixels_only or tensor.is_floating_point())
                and tensor.layout == torch.strided
                and tensor.numel() > 0
                and not tensor.requires_grad
            ):
                # RPC deserialization creates distinct RTensors for an alias.
                key = (
                    (value.shard.node_addr, value.shard.shard_id)
                    if remote
                    else id(value)
                )
                index = indices.get(key)
                if index is None:
                    index = indices[key] = len(tensors)
                    tensors.append(value)
                return _VisionRef(index)
            return value
        if isinstance(value, dict):
            return {
                key: visit(item, in_vision or vision_key(key))
                for key, item in value.items()
            }
        if isinstance(value, tuple | list):
            items = [visit(item, in_vision) for item in value]
            if isinstance(value, list):
                return items
            return type(value)(*items) if hasattr(value, "_fields") else tuple(items)
        return value

    return visit(data), tensors


def _restore_vision(data: Any, tensors: list[torch.Tensor]) -> Any:
    """A rank without mapped views keeps the metadata but omits pixel fields."""
    if isinstance(data, _VisionRef):
        return tensors[data.index]
    if isinstance(data, dict):
        return {
            key: _restore_vision(value, tensors)
            for key, value in data.items()
            if tensors or key not in _PIXEL_KEYS
        }
    if isinstance(data, tuple | list):
        items = [_restore_vision(value, tensors) for value in data]
        if isinstance(data, list):
            return items
        return type(data)(*items) if hasattr(data, "_fields") else tuple(items)
    return data


_MAPPING_HEADER_SIZE = 64


@contextmanager
def _mapping_phase(
    ranks: list[int], group: dist.ProcessGroup | None, phase: str
) -> Iterator[None]:
    """Finish local work on every rank before proceeding to the next collective."""
    error = None
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    errors = [None] * len(ranks)
    dist.all_gather_object(errors, error, group=group)
    failures = [
        f"rank {rank}: {message}"
        for rank, message in zip(ranks, errors, strict=True)
        if message is not None
    ]
    if failures:
        raise RuntimeError(f"Vision mapping {phase} failed: " + "; ".join(failures))


def _fetch_into(shards: list[TensorShardInfo], targets: list[torch.Tensor]) -> None:
    # Non-head leaders are not part of the controller's fetch-buffer drain.
    # Fetch directly and release each temporary batch after filling its views.
    start = 0
    while start < len(shards):
        end = start + 1
        size = targets[start].nbytes
        while end < len(shards) and end - start < rdma_tensor_batch.MAX_SHARDS:
            size += targets[end].nbytes
            if size > rdma_tensor_batch.BUFFER_BYTES:
                break
            end += 1
        for src, dst in zip(
            get_backend().fetch(shards[start:end]), targets[start:end], strict=True
        ):
            if src.shape != dst.shape or src.dtype != dst.dtype:
                raise ValueError(
                    "Vision shard shape or dtype differs from its reference"
                )
            dst.copy_(src)
            # The loop variable would retain the last shard during the next fetch.
            del src
        start = end


class NodeSharedVisionTransport:
    """Share one copy of each image per node and model-parallel group.

    Token tensors use the existing broadcast. Vision tensors are immutable CPU
    inputs; model forward copies the current microbatch to the accelerator.
    Communication stays within the supplied parent group, so disjoint DP
    groups progress independently without creating extra process groups.
    Calls within each parent group must follow the same order. Local ranks
    must share the mapping directory.
    """

    def __init__(self, broadcast_container: Callable, *, node_name: str | None = None):
        self.broadcast_container = broadcast_container
        self.node_name = (
            node_name or os.environ.get("SLURMD_NODENAME") or socket.gethostname()
        )
        self._layouts: dict[
            tuple[Any, int, tuple[int, ...] | None],
            tuple[list[int], list[int], int | None],
        ] = {}

    @staticmethod
    def _open_vision_mapping(path: str, marker: bytes, size: int) -> mmap.mmap:
        # Never create a receiver file: private container mounts must fail rather
        # than silently map zero pixels. Validate the file through the same fd used
        # for mmap, avoiding a path check followed by a second, creating open.
        fd = os.open(path, os.O_RDWR)
        try:
            if (
                os.fstat(fd).st_size != _MAPPING_HEADER_SIZE + size
                or os.pread(fd, _MAPPING_HEADER_SIZE, 0) != marker
            ):
                raise ValueError("Vision mapping is not the leader's backing store")
            return mmap.mmap(fd, _MAPPING_HEADER_SIZE + size, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)

    def _node_layout(self, group, src_rank, pixel_ranks):
        key = (group, src_rank, pixel_ranks)
        if key not in self._layouts:
            ranks = (
                dist.get_process_group_ranks(group)
                if group is not None
                else list(range(dist.get_world_size()))
            )
            nodes = [None] * len(ranks)
            dist.all_gather_object(nodes, self.node_name, group=group)
            # Prefer the source on its own node. A node without readers
            # needs neither a leader nor a mapping.
            leaders = {}
            for rank, node in zip(ranks, nodes, strict=True):
                if pixel_ranks is not None and rank not in pixel_ranks:
                    continue
                if node not in leaders or rank == src_rank:
                    leaders[node] = rank
            reads = pixel_ranks is None or dist.get_rank() in pixel_ranks
            leader = leaders.get(self.node_name) if reads else None
            self._layouts[key] = (ranks, list(leaders.values()), leader)
        return self._layouts[key]

    def _map_batch(
        self,
        specs: list[_VisionSpec],
        ranks: list[int],
        leader: int | None,
        group: dist.ProcessGroup | None,
    ) -> list[torch.Tensor]:
        # One mapping per batch, with aligned offsets for mixed dtypes.
        offsets = []
        total = 0
        for spec in specs:
            offsets.append(_MAPPING_HEADER_SIZE + total)
            size = math.prod(spec.shape) * spec.dtype.itemsize
            total += (size + 63) // 64 * 64
        path = marker = None
        try:
            with _mapping_phase(ranks, group, "creation"):
                if dist.get_rank() == leader:
                    fd, path = tempfile.mkstemp(
                        prefix=f"areal-vision-{os.environ.get('SLURM_JOB_ID', 'local')}-",
                        dir=envs.AREAL_VISION_SHM_DIR.get(),
                    )
                    try:
                        marker = os.urandom(_MAPPING_HEADER_SIZE)
                        # Reserve space before any rank writes. On tmpfs a sparse
                        # mapping can otherwise SIGBUS halfway through a copy.
                        os.posix_fallocate(fd, 0, _MAPPING_HEADER_SIZE + total)
                        if os.write(fd, marker) != len(marker):
                            raise OSError("Incomplete vision mapping header write")
                    finally:
                        os.close(fd)
            names = [None] * len(ranks)
            dist.all_gather_object(names, (path, marker), group=group)
            with _mapping_phase(ranks, group, "opening"):
                views = []
                if leader is not None:
                    local_path, local_marker = names[ranks.index(leader)]
                    storage = self._open_vision_mapping(local_path, local_marker, total)
                    # Each tensor retains the mmap, but has its own storage bounds.
                    views = [
                        torch.frombuffer(
                            storage,
                            dtype=spec.dtype,
                            count=math.prod(spec.shape),
                            offset=offset,
                        ).reshape(spec.shape)
                        for spec, offset in zip(specs, offsets, strict=True)
                    ]
            with _mapping_phase(ranks, group, "unlink"):
                if path is not None:
                    os.unlink(path)
                    path = None
            return views
        finally:
            if path is not None:
                with suppress(OSError):
                    os.unlink(path)

    def __call__(
        self,
        data,
        src_rank=0,
        group=None,
        *,
        preserve_tensor_aliases=False,
        pixel_ranks: tuple[int, ...] | None = None,
    ):
        """The source can restrict pixel delivery while broadcasting grids to all."""
        if dist.get_backend(group) != "gloo":
            return self.broadcast_container(
                RTensor.localize(data, preserve_tensor_aliases=preserve_tensor_aliases),
                src_rank=src_rank,
                group=group,
                preserve_tensor_aliases=preserve_tensor_aliases,
            )

        rank = dist.get_rank()
        tensors = []
        skeleton = data
        metadata = [None, None, pixel_ranks]
        if rank == src_rank:
            try:
                # Keep HTTP-only jobs on the single-fetch path. In RDMA mode
                # remove image references before localizing tokens and grids.
                pixels_only = pixel_ranks is not None
                share = preserve_tensor_aliases or pixels_only
                if share and rdma_tensor_batch.enabled():
                    skeleton, tensors = _extract_vision(data, pixels_only=pixels_only)
                    skeleton = RTensor.localize(skeleton, preserve_tensor_aliases=True)
                else:
                    skeleton = RTensor.localize(
                        data, preserve_tensor_aliases=preserve_tensor_aliases
                    )
                    if share:
                        skeleton, tensors = _extract_vision(
                            skeleton, pixels_only=pixels_only
                        )
                metadata[0] = [
                    _VisionSpec(
                        tuple(t.shape),
                        t.dtype,
                        t.shard if isinstance(t, RTensor) else None,
                    )
                    for t in tensors
                ]
            except Exception as exc:
                metadata[1] = f"{type(exc).__name__}: {exc}"
        dist.broadcast_object_list(metadata, src=src_rank, group=group)
        specs, error, pixel_ranks = metadata
        if error:
            raise RuntimeError(f"Vision input preparation failed: {error}")
        skeleton = self.broadcast_container(
            skeleton,
            src_rank=src_rank,
            group=group,
            preserve_tensor_aliases=preserve_tensor_aliases,
        )
        if not specs:
            return skeleton

        ranks, leaders, leader = self._node_layout(group, src_rank, pixel_ranks)
        views = self._map_batch(specs, ranks, leader, group)
        inline = [i for i, spec in enumerate(specs) if spec.shard is None]
        with _mapping_phase(ranks, group, "preparation"):
            if rank == leader:
                shards, targets = [], []
                for i, spec in enumerate(specs):
                    if spec.shard is not None:
                        shards.append(spec.shard)
                        targets.append(views[i])
                    elif rank == src_rank:
                        views[i].copy_(tensors[i])
                _fetch_into(shards, targets)
            elif rank == src_rank:
                # A source outside the reader set sends inline inputs directly.
                for i in inline:
                    tensors[i] = tensors[i].contiguous()
        for i in inline:
            if rank == src_rank:
                view = views[i] if views else tensors[i]
                sends = [
                    dist.isend(view, dst=destination, group=group)
                    for destination in leaders
                    if destination != src_rank
                ]
                for request in sends:
                    request.wait()
            elif rank == leader:
                dist.recv(views[i], src=src_rank, group=group)
        if inline:
            dist.barrier(group=group)
        return _restore_vision(skeleton, views)
