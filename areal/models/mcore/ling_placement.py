# SPDX-License-Identifier: Apache-2.0
"""A fixed physical-to-logical expert permutation for packed Ling training."""

import csv
import io
import re
from dataclasses import dataclass
from functools import cached_property, partial
from typing import TYPE_CHECKING

import torch
import torch.distributed.checkpoint as dcp

if TYPE_CHECKING:
    from areal.api import MegatronParallelStrategy
    from areal.engine.megatron_utils.checkpointer import CheckpointMetadata

_PLACEMENT_KEY = "ling_expert_placement"


@dataclass(frozen=True)
class ExpertPlacement:
    """Routing and HF names share this mapping, including across PP stages."""

    physical_to_logical: tuple[tuple[int, ...], ...]
    first_moe: int
    ep: int

    @property
    def order(self) -> tuple[tuple[int, ...], ...]:
        """Compatibility alias for physical-to-logical expert IDs."""
        return self.physical_to_logical

    @classmethod
    def from_csv(
        cls, text: str, *, layers: int, first_moe: int, experts: int, ep: int
    ) -> "ExpertPlacement":
        """Apply changes to the identity map. The CSV uses zero-based global layers."""
        if not 0 <= first_moe < layers or ep <= 0 or experts <= 0 or experts % ep:
            raise ValueError("Invalid Ling MoE dimensions or EP size")
        slots = experts // ep
        order = [list(range(experts)) for _ in range(layers)]
        sources = set()
        destinations = set()
        reader = csv.DictReader(io.StringIO(text))
        fields = (
            "layer_0_based",
            "logical_expert_id",
            "current_ep_rank",
            "current_local_slot",
            "proposed_ep_rank",
            "proposed_local_slot",
        )
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or not set(fields).issubset(names):
            raise ValueError("Missing or duplicate expert placement CSV columns")
        for row in reader:
            try:
                layer, logical, src, old, dst, new = (int(row[key]) for key in fields)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Malformed expert placement row {reader.line_num}"
                ) from exc
            physical = dst * slots + new
            if (
                None in row
                or not first_moe <= layer < layers
                or not 0 <= logical < experts
                or divmod(logical, slots) != (src, old)
                or not 0 <= dst < ep
                or not 0 <= new < slots
                or (layer, logical) in sources
                or (layer, physical) in destinations
            ):
                raise ValueError(
                    f"Invalid or duplicate expert placement row {reader.line_num}"
                )
            sources.add((layer, logical))
            destinations.add((layer, physical))
            order[layer][physical] = logical
        # Unlisted experts stay in their original slots. Every moved expert
        # must vacate a slot filled by another entry in the same layer.
        if not sources or sources != destinations:
            raise ValueError("Expected nonempty, bijective expert placement")
        return cls(tuple(map(tuple, order)), first_moe, ep)

    def logical_name(self, name: str) -> str:
        """Translate global MCore grouped expert weights only, never router bias."""
        if ".mlp.experts." not in name:
            return name
        match = re.fullmatch(
            r"decoder\.layers\.(\d+)\.mlp\.experts\.linear_fc[12]\.weight(\d+)", name
        )
        if not match or int(match[1]) < self.first_moe:
            raise ValueError(f"Unsupported Ling expert weight {name}")
        logical = self.physical_to_logical[int(match[1])][int(match[2])]
        return name[: match.start(2)] + str(logical)

    def checkpoint(self, *, tp: int, cp: int, pp: int, etp: int) -> dict:
        # Keep physical model and optimizer shards together. Use plain values
        # so a CPU exporter can decode them without importing Megatron.
        return dict(
            version=1,
            topology=(tp, cp, pp, self.ep, etp),
            first_moe=self.first_moe,
            physical_to_logical=self.physical_to_logical,
        )


class _PlacementReader(dcp.FileSystemReader):
    # dcp.load calls read_metadata again after the optional-key check.
    @cached_property
    def metadata(self) -> dcp.Metadata:
        return super().read_metadata()

    def read_metadata(self) -> dcp.Metadata:
        return self.metadata


def read_checkpoint_placement(reader: dcp.FileSystemReader) -> dict | None:
    """Decode the optional ShardedObject identically on resume and CPU export."""
    key = f"{_PLACEMENT_KEY}/shard_0_1"
    keys = [
        k
        for k in reader.read_metadata().state_dict_metadata
        if k.startswith(_PLACEMENT_KEY)
    ]
    if not keys:
        return None
    if keys != [key]:
        raise ValueError("Unknown Ling expert placement format")
    state = {key: io.BytesIO()}
    dcp.load(state, storage_reader=reader, no_dist=True)
    value = state[key]
    if isinstance(value, io.BytesIO):
        value.seek(0)
        value = torch.load(value, weights_only=True)
    (stored,) = value
    if not isinstance(stored, dict):
        raise ValueError("Malformed Ling expert placement in checkpoint")
    return stored


def check_checkpoint_placement(path: str, expected: dict | None) -> None:
    """Validate the physical layout before reading any model or optimizer tensor."""
    if read_checkpoint_placement(_PlacementReader(path)) != expected:
        raise ValueError(
            "Ling expert placement or topology differs from the checkpoint"
        )


def placement_metadata(
    placement: ExpertPlacement | None,
    parallel: "MegatronParallelStrategy",
) -> "CheckpointMetadata":
    """Always preflight, including a native model loading a rearranged DCP."""
    from areal.engine.megatron_utils.checkpointer import CheckpointMetadata

    expected = None
    if placement is not None:
        expected = placement.checkpoint(
            tp=parallel.tensor_parallel_size,
            cp=parallel.context_parallel_size,
            pp=parallel.pipeline_parallel_size,
            etp=parallel.expert_tensor_parallel_size,
        )
    return CheckpointMetadata(
        _PLACEMENT_KEY, expected, partial(check_checkpoint_placement, expected=expected)
    )
