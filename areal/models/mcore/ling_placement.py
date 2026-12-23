# SPDX-License-Identifier: Apache-2.0
"""A fixed physical-to-logical expert permutation for packed Ling training."""

import csv
import io
import re
from dataclasses import dataclass
from functools import cached_property

import torch
import torch.distributed.checkpoint as dcp


@dataclass(frozen=True)
class ExpertPlacement:
    """Routing and HF names share this mapping, including across PP stages."""

    order: tuple[tuple[int, ...], ...]
    first_moe: int
    ep: int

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
        logical = self.order[int(match[1])][int(match[2])]
        return name[: match.start(2)] + str(logical)

    def checkpoint(self, *, tp: int, cp: int, pp: int, etp: int) -> dict:
        # Keep physical model and optimizer shards together. Use plain values
        # so a CPU exporter can decode them without importing Megatron.
        return dict(
            version=1,
            topology=(tp, cp, pp, self.ep, etp),
            first_moe=self.first_moe,
            physical_to_logical=self.order,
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
    key = "ling_expert_placement/shard_0_1"
    stored = None
    keys = reader.read_metadata().state_dict_metadata
    if key not in keys and any(k.startswith("ling_expert_placement") for k in keys):
        raise ValueError("Unknown Ling expert placement format")
    if key in keys:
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
