# SPDX-License-Identifier: Apache-2.0

"""Opt-in Arena stream provenance for rejection-aware rollout sampling."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from areal.infra import workflow_context
from areal.utils import stats_tracker
from areal.utils.data import RolloutGroup, TrajBatchMeta
from areal.utils.stats_tracker import ReduceType

if TYPE_CHECKING:
    from examples.arena.arena_stream_dataloader import ArenaStreamDataLoader

    from areal.api.cli_args import _DatasetConfig


class ArenaStreamDataset:
    """Preserve a dataset's mixture while allowing same-stream replacements.

    ``stream_key`` identifies the source of each prompt. The original row order
    defines the base stream schedule, including any existing mixture weights.
    Training draws rows through independent per-stream cursors so replacements
    advance the affected source without consuming another source's base slot.
    Wrap only the training dataset; validation should use the original dataset.
    """

    def __init__(self, dataset: Any, *, stream_key: str) -> None:
        self.dataset = dataset
        self.stream_key = stream_key
        self.streams: list[str] = []
        self.indices: dict[str, list[int]] = defaultdict(list)
        for index in range(len(dataset)):
            stream = dataset[index].get(stream_key)
            if not isinstance(stream, str) or not stream:
                raise ValueError(
                    f"Row {index} must have a non-empty string {stream_key!r}"
                )
            self.streams.append(stream)
            self.indices[stream].append(index)
        if not self.streams:
            raise ValueError("ArenaStreamDataset must contain at least one row")

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.dataset[index]

    def create_rollout_dataloader(
        self,
        *,
        rank: int,
        world_size: int,
        dataset_config: _DatasetConfig,
        collate_fn: Callable | None,
    ) -> ArenaStreamDataLoader:
        from examples.arena.arena_stream_dataloader import ArenaStreamDataLoader

        from areal.utils.dataloader import create_dataloader

        if world_size != 1 or rank != 0:
            raise ValueError(
                "Arena stream replacement sampling requires a single rollout controller"
            )
        if collate_fn is not None:
            raise ValueError(
                "Arena stream replacement sampling requires the default list collator"
            )
        schedule = create_dataloader(self.streams, rank, world_size, dataset_config)
        return ArenaStreamDataLoader(self, schedule, shuffle=dataset_config.shuffle)


def get_arena_stream_name(data: dict[str, Any] | None) -> str | None:
    """Return the configured Arena stream name, falling back to its stream ID."""
    if not data:
        return None
    name = data.get("arena_stream_name") or data.get("stream_id")
    return str(name) if name else None


@dataclass(frozen=True)
class ArenaRolloutGroup(RolloutGroup):
    """Keep the source on Arena groups only, outside the model tensors."""

    stream_name: str = field(kw_only=True)

    @classmethod
    def from_task(cls, data: dict[str, Any], group: RolloutGroup) -> RolloutGroup:
        name = get_arena_stream_name(data)
        if not name:
            return group
        return cls(group.row_counts, group.rewards, stream_name=name)

    @staticmethod
    def record_disposition(data: dict[str, Any], metrics: dict[str, int]) -> None:
        name = get_arena_stream_name(data)
        if name:
            stats_tracker.get(workflow_context.stat_scope()).scalar(
                **{f"stream/{name}/{key}": value for key, value in metrics.items()}
            )

    def record_filter_metrics(self, metrics: dict[str, float]) -> None:
        stats_tracker.get("rollout").scalar(
            **{
                f"stream/{self.stream_name}/{key}": value
                for key, value in metrics.items()
            }
        )

    @staticmethod
    def record_training_metrics(meta: TrajBatchMeta, loss_mask: torch.Tensor) -> None:
        """Count training inputs per stream once per successful update.

        Export sums over the engine's DP group without model-parallel duplication.
        Names and definitions match the global PPO input denominators: n_groups
        counts input groups, n_seqs counts tensor rows, n_tokens includes all padded
        positions, and n_valid_tokens counts nonzero preprocessed loss-mask entries.
        Zero-advantage tokens still count; these are not gradient contribution counts.
        """
        if not meta.rollout_groups:
            return
        row_tokens = loss_mask.bool().sum(dim=-1, dtype=torch.float64)
        counts: dict[str, Counter[str]] = {}
        tokens: dict[str, torch.Tensor] = {}
        for group, group_tokens in zip(
            meta.rollout_groups, row_tokens.split(meta.traj_group_sizes), strict=True
        ):
            if not isinstance(group, ArenaRolloutGroup):
                continue
            name = group.stream_name
            counts.setdefault(name, Counter()).update(
                n_groups=1,
                n_seqs=group_tokens.numel(),
                n_tokens=group_tokens.numel() * loss_mask.shape[-1],
            )
            total = group_tokens.sum().reshape(1)
            tokens[name] = tokens[name] + total if name in tokens else total
        for name, stream in counts.items():
            stats_tracker.stat_compact(
                torch.ones(1, dtype=torch.bool, device=loss_mask.device),
                ReduceType.SUM,
                **{
                    f"stream/{name}/{key}": torch.tensor(
                        [value], dtype=torch.float64, device=loss_mask.device
                    )
                    for key, value in stream.items()
                },
                **{f"stream/{name}/n_valid_tokens": tokens[name]},
            )
