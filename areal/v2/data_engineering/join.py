# SPDX-License-Identifier: Apache-2.0
"""Explicit multi-input task_id join semantics for DAG operators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .contracts import DataRecord, JsonObject
from .operator import OperatorContext

JoinStrategy = Literal["strict", "inner", "left", "gate"]
_VALID_STRATEGIES = frozenset({"strict", "inner", "left", "gate"})


@dataclass(frozen=True)
class JoinConfig:
    """Declarative join policy across named DAG input roles."""

    strategy: JoinStrategy = "strict"
    anchor: str | None = None

    def __post_init__(self) -> None:
        if self.strategy not in _VALID_STRATEGIES:
            raise ValueError(
                "join.strategy must be one of strict, inner, left, or gate"
            )
        if self.anchor is not None and (
            not isinstance(self.anchor, str) or not self.anchor.strip()
        ):
            raise ValueError("join.anchor must be a nonempty role name")
        if self.strategy in {"left", "gate"} and not self.anchor:
            raise ValueError(
                f"join.strategy={self.strategy!r} requires an explicit join.anchor role"
            )
        if self.strategy in {"strict", "inner"} and self.anchor is not None:
            raise ValueError(
                f"join.strategy={self.strategy!r} does not accept join.anchor"
            )

    @classmethod
    def coerce(cls, value: JoinConfig | JsonObject | None) -> JoinConfig:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            try:
                return cls(**value)
            except TypeError as exc:
                raise ValueError(f"Invalid join configuration: {exc}") from exc
        raise ValueError("join must be a JoinConfig or mapping")


@dataclass(frozen=True)
class JoinedTask:
    """One task aligned across all named scalar and collection input roles."""

    task_id: str
    base_record: DataRecord
    scalars: dict[str, DataRecord | None]
    groups: dict[str, list[tuple[str, DataRecord]]]


def _index_records(records: list[DataRecord], label: str) -> dict[str, DataRecord]:
    by_id: dict[str, DataRecord] = {}
    for rec in records:
        if rec.task_id in by_id:
            raise ValueError(f"Duplicate task_id {rec.task_id!r} in upstream {label!r}")
        by_id[rec.task_id] = rec
    return by_id


def join_named_inputs(
    ctx: OperatorContext,
    config: JoinConfig,
    *,
    allow_collections: bool = True,
) -> list[JoinedTask]:
    """Align named DAG inputs according to config.strategy without order dependence."""
    if not ctx.named_inputs:
        raise ValueError("join_named_inputs requires named DAG inputs")

    scalar_roles: dict[str, dict[str, DataRecord]] = {}
    group_roles: dict[str, dict[str, dict[str, DataRecord]]] = {}
    all_sources: list[tuple[str, dict[str, DataRecord]]] = []

    for role, entry in ctx.named_inputs.items():
        if isinstance(entry, Path):
            by_id = _index_records(list(ctx.read_named(role)), role)
            scalar_roles[role] = by_id
            all_sources.append((role, by_id))
        else:
            if not allow_collections:
                raise ValueError(
                    f"Operator expects scalar role inputs, got collection for {role!r}"
                )
            grouped: dict[str, dict[str, DataRecord]] = {}
            for upstream_id, recs in ctx.read_group(role).items():
                label = f"{role}/{upstream_id}"
                by_id = _index_records(recs, label)
                grouped[upstream_id] = by_id
                all_sources.append((label, by_id))
            group_roles[role] = grouped

    anchor_map: dict[str, DataRecord] | None = None
    if config.anchor is not None:
        if config.anchor in group_roles:
            raise ValueError(
                f"join.anchor {config.anchor!r} must reference a scalar input role, "
                "not a collection role"
            )
        if config.anchor not in scalar_roles:
            raise ValueError(
                f"Unknown join.anchor role {config.anchor!r}; "
                f"available scalar roles: {sorted(scalar_roles)}"
            )
        anchor_map = scalar_roles[config.anchor]

    if config.strategy == "strict":
        ref_label, ref_map = all_sources[0]
        ref_ids = set(ref_map)
        for label, by_id in all_sources[1:]:
            for tid in ref_map:
                if tid not in by_id:
                    raise ValueError(
                        f"Missing task_id {tid!r} in upstream {label!r} "
                        "(join.strategy='strict')"
                    )
            for tid in by_id:
                if tid not in ref_ids:
                    raise ValueError(
                        f"Missing task_id {tid!r} in upstream {ref_label!r} "
                        "(join.strategy='strict')"
                    )
        selected_ids = list(ref_map)
    elif config.strategy == "inner":
        common = set(all_sources[0][1])
        for _, by_id in all_sources[1:]:
            common &= by_id.keys()
        selected_ids = [tid for tid in all_sources[0][1] if tid in common]
    elif config.strategy == "left":
        assert anchor_map is not None
        selected_ids = list(anchor_map)
    else:  # gate
        assert anchor_map is not None
        selected_ids = list(anchor_map)
        for tid in selected_ids:
            for label, by_id in all_sources:
                if tid not in by_id:
                    raise ValueError(
                        f"Missing gated task_id {tid!r} in upstream {label!r}"
                    )

    base_map = (
        anchor_map
        if anchor_map is not None
        else next(iter(scalar_roles.values()))
        if scalar_roles
        else all_sources[0][1]
    )

    joined: list[JoinedTask] = []
    for tid in selected_ids:
        scalars: dict[str, DataRecord | None] = {
            role: by_id.get(tid) for role, by_id in scalar_roles.items()
        }
        groups: dict[str, list[tuple[str, DataRecord]]] = {
            role: [
                (upstream_id, by_id[tid])
                for upstream_id, by_id in grouped.items()
                if tid in by_id
            ]
            for role, grouped in group_roles.items()
        }
        joined.append(
            JoinedTask(
                task_id=tid,
                base_record=base_map[tid],
                scalars=scalars,
                groups=groups,
            )
        )
    return joined
