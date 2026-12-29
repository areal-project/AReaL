# SPDX-License-Identifier: Apache-2.0
"""Explicit multi-input task_id and foreign-key join semantics for DAG operators."""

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
    on: str | dict[str, str] | None = None

    def __post_init__(self) -> None:
        if self.strategy not in _VALID_STRATEGIES:
            raise ValueError(
                "join.strategy must be one of strict, inner, left, or gate"
            )
        if self.anchor is not None and (
            not isinstance(self.anchor, str) or not self.anchor.strip()
        ):
            raise ValueError("join.anchor must be a nonempty role name")
        if self.on is not None:
            if isinstance(self.on, str):
                if not self.on.strip():
                    raise ValueError("join.on must be a nonempty field name")
            elif isinstance(self.on, dict):
                if not self.on or any(
                    not isinstance(k, str)
                    or not k.strip()
                    or not isinstance(v, str)
                    or not v.strip()
                    for k, v in self.on.items()
                ):
                    raise ValueError(
                        "join.on mapping must map nonempty role names to nonempty field names"
                    )
                object.__setattr__(self, "on", dict(self.on))
            else:
                raise ValueError(
                    "join.on must be a nonempty field name or {role: field} mapping"
                )
        if self.strategy in {"left", "gate"} and not self.anchor:
            raise ValueError(
                f"join.strategy={self.strategy!r} requires an explicit join.anchor role"
            )
        if (
            self.on is None
            and self.strategy in {"strict", "inner"}
            and self.anchor is not None
        ):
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


def _record_join_key(record: DataRecord, field_name: str, label: str) -> str:
    if field_name == "task_id" and "task_id" not in record.data:
        return record.task_id
    if field_name not in record.data:
        raise ValueError(
            f"Missing join key field {field_name!r} for task_id {record.task_id!r} "
            f"in upstream {label!r}"
        )
    raw = record.data[field_name]
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            f"Join key field {field_name!r} must be a nonempty string for task_id "
            f"{record.task_id!r} in upstream {label!r}"
        )
    return raw


def _index_by_key(
    records: list[DataRecord], field_name: str, label: str, *, hint: str = ""
) -> dict[str, DataRecord]:
    by_key: dict[str, DataRecord] = {}
    for rec in records:
        key = _record_join_key(rec, field_name, label)
        if key in by_key:
            suffix = f" ({hint})" if hint else ""
            raise ValueError(
                f"Duplicate join key {key!r} (field {field_name!r}) in upstream "
                f"{label!r}{suffix}"
            )
        by_key[key] = rec
    return by_key


def _join_by_foreign_key(
    ctx: OperatorContext,
    config: JoinConfig,
    *,
    allow_collections: bool,
) -> list[JoinedTask]:
    assert config.on is not None
    if isinstance(config.on, dict):
        unknown_roles = set(config.on) - set(ctx.named_inputs)
        if unknown_roles:
            raise ValueError(
                f"join.on references unknown upstream role(s): {sorted(unknown_roles)}"
            )

    def _field_for(role: str) -> str:
        if isinstance(config.on, str):
            return config.on
        assert isinstance(config.on, dict)
        return config.on.get(role, "task_id")

    scalar_lists: dict[str, list[DataRecord]] = {}
    group_lists: dict[str, dict[str, list[DataRecord]]] = {}
    for role, entry in ctx.named_inputs.items():
        if isinstance(entry, Path):
            recs = list(ctx.read_named(role))
            _index_records(recs, role)  # Always require unique task_id per role.
            scalar_lists[role] = recs
        else:
            if not allow_collections:
                raise ValueError(
                    f"Operator expects scalar role inputs, got collection for {role!r}"
                )
            grouped: dict[str, list[DataRecord]] = {}
            for upstream_id, recs in ctx.read_group(role).items():
                _index_records(recs, f"{role}/{upstream_id}")
                grouped[upstream_id] = recs
            group_lists[role] = grouped

    anchor_role = config.anchor
    if anchor_role is not None:
        if anchor_role in group_lists:
            raise ValueError(
                f"join.anchor {anchor_role!r} must reference a scalar input role, "
                "not a collection role"
            )
        if anchor_role not in scalar_lists:
            raise ValueError(
                f"Unknown join.anchor role {anchor_role!r}; "
                f"available scalar roles: {sorted(scalar_lists)}"
            )
    else:
        if not scalar_lists:
            raise ValueError(
                "join.on without join.anchor requires at least one scalar input role"
            )
        anchor_role = next(iter(scalar_lists))

    # When join.anchor is explicitly set, anchor may carry N rows per join key (N-to-1);
    # all non-anchor roles must be unique lookup tables (no many-to-many expansion).
    # When join.anchor is omitted, every role must have unique join keys (1-to-1).
    anchor_field = _field_for(anchor_role)
    anchor_records = scalar_lists[anchor_role]
    anchor_pairs: list[tuple[DataRecord, str]] = [
        (rec, _record_join_key(rec, anchor_field, anchor_role))
        for rec in anchor_records
    ]
    if config.anchor is None:
        seen_anchor_keys: set[str] = set()
        for _, key in anchor_pairs:
            if key in seen_anchor_keys:
                raise ValueError(
                    f"Duplicate join key {key!r} (field {anchor_field!r}) in upstream "
                    f"{anchor_role!r}; set join.anchor for N-to-1 joins"
                )
            seen_anchor_keys.add(key)

    lookup_hint = (
        "many-to-many joins are not supported; lookup roles must have unique keys"
        if config.anchor is not None
        else "set join.anchor for N-to-1 joins"
    )
    lookup_scalars: dict[str, dict[str, DataRecord]] = {}
    lookup_groups: dict[str, dict[str, dict[str, DataRecord]]] = {}
    lookup_sources: list[tuple[str, dict[str, DataRecord]]] = []

    for role, recs in scalar_lists.items():
        if role == anchor_role:
            continue
        by_key = _index_by_key(recs, _field_for(role), role, hint=lookup_hint)
        lookup_scalars[role] = by_key
        lookup_sources.append((role, by_key))

    for role, grouped in group_lists.items():
        role_field = _field_for(role)
        indexed_group: dict[str, dict[str, DataRecord]] = {}
        for upstream_id, recs in grouped.items():
            label = f"{role}/{upstream_id}"
            by_key = _index_by_key(recs, role_field, label, hint=lookup_hint)
            indexed_group[upstream_id] = by_key
            lookup_sources.append((label, by_key))
        lookup_groups[role] = indexed_group

    anchor_keys = {key for _, key in anchor_pairs}
    if config.strategy == "strict":
        for label, by_key in lookup_sources:
            for _, key in anchor_pairs:
                if key not in by_key:
                    raise ValueError(
                        f"Missing join key {key!r} in upstream {label!r} "
                        "(join.strategy='strict')"
                    )
            for key in by_key:
                if key not in anchor_keys:
                    raise ValueError(
                        f"Missing join key {key!r} in upstream {anchor_role!r} "
                        "(join.strategy='strict')"
                    )
        selected = anchor_pairs
    elif config.strategy == "inner":
        selected = [
            (rec, key)
            for rec, key in anchor_pairs
            if all(key in by_key for _, by_key in lookup_sources)
        ]
    elif config.strategy == "left":
        selected = anchor_pairs
    else:  # gate
        for _, key in anchor_pairs:
            for label, by_key in lookup_sources:
                if key not in by_key:
                    raise ValueError(
                        f"Missing gated join key {key!r} in upstream {label!r}"
                    )
        selected = anchor_pairs

    joined: list[JoinedTask] = []
    for rec, key in selected:
        scalars: dict[str, DataRecord | None] = {anchor_role: rec}
        for role, by_key in lookup_scalars.items():
            scalars[role] = by_key.get(key)
        groups: dict[str, list[tuple[str, DataRecord]]] = {
            role: [
                (upstream_id, by_key[key])
                for upstream_id, by_key in indexed_group.items()
                if key in by_key
            ]
            for role, indexed_group in lookup_groups.items()
        }
        joined.append(
            JoinedTask(
                task_id=rec.task_id,
                base_record=rec,
                scalars=scalars,
                groups=groups,
            )
        )
    return joined


def join_named_inputs(
    ctx: OperatorContext,
    config: JoinConfig,
    *,
    allow_collections: bool = True,
) -> list[JoinedTask]:
    """Align named DAG inputs according to config.strategy without order dependence."""
    if not ctx.named_inputs:
        raise ValueError("join_named_inputs requires named DAG inputs")

    if config.on is not None:
        return _join_by_foreign_key(ctx, config, allow_collections=allow_collections)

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
