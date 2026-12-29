# SPDX-License-Identifier: Apache-2.0
"""Declarative multi-input DAG join operator with explicit conflict handling."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from typing import Literal

from ..contracts import DataRecord, JsonObject
from ..join import JoinConfig, join_named_inputs
from ..operator import DataOperator, OperatorContext, OperatorResult
from .map import project_fields

ConflictPolicy = Literal["error", "anchor", "overwrite"]
_VALID_CONFLICT_POLICIES = frozenset({"error", "anchor", "overwrite"})


@dataclass
class JoinOperator(DataOperator):
    """Align and merge named scalar DAG inputs into one DataRecord stream."""

    join: JoinConfig | JsonObject = field(default_factory=JoinConfig)
    fields: dict[str, list[str]] | None = None
    prefixes: dict[str, str] | None = None
    on_conflict: ConflictPolicy = "error"
    include_files: list[str] | None = None

    def __post_init__(self) -> None:
        self._join = JoinConfig.coerce(self.join)
        if self.on_conflict not in _VALID_CONFLICT_POLICIES:
            raise ValueError(
                "join.on_conflict must be one of 'error', 'anchor', or 'overwrite'"
            )
        if self.on_conflict == "anchor" and self._join.anchor is None:
            raise ValueError("join.on_conflict='anchor' requires join.anchor")
        if self.fields is not None:
            if not isinstance(self.fields, dict) or not self.fields:
                raise ValueError(
                    "join.fields must map upstream role names to field name lists"
                )
            for role, cols in self.fields.items():
                if not isinstance(role, str) or not role.strip():
                    raise ValueError("join.fields keys must be nonempty role names")
                if (
                    not isinstance(cols, list)
                    or any(
                        not isinstance(col, str) or not col or col == "task_id"
                        for col in cols
                    )
                    or len(cols) != len(set(cols))
                ):
                    raise ValueError(
                        f"join.fields[{role!r}] must be a list of unique non-reserved field names"
                    )
        if self.prefixes is not None:
            if not isinstance(self.prefixes, dict) or any(
                not isinstance(role, str)
                or not role.strip()
                or not isinstance(prefix, str)
                for role, prefix in self.prefixes.items()
            ):
                raise ValueError(
                    "join.prefixes must map nonempty role names to string prefixes"
                )
        if self.include_files is not None:
            if (
                not isinstance(self.include_files, list)
                or any(
                    not isinstance(role, str) or not role.strip()
                    for role in self.include_files
                )
                or len(self.include_files) != len(set(self.include_files))
            ):
                raise ValueError(
                    "join.include_files must be a list of unique nonempty role names"
                )

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        if not ctx.named_inputs:
            raise ValueError("join operator requires named DAG inputs")

        available_roles = set(ctx.named_inputs)
        for attr, mapping in (
            ("fields", self.fields),
            ("prefixes", self.prefixes),
        ):
            if mapping is not None:
                unknown = set(mapping) - available_roles
                if unknown:
                    raise ValueError(
                        f"join.{attr} references unknown upstream role(s): {sorted(unknown)}"
                    )
        if self.include_files is not None:
            unknown = set(self.include_files) - available_roles
            if unknown:
                raise ValueError(
                    f"join.include_files references unknown upstream role(s): {sorted(unknown)}"
                )

        joined = join_named_inputs(ctx, self._join, allow_collections=False)

        anchor_role = self._join.anchor
        role_order = (
            [anchor_role, *(r for r in ctx.named_inputs if r != anchor_role)]
            if anchor_role is not None
            else list(ctx.named_inputs)
        )
        before_role = anchor_role or role_order[0]
        before_count = sum(1 for _ in ctx.read_named(before_role))
        file_roles = (
            list(self.include_files) if self.include_files is not None else role_order
        )
        prefixes = self.prefixes or {}

        result = OperatorResult()
        result.stats.before = before_count
        result.stats.after = len(joined)
        result.stats.excluded = max(0, before_count - len(joined))

        def generate() -> Iterator[DataRecord]:
            for item in joined:
                merged_data: JsonObject = {}
                data_owner: dict[str, str] = {}
                for role in role_order:
                    rec = item.scalars.get(role)
                    if rec is None:
                        continue
                    if self.fields is not None:
                        if role not in self.fields:
                            continue
                        projected = project_fields(
                            rec.data, self.fields[role], label=f"join.fields[{role!r}]"
                        )
                    else:
                        projected = rec.data
                    prefix = prefixes.get(role, "")
                    for key, value in projected.items():
                        out_key = f"{prefix}{key}"
                        if out_key in merged_data:
                            if self.on_conflict == "error":
                                raise ValueError(
                                    f"Field collision on {out_key!r} while joining task "
                                    f"{item.task_id!r} (roles {data_owner[out_key]!r} and {role!r}); "
                                    "set join.prefixes or join.on_conflict"
                                )
                            if self.on_conflict == "anchor":
                                if data_owner[out_key] == anchor_role:
                                    continue
                                raise ValueError(
                                    f"Field collision on {out_key!r} between non-anchor roles "
                                    f"{data_owner[out_key]!r} and {role!r} for task {item.task_id!r}"
                                )
                        merged_data[out_key] = value
                        data_owner[out_key] = role

                merged_files: dict[str, JsonObject] = {}
                file_owner: dict[str, str] = {}
                for role in file_roles:
                    rec = item.scalars.get(role)
                    if rec is None or not rec.files:
                        continue
                    for rel, desc in rec.files.items():
                        if rel in merged_files:
                            if self.on_conflict == "error":
                                raise ValueError(
                                    f"File collision on {rel!r} while joining task "
                                    f"{item.task_id!r} (roles {file_owner[rel]!r} and {role!r})"
                                )
                            if self.on_conflict == "anchor":
                                if file_owner[rel] == anchor_role:
                                    continue
                                raise ValueError(
                                    f"File collision on {rel!r} between non-anchor roles "
                                    f"{file_owner[rel]!r} and {role!r} for task {item.task_id!r}"
                                )
                        merged_files[rel] = desc
                        file_owner[rel] = role

                yield DataRecord(item.task_id, merged_data, merged_files)

        result.records = generate()
        return result
