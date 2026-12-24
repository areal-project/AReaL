# SPDX-License-Identifier: Apache-2.0
"""Group-level validation, top-k reduction, and optional UDF reducers over DataRecord streams."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Literal

from ..contracts import DataRecord, JsonObject, identity, positive_int
from ..execution_utils import batches
from ..executor import TransientInfraError
from ..operator import DataOperator, OperatorContext, OperatorResult
from .filter_select import _OPS
from .map import resolve


def _validate_where_count_rule(rule: JsonObject) -> None:
    if not isinstance(rule, dict):
        raise ValueError("group_by.where_count entries must be objects")
    field_name = rule.get("field")
    if not isinstance(field_name, str) or not field_name.strip():
        raise ValueError("group_by.where_count entry requires a nonempty 'field'")
    allowed_meta = {"field", "min", "max"}
    ops = {k: v for k, v in rule.items() if k not in allowed_meta}
    if not ops or ops.keys() - _OPS.keys():
        raise ValueError(
            "group_by.where_count entry must specify valid comparison operator(s)"
        )
    min_count = rule.get("min")
    max_count = rule.get("max")
    if min_count is None and max_count is None:
        raise ValueError("group_by.where_count entry requires 'min' and/or 'max'")
    if min_count is not None:
        positive_int(min_count, "where_count.min", minimum=0)
    if max_count is not None:
        positive_int(max_count, "where_count.max", minimum=0)
    if min_count is not None and max_count is not None and min_count > max_count:
        raise ValueError("where_count.min cannot exceed where_count.max")


def _parse_reduced_record(item: object, fallback_id: str) -> DataRecord:
    if not isinstance(item, dict):
        raise ValueError("group_by reducer must return a dict or list of dicts")
    if (
        "data" in item
        and isinstance(item["data"], dict)
        and set(item) <= {"task_id", "data", "files"}
    ):
        tid = item.get("task_id", fallback_id)
        if not isinstance(tid, str) or not tid.strip():
            raise ValueError("group_by reduced record has invalid 'task_id'")
        files = item.get("files", {})
        if not isinstance(files, dict):
            raise ValueError("group_by reduced record 'files' must be an object")
        return DataRecord(tid, dict(item["data"]), dict(files))
    raw_tid = item.get("task_id", fallback_id)
    if not isinstance(raw_tid, str) or not raw_tid.strip():
        raise ValueError("group_by reduced record has invalid 'task_id'")
    data = {k: v for k, v in item.items() if k != "task_id"}
    return DataRecord(raw_tid, data)


@dataclass
class GroupByOperator(DataOperator):
    """Group records by a data field, enforce group predicates, and reduce or select."""

    by: str
    min_size: int | None = None
    max_size: int | None = None
    distinct_fields: list[str] = field(default_factory=list)
    where_count: list[JsonObject] = field(default_factory=list)
    on_group_fail: Literal["drop", "error"] = "drop"
    select: Literal["all", "top_k"] = "all"
    k: int = 1
    sort_by: str | None = None
    descending: bool = True
    seed: int | None = None
    implementation: str | None = None
    params: JsonObject = field(default_factory=dict)
    batch_size: int = 256

    def __post_init__(self) -> None:
        if not isinstance(self.by, str) or not self.by.strip():
            raise ValueError("group_by.by must be a nonempty field name")
        if self.min_size is not None:
            positive_int(self.min_size, "group_by.min_size")
        if self.max_size is not None:
            positive_int(self.max_size, "group_by.max_size")
        if (
            self.min_size is not None
            and self.max_size is not None
            and self.min_size > self.max_size
        ):
            raise ValueError("group_by.min_size cannot exceed group_by.max_size")
        if not isinstance(self.distinct_fields, list) or not all(
            isinstance(f, str) and f.strip() for f in self.distinct_fields
        ):
            raise ValueError(
                "group_by.distinct_fields must be a list of nonempty field names"
            )
        if not isinstance(self.where_count, list):
            raise ValueError("group_by.where_count must be a list of rule objects")
        for rule in self.where_count:
            _validate_where_count_rule(rule)
        if self.on_group_fail not in {"drop", "error"}:
            raise ValueError("group_by.on_group_fail must be 'drop' or 'error'")
        if self.select not in {"all", "top_k"}:
            raise ValueError("group_by.select must be 'all' or 'top_k'")
        if self.select == "top_k":
            positive_int(self.k, "group_by.k")
        elif self.k != 1:
            raise ValueError("group_by.k is only supported with select='top_k'")
        if self.sort_by is not None and (
            not isinstance(self.sort_by, str) or not self.sort_by.strip()
        ):
            raise ValueError("group_by.sort_by must be a nonempty field name")
        if not isinstance(self.descending, bool):
            raise ValueError("group_by.descending must be a boolean")
        if self.seed is not None:
            positive_int(self.seed, "group_by.seed", minimum=0)
        if not isinstance(self.params, dict):
            raise ValueError("group_by.params must be an object")
        positive_int(self.batch_size, "group_by.batch_size")
        if self.implementation is not None:
            if self.select != "all" or self.sort_by is not None:
                raise ValueError(
                    "group_by.implementation cannot be combined with select='top_k' or sort_by"
                )
            self.fn, self.digest = resolve(self.implementation)
        else:
            self.fn, self.digest = None, None

    def _validate_group(
        self, group_key: object, members: list[DataRecord]
    ) -> str | None:
        size = len(members)
        if self.min_size is not None and size < self.min_size:
            return f"group {group_key!r} size {size} < min_size {self.min_size}"
        if self.max_size is not None and size > self.max_size:
            return f"group {group_key!r} size {size} > max_size {self.max_size}"
        for field_name in self.distinct_fields:
            seen_vals: set[str] = set()
            for rec in members:
                if field_name not in rec.data or rec.data[field_name] is None:
                    return (
                        f"group {group_key!r} missing distinct field {field_name!r} "
                        f"in task {rec.task_id!r}"
                    )
                val_id = identity(rec.data[field_name])
                if val_id in seen_vals:
                    return (
                        f"group {group_key!r} has duplicate value for distinct field "
                        f"{field_name!r}"
                    )
                seen_vals.add(val_id)
        for rule in self.where_count:
            field_name = rule["field"]
            preds = {
                op: target
                for op, target in rule.items()
                if op not in {"field", "min", "max"}
            }
            matched = sum(
                1
                for rec in members
                if rec.data.get(field_name) is not None
                and all(
                    _OPS[op](rec.data.get(field_name), target)
                    for op, target in preds.items()
                )
            )
            min_count = rule.get("min")
            max_count = rule.get("max")
            if min_count is not None and matched < min_count:
                return (
                    f"group {group_key!r} matched {matched} for {field_name!r}, "
                    f"expected >= {min_count}"
                )
            if max_count is not None and matched > max_count:
                return (
                    f"group {group_key!r} matched {matched} for {field_name!r}, "
                    f"expected <= {max_count}"
                )
        return None

    def _select_members(self, members: list[DataRecord]) -> list[DataRecord]:
        ordered = list(members)
        if self.seed is not None:
            ordered.sort(key=lambda r: identity([self.seed, r.task_id]))
        if self.sort_by is not None:
            ordered = [r for r in ordered if r.data.get(self.sort_by) is not None]
            ordered.sort(key=lambda r: r.data[self.sort_by], reverse=self.descending)
        if self.select == "top_k":
            return ordered[: self.k]
        return ordered

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        provenance: JsonObject = {"by": self.by}
        if self.digest is not None:
            provenance["implementation"] = self.digest
        result = OperatorResult(provenance=provenance)

        groups: OrderedDict[str, tuple[object, list[DataRecord]]] = OrderedDict()
        for row in inputs:
            result.stats.before += 1
            if self.by not in row.data or row.data[self.by] is None:
                raise ValueError(
                    f"Missing group_by field {self.by!r} in task {row.task_id!r}"
                )
            raw_key = row.data[self.by]
            norm_key = identity(raw_key)
            if norm_key not in groups:
                groups[norm_key] = (raw_key, [])
            groups[norm_key][1].append(row)

        passing: list[tuple[object, list[DataRecord]]] = []
        for raw_key, members in groups.values():
            failure = self._validate_group(raw_key, members)
            if failure is not None:
                if self.on_group_fail == "error":
                    raise ValueError(failure)
                result.stats.excluded += len(members)
                continue
            result.stats.eligible += len(members)
            passing.append((raw_key, members))

        def generate() -> Iterator[DataRecord]:
            seen_ids: set[str] = set()

            def _emit(rec: DataRecord) -> DataRecord:
                if rec.task_id in seen_ids:
                    raise ValueError(f"Duplicate task_id {rec.task_id!r} in group_by")
                seen_ids.add(rec.task_id)
                result.stats.after += 1
                return rec

            if self.fn is None:
                for _, members in passing:
                    for rec in self._select_members(members):
                        yield _emit(rec)
                return

            assert self.digest is not None
            namespace = f"group_by:{self.digest}"
            for batch in batches(passing, self.batch_size):
                requests = (
                    {
                        "group_key": raw_key,
                        "records": [asdict(r) for r in members],
                        "params": self.params,
                    }
                    for raw_key, members in batch
                )
                outcomes = ctx.executor.execute(self.fn, requests, namespace=namespace)
                for (raw_key, _), outcome in zip(batch, outcomes, strict=True):
                    outcome.count(result.stats)
                    if outcome.status == "infra":
                        raise TransientInfraError(outcome.error)
                    if outcome.status == "business":
                        continue
                    val = outcome.value
                    if isinstance(val, dict):
                        yield _emit(_parse_reduced_record(val, str(raw_key)))
                    elif isinstance(val, list):
                        for idx, item in enumerate(val):
                            yield _emit(
                                _parse_reduced_record(item, f"{raw_key}__{idx}")
                            )
                    else:
                        raise ValueError(
                            "group_by implementation must return a dict or list of dicts"
                        )

        result.records = generate()
        return result
