# SPDX-License-Identifier: Apache-2.0
"""Declarative predicates, ranking and deterministic per-group quotas."""

from __future__ import annotations

import operator
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from ..contracts import DataRecord, JsonObject, identity, positive_int
from ..operator import DataOperator, OperatorContext, OperatorResult

_OPS = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}


@dataclass
class FilterSelectOperator(DataOperator):
    where: dict[str, JsonObject] = field(default_factory=dict)
    sort_by: str | None = None
    descending: bool = False
    limit: int | None = None
    seed: int | None = None
    group_by: str | None = None
    quotas: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.where, dict) or any(
            not isinstance(ops, dict) or not ops or ops.keys() - _OPS.keys()
            for ops in self.where.values()
        ):
            raise ValueError("Expected metadata predicates using comparison operators")
        if not isinstance(self.descending, bool) or not isinstance(self.quotas, dict):
            raise ValueError("Expected boolean descending and a quotas mapping")
        for name in (self.group_by, self.sort_by):
            if name is not None and (not isinstance(name, str) or not name):
                raise ValueError("Expected a metadata field name")
        if self.limit is not None:
            positive_int(self.limit, "limit")
        if self.seed is not None:
            positive_int(self.seed, "seed", minimum=0)
        if bool(self.quotas) != bool(self.group_by):
            raise ValueError("Specify quotas and group_by together")
        for n in self.quotas.values():
            positive_int(n, "quota", minimum=0)

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult()

        def eligible() -> Iterator[DataRecord]:
            for row in inputs:
                result.stats.before += 1
                if all(
                    row.metadata.get(key) is not None
                    and _OPS[op](row.metadata.get(key), target)
                    for key, tests in self.where.items()
                    for op, target in tests.items()
                ):
                    if self.sort_by and row.metadata.get(self.sort_by) is None:
                        continue
                    result.stats.eligible += 1
                    yield row

        def select() -> Iterator[DataRecord]:
            rows: Iterable[DataRecord] = eligible()
            if self.seed is not None:
                rows = sorted(rows, key=lambda row: identity([self.seed, row.task_id]))
            if self.sort_by:
                rows = sorted(
                    rows,
                    key=lambda row: row.metadata[self.sort_by],
                    reverse=self.descending,
                )
            counts = Counter()
            for row in rows:
                if result.stats.after == self.limit:
                    # Continue draining the stream for audit counts.
                    continue
                if self.group_by:
                    group = row.metadata.get(self.group_by)
                    if group is None or counts[group] >= self.quotas.get(group, 0):
                        continue
                    counts[group] += 1
                result.stats.after += 1
                yield row

        result.records = select()
        return result
