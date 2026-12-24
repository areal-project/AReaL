# SPDX-License-Identifier: Apache-2.0
"""Exact matching after Unicode/whitespace normalization over selected or all data fields."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from ..contracts import DataRecord, JsonObject, identity
from ..operator import DataOperator, OperatorContext, OperatorResult
from ..snapshot import file_digest, write_file
from .ingest import table_rows


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFKC", value).casefold().split())
    if isinstance(value, list):
        return list(map(_normalize, value))
    if isinstance(value, dict):
        return {k: _normalize(v) for k, v in value.items()}
    return value


@dataclass
class DedupExcludeOperator(DataOperator):
    exclude: list[str] = field(default_factory=list)
    dedup_fields: list[str] | None = None
    exclude_splits: list[str] = field(default_factory=list)
    exclude_families: list[str] = field(default_factory=list)
    split_field: str = "split"
    family_field: str = "family"

    def __post_init__(self) -> None:
        for names in (self.exclude, self.exclude_splits, self.exclude_families):
            if not isinstance(names, list) or not all(
                isinstance(n, str) and n for n in names
            ):
                raise ValueError("Exclusions must be lists of names")
        if self.dedup_fields is not None and (
            not isinstance(self.dedup_fields, list)
            or not self.dedup_fields
            or not all(isinstance(k, str) and k for k in self.dedup_fields)
        ):
            raise ValueError("dedup_fields must be a nonempty list of field names")
        for label, name in (
            ("split_field", self.split_field),
            ("family_field", self.family_field),
        ):
            if not isinstance(name, str) or not name:
                raise ValueError(f"{label} must be a nonempty field name")

    def _content_key(self, data: JsonObject) -> str:
        if self.dedup_fields is not None:
            view = {k: data.get(k) for k in self.dedup_fields}
        else:
            view = data
        return identity(_normalize(view))

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        excluded_ids: set[str] = set()
        fingerprints: set[str] = set()
        families = set(self.exclude_families)
        sources: list[str] = []

        def block(task_id: str, data: JsonObject) -> None:
            excluded_ids.add(task_id)
            fingerprints.add(self._content_key(data))
            if data.get(self.family_field):
                families.add(str(data[self.family_field]))

        for name in self.exclude:
            path = ctx.base_dir / name
            sources.append(file_digest(path))
            for row in table_rows(path):
                data = (
                    row["data"]
                    if "data" in row and isinstance(row["data"], dict)
                    else {k: v for k, v in row.items() if k != "task_id"}
                )
                block(row["task_id"], data)

        result = OperatorResult(provenance={"exclusions": sources})
        if self.exclude_splits:
            # Gather every held-out family before admitting the first candidate row.
            spool = ctx.workspace / "candidates.jsonl"

            def candidates() -> Iterator[dict[str, Any]]:
                for row in inputs:
                    if row.data.get(self.split_field) in self.exclude_splits:
                        block(row.task_id, row.data)
                        result.stats.before += 1
                        result.stats.excluded += 1
                    else:
                        yield asdict(row)

            write_file(spool, candidates())
            stream: Iterable[DataRecord] = (DataRecord(**r) for r in table_rows(spool))
        else:
            stream = inputs

        def generate() -> Iterator[DataRecord]:
            seen: dict[str, str] = {}
            ids: dict[str, str] = {}
            for row in stream:
                result.stats.before += 1
                key = self._content_key(row.data)
                if (
                    row.task_id in excluded_ids
                    or key in fingerprints
                    or row.data.get(self.family_field) in families
                ):
                    result.stats.excluded += 1
                    continue
                if ids.setdefault(row.task_id, key) != key:
                    raise ValueError(
                        "Same task ID refers to different candidate content"
                    )
                full_digest = identity([_normalize(row.data), row.files])
                if key in seen:
                    if seen[key] != full_digest:
                        raise ValueError(
                            "Duplicate records have conflicting fields or files"
                        )
                    result.stats.duplicates += 1
                else:
                    seen[key] = full_digest
                    result.stats.after += 1
                    yield row

        result.records = generate()
        return result
