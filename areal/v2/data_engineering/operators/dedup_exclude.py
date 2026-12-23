# SPDX-License-Identifier: Apache-2.0
"""Exact matching after Unicode/whitespace normalization of public fields."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from typing import Any

from ..contracts import DataRecord, identity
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
    exclude_splits: list[str] = field(default_factory=list)
    exclude_families: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        for names in (self.exclude, self.exclude_splits, self.exclude_families):
            if not isinstance(names, list) or not all(
                isinstance(n, str) and n for n in names
            ):
                raise ValueError("Exclusions must be lists of names")

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        excluded_ids = set()
        fingerprints = set()
        families = set(self.exclude_families)
        sources = []

        def block(task_id: str, public: dict, metadata: dict) -> None:
            excluded_ids.add(task_id)
            fingerprints.add(identity(_normalize(public)))
            if metadata.get("family"):
                families.add(metadata["family"])

        for name in self.exclude:
            path = ctx.base_dir / name
            sources.append(file_digest(path))
            for row in table_rows(path):
                block(
                    row["task_id"],
                    row["public"] if "public" in row else row["input"],
                    row.get("metadata", {}),
                )
        result = OperatorResult(provenance={"exclusions": sources})
        if self.exclude_splits:
            # Gather every held-out family before admitting the first training row.
            spool = ctx.workspace / "candidates.jsonl"

            def candidates() -> Iterator[dict]:
                for row in inputs:
                    if row.metadata.get("split") in self.exclude_splits:
                        block(row.task_id, row.public, row.metadata)
                        result.stats.before += 1
                        result.stats.excluded += 1
                    else:
                        yield asdict(row)

            write_file(spool, candidates())
            stream = (DataRecord(**r) for r in table_rows(spool))
        else:
            stream = inputs

        def generate() -> Iterator[DataRecord]:
            seen = {}
            ids = {}
            for row in stream:
                result.stats.before += 1
                key = identity(_normalize(row.public))
                if (
                    row.task_id in excluded_ids
                    or key in fingerprints
                    or row.metadata.get("family") in families
                ):
                    result.stats.excluded += 1
                    continue
                if ids.setdefault(row.task_id, key) != key:
                    raise ValueError(
                        "Same task ID refers to different candidate content"
                    )
                reference = identity(row.reference)
                if key in seen:
                    if seen[key] != reference:
                        raise ValueError(
                            "Duplicate task inputs have conflicting references"
                        )
                    result.stats.duplicates += 1
                else:
                    seen[key] = reference
                    result.stats.after += 1
                    yield row

        result.records = generate()
        return result
