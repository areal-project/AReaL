# SPDX-License-Identifier: Apache-2.0
"""Application functions receive only detached public data."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any

from ..contracts import DataRecord, JsonObject, identity, positive_int
from ..execution_utils import batches, resolve_function
from ..executor import TransientInfraError
from ..operator import DataOperator, OperatorContext, OperatorResult


def resolve(spec: str) -> tuple[Callable[..., Any], str]:
    fn, source_digest = resolve_function(spec)
    return fn, identity([spec, source_digest])


@dataclass
class MapOperator(DataOperator):
    implementation: str
    params: JsonObject = field(default_factory=dict)
    batch_size: int = 256

    def __post_init__(self) -> None:
        positive_int(self.batch_size, "batch_size")
        if not isinstance(self.params, dict):
            raise ValueError("map params must be an object")
        self.fn, self.digest = resolve(self.implementation)

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult(provenance={"implementation": self.digest})

        def generate() -> Iterator[DataRecord]:
            for batch in batches(inputs, self.batch_size):
                requests = (
                    {"task_id": r.task_id, "public": r.public, "params": self.params}
                    for r in batch
                )
                outcomes = ctx.executor.execute(
                    self.fn, requests, namespace="map:" + self.digest
                )
                for record, outcome in zip(batch, outcomes, strict=True):
                    result.stats.before += 1
                    outcome.count(result.stats)
                    if outcome.status == "infra":
                        raise TransientInfraError(outcome.error)
                    if outcome.status == "business":
                        continue
                    result.stats.after += 1
                    yield replace(record, public=outcome.value)

        result.records = generate()
        return result
