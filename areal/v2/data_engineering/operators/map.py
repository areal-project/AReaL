# SPDX-License-Identifier: Apache-2.0
"""Per-record Python transformations with optional explicit field projection and 1-to-N expansion."""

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


def project_fields(
    data: JsonObject, fields: list[str] | None, *, label: str
) -> JsonObject:
    if fields is None:
        return dict(data)
    out: JsonObject = {}
    for key in fields:
        if key not in data:
            raise ValueError(f"Missing field {key!r} for {label}")
        out[key] = data[key]
    return out


@dataclass
class MapOperator(DataOperator):
    implementation: str
    input_fields: list[str] | None = None
    replace_data: bool = False
    expand: bool = False
    params: JsonObject = field(default_factory=dict)
    batch_size: int = 256

    def __post_init__(self) -> None:
        positive_int(self.batch_size, "batch_size")
        if not isinstance(self.params, dict):
            raise ValueError("map params must be an object")
        if not isinstance(self.replace_data, bool):
            raise ValueError("map.replace_data must be a boolean")
        if not isinstance(self.expand, bool):
            raise ValueError("map.expand must be a boolean")
        if self.input_fields is not None and (
            not isinstance(self.input_fields, list)
            or not self.input_fields
            or not all(isinstance(k, str) and k for k in self.input_fields)
        ):
            raise ValueError("map.input_fields must be a nonempty list of field names")
        self.fn, self.digest = resolve(self.implementation)

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult(provenance={"implementation": self.digest})
        namespace = f"map:{self.digest}:{'expand' if self.expand else 'one'}"

        def generate() -> Iterator[DataRecord]:
            seen_ids: set[str] = set()
            for batch in batches(inputs, self.batch_size):
                requests = (
                    {
                        "task_id": r.task_id,
                        "data": project_fields(
                            r.data, self.input_fields, label="map.input_fields"
                        ),
                        "params": self.params,
                    }
                    for r in batch
                )
                outcomes = ctx.executor.execute(self.fn, requests, namespace=namespace)
                for record, outcome in zip(batch, outcomes, strict=True):
                    result.stats.before += 1
                    outcome.count(result.stats)
                    if outcome.status == "infra":
                        raise TransientInfraError(outcome.error)
                    if outcome.status == "business":
                        continue
                    if self.expand:
                        if not isinstance(outcome.value, list):
                            raise ValueError(
                                "map with expand=True must return a list of dicts"
                            )
                        for idx, item in enumerate(outcome.value):
                            if not isinstance(item, dict):
                                raise ValueError("map expanded item must be a dict")
                            raw_id = item.get("task_id", f"{record.task_id}__{idx}")
                            if not isinstance(raw_id, str) or not raw_id.strip():
                                raise ValueError(
                                    "map expanded item has invalid task_id"
                                )
                            if raw_id in seen_ids:
                                raise ValueError(
                                    f"Duplicate task_id {raw_id!r} produced by map expand"
                                )
                            seen_ids.add(raw_id)
                            payload = {k: v for k, v in item.items() if k != "task_id"}
                            new_data = (
                                payload
                                if self.replace_data
                                else (record.data | payload)
                            )
                            result.stats.after += 1
                            yield DataRecord(raw_id, new_data, dict(record.files))
                        continue
                    if not isinstance(outcome.value, dict):
                        raise ValueError("map implementation must return a dict")
                    if "task_id" in outcome.value:
                        raise ValueError("map output cannot contain 'task_id'")
                    new_data = (
                        dict(outcome.value)
                        if self.replace_data
                        else (record.data | outcome.value)
                    )
                    result.stats.after += 1
                    yield replace(record, data=new_data)

        result.records = generate()
        return result
