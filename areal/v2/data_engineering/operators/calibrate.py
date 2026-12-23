# SPDX-License-Identifier: Apache-2.0
"""HumanEval pass@k over valid attempts, with optional private local grading."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace

from ..contracts import DataRecord, JsonObject, positive_int
from ..execution_utils import batches
from ..operator import DataOperator, OperatorContext, OperatorResult
from .map import resolve


@dataclass
class CalibrateOperator(DataOperator):
    implementation: str
    attempts: int = 1
    k: int = 1
    grader: str | None = None
    params: JsonObject = field(default_factory=dict)
    batch_size: int = 256

    def __post_init__(self) -> None:
        positive_int(self.k, "k")
        positive_int(self.attempts, "attempts", minimum=self.k)
        positive_int(self.batch_size, "batch_size")
        if not isinstance(self.params, dict):
            raise ValueError("calibrate params must be an object")
        self.fn, self.digest = resolve(self.implementation)
        self.grade, self.grade_digest = (
            resolve(self.grader) if self.grader else (None, None)
        )

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult(
            provenance={"implementation": self.digest, "grader": self.grade_digest}
        )

        def generate() -> Iterator[DataRecord]:
            for batch in batches(inputs, self.batch_size):
                requests = (
                    {
                        "task_id": r.task_id,
                        "public": r.public,
                        "attempt": i,
                        "params": self.params,
                    }
                    for r in batch
                    for i in range(self.attempts)
                )
                outcomes = ctx.executor.execute(
                    self.fn, requests, namespace="calibrate:" + self.digest
                )
                for record in batch:
                    result.stats.before += 1
                    valid = correct = 0
                    for _ in range(self.attempts):
                        outcome = next(outcomes)
                        outcome.count(result.stats)
                        if outcome.status == "infra":
                            continue
                        valid += 1
                        if outcome.status == "business":
                            continue
                        passed = (
                            self.grade(outcome.value, copy.deepcopy(record.reference))
                            if self.grade
                            else outcome.value
                        )
                        if not isinstance(passed, bool):
                            raise ValueError(
                                "Calibration needs a boolean verdict or a grader"
                            )
                        correct += passed
                    metrics = {
                        "valid_attempts": valid,
                        "correct": correct,
                        "pass_rate": correct / valid if valid else None,
                        f"pass@{self.k}": 1
                        - math.comb(valid - correct, self.k) / math.comb(valid, self.k)
                        if valid >= self.k
                        else None,
                    }
                    result.stats.after += 1
                    yield replace(record, metadata=record.metadata | metrics)
                if next(outcomes, None) is not None:
                    raise ValueError("Unexpected extra calibration outcome")

        result.records = generate()
        return result
