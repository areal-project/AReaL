# SPDX-License-Identifier: Apache-2.0

"""Boba math JSONL tasks for the native Hermes Agent Service."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.v2_online_workflows.types import (
    EnvironmentSpec,
    GradeResult,
    TaskInput,
    TaskResult,
)


@dataclass(frozen=True)
class BobaTask:
    task_id: str
    question: str
    solutions: tuple[str, ...]


def _question(prompt: str) -> str:
    text = prompt.strip()
    if text.startswith("<｜User｜>"):
        text, separator, suffix = text.removeprefix("<｜User｜>").rpartition(
            "<｜Assistant｜>"
        )
        if not separator or suffix.strip() not in ("", "<think>"):
            raise ValueError("Invalid Boba chat delimiters")
    if not text.strip():
        raise ValueError("Empty Boba question")
    return text.strip()


class BobaBenchmark:
    name = "boba"
    request_prefix = "boba"

    @staticmethod
    def load_tasks(path: Path) -> tuple[list[BobaTask], dict[str, Any]]:
        tasks = {}
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                if not line.strip():
                    continue
                row = json.loads(line)
                key, solutions = row["query_id"], row["solutions"]
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("Empty Boba query_id")
                if (
                    not isinstance(solutions, list)
                    or not solutions
                    or not all(
                        isinstance(value, str) and value.strip() for value in solutions
                    )
                ):
                    raise ValueError(f"Invalid Boba solutions for {key}")
                task = BobaTask(key, _question(row["prompt"]), tuple(solutions))
                if tasks.setdefault(key, task) != task:
                    raise ValueError(f"Conflicting Boba records for {key}")
        return list(tasks.values()), {"count": len(tasks), "sha256": digest.hexdigest()}

    @staticmethod
    def prepare(task: BobaTask) -> TaskInput:
        return TaskInput(task.task_id, task.question, EnvironmentSpec("python"))

    @staticmethod
    def grade(task: BobaTask, result: TaskResult, output: Path) -> GradeResult:
        if not result.completed:
            return GradeResult(0.0, "iteration_or_generation_limit")
        from areal.reward import get_math_verify_worker

        worker = get_math_verify_worker()
        correct = any(
            worker.verify(result.answer, gold) == 1.0 for gold in task.solutions
        )
        return GradeResult(float(correct), "correct" if correct else "incorrect")
