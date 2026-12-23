# SPDX-License-Identifier: Apache-2.0
"""Declarative local pipeline settings. Paths in YAML are relative to that file."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .contracts import JsonObject, canonical_json_bytes, positive_int


@dataclass(frozen=True)
class ExecutorConfig:
    """Local worker settings plus a shared requests-per-second token bucket."""

    max_workers: int = 1
    batch_size: int = 256
    backend: Literal["thread", "process"] = "thread"
    max_retries: int = 0
    retry_delay: float = 1.0
    requests_per_second: float | None = None
    burst: int = 1

    def __post_init__(self) -> None:
        positive_int(self.max_workers, "execution.max_workers")
        positive_int(self.batch_size, "execution.batch_size")
        positive_int(self.max_retries, "execution.max_retries", minimum=0)
        if self.backend not in {"thread", "process"}:
            raise ValueError("execution.backend must be thread or process")
        if (
            isinstance(self.retry_delay, bool)
            or not isinstance(self.retry_delay, (int, float))
            or not math.isfinite(self.retry_delay)
            or self.retry_delay < 0
        ):
            raise ValueError("execution.retry_delay must be finite and nonnegative")
        rate = self.requests_per_second
        if rate is not None and (
            type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0
        ):
            raise ValueError("requests_per_second must be finite and positive")
        positive_int(self.burst, "burst")


@dataclass(frozen=True)
class StoreConfig:
    """Optional shared cache location. Defaults to a store under work_dir."""

    root: str | None = None

    def __post_init__(self) -> None:
        if self.root is not None and (
            not isinstance(self.root, str) or not self.root.strip()
        ):
            raise ValueError("store.root must be a nonempty path")


@dataclass(frozen=True)
class OperatorStepConfig:
    name: str
    params: JsonObject = field(default_factory=dict)
    id: str | None = None
    inputs: dict[str, str | list[str]] | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or not isinstance(self.params, dict)
        ):
            raise ValueError("Each step needs a name and an object of params")
        if self.id is not None and (
            not isinstance(self.id, str) or not self.id.strip()
        ):
            raise ValueError("step.id must be a nonempty string")
        if self.inputs is not None:
            if not isinstance(self.inputs, dict) or not self.inputs:
                raise ValueError("step.inputs must be a nonempty role mapping")
            for role, ref in self.inputs.items():
                if (
                    not isinstance(role, str)
                    or not role.strip()
                    or "/" in role
                    or role in {".", ".."}
                ):
                    raise ValueError(f"Invalid input role name: {role!r}")
                if isinstance(ref, str):
                    if not ref.strip():
                        raise ValueError(f"Empty input reference for role {role!r}")
                elif isinstance(ref, list):
                    if not ref or not all(
                        isinstance(x, str) and x.strip() for x in ref
                    ):
                        raise ValueError(
                            f"Collection input for role {role!r} must be a nonempty list of step ids"
                        )
                    if len(ref) != len(set(ref)):
                        raise ValueError(
                            f"Duplicate step references in collection role {role!r}"
                        )
                else:
                    raise ValueError(
                        f"Input reference for role {role!r} must be a step id or list of step ids"
                    )
        canonical_json_bytes(self.params)

    def dependencies(self) -> list[str]:
        if not self.inputs:
            return []
        deps: list[str] = []
        for ref in self.inputs.values():
            if isinstance(ref, str):
                deps.append(ref)
            else:
                deps.extend(ref)
        return deps


@dataclass(frozen=True)
class DataPipelineConfig:
    """Linear or DAG transformations terminating in a single immutable sink export."""

    steps: tuple[OperatorStepConfig, ...]
    executor: ExecutorConfig = field(default_factory=ExecutorConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    base_dir: Path = field(default_factory=Path.cwd)

    def step_ids(self) -> list[str]:
        counts: dict[str, int] = {}
        ids: list[str] = []
        for step in self.steps:
            if step.id is not None:
                ids.append(step.id)
            else:
                idx = counts.get(step.name, 0)
                counts[step.name] = idx + 1
                ids.append(step.name if idx == 0 else f"{step.name}_{idx}")
        return ids

    def topological_order(self) -> list[int]:
        """Return step indices in valid dependency order, preserving declaration order."""
        ids = self.step_ids()
        id_to_index = {sid: idx for idx, sid in enumerate(ids)}
        deps_by_idx: dict[int, set[int]] = {}
        dependents: dict[int, list[int]] = {i: [] for i in range(len(self.steps))}
        for idx, step in enumerate(self.steps):
            if step.inputs is None:
                deps = {idx - 1} if idx > 0 and step.name != "ingest" else set()
            else:
                deps = set()
                for ref in step.dependencies():
                    if ref not in id_to_index:
                        raise ValueError(
                            f"Step {ids[idx]!r} references unknown upstream step {ref!r}"
                        )
                    target = id_to_index[ref]
                    if target == idx:
                        raise ValueError(f"Step {ids[idx]!r} cannot depend on itself")
                    deps.add(target)
            deps_by_idx[idx] = deps
            for d in deps:
                dependents[d].append(idx)
        indegree = {i: len(d) for i, d in deps_by_idx.items()}
        ready = sorted(i for i, deg in indegree.items() if deg == 0)
        order: list[int] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for nxt in dependents[current]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
                    ready.sort()
        if len(order) != len(self.steps):
            raise ValueError("Pipeline steps contain a dependency cycle")
        return order

    def __post_init__(self) -> None:
        if not self.steps or not all(
            isinstance(s, OperatorStepConfig) for s in self.steps
        ):
            raise ValueError("steps must be a nonempty sequence of OperatorStepConfig")
        ids = self.step_ids()
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate step id in pipeline")
        if any(s.inputs is not None for s in self.steps):
            # DAG mode: validate references and acyclicity.
            self.topological_order()
        else:
            names = [step.name for step in self.steps]
            if names.count("export") != 1 or names[-1] != "export":
                raise ValueError("The pipeline must end with one export step")
            if any(s.name == "ingest" for s in self.steps[1:]):
                raise ValueError("ingest must be the first step")
        if not isinstance(self.executor, ExecutorConfig) or not isinstance(
            self.store, StoreConfig
        ):
            raise ValueError("Invalid executor or store configuration")

    @classmethod
    def from_dict(
        cls, data: JsonObject, *, base_dir: Path | None = None
    ) -> DataPipelineConfig:
        if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
            raise ValueError("Expected a pipeline object with a steps list")
        values = dict(data)
        try:
            return cls(
                steps=tuple(OperatorStepConfig(**s) for s in values.pop("steps")),
                executor=ExecutorConfig(**values.pop("executor", {})),
                store=StoreConfig(**values.pop("store", {})),
                base_dir=(base_dir or Path.cwd()).resolve(),
                **values,
            )
        except TypeError as exc:
            raise ValueError(f"Invalid pipeline configuration: {exc}") from exc

    @classmethod
    def from_yaml(cls, path: str | Path) -> DataPipelineConfig:
        import yaml

        source = Path(path).resolve()
        return cls.from_dict(yaml.safe_load(source.read_text()), base_dir=source.parent)
