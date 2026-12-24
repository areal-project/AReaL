# SPDX-License-Identifier: Apache-2.0
"""Linear or DAG composition of isolated, streaming DataOperator instances."""

from __future__ import annotations

import inspect
import json
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback
    fcntl = None

from .config import DataPipelineConfig
from .contracts import DataRecord, ExecutionStats, JsonObject, identity
from .executor import Executor, LocalExecutor
from .snapshot import file_digest, iter_jsonl, write_file
from .store import (
    BlobStore,
    LocalBlobStore,
    MetadataStore,
    RequestCache,
    SQLiteMetadataStore,
)


def _chmod_tree_writable(root: Path) -> None:
    if not root.exists():
        return
    root.chmod(0o700)
    for path in root.rglob("*"):
        if path.is_dir():
            path.chmod(0o700)
        elif path.is_file():
            path.chmod(0o600)


@dataclass(frozen=True)
class OperatorContext:
    inputs: Path
    workspace: Path
    output: Path
    executor: Executor
    base_dir: Path
    blobs: BlobStore | None = None
    named_inputs: dict[str, Path | list[tuple[str, Path]]] = field(default_factory=dict)

    @classmethod
    @contextmanager
    def create(
        cls,
        root: Path,
        executor: Executor,
        *,
        base_dir: Path | None = None,
        blobs: BlobStore | None = None,
        source: str | None = None,
        named_sources: dict[str, str | list[tuple[str, str]]] | None = None,
    ) -> Iterator[OperatorContext]:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            paths = [Path(tmp) / name for name in ("inputs", "workspace", "output")]
            for path in paths:
                path.mkdir(mode=0o700)
            inputs, workspace, output = paths
            mounted: dict[str, Path | list[tuple[str, Path]]] = {}
            if source is not None:
                if blobs is None:
                    raise ValueError("Missing input blob store")
                records = inputs / "records.jsonl"
                blobs.download(source, records)
                records.chmod(0o400)
            if named_sources:
                if blobs is None:
                    raise ValueError("Missing input blob store")
                for role, spec in named_sources.items():
                    role_dir = inputs / role
                    role_dir.mkdir(mode=0o700)
                    if isinstance(spec, str):
                        target = role_dir / "records.jsonl"
                        blobs.download(spec, target)
                        target.chmod(0o400)
                        mounted[role] = target
                    else:
                        group: list[tuple[str, Path]] = []
                        for upstream_id, digest in spec:
                            item_dir = role_dir / upstream_id
                            item_dir.mkdir(mode=0o700)
                            target = item_dir / "records.jsonl"
                            blobs.download(digest, target)
                            target.chmod(0o400)
                            item_dir.chmod(0o500)
                            group.append((upstream_id, target))
                        mounted[role] = group
                    role_dir.chmod(0o500)
            inputs.chmod(0o500)
            try:
                yield cls(
                    inputs,
                    workspace,
                    output,
                    executor,
                    base_dir or Path.cwd(),
                    blobs=blobs,
                    named_inputs=mounted,
                )
            finally:
                _chmod_tree_writable(inputs)

    def read(self) -> Iterator[DataRecord]:
        path = self.inputs / "records.jsonl"
        if path.is_file():
            for row in iter_jsonl(path):
                yield DataRecord(**row)
            return
        if len(self.named_inputs) == 1:
            only = next(iter(self.named_inputs.values()))
            if isinstance(only, Path) and only.is_file():
                for row in iter_jsonl(only):
                    yield DataRecord(**row)

    def read_named(self, role: str) -> Iterator[DataRecord]:
        entry = self.named_inputs.get(role)
        if not isinstance(entry, Path):
            raise ValueError(f"Expected scalar named input for role {role!r}")
        for row in iter_jsonl(entry):
            yield DataRecord(**row)

    def read_group(self, role: str) -> dict[str, list[DataRecord]]:
        entry = self.named_inputs.get(role)
        if not isinstance(entry, list):
            raise ValueError(f"Expected collection named input for role {role!r}")
        return {
            upstream_id: [DataRecord(**row) for row in iter_jsonl(path)]
            for upstream_id, path in entry
        }


@dataclass
class OperatorResult:
    records: Iterable[DataRecord] = ()
    stats: ExecutionStats = field(default_factory=ExecutionStats)
    provenance: JsonObject = field(default_factory=dict)


class DataOperator(ABC):
    is_source = False
    is_sink = False

    @abstractmethod
    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        """Consume upstream stream(s) and return records or final export files."""


class OperatorRegistry:
    def __init__(self) -> None:
        self._operators: dict[str, type[DataOperator]] = {}

    def register(self, name: str, operator: type[DataOperator]) -> None:
        if name in self._operators or not issubclass(operator, DataOperator):
            raise ValueError(f"Invalid or duplicate operator: {name}")
        self._operators[name] = operator

    def create(self, name: str, params: JsonObject) -> DataOperator:
        if name not in self._operators:
            raise ValueError(f"Unknown operator: {name}")
        try:
            return self._operators[name](**params)
        except TypeError as exc:
            raise ValueError(f"Invalid parameters for {name}: {exc}") from exc


def _replace_dir(source: Path, destination: Path) -> None:
    """Atomically publish source directory to destination, replacing any prior run."""
    if not destination.exists():
        source.rename(destination)
        return
    backup = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}.old-", dir=destination.parent)
    )
    backup.rmdir()
    destination.rename(backup)
    try:
        source.rename(destination)
    except Exception:
        backup.rename(destination)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def _write_json_atomic(path: Path, payload: JsonObject) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix=f".{path.name}.",
        dir=path.parent,
        delete=False,
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(
                json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    os.chmod(tmp, 0o600)
    tmp.replace(path)


@dataclass(frozen=True)
class PublishedOutput:
    root: Path
    format: str
    count: int
    lineage: list[JsonObject] = field(default_factory=list)


@dataclass(frozen=True)
class PipelineResult:
    root: Path
    format: str
    count: int
    stats: list[JsonObject]
    summary_path: Path
    outputs: dict[str, PublishedOutput] = field(default_factory=dict)


class Pipeline:
    def __init__(
        self,
        config: DataPipelineConfig,
        *,
        registry: OperatorRegistry | None = None,
        metadata: MetadataStore | None = None,
        blobs: BlobStore | None = None,
        executor: Executor | None = None,
    ):
        from .operators import default_registry

        self.config = config
        self.registry = registry or default_registry()
        self.metadata = metadata
        self.blobs = blobs
        self.executor = executor

    def run(self, work_dir: str | Path) -> PipelineResult:
        step_ids = self.config.step_ids()
        instantiated = [
            (sid, s, self.registry.create(s.name, s.params))
            for sid, s in zip(step_ids, self.config.steps, strict=True)
        ]
        order = self.config.topological_order()
        ordered_steps = [instantiated[i] for i in order]
        sinks = [sid for sid, _, op in ordered_steps if op.is_sink]
        if not sinks:
            raise ValueError("The pipeline must contain at least one sink step")
        is_dag = any(s.inputs is not None for s in self.config.steps)
        if not is_dag and (len(sinks) != 1 or not ordered_steps[-1][2].is_sink):
            raise ValueError("Linear pipelines must terminate in exactly one sink step")
        referenced = {
            dep for _, step, _ in ordered_steps for dep in step.dependencies()
        }
        sink_as_input = set(sinks) & referenced
        if sink_as_input:
            raise ValueError(
                f"Sink step(s) cannot be referenced as upstream inputs: "
                f"{sorted(sink_as_input)}"
            )
        if len(sinks) > 1:
            for sid in sinks:
                if (
                    sid in {".", ".."}
                    or "/" in sid
                    or "\\" in sid
                    or Path(sid).name != sid
                ):
                    raise ValueError(
                        f"Unsafe sink step id for multi-sink output: {sid!r}"
                    )
        for pos, (sid, step, op) in enumerate(ordered_steps):
            if step.inputs is None:
                if pos == 0 and not op.is_source:
                    raise ValueError(
                        "Begin the pipeline with ingest or a custom source"
                    )
                if pos > 0 and op.is_source and not is_dag:
                    raise ValueError(
                        f"Source step {sid!r} cannot implicitly follow another step"
                    )
            else:
                if op.is_source:
                    raise ValueError(f"Source step {sid!r} cannot declare inputs")

        root = Path(work_dir).resolve()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        store = (
            self.config.base_dir / self.config.store.root
            if self.config.store.root
            else root / "store"
        )
        multi_sink = len(sinks) > 1
        multi_root = root / "datasets"
        if multi_sink:
            multi_root.mkdir(mode=0o700, parents=True, exist_ok=True)

        with ExitStack() as stack:
            lock = stack.enter_context((root / ".lock").open("a"))
            if fcntl is not None:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            metadata = self.metadata
            if metadata is None:
                metadata = SQLiteMetadataStore(store / "metadata.sqlite")
                stack.callback(metadata.close)
            blobs = self.blobs or LocalBlobStore(store / "blobs")
            executor = self.executor or LocalExecutor(
                self.config.executor, RequestCache(metadata, blobs)
            )
            # Map step_id -> (records_blob_digest, step_digest)
            produced: dict[str, tuple[str, str]] = {}
            last_step_id: str | None = None
            executed_ids: list[str] = []
            history_by_id: dict[str, JsonObject] = {}
            ancestors_by_id: dict[str, set[str]] = {}
            stats: list[JsonObject] = []
            published: dict[str, PublishedOutput] = {}

            for sid, step, op in ordered_steps:
                final = op.is_sink
                source_digest: str | None = None
                named_sources: dict[str, str | list[tuple[str, str]]] | None = None
                parent_digests: list[str] = []
                direct_parents: list[str] = []

                if step.inputs is None:
                    if last_step_id is not None and not op.is_source:
                        if last_step_id not in produced:
                            raise ValueError(
                                f"Step {sid!r} cannot implicitly follow sink step {last_step_id!r}"
                            )
                        source_digest, parent_manifest = produced[last_step_id]
                        parent_digests = [parent_manifest]
                        direct_parents = [last_step_id]
                else:
                    named_sources = {}
                    seen_parents: set[str] = set()
                    for role, ref in step.inputs.items():
                        if isinstance(ref, str):
                            rec_digest, man_digest = produced[ref]
                            named_sources[role] = rec_digest
                            direct_parents.append(ref)
                            if man_digest not in seen_parents:
                                seen_parents.add(man_digest)
                                parent_digests.append(man_digest)
                        else:
                            group_items: list[tuple[str, str]] = []
                            for upstream_id in ref:
                                rec_digest, man_digest = produced[upstream_id]
                                group_items.append((upstream_id, rec_digest))
                                direct_parents.append(upstream_id)
                                if man_digest not in seen_parents:
                                    seen_parents.add(man_digest)
                                    parent_digests.append(man_digest)
                            named_sources[role] = group_items

                with OperatorContext.create(
                    root,
                    executor,
                    base_dir=self.config.base_dir,
                    blobs=blobs,
                    source=source_digest,
                    named_sources=named_sources,
                ) as ctx:
                    result = op.execute(ctx.read(), ctx)
                    if not final:
                        write_file(
                            ctx.output / "records.jsonl",
                            (asdict(r) for r in result.records),
                        )
                    if source_digest:
                        records = ctx.inputs / "records.jsonl"
                        if (
                            records.is_symlink()
                            or file_digest(records) != source_digest
                        ):
                            raise ValueError("Operator modified read-only inputs")
                    if named_sources:
                        for role, spec in named_sources.items():
                            mounted_entry = ctx.named_inputs[role]
                            if isinstance(spec, str):
                                assert isinstance(mounted_entry, Path)
                                if (
                                    mounted_entry.is_symlink()
                                    or file_digest(mounted_entry) != spec
                                ):
                                    raise ValueError(
                                        "Operator modified read-only inputs"
                                    )
                            else:
                                assert isinstance(mounted_entry, list)
                                for (_, expected_digest), (_, mounted_path) in zip(
                                    spec, mounted_entry, strict=True
                                ):
                                    if (
                                        mounted_path.is_symlink()
                                        or file_digest(mounted_path) != expected_digest
                                    ):
                                        raise ValueError(
                                            "Operator modified read-only inputs"
                                        )
                    counters = asdict(result.stats)
                    step_stat = {"id": sid, "operator": step.name, **counters}
                    stats.append(step_stat)
                    parent_entry: str | list[str] | None = (
                        None
                        if not parent_digests
                        else parent_digests[0]
                        if len(parent_digests) == 1
                        else parent_digests
                    )
                    ancestors: set[str] = set(direct_parents)
                    for parent_id in direct_parents:
                        ancestors |= ancestors_by_id[parent_id]
                    ancestors_by_id[sid] = ancestors
                    executed_ids.append(sid)
                    # Do not embed potentially private algorithm parameters.
                    step_meta: JsonObject = {
                        "id": sid,
                        "operator": step.name,
                        "params_digest": identity(step.params),
                        "code_digest": file_digest(Path(inspect.getfile(type(op)))),
                        "parent": parent_entry,
                        "before": result.stats.before,
                        "after": result.stats.after,
                        "provenance": result.provenance,
                    }
                    history_by_id[sid] = step_meta
                    if not final:
                        rec_blob = blobs.put(ctx.output / "records.jsonl")
                        step_digest = identity({"step": step_meta, "records": rec_blob})
                        metadata.record(step_digest, step_meta, parent_entry, step_stat)
                        produced[sid] = (rec_blob, step_digest)
                        last_step_id = sid
                        continue

                    relevant = ancestors | {sid}
                    lineage = [history_by_id[s] for s in executed_ids if s in relevant]
                    fmt = str(getattr(op, "format", "jsonl"))
                    destination = (
                        (multi_root / sid) if multi_sink else (root / "dataset")
                    )
                    _replace_dir(ctx.output, destination)
                    sink_meta: JsonObject = {
                        "path": str(destination),
                        "format": fmt,
                        "count": result.stats.after,
                        "lineage": lineage,
                    }
                    step_digest = identity(sink_meta)
                    metadata.record(step_digest, sink_meta, parent_entry, step_stat)
                    published[sid] = PublishedOutput(
                        destination, fmt, result.stats.after, lineage
                    )

            summary_path = root / "run_summary.json"
            _write_json_atomic(
                summary_path,
                {
                    "outputs": {
                        sid: {
                            "path": str(pub.root),
                            "format": pub.format,
                            "count": pub.count,
                            "lineage": pub.lineage,
                        }
                        for sid, pub in published.items()
                    },
                    "stats": stats,
                },
            )

            if not multi_sink:
                only = published[sinks[0]]
                return PipelineResult(
                    only.root,
                    only.format,
                    only.count,
                    stats,
                    summary_path,
                    outputs=published,
                )
            total_count = sum(pub.count for pub in published.values())
            return PipelineResult(
                multi_root,
                "multi",
                total_count,
                stats,
                summary_path,
                outputs=published,
            )
