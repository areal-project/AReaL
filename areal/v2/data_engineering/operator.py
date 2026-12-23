# SPDX-License-Identifier: Apache-2.0
"""Linear or DAG composition of isolated, streaming DataOperator instances."""

from __future__ import annotations

import inspect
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

from .artifacts import seal, verify_artifact
from .config import DataPipelineConfig
from .contracts import ArtifactRef, DataRecord, ExecutionStats, JsonObject, identity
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


@dataclass(frozen=True)
class PipelineResult:
    root: Path
    artifact: ArtifactRef
    stats: list[JsonObject]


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
        if len(sinks) != 1 or not ordered_steps[-1][2].is_sink:
            raise ValueError("The pipeline must terminate in exactly one sink step")
        for pos, (sid, step, op) in enumerate(ordered_steps):
            if step.inputs is None:
                if pos == 0 and not op.is_source:
                    raise ValueError(
                        "Begin the pipeline with ingest or a custom source"
                    )
                if pos > 0 and op.is_source:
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
            # Map step_id -> (records_blob_digest, manifest_digest)
            produced: dict[str, tuple[str, str]] = {}
            last_step_id: str | None = None
            history: list[JsonObject] = []
            stats: list[JsonObject] = []
            destination = root / "dataset"

            for sid, step, op in ordered_steps:
                final = op.is_sink
                source_digest: str | None = None
                named_sources: dict[str, str | list[tuple[str, str]]] | None = None
                parent_digests: list[str] = []

                if step.inputs is None:
                    if last_step_id is not None and not op.is_source:
                        source_digest, parent_manifest = produced[last_step_id]
                        parent_digests = [parent_manifest]
                else:
                    named_sources = {}
                    seen_parents: set[str] = set()
                    for role, ref in step.inputs.items():
                        if isinstance(ref, str):
                            rec_digest, man_digest = produced[ref]
                            named_sources[role] = rec_digest
                            if man_digest not in seen_parents:
                                seen_parents.add(man_digest)
                                parent_digests.append(man_digest)
                        else:
                            group_items: list[tuple[str, str]] = []
                            for upstream_id in ref:
                                rec_digest, man_digest = produced[upstream_id]
                                group_items.append((upstream_id, rec_digest))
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
                    stats.append({"id": sid, "operator": step.name, **counters})
                    parent_entry: str | list[str] | None = (
                        None
                        if not parent_digests
                        else parent_digests[0]
                        if len(parent_digests) == 1
                        else parent_digests
                    )
                    # Do not embed potentially private algorithm parameters.
                    history.append(
                        {
                            "id": sid,
                            "operator": step.name,
                            "params_digest": identity(step.params),
                            "code_digest": file_digest(Path(inspect.getfile(type(op)))),
                            "parent": parent_entry,
                            "before": result.stats.before,
                            "after": result.stats.after,
                            "provenance": result.provenance,
                        }
                    )
                    report = {
                        "format": getattr(op, "format", "records"),
                        "count": result.stats.after,
                        "lineage": history,
                    }
                    manifest = seal(ctx.output, report, stats)
                    for descriptor in (manifest.config, *manifest.layers):
                        if blobs.put(ctx.output / descriptor.name) != descriptor.digest:
                            raise ValueError("Artifact changed during publication")
                    if blobs.put(manifest.encode()) != manifest.ref.digest:
                        raise ValueError("Stored manifest digest mismatch")
                    if final and destination.exists():
                        verify_artifact(destination, manifest.ref.digest)
                    metadata.record(manifest, parent_entry, stats[-1])
                    if not final:
                        rec_blob = next(
                            b.digest
                            for b in manifest.layers
                            if b.name == "records.jsonl"
                        )
                        produced[sid] = (rec_blob, manifest.ref.digest)
                        last_step_id = sid
                        continue
                    if not destination.exists():
                        ctx.output.rename(destination)
                    return PipelineResult(destination, manifest.ref, stats)
        raise ValueError("Missing sink step")
