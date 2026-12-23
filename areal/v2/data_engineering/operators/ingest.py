# SPDX-License-Identifier: Apache-2.0
"""Ingest explicit record views, projected flat rows, Harbor tasks, or task directories."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from ..artifacts import store_tree, verify_artifact
from ..contracts import DataRecord, JsonObject, identity
from ..operator import DataOperator, OperatorContext, OperatorResult
from ..snapshot import file_digest, iter_jsonl
from ..store import BlobStore


def table_rows(path: Path) -> Iterator[JsonObject]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
    else:
        yield from iter_jsonl(path)


def validate_task(path: Path) -> None:
    from areal.dataset.harbor import HarborDatasetLoader

    if (
        not HarborDatasetLoader.is_task_dir(path)
        or not (path / "instruction.md").is_file()
        or not any(
            (path / "tests" / name).is_file() for name in ("test.sh", "test.bat")
        )
    ):
        raise ValueError(f"Invalid single-step Harbor task: {path.name}")


def harbor_rows(root: Path, *, blobs: BlobStore | None = None) -> Iterator[DataRecord]:
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Harbor task symlinks are not supported")
    tasks = (
        [root]
        if (root / "task.toml").exists()
        else sorted(p for p in root.iterdir() if p.is_dir())
    )
    if not tasks:
        raise ValueError("No Harbor tasks found")
    for task in tasks:
        validate_task(task)
        instruction = (task / "instruction.md").read_bytes().decode()
        if blobs is not None:
            reference: JsonObject = {
                "harbor_blobs": store_tree(blobs, task, exclude={"instruction.md"})
            }
        else:
            files = {
                p.relative_to(task).as_posix(): base64.b64encode(
                    p.read_bytes()
                ).decode()
                for p in sorted(task.rglob("*"))
                if p.is_file() and p != task / "instruction.md"
            }
            reference = {"harbor_files": files}
        yield DataRecord(task.name, {"instruction": instruction}, reference)


def directory_query_rows(root: Path, *, blobs: BlobStore) -> Iterator[DataRecord]:
    """Ingest per-task directories (e.g., query.json + binary assets) via BlobStore."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a directory of task folders: {root}")
    tasks = (
        [root]
        if (root / "query.json").is_file()
        else sorted(p for p in root.iterdir() if p.is_dir())
    )
    if not tasks:
        raise ValueError("No task directories found")
    for task_dir in tasks:
        public: JsonObject = {"files": store_tree(blobs, task_dir)}
        task_id = task_dir.name
        metadata: JsonObject = {}
        query_file = task_dir / "query.json"
        if query_file.is_file():
            payload = json.loads(query_file.read_bytes())
            if not isinstance(payload, dict):
                raise ValueError(f"query.json must be a JSON object: {query_file}")
            if isinstance(payload.get("case_id"), str) and payload["case_id"].strip():
                task_id = payload["case_id"].strip()
            public["query_spec"] = payload
            if isinstance(payload.get("query"), str):
                qpath = task_dir / payload["query"]
                if qpath.is_file():
                    public["instruction"] = qpath.read_bytes().decode()
            if isinstance(payload.get("split"), str):
                metadata["split"] = payload["split"]
            if isinstance(payload.get("family"), str):
                metadata["family"] = payload["family"]
        elif (task_dir / "instruction.md").is_file():
            public["instruction"] = (task_dir / "instruction.md").read_bytes().decode()
        yield DataRecord(task_id, public, {}, metadata)


@dataclass
class IngestOperator(DataOperator):
    is_source = True
    path: str
    format: str | None = None
    public_fields: list[str] | None = None
    reference_fields: list[str] | None = None
    metadata_fields: list[str] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("ingest.path must be nonempty")
        if self.format is not None and self.format not in {
            "auto",
            "table",
            "harbor",
            "directory_query",
        }:
            raise ValueError(
                "ingest.format must be auto, table, harbor, or directory_query"
            )
        groups = [self.public_fields, self.reference_fields, self.metadata_fields]
        keys = []
        for group in groups:
            if group is not None:
                if not isinstance(group, list) or not all(
                    isinstance(k, str) and k for k in group
                ):
                    raise ValueError("Field projections must be lists of names")
                keys.extend(group)
        if len(keys) != len(set(keys)) or (keys and not self.public_fields):
            raise ValueError(
                "Use disjoint field projections with explicit public_fields"
            )

    def _read(self, path: Path, ctx: OperatorContext) -> Iterator[DataRecord]:
        if self.format == "directory_query":
            if ctx.blobs is None:
                raise ValueError("directory_query ingest requires a BlobStore")
            yield from directory_query_rows(path, blobs=ctx.blobs)
            return
        if path.is_dir():
            if (path / "receipt.json").is_file():
                report = verify_artifact(path)
                fmt = report["format"]
                if fmt in ("jsonl", "parquet"):
                    public = table_rows(path / f"public.{fmt}")
                    references = table_rows(path / f"references.{fmt}")
                    for row, ref in zip(public, references, strict=True):
                        if row["task_id"] != ref["task_id"]:
                            raise ValueError("Mismatched snapshot task IDs")
                        yield DataRecord(
                            row["task_id"],
                            row["input"],
                            ref.get("reference", {}),
                            row.get("metadata", {}),
                        )
                    return
            yield from harbor_rows(path, blobs=ctx.blobs)
            return
        for row in table_rows(path):
            if self.public_fields:
                public = {k: row[k] for k in self.public_fields}
                yield DataRecord(
                    row.get("task_id", identity(public)),
                    public,
                    {k: row[k] for k in self.reference_fields or ()},
                    {k: row[k] for k in self.metadata_fields or ()},
                )
            else:
                yield DataRecord(**row)

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult()

        def generate() -> Iterator[DataRecord]:
            path = ctx.base_dir / self.path
            if (path / "receipt.json").is_file():
                result.provenance["source_digest"] = file_digest(path / "manifest.json")
            elif path.is_file():
                result.provenance["source_digest"] = file_digest(path)
            elif path.is_dir() and ctx.output.is_relative_to(path.resolve()):
                raise ValueError("Work directory must be outside the source directory")
            for record in self._read(path, ctx):
                result.stats.before += 1
                result.stats.after += 1
                yield record
            if "source_digest" in result.provenance and result.provenance[
                "source_digest"
            ] != file_digest(path / "manifest.json" if path.is_dir() else path):
                raise ValueError("Input changed during ingestion")

        result.records = generate()
        return result
