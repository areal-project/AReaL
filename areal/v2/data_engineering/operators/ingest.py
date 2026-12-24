# SPDX-License-Identifier: Apache-2.0
"""Ingest tabular rows, Harbor tasks, or explicitly selected task directories."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import cache
from pathlib import Path

from ..artifacts import store_tree, validate_rel_path
from ..contracts import DataRecord, JsonObject, identity
from ..operator import DataOperator, OperatorContext, OperatorResult
from ..snapshot import detect_dataset_format, file_digest, iter_jsonl
from ..store import BlobStore


def _validate_rel_pattern(pattern: str) -> str:
    if not isinstance(pattern, str) or not pattern or "\\" in pattern:
        raise ValueError(f"Unsafe file pattern: {pattern!r}")
    segments = pattern.split("/")
    if any(part in {"", ".", ".."} for part in segments):
        raise ValueError(f"Unsafe file pattern: {pattern!r}")
    return pattern


def _match_rel_pattern(rel: str, pattern: str) -> bool:
    rel_parts = tuple(rel.split("/"))
    pat_parts = tuple(pattern.split("/"))

    @cache
    def _match(i: int, j: int) -> bool:
        if j == len(pat_parts):
            return i == len(rel_parts)
        seg = pat_parts[j]
        if seg == "**":
            return _match(i, j + 1) or (i < len(rel_parts) and _match(i + 1, j))
        return (
            i < len(rel_parts)
            and fnmatchcase(rel_parts[i], seg)
            and _match(i + 1, j + 1)
        )

    return _match(0, 0)


def _match_patterns(patterns: Sequence[str], available: Sequence[str]) -> set[str]:
    return {
        rel
        for rel in available
        if any(_match_rel_pattern(rel, pat) for pat in patterns)
    }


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


def harbor_rows(root: Path, *, blobs: BlobStore) -> Iterator[DataRecord]:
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
        files = store_tree(blobs, task, exclude={"instruction.md"})
        yield DataRecord(task.name, {"instruction": instruction}, files)


def directory_rows(
    root: Path,
    *,
    blobs: BlobStore,
    include: Sequence[str],
    exclude: Sequence[str] = (),
    id_field: str = "task_id",
    fields: Sequence[str] | None = None,
    text_fields: Mapping[str, str] | None = None,
    json_file: str | None = None,
) -> Iterator[DataRecord]:
    """Ingest per-task directories via BlobStore using explicit file selection globs."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected a directory of task folders: {root}")
    inc_pats = [_validate_rel_pattern(p) for p in include]
    exc_pats = [_validate_rel_pattern(p) for p in exclude]
    json_rel = validate_rel_path(json_file).as_posix() if json_file else None
    text_map = (
        {k: validate_rel_path(v).as_posix() for k, v in text_fields.items()}
        if text_fields
        else {}
    )

    is_single_task = (json_rel is not None and (root / json_rel).is_file()) or (
        bool(text_map) and any((root / p).is_file() for p in text_map.values())
    )
    tasks = (
        [root] if is_single_task else sorted(p for p in root.iterdir() if p.is_dir())
    )
    if not tasks:
        raise ValueError("No task directories found")

    for task_dir in tasks:
        if task_dir.is_symlink():
            raise ValueError(f"Symlinks are not allowed in artifact tree: {task_dir}")
        available_files: list[str] = []
        for path in sorted(task_dir.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Symlinks are not allowed in artifact tree: {path}")
            if path.is_file():
                available_files.append(path.relative_to(task_dir).as_posix())
        available_set = set(available_files)

        task_id = task_dir.name
        data: JsonObject = {}

        if json_rel is not None:
            if json_rel not in available_set:
                raise ValueError(
                    f"Declared json_file {json_rel!r} not found in task {task_dir.name!r}"
                )
            payload = json.loads((task_dir / json_rel).read_bytes())
            if not isinstance(payload, dict):
                raise ValueError(
                    f"json_file must be a JSON object: {task_dir / json_rel}"
                )
            raw_id = payload.get(id_field)
            if isinstance(raw_id, str) and raw_id.strip():
                task_id = raw_id.strip()
            if fields is not None:
                for key in fields:
                    if key not in payload:
                        raise ValueError(
                            f"Missing field {key!r} in {task_dir / json_rel}"
                        )
                    data[key] = payload[key]
            else:
                for key, val in payload.items():
                    if key not in {id_field, "task_id"}:
                        data[key] = val

        for field_name, rel_path in text_map.items():
            if rel_path not in available_set:
                raise ValueError(
                    f"Declared text file {rel_path!r} not found in task {task_dir.name!r}"
                )
            data[field_name] = (task_dir / rel_path).read_bytes().decode()

        matched = _match_patterns(inc_pats, available_files)
        if exc_pats:
            matched -= _match_patterns(exc_pats, available_files)
        if not matched and not data:
            raise ValueError(
                f"No files matched include patterns in task {task_dir.name!r}"
            )
        files = store_tree(blobs, task_dir, include=matched) if matched else {}
        yield DataRecord(task_id, data, files)


@dataclass
class IngestOperator(DataOperator):
    is_source = True
    path: str
    format: str | None = None
    id_field: str = "task_id"
    fields: list[str] | None = None
    include: list[str] | None = None
    exclude: list[str] | None = None
    text_fields: dict[str, str] | None = None
    json_file: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("ingest.path must be nonempty")
        if self.format is not None and self.format not in {
            "auto",
            "table",
            "harbor",
            "directory",
        }:
            raise ValueError("ingest.format must be auto, table, harbor, or directory")
        if not isinstance(self.id_field, str) or not self.id_field.strip():
            raise ValueError("ingest.id_field must be a nonempty string")
        if self.fields is not None:
            if (
                not isinstance(self.fields, list)
                or not self.fields
                or any(
                    not isinstance(k, str) or not k or k == "task_id"
                    for k in self.fields
                )
                or len(self.fields) != len(set(self.fields))
            ):
                raise ValueError(
                    "ingest.fields must be a nonempty list of unique non-reserved field names"
                )
        dir_only = (
            ("include", self.include),
            ("exclude", self.exclude),
            ("text_fields", self.text_fields),
            ("json_file", self.json_file),
        )
        if self.format == "directory":
            if not isinstance(self.include, list) or not self.include:
                raise ValueError(
                    "ingest.include is required for format='directory' (use ['**'] to include all files)"
                )
            for pat in self.include:
                _validate_rel_pattern(pat)
            if self.exclude is not None:
                if not isinstance(self.exclude, list):
                    raise ValueError(
                        "ingest.exclude must be a list of relative patterns"
                    )
                for pat in self.exclude:
                    _validate_rel_pattern(pat)
            if self.text_fields is not None:
                if not isinstance(self.text_fields, dict) or any(
                    not isinstance(k, str) or not k or k == "task_id"
                    for k in self.text_fields
                ):
                    raise ValueError(
                        "ingest.text_fields must map field names to relative file paths"
                    )
                for rel in self.text_fields.values():
                    validate_rel_path(rel)
            if self.json_file is not None:
                validate_rel_path(self.json_file)
        else:
            for name, val in dir_only:
                if val is not None:
                    raise ValueError(f"ingest.{name} requires format='directory'")

    def _row_to_record(self, row: JsonObject) -> DataRecord:
        if (
            self.fields is None
            and self.id_field == "task_id"
            and "task_id" in row
            and "data" in row
            and isinstance(row["data"], dict)
            and set(row) <= {"task_id", "data", "files"}
        ):
            return DataRecord(**row)
        if self.fields is not None:
            data: JsonObject = {}
            for key in self.fields:
                if key not in row:
                    raise ValueError(f"Missing field {key!r} in input row")
                data[key] = row[key]
        else:
            data = {k: v for k, v in row.items() if k not in {self.id_field, "task_id"}}
        raw_id = row.get(self.id_field)
        if raw_id is not None:
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError(f"Invalid {self.id_field!r} value in input row")
            task_id = raw_id
        else:
            task_id = identity(data)
        return DataRecord(task_id, data)

    def _read(self, path: Path, ctx: OperatorContext) -> Iterator[DataRecord]:
        if self.format == "directory":
            if ctx.blobs is None:
                raise ValueError("directory ingest requires a BlobStore")
            assert self.include is not None
            yield from directory_rows(
                path,
                blobs=ctx.blobs,
                include=self.include,
                exclude=self.exclude or (),
                id_field=self.id_field,
                fields=self.fields,
                text_fields=self.text_fields,
                json_file=self.json_file,
            )
            return
        if path.is_dir():
            fmt = detect_dataset_format(path)
            if fmt in ("jsonl", "parquet"):
                for row in table_rows(path / f"data.{fmt}"):
                    yield self._row_to_record(row)
                return
            if fmt == "hf_arrow":
                from datasets import load_from_disk

                for row in load_from_disk(str(path)).to_list():
                    yield self._row_to_record(row)
                return
            if ctx.blobs is None:
                raise ValueError("harbor ingest requires a BlobStore")
            yield from harbor_rows(path, blobs=ctx.blobs)
            return
        for row in table_rows(path):
            yield self._row_to_record(row)

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult()

        def generate() -> Iterator[DataRecord]:
            path = ctx.base_dir / self.path
            if path.is_file():
                result.provenance["source_digest"] = file_digest(path)
            elif path.is_dir() and ctx.output.is_relative_to(path.resolve()):
                raise ValueError("Work directory must be outside the source directory")
            for record in self._read(path, ctx):
                result.stats.before += 1
                result.stats.after += 1
                yield record
            if "source_digest" in result.provenance and result.provenance[
                "source_digest"
            ] != file_digest(path):
                raise ValueError("Input changed during ingestion")

        result.records = generate()
        return result
