# SPDX-License-Identifier: Apache-2.0
"""Public, reference and explicitly projected training views, or Harbor tasks."""

from __future__ import annotations

import base64
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

from ..artifacts import materialize_tree
from ..contracts import DataRecord, JsonObject, canonical_json_bytes
from ..operator import DataOperator, OperatorContext, OperatorResult
from ..snapshot import iter_jsonl, json_bytes, write_file
from ..store import BlobStore
from .ingest import validate_task

_DEFAULT_TASK_TOML = 'schema_version = "1.4"\n[environment]\n'


def _check_harbor_task_id(task_id: str) -> None:
    if (
        task_id in {".", "..", "manifest.json", "receipt.json", "report.json"}
        or Path(task_id).name != task_id
    ):
        raise ValueError("Unsafe Harbor task name")


def _harbor(record: DataRecord, root: Path, *, blobs: BlobStore | None = None) -> None:
    task_id = record.task_id
    _check_harbor_task_id(task_id)
    task = root / task_id
    task.mkdir()
    write_file(task / "instruction.md", record.public["instruction"].encode())
    if "harbor_blobs" in record.reference:
        if blobs is None:
            raise ValueError("BlobStore is required to materialize harbor_blobs")
        materialize_tree(blobs, record.reference["harbor_blobs"], task)
    elif "harbor_files" in record.reference:
        for name, encoded in record.reference["harbor_files"].items():
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or not path.name:
                raise ValueError("Unsafe Harbor file path")
            target = task / path
            target.parent.mkdir(parents=True, exist_ok=True)
            write_file(target, base64.b64decode(encoded, validate=True))
            if target.suffix == ".sh":
                target.chmod(0o700)
    else:
        raise ValueError("Harbor export requires harbor_blobs or harbor_files")
    (task / "environment").mkdir(exist_ok=True)
    validate_task(task)


def _assemble_multi_input_harbor(ctx: OperatorContext) -> int:
    """Assemble Harbor tasks by joining named DAG inputs (e.g. public/golden/reward/score)."""
    if ctx.blobs is None:
        raise ValueError("Multi-input Harbor export requires a BlobStore")
    role_records: dict[str, dict[str, DataRecord]] = {}
    for role, entry in ctx.named_inputs.items():
        if not isinstance(entry, Path):
            raise ValueError(
                f"Harbor multi-input export expects scalar role inputs, got collection for {role!r}"
            )
        rows: dict[str, DataRecord] = {}
        for rec in ctx.read_named(role):
            if rec.task_id in rows:
                raise ValueError(f"Duplicate task_id {rec.task_id!r} in role {role!r}")
            rows[rec.task_id] = rec
        role_records[role] = rows

    # Use score/filter role as task selector if provided, else public role, else first role.
    anchor_role = (
        "score"
        if "score" in role_records
        else "public"
        if "public" in role_records
        else next(iter(role_records))
    )
    selected_ids = list(role_records[anchor_role])
    if not selected_ids:
        raise ValueError("Cannot export an empty Harbor dataset")

    for task_id in selected_ids:
        _check_harbor_task_id(task_id)
        task = ctx.output / task_id
        task.mkdir()
        review: JsonObject = {}

        for role, rows in role_records.items():
            rec = rows.get(task_id)
            if rec is None:
                raise ValueError(
                    f"Missing task_id {task_id!r} in upstream role {role!r}"
                )
            if role == "public":
                if "instruction" in rec.public:
                    write_file(
                        task / "instruction.md", rec.public["instruction"].encode()
                    )
                if "harbor_blobs" in rec.reference:
                    materialize_tree(ctx.blobs, rec.reference["harbor_blobs"], task)
                if "files" in rec.public:
                    env_files = {
                        k: v
                        for k, v in rec.public["files"].items()
                        if k != "instruction.md"
                    }
                    if env_files:
                        materialize_tree(ctx.blobs, env_files, task / "environment")
            elif role == "golden":
                files = rec.reference.get("files") or rec.public.get("files")
                if files:
                    materialize_tree(ctx.blobs, files, task / "solution")
            elif role == "reward":
                files = rec.reference.get("files") or rec.reference.get("harbor_blobs")
                if files:
                    # Place reward artifacts under tests/ unless already prefixed with tests/ or task.toml.
                    direct = {
                        k: v
                        for k, v in files.items()
                        if k == "task.toml" or k.startswith(("tests/", "environment/"))
                    }
                    nested = {k: v for k, v in files.items() if k not in direct}
                    if direct:
                        materialize_tree(ctx.blobs, direct, task)
                    if nested:
                        materialize_tree(ctx.blobs, nested, task / "tests")
            elif role == "score":
                review["score"] = rec.metadata
                if rec.reference.get("score_report") is not None:
                    review["report"] = rec.reference["score_report"]
            else:
                files = rec.reference.get("files") or rec.public.get("files")
                if files:
                    materialize_tree(ctx.blobs, files, task / role)
                if rec.metadata:
                    review[role] = rec.metadata

        if not (task / "task.toml").is_file():
            write_file(task / "task.toml", _DEFAULT_TASK_TOML.encode())
        if review:
            write_file(task / "review.json", canonical_json_bytes(review))
        (task / "environment").mkdir(exist_ok=True)
        validate_task(task)
    return len(selected_ids)


def _parquet(source: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    # Keep a fixed schema across row groups and reject dropped/coerced fields.
    target = source.with_suffix(".parquet")
    stream = iter_jsonl(source)
    with ExitStack() as stack:
        writer = None
        while rows := list(islice(stream, 1024)):
            for row in rows:
                # Parquet has no empty struct. Only optional view objects may
                # be absent. Never discard arbitrary fields of training rows.
                if source.stem == "public" and row["metadata"] == {}:
                    del row["metadata"]
                if source.stem == "references" and row["reference"] == {}:
                    del row["reference"]
            table = pa.Table.from_pylist(rows, schema=writer.schema if writer else None)
            if table.to_pylist() != rows:
                raise ValueError("Parquet requires a uniform, lossless row schema")
            if writer is None:
                writer = stack.enter_context(pq.ParquetWriter(target, table.schema))
            writer.write_table(table)
        if writer is None:
            pq.write_table(
                pa.table({"task_id": pa.array([], type=pa.string())}), target
            )
    target.chmod(0o600)
    source.unlink()


@dataclass
class ExportOperator(DataOperator):
    is_sink = True
    format: str = "jsonl"
    training_reference_fields: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.format not in {"jsonl", "parquet", "harbor"}:
            raise ValueError("Expected jsonl, parquet or harbor")
        if not isinstance(self.training_reference_fields, list) or any(
            not isinstance(k, str) or k == "task_id"
            for k in self.training_reference_fields
        ):
            raise ValueError("Invalid training reference fields")

    def execute(
        self, inputs: Iterable[DataRecord], ctx: OperatorContext
    ) -> OperatorResult:
        result = OperatorResult()
        if self.format == "harbor" and len(ctx.named_inputs) > 1:
            count = _assemble_multi_input_harbor(ctx)
            result.stats.before = result.stats.after = count
            return result

        seen = set()
        with ExitStack() as stack:
            files = {}
            if self.format != "harbor":
                for view in ("public", "references", "train"):
                    path = ctx.output / f"{view}.jsonl"
                    files[view] = stack.enter_context(path.open("xb"))
                    path.chmod(0o600)
            for row in inputs:
                if row.task_id in seen:
                    raise ValueError("Duplicate task_id in export")
                seen.add(row.task_id)
                if self.format == "harbor":
                    _harbor(row, ctx.output, blobs=ctx.blobs)
                    continue
                key = {"task_id": row.task_id}
                files["public"].write(
                    json_bytes(key | {"input": row.public, "metadata": row.metadata})
                )
                files["references"].write(
                    json_bytes(key | {"reference": row.reference})
                )
                private = {k: row.reference[k] for k in self.training_reference_fields}
                if private.keys() & row.public.keys():
                    raise ValueError("Overlapping public and reference training fields")
                files["train"].write(json_bytes(key | row.public | private))
        if self.format == "parquet":
            for path in ctx.output.glob("*.jsonl"):
                _parquet(path)
        if self.format == "harbor" and not seen:
            raise ValueError("Cannot export an empty Harbor dataset")
        result.stats.before = result.stats.after = len(seen)
        return result
