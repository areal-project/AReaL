# SPDX-License-Identifier: Apache-2.0

"""Content-verified dataset snapshots and training-data materialization."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .contracts import ARTIFACT


def json_bytes(value: Any) -> bytes:
    """Fixed JSONL encoding."""
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_file(path: Path, data: bytes | Iterable[dict[str, Any]]) -> None:
    with path.open("xb") as stream:
        os.chmod(path, 0o600)
        if isinstance(data, bytes):
            stream.write(data)
        else:
            for row in data:
                stream.write(json_bytes(row))
        stream.flush()
        os.fsync(stream.fileno())


def file_digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return "sha256:" + sha.hexdigest()


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("JSONL rows must be objects")
                yield row


def _verified_manifest(root: Path) -> dict[str, Any]:
    """Verify an OCI dataset artifact without loading full payloads into memory."""
    manifest = json.loads((root / "manifest.json").read_bytes())
    if not isinstance(manifest, dict) or manifest.get("artifactType") != ARTIFACT:
        raise ValueError("Unsupported data snapshot format")
    from .artifacts import verify_artifact

    report = verify_artifact(root)
    if report["format"] not in ("jsonl", "parquet"):
        raise ValueError("Expected a JSONL or Parquet dataset snapshot")
    return report


@dataclass(frozen=True)
class DatasetSnapshot:
    root: Path
    dataset_id: str
    extension: str = "jsonl"

    @property
    def public_path(self) -> Path:
        return self.root / f"public.{self.extension}"

    @property
    def training_path(self) -> Path:
        return self.root / f"train.{self.extension}"

    def training_rows(self) -> list[dict[str, Any]]:
        manifest = _verified_manifest(self.root)
        if manifest["dataset_id"] != self.dataset_id:
            raise ValueError("Snapshot differs from the requested dataset identity")
        if self.extension != manifest["format"]:
            raise ValueError("Incorrect training view format")
        from .operators.ingest import table_rows

        return list(table_rows(self.training_path))


def load_snapshot(root: str | Path) -> DatasetSnapshot:
    path = Path(root).resolve()
    manifest = _verified_manifest(path)
    return DatasetSnapshot(
        path,
        manifest["dataset_id"],
        "parquet" if manifest["format"] == "parquet" else "jsonl",
    )


def export_hf_dataset(snapshot: DatasetSnapshot, destination: str | Path) -> Path:
    """Materialize a snapshot's training view for HuggingFace dataset loaders."""
    from datasets import Dataset

    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / f".{destination.name}.export.lock"
    with lock.open("x"):
        staging: Path | None = None
        try:
            if destination.exists():
                raise FileExistsError(f"Training dataset already exists: {destination}")
            rows = snapshot.training_rows()
            staging = Path(tempfile.mkdtemp(prefix=".hf-data-", dir=destination.parent))
            Dataset.from_list(rows).save_to_disk(str(staging))
            write_file(
                staging / "areal-source.json",
                json_bytes({"dataset_id": snapshot.dataset_id}),
            )
            staging.rename(destination)
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            lock.unlink(missing_ok=True)
    return destination
