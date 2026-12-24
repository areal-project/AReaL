# SPDX-License-Identifier: Apache-2.0

"""Native dataset snapshots and training-data materialization."""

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


def detect_dataset_format(root: Path) -> str:
    """Detect a native dataset format from a directory or tabular file."""
    if root.is_file():
        if root.suffix == ".parquet":
            return "parquet"
        if root.suffix == ".jsonl":
            return "jsonl"
        raise ValueError(f"Unsupported dataset file: {root}")
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset path not found: {root}")
    if (root / "dataset_info.json").is_file() or (root / "state.json").is_file():
        return "hf_arrow"
    if (root / "data.parquet").is_file():
        return "parquet"
    if (root / "data.jsonl").is_file():
        return "jsonl"
    if (root / "task.toml").is_file() or any(
        child.is_dir() and (child / "task.toml").is_file() for child in root.iterdir()
    ):
        return "harbor"
    raise ValueError(f"Unsupported dataset directory: {root}")


@dataclass(frozen=True)
class DatasetSnapshot:
    root: Path
    format: str = "jsonl"

    @property
    def data_path(self) -> Path:
        if self.format in ("hf_arrow", "harbor") or self.root.is_file():
            return self.root
        return self.root / f"data.{self.format}"

    def rows(self) -> list[dict[str, Any]]:
        if self.format == "hf_arrow":
            from datasets import load_from_disk

            return load_from_disk(str(self.root)).to_list()
        if self.format not in ("jsonl", "parquet"):
            raise ValueError(f"Cannot read tabular rows from {self.format!r} dataset")
        from .operators.ingest import table_rows

        return list(table_rows(self.data_path))


def load_snapshot(root: str | Path) -> DatasetSnapshot:
    path = Path(root).resolve()
    fmt = detect_dataset_format(path)
    if fmt not in ("jsonl", "parquet", "hf_arrow"):
        raise ValueError("Expected a JSONL, Parquet, or hf_arrow dataset")
    return DatasetSnapshot(path, fmt)


def export_hf_dataset(snapshot: DatasetSnapshot, destination: str | Path) -> Path:
    """Materialize a dataset snapshot as a standard HuggingFace Arrow directory."""
    from datasets import Dataset

    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.parent / f".{destination.name}.export.lock"
    with lock.open("x"):
        staging: Path | None = None
        try:
            if destination.exists():
                raise FileExistsError(f"Training dataset already exists: {destination}")
            rows = snapshot.rows()
            staging = Path(tempfile.mkdtemp(prefix=".hf-data-", dir=destination.parent))
            Dataset.from_list(rows).save_to_disk(str(staging))
            staging.rename(destination)
        finally:
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)
            lock.unlink(missing_ok=True)
    return destination
