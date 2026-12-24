# SPDX-License-Identifier: Apache-2.0
"""Coordinator-owned DB-API metadata and content-addressed object storage."""

from __future__ import annotations

import json
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Protocol

from .contracts import (
    JsonObject,
    canonical_json_bytes,
    sha256_digest,
    validate_digest,
)
from .snapshot import file_digest, json_bytes


class MetadataStore(Protocol):
    def record(
        self,
        step_digest: str,
        metadata: JsonObject,
        parent: str | list[str] | None,
        stats: JsonObject,
    ) -> None: ...
    def lookup(self, key: str) -> str | None: ...
    def checkpoint(self, key: str, digest: str) -> None: ...
    def audit(self, event: JsonObject) -> None: ...


class SQLiteMetadataStore:
    def __init__(self, path: Path):
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        path.chmod(0o600)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS step_records (
                digest CHAR(71) PRIMARY KEY, metadata TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS lineage (
                child CHAR(71), parent CHAR(71), PRIMARY KEY(child, parent));
            CREATE TABLE IF NOT EXISTS request_cache (
                request_key CHAR(71) PRIMARY KEY, digest CHAR(71) NOT NULL);
            CREATE TABLE IF NOT EXISTS audit (event TEXT NOT NULL);
        """)

    def close(self) -> None:
        self.db.close()

    def record(
        self,
        step_digest: str,
        metadata: JsonObject,
        parent: str | list[str] | None,
        stats: JsonObject,
    ) -> None:
        validate_digest(step_digest)
        parents = (
            [parent]
            if isinstance(parent, str)
            else list(parent)
            if parent is not None
            else []
        )
        with self.db:
            self.db.execute(
                "INSERT OR IGNORE INTO step_records VALUES (?,?)",
                (step_digest, canonical_json_bytes(metadata).decode()),
            )
            for item in parents:
                self.db.execute(
                    "INSERT OR IGNORE INTO lineage VALUES (?,?)", (step_digest, item)
                )
            self.db.execute(
                "INSERT INTO audit VALUES (?)",
                (json.dumps({"step_digest": step_digest, **stats}),),
            )

    def audit(self, event: JsonObject) -> None:
        with self.db:
            self.db.execute("INSERT INTO audit VALUES (?)", (json.dumps(event),))

    def lookup(self, key: str) -> str | None:
        row = self.db.execute(
            "SELECT digest FROM request_cache WHERE request_key=?", (key,)
        ).fetchone()
        return row[0] if row else None

    def checkpoint(self, key: str, digest: str) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO request_cache VALUES (?,?)", (key, digest)
            )


class BlobStore(Protocol):
    def put(self, data: bytes | Path) -> str: ...
    def get(self, digest: str) -> bytes: ...
    def download(self, digest: str, target: Path) -> None: ...


class LocalBlobStore:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(mode=0o700, parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        validate_digest(digest)
        return self.root / digest.removeprefix("sha256:")

    def put(self, data: bytes | Path) -> str:
        key = file_digest(data) if isinstance(data, Path) else sha256_digest(data)
        dest = self._path(key)
        if dest.exists():
            if dest.is_symlink() or file_digest(dest) != key:
                raise ValueError("Blob digest mismatch")
            return key
        with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                if isinstance(data, Path):
                    with data.open("rb") as src:
                        shutil.copyfileobj(src, stream)
                else:
                    stream.write(data)
                stream.flush()
                if file_digest(tmp) != key:
                    raise ValueError("Blob digest mismatch on write")
                tmp.replace(dest)
            finally:
                tmp.unlink(missing_ok=True)
        return key

    def get(self, digest: str) -> bytes:
        path = self._path(digest)
        if path.is_symlink():
            raise ValueError("Invalid blob path")
        data = path.read_bytes()
        if sha256_digest(data) != digest:
            raise ValueError("Blob digest mismatch")
        return data

    def download(self, digest: str, target: Path) -> None:
        path = self._path(digest)
        if path.is_symlink():
            raise ValueError("Invalid blob path")
        with path.open("rb") as src, target.open("xb") as out:
            shutil.copyfileobj(src, out)
        if file_digest(target) != digest:
            raise ValueError("Blob digest mismatch")


class RequestCache:
    def __init__(self, metadata: MetadataStore, blobs: BlobStore):
        self.metadata = metadata
        self.blobs = blobs

    def get(self, key: str) -> JsonObject | None:
        digest = self.metadata.lookup(key)
        if digest is None:
            return None
        entry = json.loads(self.blobs.get(digest))
        if entry["key"] != key:
            raise ValueError("Request cache key mismatch")
        return entry["result"]

    def put(self, key: str, result: JsonObject) -> None:
        digest = self.blobs.put(json_bytes({"key": key, "result": result}))
        self.metadata.checkpoint(key, digest)
