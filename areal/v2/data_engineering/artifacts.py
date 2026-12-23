# SPDX-License-Identifier: Apache-2.0
"""Build and verify an OCI manifest with a report config and named file layers."""

from __future__ import annotations

import json
from dataclasses import asdict
from itertools import zip_longest
from pathlib import Path

from .contracts import (
    CONFIG,
    MANIFEST,
    TITLE,
    ArtifactManifest,
    BlobDescriptor,
    JsonObject,
    ProductionReceipt,
    canonical_json_bytes,
    sha256_digest,
)
from .snapshot import file_digest, write_file
from .store import BlobStore


def _validate_rel_path(name: str) -> Path:
    path = Path(name)
    if (
        not isinstance(name, str)
        or not name
        or path.is_absolute()
        or ".." in path.parts
        or not path.name
    ):
        raise ValueError(f"Unsafe artifact relative path: {name!r}")
    return path


def store_tree(
    blobs: BlobStore, root: Path, *, exclude: set[str] = frozenset()
) -> dict[str, JsonObject]:
    """Store every regular file under root in BlobStore and return a manifest map."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Invalid directory for blob tree: {root}")
    entries: dict[str, JsonObject] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not allowed in artifact tree: {path}")
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel in exclude:
            continue
        st = path.stat()
        entries[rel] = {
            "digest": blobs.put(path),
            "size": st.st_size,
            "executable": bool(st.st_mode & 0o111),
        }
    return entries


def materialize_tree(
    blobs: BlobStore,
    entries: dict[str, JsonObject],
    target: Path,
    *,
    read_only: bool = False,
) -> None:
    """Download verified blobs into target without allowing path escape."""
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, info in sorted(entries.items()):
        rel = _validate_rel_path(name)
        dest = target / rel
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        blobs.download(info["digest"], dest)
        executable = bool(info.get("executable")) or dest.suffix == ".sh"
        if read_only:
            dest.chmod(0o500 if executable else 0o400)
        else:
            dest.chmod(0o700 if executable else 0o600)


def _files(root: Path) -> list[Path]:
    paths = []
    for p in root.rglob("*"):
        if p.is_symlink() or not (p.is_file() or p.is_dir()):
            raise ValueError(f"Invalid artifact entry: {p}")
        if p.is_file() and p not in (root / "manifest.json", root / "receipt.json"):
            paths.append(p)
    return sorted(paths)


def build_manifest(root: Path) -> ArtifactManifest:
    def describe(path: Path) -> BlobDescriptor:
        media = {
            ".jsonl": "application/x-ndjson",
            ".parquet": "application/vnd.apache.parquet",
        }.get(path.suffix, "application/octet-stream")
        if path == root / "report.json":
            media = CONFIG
        return BlobDescriptor(
            file_digest(path),
            path.stat().st_size,
            media,
            {TITLE: path.relative_to(root).as_posix()},
        )

    return ArtifactManifest(
        describe(root / "report.json"),
        tuple(describe(p) for p in _files(root) if p != root / "report.json"),
    )


def seal(root: Path, report: JsonObject, stats: list[JsonObject]) -> ArtifactManifest:
    write_file(root / "report.json", canonical_json_bytes(report))
    manifest = build_manifest(root)
    write_file(root / "manifest.json", manifest.encode())
    write_file(
        root / "receipt.json",
        canonical_json_bytes(asdict(ProductionReceipt(manifest.ref, stats))),
    )
    return manifest


def verify_artifact(root: Path, expected: str | None = None) -> JsonObject:
    """Reconstruct descriptors from local files, never follow manifest paths."""
    if root.is_symlink() or any(
        (root / name).is_symlink()
        for name in ("report.json", "manifest.json", "receipt.json")
    ):
        raise ValueError("Artifact links are not allowed")
    raw = (root / "manifest.json").read_bytes()
    receipt = json.loads((root / "receipt.json").read_bytes())
    digest = sha256_digest(raw)
    if (expected is not None and expected != digest) or receipt.get("artifact") != {
        "digest": digest,
        "size": len(raw),
        "mediaType": MANIFEST,
    }:
        raise ValueError("Manifest digest mismatch")
    if build_manifest(root).encode() != raw:
        raise ValueError("Artifact file digest mismatch")
    report = json.loads((root / "report.json").read_bytes())
    if report["format"] == "harbor":
        from .operators.ingest import validate_task

        tasks = [p for p in root.iterdir() if p.is_dir()]
        if len(tasks) != report["count"]:
            raise ValueError("Harbor task count mismatch")
        for task in tasks:
            validate_task(task)
    elif report["format"] in ("jsonl", "parquet"):
        from .operators.ingest import table_rows

        fmt = report["format"]
        ids = set()
        views = [
            table_rows(root / f"{view}.{fmt}")
            for view in ("public", "references", "train")
        ]
        for rows in zip_longest(*views):
            names = [row.get("task_id") if row else None for row in rows]
            if not names[0] or names[0] in ids or len(set(names)) != 1:
                raise ValueError("Mismatched snapshot task IDs")
            ids.add(names[0])
        if len(ids) != report["count"]:
            raise ValueError("Snapshot row count mismatch")
    else:
        raise ValueError("Unsupported artifact format")
    return {**report, "dataset_id": digest, "stats": receipt["stats"]}
