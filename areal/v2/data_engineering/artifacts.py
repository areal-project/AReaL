# SPDX-License-Identifier: Apache-2.0
"""Safe relative-path validation and BlobStore file-tree staging helpers."""

from __future__ import annotations

from pathlib import Path

from .contracts import JsonObject
from .store import BlobStore


def validate_rel_path(name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError(f"Unsafe artifact relative path: {name!r}")
    segments = name.split("/")
    if any(part in {"", ".", ".."} for part in segments):
        raise ValueError(f"Unsafe artifact relative path: {name!r}")
    path = Path(name)
    if path.is_absolute() or not path.name:
        raise ValueError(f"Unsafe artifact relative path: {name!r}")
    return path


def store_tree(
    blobs: BlobStore,
    root: Path,
    *,
    include: set[str] | None = None,
    exclude: set[str] = frozenset(),
) -> dict[str, JsonObject]:
    """Store regular files under root in BlobStore and return a file map."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Invalid directory for blob tree: {root}")
    entries: dict[str, JsonObject] = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlinks are not allowed in artifact tree: {path}")
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if include is not None and rel not in include:
            continue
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
        rel = validate_rel_path(name)
        dest = target / rel
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        blobs.download(info["digest"], dest)
        executable = bool(info.get("executable")) or dest.suffix == ".sh"
        if read_only:
            dest.chmod(0o500 if executable else 0o400)
        else:
            dest.chmod(0o700 if executable else 0o600)
