# SPDX-License-Identifier: Apache-2.0
"""Load Harbor tasks and freeze the historical Terminal-Bench 1.0 split."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import os
import re
import shutil
import tempfile
import tomllib
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasets import Dataset

from examples.terminal_bench.harbor.scripts import patch_tb1_verifier

from areal.dataset.harbor import HarborDatasetLoader

_CONFIGS = Path(__file__).with_name("configs")
_SPLITS = {
    "train": ("train_noncore41_tasks.txt", 41),
    "eval": ("eval_core10_tasks.txt", 10),
}


def _expected_ids(split: str) -> list[str]:
    filename, count = _SPLITS[split]
    names = (_CONFIGS / filename).read_text().splitlines()
    if len(names) != count or len(set(names)) != count or not all(names):
        raise ValueError(f"Expected {count} distinct task names in {filename}")
    return names


def _task_record(path: Path, task_id: str) -> dict[str, Any]:
    config = tomllib.loads((path / "task.toml").read_text())
    return {
        "task_id": task_id,
        "source_task_id": config.get("task", {}).get("name") or path.name,
        "task_dir_name": path.name,
        "task_path": str(path.resolve()),
    }


async def _registry_rows(source: str, cache: str | None) -> list[dict[str, Any]]:
    from harbor.registry.client import RegistryClientFactory

    client = RegistryClientFactory.create()
    kwargs = {}
    if cache:
        target = Path(cache).expanduser().resolve()
        target.mkdir(parents=True, exist_ok=True)
        kwargs["output_dir"] = target
    result = client.download_dataset(source, **kwargs)
    items = await result if inspect.isawaitable(result) else result
    rows = []
    for item in items:
        path = Path(item.downloaded_path)
        if not HarborDatasetLoader.is_task_dir(path):
            raise ValueError(f"Invalid task downloaded from {source}: {path}")
        name = getattr(getattr(item, "id", None), "name", None) or path.name
        rows.append(_task_record(path, name))
    return rows


def _local_rows(root: Path) -> list[dict[str, Any]]:
    """Use the upstream task validator, including for nested benchmark exports."""
    if not root.is_dir():
        raise FileNotFoundError(f"Harbor task directory not found: {root}")
    rows = []
    # Stop at task roots. Files inside an environment can themselves be task fixtures.
    for directory, children, files in os.walk(root):
        folder = Path(directory)
        children.sort()
        if "task.toml" in files:
            children.clear()
            if HarborDatasetLoader.is_task_dir(folder):
                rows.append(_task_record(folder, folder.name))
    return rows


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".jsonl":
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
    elif path.suffix == ".json":
        rows = json.loads(path.read_text())
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(path).to_pylist()
    else:
        raise ValueError(f"Expected a JSON, JSONL or Parquet manifest: {path}")
    if (
        not isinstance(rows, list)
        or not rows
        or not all(isinstance(row, dict) for row in rows)
    ):
        raise ValueError(f"Expected a nonempty list of records in {path}")
    return rows


def load_tasks(
    source: str,
    *,
    registry_cache_dir: str | None = None,
    manifest: str | None = None,
    manifest_task_column: str = "task_name",
    task_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> Dataset:
    """Resolve a local tree or registry dataset, preserving ordered manifest repeats."""
    if not source:
        raise ValueError("Specify a local Harbor task directory or a registry dataset")
    if manifest and task_ids is not None:
        raise ValueError("Choose either a manifest or task_ids")
    if limit is not None and limit < 1:
        raise ValueError("Harbor training requires a positive limit")
    root = Path(source).expanduser()
    if not root.exists() and "@" in str(source):
        rows = asyncio.run(_registry_rows(str(source), registry_cache_dir))
    else:
        rows = _local_rows(root)
    if not rows:
        raise ValueError(f"No valid Harbor tasks found in {source}")

    if manifest or task_ids is not None:
        lookup: dict[str, dict[str, Any]] = {}
        ambiguous = set()
        for row in rows:
            for key in ("task_id", "task_dir_name", "source_task_id"):
                name = row[key]
                if name in lookup and lookup[name]["task_path"] != row["task_path"]:
                    ambiguous.add(name)
                lookup[name] = row
        if manifest:
            selection = _read_manifest(Path(manifest).expanduser())
        else:
            selection = [{manifest_task_column: name} for name in task_ids or ()]
        rows = []
        for idx, item in enumerate(selection):
            name = item.get(manifest_task_column)
            if not isinstance(name, str) or name not in lookup or name in ambiguous:
                raise ValueError(
                    f"Missing or ambiguous Harbor task {name!r} at row {idx}"
                )
            record = dict(lookup[name], task_id=name)
            if manifest:
                record.update(
                    manifest_index=idx, parser_name=item.get("parser_name") or ""
                )
            rows.append(record)
    if not rows:
        raise ValueError("Empty task selection")
    return Dataset.from_list(rows[:limit])


def _identities(row: dict[str, Any], strict: bool) -> set[tuple[str, str]]:
    root = Path(row["task_path"]).resolve(strict=True)
    keys = {("path", str(root))}
    for name in ("task_id", "task_dir_name", "source_task_id"):
        if row.get(name):
            keys.add(("ID", row[name]))

    config = tomllib.loads((root / "task.toml").read_text())
    keys.add(("ID", config.get("task", {}).get("name") or root.name))
    steps = config.get("steps") or []
    if strict:
        image = config.get("environment", {}).get("docker_image")
        docker_files = (
            "Dockerfile",
            "docker-compose.yaml",
            "docker-compose.yml",
            "compose.yaml",
            "compose.yml",
        )
        if not image and not any(
            (root / "environment" / name).is_file() for name in docker_files
        ):
            raise ValueError(
                f"{root} requires a Dockerfile, Compose file or Docker image"
            )
        test_script = root / "tests/test.sh"
        script = test_script.read_bytes() if test_script.is_file() else b""
        if steps or config.get("verifier", {}).get("disable") or not script.strip():
            raise ValueError(f"{root} requires a single-step task with tests/test.sh")
        if patch_tb1_verifier.needs_patch(script):
            raise ValueError(
                f"{test_script} contains the broken TB1 verifier. "
                "Rebuild the split with prepare_tb1.sh and use its new inventory."
            )

    paths = [root / "steps" / step["name"] / "instruction.md" for step in steps] or [
        root / "instruction.md"
    ]
    for path in paths:
        # Ignore leading Harbor canary markers, as the agent does.
        text = re.sub(
            r"\A(?:(?:<!--.*?canary.*?-->|#.*?canary.*?)\n)+",
            "",
            path.read_text(),
            flags=re.IGNORECASE,
        )
        normalized = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if not normalized:
            raise ValueError(f"Empty instruction in {path}")
        keys.add(("instruction", hashlib.sha256(normalized.encode()).hexdigest()))
    return keys


def validate_splits(
    train: Dataset, valid: Dataset | None, *, require_tb1_split: bool = False
) -> None:
    """Reject leakage even when a manifest changes a task's display ID."""
    if valid is None and not require_tb1_split:
        return
    seen = {}
    for split, data in (("train", train), ("eval", valid)):
        if data is None or not len(data):
            raise ValueError(f"Missing {split} tasks")
        if require_tb1_split:
            expected = set(_expected_ids(split))
            actual = set(data["task_id"])
            if len(data) != len(expected) or actual != expected:
                raise ValueError(
                    f"Wrong TB1 {split} split: expected {len(expected)} distinct rows, "
                    f"got {len(data)}, missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
                )
        for row in data:
            for key in _identities(row, require_tb1_split):
                if key in seen and (require_tb1_split or seen[key][0] != split):
                    raise ValueError(
                        f"Harbor {key[0]} overlap: {seen[key]} and {(split, row['task_id'])}"
                    )
                seen[key] = (split, row["task_id"])


def _task_digest(root: Path) -> str:
    """Include file boundaries, names, executable modes and contents, independent of the host root."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Cannot freeze a symlink inside a benchmark task: {path}")
        if path.is_file():
            with path.open("rb") as stream:
                content = hashlib.file_digest(stream, "sha256").hexdigest()
            digest.update(
                json.dumps(
                    [
                        path.relative_to(root).as_posix(),
                        path.stat().st_mode & 0o111,
                        content,
                    ]
                ).encode()
            )
    return digest.hexdigest()


def freeze_inventory(train: Dataset, valid: Dataset, output: str | Path) -> None:
    """Write a portable split inventory once. Reusing its path verifies identity."""
    validate_splits(train, valid, require_tb1_split=True)
    path = Path(output).expanduser().resolve()
    inventory = {}
    for split, data in (("train", train), ("eval", valid)):
        records = []
        for row in data:
            root = Path(row["task_path"])
            if path.is_relative_to(root):
                raise ValueError("Save the inventory outside the task directories")
            records.append(
                {
                    "task_id": row["task_id"],
                    "source_task_id": row.get("source_task_id") or root.name,
                    "parser_name": row.get("parser_name") or "",
                    "sha256": _task_digest(root),
                }
            )
        inventory[split] = records
    if path.exists():
        if json.loads(path.read_text()) != inventory:
            raise ValueError(
                f"Harbor task content, order or identity differs from {path}"
            )
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as stream:
            json.dump(inventory, stream, indent=2, sort_keys=True)
            stream.write("\n")


def _prepare_pool(pool: str, destination: Path, output: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"Split directory already exists: {destination}")
    if output.is_relative_to(destination):
        raise ValueError("Supply an inventory path outside the new split directory")
    names = {split: _expected_ids(split) for split in _SPLITS}
    rows = load_tasks(pool, task_ids=names["train"] + names["eval"])
    n_train = len(names["train"])
    train, valid = rows.select(range(n_train)), rows.select(range(n_train, len(rows)))
    validate_splits(train, valid, require_tb1_split=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staging = Path(tmp) / "split"
        for split, data in (("train", train), ("eval", valid)):
            for row in data:
                shutil.copytree(
                    row["task_path"], staging / split / row["task_id"], symlinks=True
                )
        freeze_inventory(
            load_tasks(str(staging / "train")),
            load_tasks(str(staging / "eval")),
            output,
        )
        staging.rename(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", help="Migrated TB1 training directory")
    parser.add_argument("--eval", help="Migrated TB1 held-out directory")
    parser.add_argument(
        "--pool", help="Larger directory of migrated tasks to select by ID"
    )
    parser.add_argument(
        "--split-dir", type=Path, help="New directory for the train and eval copies"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Create or verify this inventory"
    )
    args = parser.parse_args()
    if args.pool and args.split_dir and not (args.train or args.eval):
        _prepare_pool(
            args.pool,
            args.split_dir.expanduser().resolve(),
            args.output.expanduser().resolve(),
        )
    elif args.train and args.eval and not (args.pool or args.split_dir):
        freeze_inventory(load_tasks(args.train), load_tasks(args.eval), args.output)
    else:
        parser.error("Choose --train and --eval, or --pool and --split-dir")
    print(f"Verified 41 training and 10 evaluation tasks against {args.output}")


if __name__ == "__main__":
    main()
