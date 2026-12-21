# SPDX-License-Identifier: Apache-2.0

"""Offline dataset contracts for the Harbor training and held-out recipes."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples.harbor import tasks


def _task(root: Path, name: str, *, source_id: str = "") -> Path:
    folder = root / name
    (folder / "tests").mkdir(parents=True)
    (folder / "environment").mkdir()
    config = 'version = "1.0"\n'
    if source_id:
        config += f'[task]\nname = "{source_id}"\n'
    (folder / "task.toml").write_text(config)
    (folder / "tests/test.sh").write_text("echo 0 > /logs/verifier/reward.txt\n")
    (folder / "environment/Dockerfile").write_text("FROM scratch\n")
    (folder / "instruction.md").write_text(f"Solve {name}.\n")
    return folder


@pytest.mark.parametrize("fmt", ["json", "jsonl", "parquet"])
def test_ordered_manifests_preserve_aliases_and_repeats(tmp_path, fmt):
    a = _task(tmp_path / "nested", "alpha", source_id="demo/alpha")
    _task(tmp_path, "beta")
    manifest = tmp_path / f"tasks.{fmt}"
    rows = [
        {"task_name": "alpha", "parser_name": "pytest"},
        {"task_name": "beta"},
        {"task_name": "demo/alpha"},
    ]
    if fmt == "parquet":
        pq.write_table(pa.Table.from_pylist(rows), manifest)
    elif fmt == "json":
        manifest.write_text(json.dumps(rows))
    else:
        manifest.write_text("\n".join(map(json.dumps, rows)))
    data = tasks.load_tasks(str(tmp_path), manifest=str(manifest))
    assert list(data["task_id"]) == ["alpha", "beta", "demo/alpha"]
    assert list(data["manifest_index"]) == [0, 1, 2]
    assert list(data["parser_name"]) == ["pytest", "", ""]
    assert data[0]["source_task_id"] == data[2]["source_task_id"] == "demo/alpha"
    assert data[0]["task_path"] == data[2]["task_path"] == str(a.resolve())
    with pytest.raises(ValueError, match="overlap"):
        tasks.validate_splits(data.select([0]), data.select([2]))
    with pytest.raises(ValueError, match="either"):
        tasks.load_tasks(str(tmp_path), manifest=str(manifest), task_ids=["alpha"])


def test_deterministic_selection_rejects_ambiguous_nested_name(tmp_path):
    _task(tmp_path, "gamma")
    _task(tmp_path, "beta")
    _task(tmp_path / "nested", "alpha")
    data = tasks.load_tasks(str(tmp_path), task_ids=["gamma", "alpha"], limit=1)
    assert list(data["task_id"]) == ["gamma"]
    _task(tmp_path, "alpha")
    with pytest.raises(ValueError, match="ambiguous.*alpha"):
        tasks.load_tasks(str(tmp_path), task_ids=["alpha"])
    with pytest.raises(ValueError, match="ambiguous.*unknown"):
        tasks.load_tasks(str(tmp_path), task_ids=["unknown"])


def test_registry_download_has_local_paths_and_cache(tmp_path, monkeypatch):
    client = pytest.importorskip("harbor.registry.client")
    task = _task(tmp_path, "alpha")

    async def download(name, *, output_dir):
        assert name == "demo@2.0"
        assert output_dir == tmp_path.resolve() / "downloads"
        assert output_dir.is_dir()
        return [
            SimpleNamespace(id=SimpleNamespace(name="org/alpha"), downloaded_path=task)
        ]

    monkeypatch.setattr(
        client.RegistryClientFactory,
        "create",
        lambda: SimpleNamespace(download_dataset=download),
    )
    data = tasks.load_tasks("demo@2.0", registry_cache_dir=str(tmp_path / "downloads"))
    assert data[0]["task_id"] == "org/alpha"
    assert data[0]["task_path"] == str(task.resolve())


def test_split_guard_catches_copied_task_ids_and_renamed_instructions(tmp_path):
    train_dir = _task(tmp_path / "train", "alpha", source_id="demo/alpha")
    copied = _task(tmp_path / "eval", "beta", source_id="demo/alpha")
    renamed = _task(tmp_path, "renamed")
    train = tasks.load_tasks(str(train_dir))
    with pytest.raises(ValueError, match="ID overlap"):
        tasks.validate_splits(train, tasks.load_tasks(str(copied)))
    valid = tasks.load_tasks(str(renamed))
    tasks.validate_splits(train, valid)
    (renamed / "instruction.md").write_text("<!-- canary marker -->\n Solve   ALPHA.\n")
    with pytest.raises(ValueError, match="instruction overlap"):
        tasks.validate_splits(train, valid)


def _run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["tasks", *map(str, args)])
    tasks.main()


def test_frozen_pool_and_negative_controls(tmp_path, monkeypatch):
    source, destination = tmp_path / "pool", tmp_path / "split"
    output = tmp_path / "frozen.json"
    for split in ("train", "eval"):
        for name in tasks._expected_ids(split):
            _task(source, name)
    _task(source, "unrelated")
    pool_args = ["--pool", source, "--split-dir", destination, "--output", output]
    _run_cli(monkeypatch, *pool_args)
    original = output.read_bytes()
    frozen = json.loads(original)
    assert len(frozen["train"]) == 41
    assert len(frozen["eval"]) == 10
    assert "unrelated" not in original.decode()
    assert str(tmp_path) not in original.decode()
    assert len(frozen["eval"][0]["sha256"]) == 64
    with pytest.raises(FileExistsError):
        _run_cli(monkeypatch, *pool_args)

    train_dir, eval_dir = destination / "train", destination / "eval"
    _run_cli(monkeypatch, "--train", train_dir, "--eval", eval_dir, "--output", output)
    train, valid = tasks.load_tasks(str(train_dir)), tasks.load_tasks(str(eval_dir))
    with pytest.raises(ValueError, match="Wrong TB1 train"):
        tasks.validate_splits(valid, train, require_tb1_split=True)
    with pytest.raises(ValueError, match="Wrong TB1 eval"):
        tasks.validate_splits(train, valid.select(range(9)), require_tb1_split=True)

    test = eval_dir / "hello-world" / "tests" / "test.sh"
    test.write_text("echo 1 > /logs/verifier/reward.txt\n")
    with pytest.raises(ValueError, match="differs"):
        tasks.freeze_inventory(train, valid, output)
    assert output.read_bytes() == original
    test.write_text("   \n")
    with pytest.raises(ValueError, match="tests/test.sh"):
        tasks.validate_splits(train, valid, require_tb1_split=True)


def test_incomplete_pool_does_not_publish(tmp_path):
    _task(tmp_path / "pool", "hello-world")
    with pytest.raises(ValueError, match="Missing"):
        tasks._prepare_pool(
            str(tmp_path / "pool"), tmp_path / "split", tmp_path / "inventory.json"
        )
    assert not (tmp_path / "split").exists()
    assert not (tmp_path / "inventory.json").exists()
