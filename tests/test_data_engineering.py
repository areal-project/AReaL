# SPDX-License-Identifier: Apache-2.0

import json
import sqlite3
from pathlib import Path

import pytest
from click.testing import CliRunner

from areal.v2.cli.data import data
from areal.v2.data_engineering import (
    BusinessFailure,
    DataPipelineConfig,
    DataRecord,
    DedupExcludeOperator,
    ExecutorConfig,
    FilterSelectOperator,
    LocalBlobStore,
    LocalExecutor,
    OperatorContext,
    Pipeline,
    RequestCache,
    SQLiteMetadataStore,
    TransientInfraError,
    canonical_json_bytes,
    load_snapshot,
    sha256_digest,
    verify_artifact,
)
from areal.v2.data_engineering.snapshot import read_jsonl


def test_jcs_uses_utf16_key_order_and_ecmascript_numbers():
    """RFC 8785 sections 3.2.2 and 3.2.3 and Appendix B."""
    value = {"\ufb33": 1e21, "😀": [1e-7, 1e-6, -0.0, 1.0, 5e-324], "a": 1e20}
    expected = '{"a":100000000000000000000,"😀":[1e-7,0.000001,0,1,5e-324],"דּ":1e+21}'
    assert canonical_json_bytes(value) == expected.encode()
    assert canonical_json_bytes(dict(reversed(value.items()))) == expected.encode()
    for invalid in [float("inf"), float("nan"), 2**53, "\ud800"]:
        with pytest.raises(ValueError):
            canonical_json_bytes(invalid)


@pytest.fixture
def local_executor(tmp_path):
    """Use the actual adapter and coordinator instead of a mocked cache."""
    db = SQLiteMetadataStore(tmp_path / "cache.sqlite")
    blobs = LocalBlobStore(tmp_path / "blobs")
    try:
        yield LocalExecutor(
            ExecutorConfig(max_retries=1, retry_delay=0), RequestCache(db, blobs)
        )
    finally:
        db.close()


def test_operator_input_is_read_only_and_workspace_is_private(tmp_path, local_executor):
    """No hard links to shared data and no stale files between steps."""
    blobs = local_executor.cache.blobs
    source = blobs.put(b'{"task_id":"a","public":{}}\n')
    with OperatorContext.create(
        tmp_path, local_executor, blobs=blobs, source=source
    ) as ctx:
        assert len({ctx.inputs, ctx.workspace, ctx.output}) == 3
        assert not ctx.inputs.stat().st_mode & 0o222
        assert not (ctx.inputs / "records.jsonl").stat().st_mode & 0o222
        assert next(ctx.read()).task_id == "a"
        (ctx.workspace / "private").touch()
        assert not list(ctx.output.iterdir())
    assert not ctx.workspace.exists()


def test_local_executor_retries_only_transient_and_persists_terminal_outcomes(
    local_executor, tmp_path
):
    """Exhausted transients remain retryable on a later run."""
    calls = []

    def request(*, key):
        calls.append(key)
        if key == "reject":
            raise BusinessFailure("bad input")
        if key == "offline" or calls.count(key) == 1:
            raise TransientInfraError("unavailable")
        return key

    items = [{"key": k} for k in ("retry", "reject", "offline")]
    first = list(local_executor.execute(request, items, namespace="one"))
    assert [o.status for o in first] == ["ok", "business", "infra"]
    assert [o.retries for o in first] == [1, 0, 1]
    assert calls.count("reject") == 1
    second = list(local_executor.execute(request, items, namespace="one"))
    assert [o.cached for o in second] == [True, True, False]
    assert calls.count("offline") == 4
    with sqlite3.connect(tmp_path / "cache.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM request_cache").fetchone() == (2,)
        assert db.execute("SELECT COUNT(*) FROM audit").fetchone() == (3,)


def test_interruption_preserves_completed_requests(local_executor):
    """Unexpected exceptions propagate without poisoning later retries."""
    calls = []

    def request(*, i):
        calls.append(i)
        if calls == [0, 1]:
            raise RuntimeError("stop")
        return i

    items = [{"i": 0}, {"i": 1}]
    with pytest.raises(RuntimeError, match="stop"):
        list(local_executor.execute(request, items, namespace="run"))
    outcomes = list(local_executor.execute(request, items, namespace="run"))
    assert [o.value for o in outcomes] == [0, 1]
    assert calls == [0, 1, 1]


def test_corrupt_blob_cannot_be_reused(tmp_path):
    """The requested digest is checked on both read and write."""
    blobs = LocalBlobStore(tmp_path)
    digest = blobs.put(b"original")
    next(tmp_path.iterdir()).write_bytes(b"replaced")
    with pytest.raises(ValueError, match="digest"):
        blobs.get(digest)
    with pytest.raises(ValueError, match="digest"):
        blobs.put(b"original")


def test_dedup_excludes_later_held_out_rows_and_audits_selection(
    tmp_path, local_executor
):
    """A held-out sibling can appear after a candidate in the same stream."""
    rows = [
        DataRecord(
            str(i),
            {"text": text},
            metadata={"split": split, "family": family, "pass_rate": rate},
        )
        for i, (text, split, family, rate) in enumerate(
            [
                (" x ", "train", "a", 0),
                ("Ｘ", "train", "a", 0),
                ("y", "train", "b", 0),
                ("z", "train", "c", 0.5),
                ("Y", "test", "c", 1),
                ("w", "train", "d", 1),
                ("v", "train", "a", 0.2),
            ]
        )
    ]
    with OperatorContext.create(tmp_path, local_executor) as ctx:
        unique = DedupExcludeOperator(exclude_splits=["test"]).execute(rows, ctx)
        selection = FilterSelectOperator(
            where={"pass_rate": {">=": 0, "<": 1}},
            sort_by="pass_rate",
            seed=7,
            group_by="family",
            quotas={"a": 1},
        ).execute(unique.records, ctx)
        assert [r.task_id for r in selection.records] == ["0"]
        assert (
            unique.stats.before,
            unique.stats.excluded,
            unique.stats.duplicates,
        ) == (7, 3, 1)
        assert (
            selection.stats.before,
            selection.stats.eligible,
            selection.stats.after,
        ) == (3, 2, 1)


def _probe(*, task_id: str, public: dict, attempt: int, params: dict) -> bool:
    assert public == {"question": "q"}
    public.clear()
    if attempt == 0 or task_id == "offline":
        raise TransientInfraError("offline")
    if attempt == 1:
        raise BusinessFailure("unsolved")
    return attempt == 2


def test_calibration_distinguishes_unavailable_and_wrong_answers(tmp_path):
    """HumanEval n=3, c=1, k=2 gives 2/3. A failed backend has no score."""
    (tmp_path / "input.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "task_id": i,
                    "public": {"question": "q"},
                    "reference": {"answer": "secret"},
                }
            )
            + "\n"
            for i in ("mixed", "offline")
        )
    )
    cfg = DataPipelineConfig.from_dict(
        {
            "executor": {"max_workers": 2},
            "steps": [
                {"name": "ingest", "params": {"path": "input.jsonl"}},
                {
                    "name": "calibrate",
                    "params": {
                        "implementation": f"{__name__}:_probe",
                        "attempts": 4,
                        "k": 2,
                    },
                },
                {"name": "export"},
            ],
        },
        base_dir=tmp_path,
    )
    first = Pipeline(cfg).run(tmp_path / "work")
    second = Pipeline(cfg).run(tmp_path / "work")
    assert first.artifact == second.artifact
    assert second.stats[1]["cache_hits"] == 3
    mixed, offline = read_jsonl(first.root / "public.jsonl")
    assert mixed["input"] == {"question": "q"}
    assert mixed["metadata"]["pass@2"] == pytest.approx(2 / 3)
    assert mixed["metadata"]["pass_rate"] == pytest.approx(1 / 3)
    assert offline["metadata"]["pass_rate"] is None
    assert offline["metadata"]["pass@2"] is None
    assert offline["metadata"]["valid_attempts"] == 0


@pytest.mark.parametrize("fmt", ["jsonl", "parquet"])
def test_pipeline_cli_export_inspect_and_training_loader(tmp_path, fmt):
    """The manifest covers every view. Private answers stay opt-in."""
    from areal.dataset import get_custom_dataset
    from areal.v2.data_engineering.operators.ingest import table_rows

    (tmp_path / "input.jsonl").write_text(
        '{"task_id":"a","q":"hello","answer":"secret"}\n'
    )
    path = tmp_path / "job.yaml"
    path.write_text(f"""steps:
  - name: ingest
    params: {{path: input.jsonl, public_fields: [q], reference_fields: [answer]}}
  - name: export
    params: {{format: {fmt}}}
""")
    runner = CliRunner()
    run = runner.invoke(data, ["run", "--config", str(path)])
    assert run.exit_code == 0, run.output
    info = json.loads(run.output)
    root = Path(info["dataset_path"])
    raw = (root / "manifest.json").read_bytes()
    assert raw == canonical_json_bytes(json.loads(raw))
    assert info["dataset_id"] == sha256_digest(raw)
    inspected = runner.invoke(
        data, ["inspect", str(root), "--digest", info["dataset_id"]]
    )
    assert inspected.exit_code == 0, inspected.output
    assert json.loads(inspected.output)["lineage"][-1]["parent"]
    snapshot = load_snapshot(root)
    assert "secret" not in str(list(table_rows(snapshot.public_path)))
    assert list(table_rows(root / f"references.{fmt}"))[0]["reference"] == {
        "answer": "secret"
    }
    assert snapshot.training_rows() == [{"task_id": "a", "q": "hello"}]
    assert (
        get_custom_dataset(path=str(root), type="rl").to_list()
        == snapshot.training_rows()
    )
    snapshot.training_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        load_snapshot(root)
    assert runner.invoke(data, ["inspect", str(root)]).exit_code != 0


def test_harbor_roundtrip_preserves_private_tests_and_rejects_path_escape(tmp_path):
    """Check the single-step Harbor spec and rejection of unsafe artifact names."""
    from areal.dataset.harbor import HarborDatasetLoader

    task = tmp_path / "tasks" / "sample"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text('schema_version = "1.4"\n[environment]\n')
    (task / "instruction.md").write_text("Write a greeting.")
    (task / "environment/Dockerfile").write_text("FROM scratch\n")
    (task / "tests/test.sh").write_bytes(b"#!/bin/sh\nexit 1\n")
    steps = [
        {"name": "ingest", "params": {"path": "tasks"}},
        {"name": "export", "params": {"format": "harbor"}},
    ]
    cfg = DataPipelineConfig.from_dict({"steps": steps}, base_dir=tmp_path)
    result = Pipeline(cfg).run(tmp_path / "job")
    assert HarborDatasetLoader.is_task_dir(result.root / "sample")
    assert (result.root / "sample/tests/test.sh").read_bytes() == (
        task / "tests/test.sh"
    ).read_bytes()
    assert verify_artifact(result.root)["count"] == 1
    # Verify Harbor assets are stored as BlobStore refs rather than inline base64.
    store_blobs = list((tmp_path / "job/store/blobs").iterdir())
    assert len(store_blobs) >= 4
    (tmp_path / "bad.jsonl").write_text(
        '{"task_id":"../escape","public":{"instruction":"x"}}\n'
    )
    steps[0] = {"name": "ingest", "params": {"path": "bad.jsonl"}}
    with pytest.raises(ValueError, match="Unsafe"):
        Pipeline(DataPipelineConfig.from_dict({"steps": steps}, base_dir=tmp_path)).run(
            tmp_path / "bad"
        )


def test_dag_cycle_and_unknown_ref_are_rejected():
    """Named DAG configs reject unknown upstream IDs and dependency cycles."""
    with pytest.raises(ValueError, match="unknown upstream"):
        DataPipelineConfig.from_dict(
            {
                "steps": [
                    {"id": "a", "name": "ingest", "params": {"path": "in.jsonl"}},
                    {"id": "b", "name": "export", "inputs": {"x": "missing"}},
                ]
            }
        )
    with pytest.raises(ValueError, match="cycle"):
        DataPipelineConfig.from_dict(
            {
                "steps": [
                    {"id": "src", "name": "ingest", "params": {"path": "in.jsonl"}},
                    {"id": "a", "name": "dedup_exclude", "inputs": {"x": "b"}},
                    {"id": "b", "name": "dedup_exclude", "inputs": {"x": "a"}},
                    {"id": "out", "name": "export", "inputs": {"x": "b"}},
                ]
            }
        )


def _py_rewrite(*, task_id: str, public: dict, params: dict) -> dict:
    return {"q": public["q"].upper()}


def test_tool_agnostic_parity_between_python_and_external_tool(tmp_path):
    """Different tools over the same input standard produce equivalent training data."""
    import sys

    (tmp_path / "input.jsonl").write_text(
        '{"task_id":"t1","q":"hello","answer":"42"}\n'
        '{"task_id":"t2","q":"world","answer":"99"}\n'
    )
    cli_tool = tmp_path / "upper_tool.py"
    cli_tool.write_text(
        """\
import json, os
from pathlib import Path

manifest = json.loads(Path(os.environ["AREAL_DATA_INPUT_MANIFEST"]).read_text())
rec = json.loads(Path(manifest["inputs"]["input"]["record_path"]).read_text())
out = Path(os.environ["AREAL_DATA_OUTPUT_DIR"]) / "result.json"
out.write_text(json.dumps({"public": {"q": rec["public"]["q"].upper()}}))
"""
    )

    cfg_python = DataPipelineConfig.from_dict(
        {
            "steps": [
                {
                    "name": "ingest",
                    "params": {
                        "path": "input.jsonl",
                        "public_fields": ["q"],
                        "reference_fields": ["answer"],
                    },
                },
                {
                    "name": "map",
                    "params": {"implementation": f"{__name__}:_py_rewrite"},
                },
                {"name": "export", "params": {"training_reference_fields": ["answer"]}},
            ]
        },
        base_dir=tmp_path,
    )
    cfg_external = DataPipelineConfig.from_dict(
        {
            "steps": [
                {
                    "name": "ingest",
                    "params": {
                        "path": "input.jsonl",
                        "public_fields": ["q"],
                        "reference_fields": ["answer"],
                    },
                },
                {
                    "name": "external_tool",
                    "params": {"cmd": [sys.executable, str(cli_tool)]},
                },
                {"name": "export", "params": {"training_reference_fields": ["answer"]}},
            ]
        },
        base_dir=tmp_path,
    )

    res_a = Pipeline(cfg_python).run(tmp_path / "run_python")
    res_b = Pipeline(cfg_external).run(tmp_path / "run_external")
    snap_a = load_snapshot(res_a.root)
    snap_b = load_snapshot(res_b.root)
    assert (
        snap_a.training_rows()
        == snap_b.training_rows()
        == [
            {"task_id": "t1", "q": "HELLO", "answer": "42"},
            {"task_id": "t2", "q": "WORLD", "answer": "99"},
        ]
    )
    assert read_jsonl(snap_a.public_path) == read_jsonl(snap_b.public_path)
