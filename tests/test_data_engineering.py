# SPDX-License-Identifier: Apache-2.0

import json
import sqlite3
import sys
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
    ExternalToolOperator,
    FilterSelectOperator,
    JoinConfig,
    LocalBlobStore,
    LocalExecutor,
    OperatorContext,
    OutputContract,
    Pipeline,
    RequestCache,
    SQLiteMetadataStore,
    TransientInfraError,
    canonical_json_bytes,
    load_snapshot,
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
    source = blobs.put(b'{"task_id":"a","data":{},"files":{}}\n')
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
            {"text": text, "split": split, "family": family, "pass_rate": rate},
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
        unique = DedupExcludeOperator(
            dedup_fields=["text"], exclude_splits=["test"]
        ).execute(rows, ctx)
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


def _probe(*, task_id: str, data: dict, attempt: int, params: dict) -> bool:
    assert data == {"question": "q"}
    data.clear()
    if attempt == 0 or task_id == "offline":
        raise TransientInfraError("offline")
    if attempt == 1:
        raise BusinessFailure("unsolved")
    return attempt == 2


def test_calibration_distinguishes_unavailable_and_wrong_answers(tmp_path):
    """HumanEval n=3, c=1, k=2 gives 2/3. A failed backend has no score."""
    (tmp_path / "input.jsonl").write_text(
        "".join(
            json.dumps({"task_id": i, "question": "q", "answer": "secret"}) + "\n"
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
                        "input_fields": ["question"],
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
    assert first.count == second.count == 2
    assert first.summary_path.is_file()
    assert second.stats[1]["cache_hits"] == 3
    mixed, offline = read_jsonl(first.root / "data.jsonl")
    assert mixed["question"] == "q"
    assert mixed["pass@2"] == pytest.approx(2 / 3)
    assert mixed["pass_rate"] == pytest.approx(1 / 3)
    assert offline["pass_rate"] is None
    assert offline["pass@2"] is None
    assert offline["valid_attempts"] == 0


@pytest.mark.parametrize("fmt", ["jsonl", "parquet"])
def test_pipeline_cli_export_inspect_and_training_loader(tmp_path, fmt):
    """Export emits pure native files, writes run_summary.json, and enforces field projection."""
    from areal.dataset import get_custom_dataset

    (tmp_path / "input.jsonl").write_text(
        '{"task_id":"a","q":"hello","answer":"secret"}\n'
    )
    path = tmp_path / "job.yaml"
    path.write_text(f"""steps:
  - name: ingest
    params: {{path: input.jsonl}}
  - name: export
    params: {{format: {fmt}, fields: [q]}}
""")
    runner = CliRunner()
    run = runner.invoke(data, ["run", "--config", str(path)])
    assert run.exit_code == 0, run.output
    info = json.loads(run.output)
    root = Path(info["dataset_path"])
    summary_path = Path(info["summary_path"])
    assert summary_path.is_file()
    for extra in ("manifest.json", "report.json", "receipt.json"):
        assert not (root / extra).exists()
    inspected_work = runner.invoke(data, ["inspect", str(summary_path.parent)])
    assert inspected_work.exit_code == 0, inspected_work.output
    work_summary = json.loads(inspected_work.output)
    assert work_summary["outputs"]["export"]["lineage"][-1]["parent"]
    inspected_ds = runner.invoke(data, ["inspect", str(root)])
    assert inspected_ds.exit_code == 0, inspected_ds.output
    assert json.loads(inspected_ds.output) == {
        "path": str(root),
        "format": fmt,
        "count": 1,
    }
    snapshot = load_snapshot(root)
    assert snapshot.rows() == [{"task_id": "a", "q": "hello"}]
    assert get_custom_dataset(path=str(root), type="rl").to_list() == snapshot.rows()


def test_harbor_roundtrip_preserves_files_and_rejects_path_escape(tmp_path):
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
    assert result.format == "harbor" and result.count == 1
    for extra in ("manifest.json", "report.json", "receipt.json"):
        assert not (result.root / extra).exists()
    store_blobs = list((tmp_path / "job/store/blobs").iterdir())
    assert len(store_blobs) >= 4
    (tmp_path / "bad.jsonl").write_text('{"task_id":"../escape","instruction":"x"}\n')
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


def _py_rewrite(*, task_id: str, data: dict, params: dict) -> dict:
    return {"q": data["q"].upper()}


def test_tool_agnostic_parity_between_python_and_external_tool(tmp_path):
    """Different tools over the same input standard produce equivalent datasets."""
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
assert set(rec["data"]) == {"q"}
out = Path(os.environ["AREAL_DATA_OUTPUT_DIR"]) / "result.json"
out.write_text(json.dumps({"data": {"q": rec["data"]["q"].upper()}}))
"""
    )

    cfg_python = DataPipelineConfig.from_dict(
        {
            "steps": [
                {"name": "ingest", "params": {"path": "input.jsonl"}},
                {
                    "name": "map",
                    "params": {
                        "implementation": f"{__name__}:_py_rewrite",
                        "input_fields": ["q"],
                    },
                },
                {"name": "export", "params": {"fields": ["q", "answer"]}},
            ]
        },
        base_dir=tmp_path,
    )
    cfg_external = DataPipelineConfig.from_dict(
        {
            "steps": [
                {"name": "ingest", "params": {"path": "input.jsonl"}},
                {
                    "name": "external_tool",
                    "params": {
                        "cmd": [sys.executable, str(cli_tool)],
                        "input_fields": ["q"],
                    },
                },
                {"name": "export", "params": {"fields": ["q", "answer"]}},
            ]
        },
        base_dir=tmp_path,
    )

    res_a = Pipeline(cfg_python).run(tmp_path / "run_python")
    res_b = Pipeline(cfg_external).run(tmp_path / "run_external")
    snap_a = load_snapshot(res_a.root)
    snap_b = load_snapshot(res_b.root)
    assert (
        snap_a.rows()
        == snap_b.rows()
        == [
            {"task_id": "t1", "q": "HELLO", "answer": "42"},
            {"task_id": "t2", "q": "WORLD", "answer": "99"},
        ]
    )
    assert read_jsonl(snap_a.data_path) == read_jsonl(snap_b.data_path)


def test_external_tool_pass_env_invalidates_cache_and_secret_env_does_not_leak(
    tmp_path, monkeypatch
):
    """Changing pass_env busts cache, while secret_env never leaks or busts on rotation."""
    (tmp_path / "in.jsonl").write_text('{"task_id":"t1","q":"hi"}\n')
    tool = tmp_path / "echo_model.py"
    tool.write_text(
        """\
import json, os
from pathlib import Path

assert os.environ.get("API_TOKEN", "").startswith("sk-")
out = Path(os.environ["AREAL_DATA_OUTPUT_DIR"]) / "result.json"
out.write_text(json.dumps({"data": {"model": os.environ["MODEL_NAME"]}}))
"""
    )

    def _run(run_name: str):
        cfg = DataPipelineConfig.from_dict(
            {
                "store": {"root": "shared_store"},
                "steps": [
                    {"name": "ingest", "params": {"path": "in.jsonl"}},
                    {
                        "id": "gen",
                        "name": "external_tool",
                        "params": {
                            "cmd": [sys.executable, str(tool)],
                            "pass_env": ["MODEL_NAME"],
                            "secret_env": ["API_TOKEN"],
                        },
                    },
                    {"name": "export", "params": {"fields": ["model"]}},
                ],
            },
            base_dir=tmp_path,
        )
        return Pipeline(cfg).run(tmp_path / run_name)

    monkeypatch.setenv("MODEL_NAME", "model_a")
    monkeypatch.setenv("API_TOKEN", "sk-secret-v1")
    res_1 = _run("run_1")
    assert load_snapshot(res_1.root).rows() == [{"task_id": "t1", "model": "model_a"}]
    assert next(s["cache_hits"] for s in res_1.stats if s["id"] == "gen") == 0

    # Rotating credentials in secret_env must not invalidate cached results.
    monkeypatch.setenv("API_TOKEN", "sk-secret-v2")
    res_2 = _run("run_2")
    assert load_snapshot(res_2.root).rows() == [{"task_id": "t1", "model": "model_a"}]
    assert next(s["cache_hits"] for s in res_2.stats if s["id"] == "gen") == 1

    # Switching model in pass_env must miss cache and execute with the new model.
    monkeypatch.setenv("MODEL_NAME", "model_b")
    res_3 = _run("run_3")
    assert load_snapshot(res_3.root).rows() == [{"task_id": "t1", "model": "model_b"}]
    assert next(s["cache_hits"] for s in res_3.stats if s["id"] == "gen") == 0

    # Verify secrets never leak into persisted SQLite cache or dataset artifacts.
    db_bytes = (tmp_path / "shared_store/metadata.sqlite").read_bytes()
    assert b"sk-secret-v1" not in db_bytes and b"sk-secret-v2" not in db_bytes
    for artifact_file in (res_1.summary_path, res_1.root / "data.jsonl"):
        raw = artifact_file.read_bytes()
        assert b"sk-secret-v1" not in raw and b"sk-secret-v2" not in raw

    with pytest.raises(ValueError, match="secret_env cannot overlap"):
        ExternalToolOperator(
            cmd=["echo", "ok"], pass_env=["TOKEN"], secret_env=["TOKEN"]
        )


def test_multi_input_dag_join_strategies_are_explicit_and_order_independent(tmp_path):
    """strict, inner, left, and gate join policies behave deterministically."""
    (tmp_path / "all.jsonl").write_text(
        '{"task_id":"t1","q":"a","keep":1}\n{"task_id":"t2","q":"b","keep":0}\n'
    )
    probe = tmp_path / "join_probe.py"
    probe.write_text(
        """\
import json, os
from pathlib import Path

m = json.loads(Path(os.environ["AREAL_DATA_INPUT_MANIFEST"]).read_text())
has_approve = m["inputs"].get("approve") is not None
out = Path(os.environ["AREAL_DATA_OUTPUT_DIR"]) / "result.json"
out.write_text(json.dumps({"data": {"has_approve": has_approve}}))
"""
    )

    def _run_join(inputs_map: dict, join_cfg: dict | None, work_name: str):
        step_params: dict = {"cmd": [sys.executable, str(probe)]}
        if join_cfg is not None:
            step_params["join"] = join_cfg
        cfg = DataPipelineConfig.from_dict(
            {
                "steps": [
                    {
                        "id": "items",
                        "name": "ingest",
                        "params": {"path": "all.jsonl"},
                    },
                    {
                        "id": "approve",
                        "name": "filter_select",
                        "inputs": {"data": "items"},
                        "params": {"where": {"keep": {"==": 1}}},
                    },
                    {
                        "id": "merge",
                        "name": "external_tool",
                        "inputs": inputs_map,
                        "params": step_params,
                    },
                    {
                        "id": "out",
                        "name": "export",
                        "inputs": {"data": "merge"},
                        "params": {"fields": ["has_approve"]},
                    },
                ]
            },
            base_dir=tmp_path,
        )
        return Pipeline(cfg).run(tmp_path / work_name)

    for idx, order in enumerate(
        [
            {"items": "items", "approve": "approve"},
            {"approve": "approve", "items": "items"},
        ]
    ):
        with pytest.raises(ValueError, match="join.strategy='strict'"):
            _run_join(order, None, f"strict_{idx}")

    inner_res = _run_join(
        {"items": "items", "approve": "approve"}, {"strategy": "inner"}, "inner"
    )
    assert load_snapshot(inner_res.root).rows() == [
        {"task_id": "t1", "has_approve": True}
    ]

    gate_res = _run_join(
        {"items": "items", "approve": "approve"},
        {"strategy": "gate", "anchor": "approve"},
        "gate",
    )
    assert load_snapshot(gate_res.root).rows() == [
        {"task_id": "t1", "has_approve": True}
    ]
    with pytest.raises(ValueError, match="Missing gated task_id"):
        _run_join(
            {"items": "items", "approve": "approve"},
            {"strategy": "gate", "anchor": "items"},
            "gate_missing",
        )

    left_res = _run_join(
        {"items": "items", "approve": "approve"},
        {"strategy": "left", "anchor": "items"},
        "left",
    )
    assert load_snapshot(left_res.root).rows() == [
        {"task_id": "t1", "has_approve": True},
        {"task_id": "t2", "has_approve": False},
    ]

    with pytest.raises(ValueError, match="requires an explicit join.anchor"):
        JoinConfig(strategy="gate")
    with pytest.raises(ValueError, match="does not accept join.anchor"):
        JoinConfig(strategy="strict", anchor="items")


def test_external_tool_output_contract_rejects_empty_noop_and_enforces_artifacts(
    tmp_path,
):
    """No-op exit-0 tools fail unless allow_passthrough=True; contracts check files & schema."""
    (tmp_path / "in.jsonl").write_text('{"task_id":"t1","q":"hello"}\n')
    noop = tmp_path / "noop.py"
    noop.write_text("import sys; sys.exit(0)\n")
    producer = tmp_path / "producer.py"
    producer.write_text(
        """\
import json, os, sys
from pathlib import Path

mode = sys.argv[1]
out = Path(os.environ["AREAL_DATA_OUTPUT_DIR"])
if mode == "bad_schema":
    (out / "result.json").write_text(json.dumps({"schema": "wrong.v1", "data": {"ok": True}}))
elif mode == "missing_file":
    (out / "result.json").write_text(json.dumps({"schema": "delivery.v2", "data": {"ok": True}}))
elif mode == "valid":
    files = out / "files"
    files.mkdir()
    (files / "delivery.json").write_text('{"artifact": true}')
    (out / "result.json").write_text(json.dumps({"schema": "delivery.v2", "data": {"ok": True}}))
"""
    )

    def _run_tool(cmd: list[str], outputs: dict | None, work_name: str):
        params: dict = {"cmd": cmd}
        if outputs is not None:
            params["outputs"] = outputs
        cfg = DataPipelineConfig.from_dict(
            {
                "store": {"root": "shared"},
                "steps": [
                    {"name": "ingest", "params": {"path": "in.jsonl"}},
                    {"name": "external_tool", "params": params},
                    {"name": "export", "params": {"fields": ["q"]}},
                ],
            },
            base_dir=tmp_path,
        )
        return Pipeline(cfg).run(tmp_path / work_name)

    with pytest.raises(RuntimeError, match="without producing any artifacts"):
        _run_tool([sys.executable, str(noop)], None, "noop_strict")

    res_pass = _run_tool(
        [sys.executable, str(noop)], {"allow_passthrough": True}, "noop_passthrough"
    )
    assert load_snapshot(res_pass.root).rows() == [{"task_id": "t1", "q": "hello"}]

    contract = {
        "result_required": True,
        "required_files": ["delivery.json"],
        "schema": "delivery.v2",
    }
    with pytest.raises(RuntimeError, match="schema mismatch"):
        _run_tool([sys.executable, str(producer), "bad_schema"], contract, "bad_schema")
    with pytest.raises(RuntimeError, match="missing required output file"):
        _run_tool(
            [sys.executable, str(producer), "missing_file"], contract, "missing_file"
        )
    res_ok = _run_tool([sys.executable, str(producer), "valid"], contract, "valid")
    assert load_snapshot(res_ok.root).rows() == [{"task_id": "t1", "q": "hello"}]

    with pytest.raises(ValueError, match="allow_passthrough cannot be combined"):
        OutputContract(result_required=True, allow_passthrough=True)


def test_directory_ingest_and_declarative_harbor_export_enforce_explicit_selection(
    tmp_path,
):
    """directory ingest is fail-closed via include globs; Harbor export maps arbitrary roles."""
    task_dir = tmp_path / "cases" / "item-1"
    (task_dir / "assets").mkdir(parents=True)
    (task_dir / "private" / "assets").mkdir(parents=True)
    (task_dir / "query.txt").write_text("Build the target.")
    (task_dir / "assets/ref.png").write_bytes(b"PNG-BYTES")
    (task_dir / "private/assets/leak.bin").write_bytes(b"PRIVATE-LEAK")
    (task_dir / "solution.bin").write_bytes(b"REF-BYTES")
    (task_dir / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    (task_dir / "undeclared.txt").write_text("UNDECLARED\n")
    (task_dir / "meta.json").write_text(
        json.dumps({"case_id": "item-1", "split": "train", "internal_note": "drop"})
    )

    # 1) Missing include fails closed.
    with pytest.raises(ValueError, match="ingest.include is required"):
        Pipeline(
            DataPipelineConfig.from_dict(
                {
                    "steps": [
                        {
                            "name": "ingest",
                            "params": {"path": "cases", "format": "directory"},
                        },
                        {"name": "export"},
                    ]
                },
                base_dir=tmp_path,
            )
        ).run(tmp_path / "fail_no_include")

    # 2) Separate directory ingests select disjoint file sets and assemble Harbor declaratively.
    cfg = DataPipelineConfig.from_dict(
        {
            "steps": [
                {
                    "id": "prompt_pkg",
                    "name": "ingest",
                    "params": {
                        "path": "cases",
                        "format": "directory",
                        "include": ["assets/**"],
                        "id_field": "case_id",
                        "fields": ["split"],
                        "text_fields": {"prompt": "query.txt"},
                        "json_file": "meta.json",
                    },
                },
                {
                    "id": "sol_pkg",
                    "name": "ingest",
                    "params": {
                        "path": "cases",
                        "format": "directory",
                        "include": ["solution.bin"],
                    },
                },
                {
                    "id": "test_pkg",
                    "name": "ingest",
                    "params": {
                        "path": "cases",
                        "format": "directory",
                        "include": ["test.sh"],
                    },
                },
                {
                    "id": "pack",
                    "name": "export",
                    "inputs": {
                        "prompts": "prompt_pkg",
                        "sol": "sol_pkg",
                        "checks": "test_pkg",
                    },
                    "params": {
                        "format": "harbor",
                        "harbor": {
                            "instruction": {"role": "prompts", "field": "prompt"},
                            "environment": ["prompts"],
                            "solution": ["sol"],
                            "tests": ["checks"],
                            "metadata_files": {"info.json": ["prompts"]},
                        },
                    },
                },
            ]
        },
        base_dir=tmp_path,
    )
    res = Pipeline(cfg).run(tmp_path / "run_harbor")
    task_out = res.root / "item-1"
    assert (task_out / "instruction.md").read_text() == "Build the target."
    assert (task_out / "environment/assets/ref.png").read_bytes() == b"PNG-BYTES"
    assert not (task_out / "environment/private").exists()
    assert not (task_out / "environment/undeclared.txt").exists()
    assert not (task_out / "environment/solution.bin").exists()
    assert (task_out / "solution/solution.bin").read_bytes() == b"REF-BYTES"
    assert (task_out / "tests/test.sh").is_file()
    info = json.loads((task_out / "info.json").read_text())
    assert info["prompts"]["split"] == "train"
    assert "internal_note" not in info["prompts"]
    assert res.format == "harbor" and res.count == 1
    for extra in ("manifest.json", "report.json", "receipt.json"):
        assert not (res.root / extra).exists()


def _py_expand(*, task_id: str, data: dict, params: dict) -> list[dict]:
    return [
        {
            "task_id": f"{task_id}-{idx}",
            "data": {
                "group": data["group"],
                "seed": f"s{idx}",
                "passed": idx < 2,
                "score": float(idx),
            },
        }
        for idx in range(3)
    ]


def test_expand_and_group_by_validate_and_select_records(tmp_path):
    """1-to-N expand works on map and external_tool; group_by enforces group constraints."""
    (tmp_path / "seeds.jsonl").write_text('{"task_id":"case1","group":"g1"}\n')
    expand_tool = tmp_path / "expand_tool.py"
    expand_tool.write_text(
        """\
import json, os
from pathlib import Path

m = json.loads(Path(os.environ["AREAL_DATA_INPUT_MANIFEST"]).read_text())
rec = json.loads(Path(m["inputs"]["input"]["record_path"]).read_text())
out = Path(os.environ["AREAL_DATA_OUTPUT_DIR"]) / "result.json"
out.write_text(json.dumps({
    "schema": "expand.v1",
    "records": [
        {"task_id": f"{rec['task_id']}-a", "data": {"group": rec["data"]["group"], "seed": "sa", "passed": True, "score": 0.9}},
        {"task_id": f"{rec['task_id']}-b", "data": {"group": rec["data"]["group"], "seed": "sb", "passed": True, "score": 0.4}},
    ],
}))
"""
    )

    cfg_map = DataPipelineConfig.from_dict(
        {
            "steps": [
                {"id": "src", "name": "ingest", "params": {"path": "seeds.jsonl"}},
                {
                    "id": "fan",
                    "name": "map",
                    "params": {
                        "implementation": f"{__name__}:_py_expand",
                        "expand": True,
                    },
                },
                {
                    "id": "grp",
                    "name": "group_by",
                    "params": {
                        "by": "group",
                        "min_size": 3,
                        "distinct_fields": ["seed"],
                        "where_count": [{"field": "passed", "==": True, "min": 2}],
                        "select": "top_k",
                        "k": 2,
                        "sort_by": "score",
                        "descending": True,
                    },
                },
                {
                    "id": "out",
                    "name": "export",
                    "params": {"fields": ["seed", "score"]},
                },
            ]
        },
        base_dir=tmp_path,
    )
    res_map = Pipeline(cfg_map).run(tmp_path / "run_map_expand")
    assert load_snapshot(res_map.root).rows() == [
        {"task_id": "case1-2", "seed": "s2", "score": 2.0},
        {"task_id": "case1-1", "seed": "s1", "score": 1.0},
    ]

    cfg_ext = DataPipelineConfig.from_dict(
        {
            "steps": [
                {"id": "src", "name": "ingest", "params": {"path": "seeds.jsonl"}},
                {
                    "id": "fan",
                    "name": "external_tool",
                    "params": {
                        "cmd": [sys.executable, str(expand_tool)],
                        "expand": True,
                        "outputs": {"result_required": True, "schema": "expand.v1"},
                    },
                },
                {
                    "id": "grp",
                    "name": "group_by",
                    "params": {
                        "by": "group",
                        "min_size": 2,
                        "distinct_fields": ["seed"],
                        "where_count": [{"field": "passed", "==": True, "min": 2}],
                        "select": "all",
                    },
                },
                {
                    "id": "out",
                    "name": "export",
                    "params": {"fields": ["seed", "score"]},
                },
            ]
        },
        base_dir=tmp_path,
    )
    res_ext = Pipeline(cfg_ext).run(tmp_path / "run_ext_expand")
    assert [r["task_id"] for r in load_snapshot(res_ext.root).rows()] == [
        "case1-a",
        "case1-b",
    ]


def _make_mask(*, task_id: str, data: dict, params: dict) -> dict:
    mask = [0, 1, 1] if params["variant"] == "B" else [0, 0, 1]
    return {"input_ids": [10, 20, 30], "loss_mask": mask}


def test_multi_sink_hf_arrow_swe_sft_and_harbor_extra_dirs(tmp_path):
    """Multi-sink DAG writes isolated lineage per sink and native SWESFTDataset Arrow dirs."""
    from areal.dataset import get_custom_dataset

    (tmp_path / "traj.jsonl").write_text('{"task_id":"t1","text":"ok"}\n')
    cfg = DataPipelineConfig.from_dict(
        {
            "steps": [
                {"id": "src", "name": "ingest", "params": {"path": "traj.jsonl"}},
                {
                    "id": "pack_a",
                    "name": "map",
                    "inputs": {"data": "src"},
                    "params": {
                        "implementation": f"{__name__}:_make_mask",
                        "replace_data": True,
                        "params": {"variant": "A"},
                    },
                },
                {
                    "id": "pack_b",
                    "name": "map",
                    "inputs": {"data": "src"},
                    "params": {
                        "implementation": f"{__name__}:_make_mask",
                        "replace_data": True,
                        "params": {"variant": "B"},
                    },
                },
                {
                    "id": "export_a",
                    "name": "export",
                    "inputs": {"data": "pack_a"},
                    "params": {
                        "format": "hf_arrow",
                        "fields": ["input_ids", "loss_mask"],
                        "include_task_id": False,
                    },
                },
                {
                    "id": "export_b",
                    "name": "export",
                    "inputs": {"data": "pack_b"},
                    "params": {
                        "format": "hf_arrow",
                        "fields": ["input_ids", "loss_mask"],
                        "include_task_id": False,
                    },
                },
            ]
        },
        base_dir=tmp_path,
    )
    res = Pipeline(cfg).run(tmp_path / "run_sft")
    assert set(res.outputs) == {"export_a", "export_b"}
    assert [s["id"] for s in res.outputs["export_a"].lineage] == [
        "src",
        "pack_a",
        "export_a",
    ]
    assert [s["id"] for s in res.outputs["export_b"].lineage] == [
        "src",
        "pack_b",
        "export_b",
    ]
    for pub in res.outputs.values():
        assert (pub.root / ".areal_swe_sft.json").is_file()
        for extra in ("manifest.json", "report.json", "receipt.json"):
            assert not (pub.root / extra).exists()
    rows_a = get_custom_dataset(
        path=str(res.outputs["export_a"].root), type="sft"
    ).to_list()
    rows_b = get_custom_dataset(
        path=str(res.outputs["export_b"].root), type="sft"
    ).to_list()
    assert rows_a == [{"input_ids": [10, 20, 30], "loss_mask": [0, 0, 1]}]
    assert rows_b == [{"input_ids": [10, 20, 30], "loss_mask": [0, 1, 1]}]
