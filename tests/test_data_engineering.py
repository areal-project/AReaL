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


def test_ingest_table_glob_shards_and_harbor_trials_atif(tmp_path):
    """Sharded table globs and harbor_trials ATIF v1/v2 ingest preserve clean contracts."""
    shards = tmp_path / "shards"
    shards.mkdir()
    (shards / "part_02.jsonl").write_text('{"task_id":"b","val":2}\n')
    (shards / "part_01.jsonl").write_text('{"task_id":"a","val":1}\n')
    cfg_glob = DataPipelineConfig.from_dict(
        {
            "steps": [
                {
                    "id": "src",
                    "name": "ingest",
                    "params": {
                        "path": "shards/*.jsonl",
                        "source_path_field": "source_shard",
                    },
                },
                {"id": "out", "name": "export", "params": {"format": "jsonl"}},
            ]
        },
        base_dir=tmp_path,
    )
    res_glob = Pipeline(cfg_glob).run(tmp_path / "run_glob")
    assert load_snapshot(res_glob.root).rows() == [
        {"task_id": "a", "val": 1, "source_shard": "shards/part_01.jsonl"},
        {"task_id": "b", "val": 2, "source_shard": "shards/part_02.jsonl"},
    ]

    # Harbor Job directory with a job-level aggregate result.json plus 3 trials.
    job_dir = tmp_path / "harbor_job"
    job_dir.mkdir()
    (job_dir / "result.json").write_text(
        json.dumps({"job_name": "tb_run_1", "n_total_trials": 3, "stats": {}})
    )

    t_pass = job_dir / "task_a__pass"
    (t_pass / "agent").mkdir(parents=True)
    (t_pass / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "task_a__pass",
                "task_name": "task_a",
                "agent_info": {
                    "name": "areal-harness",
                    "version": "0.2.0",
                    "model_info": {"name": "frontier-model"},
                },
                "verifier_result": {"rewards": {"reward": 1.0}},
            }
        )
    )
    (t_pass / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v2.0",
                "session_id": "sess-pass",
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "steps": [
                    {"source": "user", "message": "Fix bug"},
                    {
                        "source": "agent",
                        "message": "Checking files",
                        "reasoning": {
                            "type": "encrypted_reasoning",
                            "encrypted_content": "cipher",
                        },
                        "tool_calls": [
                            {
                                "tool_call_id": "c1",
                                "function_name": "bash",
                                "arguments": {"cmd": "ls"},
                            }
                        ],
                        "observation": {
                            "results": [{"source_call_id": "c1", "content": "ok.py"}]
                        },
                    },
                    {"source": "agent", "message": "Done"},
                ],
                "final_metrics": {
                    "total_tokens": {"prompt": 120, "completion": 45, "cached": 20},
                    "cost_usd": 0.01,
                },
            }
        )
    )

    t_zero = job_dir / "task_a__zero"
    (t_zero / "agent").mkdir(parents=True)
    (t_zero / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "task_a__zero",
                "task_name": "task_a",
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
        )
    )
    (t_zero / "agent" / "trajectory.json").write_text(
        json.dumps(
            {
                "schema_version": "ATIF-v1.6",
                "session_id": "sess-zero",
                "steps": [
                    {"role": "user", "content": "Fix bug"},
                    {"role": "assistant", "content": "Wrong answer"},
                ],
            }
        )
    )

    t_timeout = job_dir / "task_b__timeout"
    (t_timeout / "agent").mkdir(parents=True)
    (t_timeout / "result.json").write_text(
        json.dumps(
            {
                "trial_name": "task_b__timeout",
                "task_name": "task_b",
                "exception_info": "AgentTimeoutError: exceeded 600s",
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
        )
    )
    (t_timeout / "agent" / "trajectory.atif.jsonl").write_text(
        json.dumps(
            {"type": "header", "schema_version": "ATIF-v2.0", "session_id": "s3"}
        )
        + "\n"
        + json.dumps({"source": "user", "message": "Solve task_b"})
        + "\n"
    )

    cfg_trials = DataPipelineConfig.from_dict(
        {
            "steps": [
                {
                    "id": "trials",
                    "name": "ingest",
                    "params": {
                        "path": "harbor_job",
                        "format": "harbor_trials",
                        "source_path_field": "trial_dir",
                    },
                },
                {"id": "out", "name": "export", "params": {"format": "jsonl"}},
            ]
        },
        base_dir=tmp_path,
    )
    res_trials = Pipeline(cfg_trials).run(tmp_path / "run_trials")
    rows = {r["task_id"]: r for r in load_snapshot(res_trials.root).rows()}
    assert set(rows) == {"task_a__pass", "task_a__zero", "task_b__timeout"}

    pass_row = rows["task_a__pass"]
    assert pass_row["source_task_id"] == "task_a"
    assert pass_row["reward"] == 1.0
    assert pass_row["passed"] is True
    assert pass_row["failure_class"] == "none"
    assert pass_row["agent_name"] == "areal-harness"
    assert pass_row["model"] == "frontier-model"
    assert pass_row["usage"] == {
        "prompt_tokens": 120,
        "completion_tokens": 45,
        "cached_tokens": 20,
        "cost_usd": 0.01,
    }
    assert "token_ids" not in pass_row
    assert [m["role"] for m in pass_row["messages"]] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert pass_row["messages"][2]["tool_call_id"] == "c1"
    assert "reasoning_content" not in pass_row["messages"][1]

    # Valid zero reward is distinct from execution failure/timeout.
    zero_row = rows["task_a__zero"]
    assert zero_row["reward"] == 0.0
    assert zero_row["passed"] is False
    assert zero_row["failure_class"] == "none"

    timeout_row = rows["task_b__timeout"]
    assert timeout_row["reward"] is None
    assert timeout_row["passed"] is False
    assert timeout_row["failure_class"] == "timeout"


def test_foreign_key_n_to_1_join_and_join_operator(tmp_path):
    """JoinConfig.on and JoinOperator support N-to-1 foreign-key joins and fail-closed conflicts."""
    (tmp_path / "tasks.jsonl").write_text(
        '{"task_id":"task_a","instruction":"Solve A","tag":"from_task"}\n'
        '{"task_id":"task_b","instruction":"Solve B","tag":"from_task"}\n'
    )
    (tmp_path / "trials.jsonl").write_text(
        '{"task_id":"tr_1","source_task_id":"task_a","reward":1.0,"tag":"from_trial"}\n'
        '{"task_id":"tr_2","source_task_id":"task_a","reward":0.0,"tag":"from_trial"}\n'
        '{"task_id":"tr_3","source_task_id":"task_missing","reward":1.0,"tag":"from_trial"}\n'
    )

    def _run_join(strategy: str, *, on_conflict: str = "anchor", prefixes=None):
        cfg = DataPipelineConfig.from_dict(
            {
                "steps": [
                    {
                        "id": "tasks",
                        "name": "ingest",
                        "params": {"path": "tasks.jsonl"},
                    },
                    {
                        "id": "trials",
                        "name": "ingest",
                        "params": {"path": "trials.jsonl"},
                    },
                    {
                        "id": "joined",
                        "name": "join",
                        "inputs": {"trials": "trials", "tasks": "tasks"},
                        "params": {
                            "join": {
                                "strategy": strategy,
                                "anchor": "trials",
                                "on": {"trials": "source_task_id", "tasks": "task_id"},
                            },
                            "fields": {
                                "trials": ["source_task_id", "reward", "tag"],
                                "tasks": ["instruction", "tag"],
                            },
                            "prefixes": prefixes,
                            "on_conflict": on_conflict,
                        },
                    },
                    {"id": "out", "name": "export", "params": {"format": "jsonl"}},
                ]
            },
            base_dir=tmp_path,
        )
        return Pipeline(cfg).run(
            tmp_path / f"run_join_{strategy}_{on_conflict}_{bool(prefixes)}"
        )

    res_inner = _run_join("inner")
    inner_rows = load_snapshot(res_inner.root).rows()
    assert [r["task_id"] for r in inner_rows] == ["tr_1", "tr_2"]
    assert inner_rows[0]["instruction"] == "Solve A"
    assert inner_rows[0]["tag"] == "from_trial"

    res_left = _run_join("left", on_conflict="error", prefixes={"tasks": "task_"})
    left_rows = {r["task_id"]: r for r in load_snapshot(res_left.root).rows()}
    assert set(left_rows) == {"tr_1", "tr_2", "tr_3"}
    assert left_rows["tr_1"]["task_tag"] == "from_task"
    assert left_rows["tr_1"]["tag"] == "from_trial"
    assert "task_instruction" not in left_rows["tr_3"]

    with pytest.raises(ValueError, match="Field collision"):
        _run_join("inner", on_conflict="error")

    with pytest.raises(ValueError, match="Missing gated join key"):
        _run_join("gate")

    # Many-to-many lookup keys fail closed.
    (tmp_path / "dup_tasks.jsonl").write_text(
        '{"task_id":"d1","ref":"task_a","instruction":"A1"}\n'
        '{"task_id":"d2","ref":"task_a","instruction":"A2"}\n'
    )
    cfg_m2m = DataPipelineConfig.from_dict(
        {
            "steps": [
                {
                    "id": "tasks",
                    "name": "ingest",
                    "params": {"path": "dup_tasks.jsonl"},
                },
                {"id": "trials", "name": "ingest", "params": {"path": "trials.jsonl"}},
                {
                    "id": "joined",
                    "name": "join",
                    "inputs": {"trials": "trials", "tasks": "tasks"},
                    "params": {
                        "join": {
                            "strategy": "inner",
                            "anchor": "trials",
                            "on": {"trials": "source_task_id", "tasks": "ref"},
                        }
                    },
                },
                {"id": "out", "name": "export", "params": {"format": "jsonl"}},
            ]
        },
        base_dir=tmp_path,
    )
    with pytest.raises(ValueError, match="many-to-many"):
        Pipeline(cfg_m2m).run(tmp_path / "run_m2m")


class _TinySFTChatTokenizer:
    """Deterministic offline tokenizer covering both native generation-tag and ChatML fallback paths."""

    def __init__(self, *, native_generation: bool, name_or_path: str):
        self.name_or_path = name_or_path
        self.vocab_size = 128
        self.special_tokens_map = {"eos_token": "<|im_end|>"}
        self.init_kwargs = {"native_generation": native_generation}
        self._native = native_generation
        self.chat_template = (
            "<|im_start|>{% generation %}{% endgeneration %}<|im_end|>"
            if native_generation
            else "last_query_index <|im_start|> <|im_end|>"
        )

    def get_vocab(self) -> dict[str, int]:
        return {chr(i): i for i in range(32, 127)}

    def _render(
        self, messages: list[dict], *, add_generation_prompt: bool = False
    ) -> tuple[str, list[int]]:
        parts: list[str] = []
        mask: list[int] = []
        last_idx = len(messages) - 1
        for idx, msg in enumerate(messages):
            role = msg["role"]
            content = msg.get("content") or ""
            if role == "assistant":
                header = "<|im_start|>assistant\n"
                prefix = (
                    "<think>\n\n</think>\n\n"
                    if (not self._native and idx == last_idx)
                    else ""
                )
                body = f"{prefix}{content}<|im_end|>\n"
                parts.append(header + body)
                mask.extend([0] * len(header) + [1] * len(body))
            else:
                chunk = f"<|im_start|>{role}\n{content}<|im_end|>\n"
                parts.append(chunk)
                mask.extend([0] * len(chunk))
        if add_generation_prompt:
            prompt_hdr = "<|im_start|>assistant\n"
            parts.append(prompt_hdr)
            mask.extend([0] * len(prompt_hdr))
        return "".join(parts), mask

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
        return_assistant_tokens_mask: bool = False,
        **kwargs,
    ):
        text, mask = self._render(messages, add_generation_prompt=add_generation_prompt)
        if not tokenize:
            return text
        assert return_dict and return_assistant_tokens_mask
        return {"input_ids": [ord(ch) for ch in text], "assistant_masks": mask}

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> dict:
        assert add_special_tokens is False and return_offsets_mapping is True
        return {
            "input_ids": [ord(ch) for ch in text],
            "offset_mapping": [(idx, idx + 1) for idx in range(len(text))],
        }


def test_pack_sft_compaction_thinking_mask_and_hf_arrow_export(tmp_path, monkeypatch):
    """pack_sft splits compactions, strips encrypted/plain thinking, builds A/B masks, and caches."""
    from transformers import AutoTokenizer

    from areal.dataset import get_custom_dataset
    from areal.v2.data_engineering.operators import pack_sft as pack_sft_mod

    tok_native = f"mock/native-{tmp_path.name}"
    tok_fallback = f"mock/fallback-{tmp_path.name}"
    tokenizers = {
        tok_native: _TinySFTChatTokenizer(
            native_generation=True, name_or_path=tok_native
        ),
        tok_fallback: _TinySFTChatTokenizer(
            native_generation=False, name_or_path=tok_fallback
        ),
    }
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda path, **kwargs: tokenizers[path]),
    )
    pack_sft_mod._TOKENIZER_CACHE.clear()

    # Record 1: 3 assistant turns split across a compaction marker (turns 0,1 in seg0; turn 2 in seg1).
    # Record 2: overlength record dropped by max_length.
    rows_in = [
        {
            "task_id": "traj_1",
            "supervised_turns": {"A": [0, 2], "B": [0, 1, 2]},
            "steps": [
                {"source": "user", "message": "Q1"},
                {
                    "source": "agent",
                    "message": "<think>secret_thought</think>Ans0",
                    "reasoning": {
                        "type": "encrypted_reasoning",
                        "encrypted_content": "ENCRYPTED_BLOB",
                    },
                },
                {"source": "user", "message": "Followup"},
                {"source": "agent", "message": "Ans1"},
                {"type": "compaction", "summary": "Compacted summary"},
                {"source": "agent", "message": "Ans2"},
            ],
        },
        {
            "task_id": "traj_long",
            "supervised_turns": {"A": [0], "B": [0]},
            "steps": [
                {"source": "user", "message": "X" * 300},
                {"source": "agent", "message": "Y" * 300},
            ],
        },
    ]
    (tmp_path / "trajs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows_in) + "\n"
    )

    def _build_cfg(tok_id: str) -> DataPipelineConfig:
        return DataPipelineConfig.from_dict(
            {
                "store": {"root": "shared_store"},
                "steps": [
                    {"id": "src", "name": "ingest", "params": {"path": "trajs.jsonl"}},
                    {
                        "id": "pack_a",
                        "name": "pack_sft",
                        "inputs": {"data": "src"},
                        "params": {
                            "tokenizer_path": tok_id,
                            "steps_field": "steps",
                            "supervised_turns_field": "supervised_turns.A",
                            "strip_thinking": True,
                            "split_compaction": True,
                            "max_length": 256,
                        },
                    },
                    {
                        "id": "pack_b",
                        "name": "pack_sft",
                        "inputs": {"data": "src"},
                        "params": {
                            "tokenizer_path": tok_id,
                            "steps_field": "steps",
                            "supervised_turns_field": "supervised_turns.B",
                            "strip_thinking": True,
                            "split_compaction": True,
                            "max_length": 256,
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
                ],
            },
            base_dir=tmp_path,
        )

    res_native = Pipeline(_build_cfg(tok_native)).run(tmp_path / "run_native")
    ds_a = get_custom_dataset(
        path=str(res_native.outputs["export_a"].root), type="sft"
    ).to_list()
    ds_b = get_custom_dataset(
        path=str(res_native.outputs["export_b"].root), type="sft"
    ).to_list()
    # traj_1 splits into 2 compaction segments; traj_long is excluded by max_length.
    assert len(ds_a) == 2 and len(ds_b) == 2
    assert [row["input_ids"] for row in ds_a] == [row["input_ids"] for row in ds_b]
    # Segment 0: Track A supervises turn 0 only; Track B supervises turns 0 and 1.
    assert sum(ds_a[0]["loss_mask"]) < sum(ds_b[0]["loss_mask"])
    # Segment 1: Both tracks supervise turn 2 identically.
    assert ds_a[1]["loss_mask"] == ds_b[1]["loss_mask"]
    rendered_seg0 = "".join(chr(tok) for tok in ds_a[0]["input_ids"])
    assert "secret_thought" not in rendered_seg0
    assert "ENCRYPTED_BLOB" not in rendered_seg0
    assert "Ans0" in rendered_seg0 and "Ans1" in rendered_seg0

    # Re-running with shared store hits RequestCache.
    res_cached = Pipeline(_build_cfg(tok_native)).run(tmp_path / "run_native_cached")
    pack_a_stat = next(s for s in res_cached.stats if s["id"] == "pack_a")
    assert pack_a_stat["cache_hits"] == 3

    # Fallback ChatML path (no {% generation %} tags, non-monotonic empty <think> prefix).
    res_fallback = Pipeline(_build_cfg(tok_fallback)).run(tmp_path / "run_fallback")
    fb_a = get_custom_dataset(
        path=str(res_fallback.outputs["export_a"].root), type="sft"
    ).to_list()
    fb_b = get_custom_dataset(
        path=str(res_fallback.outputs["export_b"].root), type="sft"
    ).to_list()
    assert len(fb_a) == 2 and len(fb_b) == 2
    assert [row["input_ids"] for row in fb_a] == [row["input_ids"] for row in fb_b]
    assert sum(fb_a[0]["loss_mask"]) < sum(fb_b[0]["loss_mask"])
    # Empty boilerplate "<think>\n\n</think>\n\n" injected by unpatched ChatML is excluded from loss_mask.
    fb_seg1_text = "".join(chr(tok) for tok in fb_a[1]["input_ids"])
    supervised_seg1 = "".join(
        chr(tok)
        for tok, m in zip(fb_a[1]["input_ids"], fb_a[1]["loss_mask"], strict=True)
        if m
    )
    assert "<think>\n\n</think>\n\n" in fb_seg1_text
    assert "<think>" not in supervised_seg1
    assert supervised_seg1 == "Ans2<|im_end|>\n"
