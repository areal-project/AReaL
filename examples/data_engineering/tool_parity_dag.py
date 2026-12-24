# SPDX-License-Identifier: Apache-2.0
"""Verify tool-agnostic parity and multi-input DAG execution with BlobStore assets."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from areal.dataset import get_custom_dataset
from areal.v2.data_engineering import (
    DataPipelineConfig,
    Pipeline,
    load_snapshot,
)


def py_rewrite(*, task_id: str, data: dict, params: dict) -> dict:
    return {"question": data["question"].strip() + " (normalized)"}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        # 1) Tool-agnostic parity check: Python map vs external CLI subprocess.
        (root / "qa.jsonl").write_text(
            '{"task_id":"q1","question":"2 + 2 = ?","answer":"4"}\n'
            '{"task_id":"q2","question":"3 * 5 = ?","answer":"15"}\n'
        )
        cli_norm = root / "cli_norm.py"
        cli_norm.write_text(
            """\
import json, os
from pathlib import Path

manifest = json.loads(Path(os.environ["AREAL_DATA_INPUT_MANIFEST"]).read_text())
rec = json.loads(Path(manifest["inputs"]["input"]["record_path"]).read_text())
q = rec["data"]["question"].strip() + " (normalized)"
(Path(os.environ["AREAL_DATA_OUTPUT_DIR"]) / "result.json").write_text(
    json.dumps({"data": {"question": q}})
)
"""
        )
        res_py = Pipeline(
            DataPipelineConfig.from_dict(
                {
                    "steps": [
                        {"name": "ingest", "params": {"path": "qa.jsonl"}},
                        {
                            "name": "map",
                            "params": {
                                "implementation": "examples.data_engineering.tool_parity_dag:py_rewrite",
                                "input_fields": ["question"],
                            },
                        },
                        {
                            "name": "export",
                            "params": {"fields": ["question", "answer"]},
                        },
                    ]
                },
                base_dir=root,
            )
        ).run(root / "parity_py")

        res_cli = Pipeline(
            DataPipelineConfig.from_dict(
                {
                    "steps": [
                        {"name": "ingest", "params": {"path": "qa.jsonl"}},
                        {
                            "name": "external_tool",
                            "params": {
                                "cmd": [sys.executable, str(cli_norm)],
                                "input_fields": ["question"],
                            },
                        },
                        {
                            "name": "export",
                            "params": {"fields": ["question", "answer"]},
                        },
                    ]
                },
                base_dir=root,
            )
        ).run(root / "parity_cli")

        assert load_snapshot(res_py.root).rows() == load_snapshot(res_cli.root).rows()

        # 2) Generic multi-input fan-out/fan-in DAG with BlobStore assets -> Harbor Task.
        for tid, prompt, payload in [
            ("task-a", "Solve task A.", b"BINARY-PAYLOAD-A"),
            ("task-b", "Solve task B.", b"BINARY-PAYLOAD-B"),
        ]:
            tdir = root / "tasks_in" / tid
            (tdir / "assets").mkdir(parents=True)
            (tdir / "instruction.md").write_text(prompt)
            (tdir / "assets/input.bin").write_bytes(payload)

        stage_bin = root / "generic_stage.py"
        stage_bin.write_text(
            """\
import json, os, sys
from pathlib import Path

stage = sys.argv[1]
m = json.loads(Path(os.environ["AREAL_DATA_INPUT_MANIFEST"]).read_text())
out = Path(os.environ["AREAL_DATA_OUTPUT_DIR"])
files = out / "files"
files.mkdir(parents=True, exist_ok=True)
tid = m["task_id"]

if stage == "branch_a":
    src = Path(m["inputs"]["source"]["files_dir"]) / "assets/input.bin"
    (files / "reference.bin").write_bytes(b"REF:" + src.read_bytes())
elif stage == "branch_b":
    (files / "attempt.bin").write_bytes(b"ATTEMPT:" + tid.encode())
elif stage == "verifier":
    assert (Path(m["inputs"]["ref"]["files_dir"]) / "reference.bin").is_file()
    (files / "test.sh").write_text("#!/bin/sh\\necho 1 > /logs/verifier/reward.txt\\n")
elif stage == "eval_merge":
    assert len(m["inputs"]["candidates"]) == 1
    metric = 0.25 if tid == "task-a" else 0.95
    (out / "result.json").write_text(json.dumps({"data": {"metric": metric}}))
"""
        )

        dag_cfg = DataPipelineConfig.from_dict(
            {
                "executor": {"max_workers": 2},
                "steps": [
                    {
                        "id": "queries",
                        "name": "ingest",
                        "params": {
                            "path": "tasks_in",
                            "format": "directory",
                            "include": ["assets/**"],
                            "text_fields": {"instruction": "instruction.md"},
                        },
                    },
                    {
                        "id": "branch_a",
                        "name": "external_tool",
                        "inputs": {"source": "queries"},
                        "params": {"cmd": [sys.executable, str(stage_bin), "branch_a"]},
                    },
                    {
                        "id": "branch_b",
                        "name": "external_tool",
                        "inputs": {"source": "queries"},
                        "params": {"cmd": [sys.executable, str(stage_bin), "branch_b"]},
                    },
                    {
                        "id": "verifier",
                        "name": "external_tool",
                        "inputs": {"source": "queries", "ref": "branch_a"},
                        "params": {"cmd": [sys.executable, str(stage_bin), "verifier"]},
                    },
                    {
                        "id": "eval_merge",
                        "name": "external_tool",
                        "inputs": {"verifier": "verifier", "candidates": ["branch_b"]},
                        "params": {
                            "cmd": [sys.executable, str(stage_bin), "eval_merge"]
                        },
                    },
                    {
                        "id": "filtered",
                        "name": "filter_select",
                        "inputs": {"data": "eval_merge"},
                        "params": {"where": {"metric": {"<": 0.5}}},
                    },
                    {
                        "id": "pack",
                        "name": "export",
                        "inputs": {
                            "queries": "queries",
                            "ref_solution": "branch_a",
                            "verifier": "verifier",
                            "metrics": "filtered",
                        },
                        "params": {
                            "format": "harbor",
                            "join": {"strategy": "gate", "anchor": "metrics"},
                            "harbor": {
                                "instruction": {
                                    "role": "queries",
                                    "field": "instruction",
                                },
                                "environment": ["queries"],
                                "solution": ["ref_solution"],
                                "tests": ["verifier"],
                                "metadata_files": {"review.json": ["metrics"]},
                            },
                        },
                    },
                ],
            },
            base_dir=root,
        )

        dag_res = Pipeline(dag_cfg).run(root / "dag_work")
        dag_res_cached = Pipeline(dag_cfg).run(root / "dag_work")
        assert dag_res.count == dag_res_cached.count == 1
        assert dag_res.summary_path.is_file()
        for extra in ("manifest.json", "report.json", "receipt.json"):
            assert not (dag_res.root / extra).exists()
        rows = get_custom_dataset(path=str(dag_res.root), type="rl").to_list()
        assert [r["task_id"] for r in rows] == ["task-a"]

        sys.stdout.write(
            json.dumps(
                {
                    "parity_ok": True,
                    "dag_dataset_path": str(dag_res.root),
                    "summary_path": str(dag_res.summary_path),
                    "selected_tasks": [r["task_id"] for r in rows],
                    "cache_hits_on_rerun": next(
                        s["cache_hits"]
                        for s in dag_res_cached.stats
                        if s["id"] == "branch_a"
                    ),
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
