# SPDX-License-Identifier: Apache-2.0
"""Simulate a worker interruption, then verify cache reuse and Harbor delivery."""

import json
import sys
import tempfile
from pathlib import Path

from areal.dataset import get_custom_dataset
from areal.v2.data_engineering import DataPipelineConfig, Pipeline


def rewrite(*, task_id: str, data: dict, params: dict) -> dict:
    assert set(data) == {"instruction"}
    marker = Path(params["marker"])
    if task_id == "second" and not marker.exists():
        marker.touch()
        raise InterruptedError("simulated interruption")
    return {"instruction": data["instruction"] + "\nUse a single line.\n"}


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for task_id in ("first", "second"):
            task = root / "tasks" / task_id
            (task / "environment").mkdir(parents=True)
            (task / "tests").mkdir()
            (task / "instruction.md").write_text(f"Write {task_id} to /app/answer.")
            (task / "task.toml").write_text('schema_version = "1.4"\n[environment]\n')
            (task / "environment/Dockerfile").write_text(
                "FROM ubuntu:24.04\nWORKDIR /app\n"
            )
            (task / "tests/test.sh").write_text(
                "#!/bin/sh\n"
                f'if grep -qx "{task_id}" /app/answer; then score=1; else score=0; fi\n'
                'echo "$score" > /logs/verifier/reward.txt\n'
            )
        config = DataPipelineConfig.from_dict(
            {
                "executor": {"batch_size": 1},
                "steps": [
                    {"name": "ingest", "params": {"path": "tasks"}},
                    {
                        "name": "dedup_exclude",
                        "params": {"dedup_fields": ["instruction"]},
                    },
                    {
                        "name": "map",
                        "params": {
                            "implementation": "examples.data_engineering.harbor_resume:rewrite",
                            "input_fields": ["instruction"],
                            "params": {"marker": str(root / "interrupted")},
                        },
                    },
                    {"name": "export", "params": {"format": "harbor"}},
                ],
            },
            base_dir=root,
        )
        work = root / "job"
        try:
            Pipeline(config).run(work)
        except InterruptedError:
            assert not (work / "dataset").exists()
        else:
            raise AssertionError("The simulated failure was not observed")
        result = Pipeline(config).run(work)
        assert result.stats[2]["cache_hits"] == 1
        assert result.format == "harbor" and result.count == 2
        assert result.summary_path.is_file()
        for extra in ("manifest.json", "report.json", "receipt.json"):
            assert not (result.root / extra).exists()
        rows = get_custom_dataset(path=str(result.root), type="rl").to_list()
        assert [r["task_id"] for r in rows] == ["first", "second"]
        for row in rows:
            path = Path(row["task_path"])
            assert (path / "tests/test.sh").read_bytes() == (
                root / "tasks" / path.name / "tests/test.sh"
            ).read_bytes()
            assert "single line" in (path / "instruction.md").read_text()
        sys.stdout.write(
            json.dumps(
                {
                    "dataset_path": str(result.root),
                    "summary_path": str(result.summary_path),
                    "cache_hits": result.stats[2]["cache_hits"],
                    "tasks": len(rows),
                }
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
