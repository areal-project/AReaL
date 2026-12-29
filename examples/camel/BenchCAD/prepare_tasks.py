#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate generic Harbor (schema 1.3) tasks for BenchCAD 2.1 RL training.

Each generated task directory (``<out>/<tN-caseMMM>/``) uses Harbor's separate
offline verifier contract so ground truth and the locked BenchCAD 2.1 scorer
stay isolated from the agent container:

- ``task.toml``: Harbor 1.3 spec with separate ``no-network`` verifier and
  artifact handoff (``/work/answer.py`` and ``/work/_oracle``).
- ``instruction.md``: BenchCAD 2.1 prompt using ``/work`` paths.
- ``environment/.benchcad_case``: Tiny case selector consumed by
  ``docker/stage_case.sh``.
- ``tests/test.sh``: Verifier entrypoint invoking ``/opt/benchcad/verify_harbor.py``.
- ``solution/solve.sh`` + ``solution/_oracle/``: Faithful oracle solution for
  ``harbor run --agent oracle`` end-to-end verification.

Expected ``--staged-dir`` layout (one subdirectory per case, e.g. ``task1_case001``):
- ``Target.md``: Prompt text for the case.
- ``oracle/case.json``: Case metadata (``kind``, ``env``, ``id``).
- ``oracle/gt/``: Ground-truth geometry or ECAD graph for oracle generation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

TASK_MAP = {
    "task1": "t1",
    "task2": "t2",
    "task3": "t3",
    "task4": "t4",
    "task5": "t5",
    "task6": "t6",
}


def build_oracle(
    oracle_dir: Path, sol_dir: Path, upstream_dir: Path | None = None
) -> str:
    """Create ``solution/_oracle/*`` and return the oracle ``answer.py`` source."""
    if upstream_dir is not None and str(upstream_dir) not in sys.path:
        sys.path.insert(0, str(upstream_dir))

    gt_step = oracle_dir / "gt" / "gt.step"
    gt_graph = oracle_dir / "gt" / "gt_graph.json"
    ref = sol_dir / "_oracle"
    ref.mkdir(parents=True, exist_ok=True)

    if gt_graph.exists():
        rec = json.loads(gt_graph.read_text(encoding="utf-8"))
        if upstream_dir is not None:
            from envs.verifiers.ecad import position_mode, position_reference

            if position_mode(oracle_dir):
                rec = position_reference(oracle_dir)
        (ref / "ref.json").write_text(json.dumps(rec) + "\n", encoding="utf-8")
        return "import json\nresult = json.loads(open('_oracle/ref.json').read())\n"

    instances_json = oracle_dir / "gt" / "instances.json"
    if instances_json.exists():
        inst = json.loads(instances_json.read_text(encoding="utf-8"))["instances"]
        lines = ["import tools"]
        for pid in sorted({r["part_id"] for r in inst}):
            posed = oracle_dir / "gt" / "parts" / f"{pid}.step"
            input_step = oracle_dir / "input" / "step_files" / f"{pid}.step"
            if not posed.exists() and input_step.exists():
                lines.append(f"tools.use_part({pid!r})")
            else:
                shutil.copy2(posed, ref / f"{pid}.step")
                lines.append(f"tools.export_part('_oracle/{pid}.step', {pid!r})")
        recs = [
            {
                "part_id": r["part_id"],
                "instance_id": r["instance_id"],
                "transform": r["T"],
            }
            for r in inst
        ]
        lines.append(f"tools.submit_assembly({json.dumps(recs)})")
        return "\n".join(lines) + "\n"

    shutil.copy2(gt_step, ref / "ref.step")
    return (
        "import cadquery as cq\nresult = cq.importers.importStep('_oracle/ref.step')\n"
    )


def render_task_toml(
    *,
    case_name: str,
    task_short: str,
    kind: str,
    agent_image: str,
    verifier_image: str,
    agent_timeout_sec: float,
    verifier_timeout_sec: float,
    verifier_memory_mb: int,
) -> str:
    """Render a Harbor schema 1.3 ``task.toml`` for one BenchCAD 2.1 case."""
    return f"""# BenchCAD 2.1 Harbor Task ({case_name})
schema_version = "1.3"
artifacts = ["/work/answer.py", "/work/_oracle"]

[task]
name = "benchcad-2.1/{case_name}"
description = "BenchCAD 2.1 case {case_name} ({kind}) for Harbor RL training."
keywords = ["cad", "cadquery", "benchcad", "benchcad-2.1"]

[metadata]
category = "cad"
tags = ["benchcad-2.1", "{task_short}", "{kind}", "continuous-score"]
grading = "checks"

[agent]
timeout_sec = {agent_timeout_sec:.1f}

[environment]
docker_image = "{agent_image}"
os = "linux"
cpus = 2
memory_mb = 8192
storage_mb = 20480
gpus = 0
workdir = "/work"
network_mode = "public"

[environment.env]
BENCHCAD_CASE = "{case_name}"

[verifier]
timeout_sec = {verifier_timeout_sec:.1f}
network_mode = "no-network"
environment_mode = "separate"

[verifier.env]
BENCHCAD_CASE = "{case_name}"

[verifier.environment]
docker_image = "{verifier_image}"
os = "linux"
cpus = 2
memory_mb = {verifier_memory_mb}
storage_mb = 20480
gpus = 0
workdir = "/work"
network_mode = "no-network"

[verifier.environment.env]
BENCHCAD_CASE = "{case_name}"
"""


def generate_tasks(
    *,
    staged_dir: Path,
    out_dir: Path,
    agent_image: str,
    verifier_image: str,
    upstream_dir: Path | None = None,
    cases: set[str] | None = None,
    agent_timeout_sec: float = 3600.0,
    verifier_timeout_sec: float = 3600.0,
) -> list[dict]:
    """Generate Harbor task directories for all matching cases in *staged_dir*."""
    vmem: dict[str, int] = {"default": 8192}
    if upstream_dir is not None:
        vmem_path = upstream_dir / "own_agent" / "verifier_memory.json"
        if vmem_path.is_file():
            vmem = json.loads(vmem_path.read_text(encoding="utf-8"))

    out_root = out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    built: list[dict] = []
    for cdir in sorted(staged_dir.iterdir()):
        if not cdir.is_dir() or "_" not in cdir.name:
            continue
        task_part, case_part = cdir.name.split("_", 1)
        if task_part not in TASK_MAP:
            continue
        task_short = TASK_MAP[task_part]
        case_name = f"{task_short}-{case_part}"
        if cases and case_name not in cases:
            continue

        oracle_dir = cdir / "oracle"
        cj = json.loads((oracle_dir / "case.json").read_text(encoding="utf-8"))
        kind = str(cj.get("kind") or "part")

        tdir = out_root / case_name
        if tdir.exists():
            shutil.rmtree(tdir)
        (tdir / "environment").mkdir(parents=True)
        (tdir / "tests").mkdir(parents=True)
        (tdir / "solution").mkdir(parents=True)

        mem_mb = max(8192, int(vmem.get(case_name, vmem.get("default", 8192))))
        (tdir / "task.toml").write_text(
            render_task_toml(
                case_name=case_name,
                task_short=task_short,
                kind=kind,
                agent_image=agent_image,
                verifier_image=verifier_image,
                agent_timeout_sec=agent_timeout_sec,
                verifier_timeout_sec=verifier_timeout_sec,
                verifier_memory_mb=mem_mb,
            ),
            encoding="utf-8",
        )

        prompt_path = cdir / "Target.md"
        if not prompt_path.is_file():
            prompt_path = cdir / "instruction.md"
        (tdir / "instruction.md").write_text(
            prompt_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

        (tdir / "environment" / ".benchcad_case").write_text(
            case_name + "\n", encoding="utf-8"
        )

        test_sh = tdir / "tests" / "test.sh"
        test_sh.write_text(
            "#!/bin/bash\n"
            "set -euo pipefail\n"
            f"exec /opt/scorer/bin/python /opt/benchcad/verify_harbor.py {case_name!r} /work\n",
            encoding="utf-8",
        )
        test_sh.chmod(0o755)

        oracle_py = build_oracle(oracle_dir, tdir / "solution", upstream_dir)
        (tdir / "solution" / "answer.py").write_text(oracle_py, encoding="utf-8")
        solve_sh = tdir / "solution" / "solve.sh"
        solve_sh.write_text(
            "#!/bin/bash\n"
            "set -euo pipefail\n"
            "/usr/local/bin/benchcad-stage-case\n"
            "rm -rf /work/_oracle\n"
            "cp -a /solution/_oracle /work/_oracle\n"
            "cp /solution/answer.py /work/answer.py\n",
            encoding="utf-8",
        )
        solve_sh.chmod(0o755)

        built.append(
            {
                "name": case_name,
                "task": task_short,
                "kind": kind,
                "verifier_memory_mb": mem_mb,
            }
        )

    (out_root / "manifest.json").write_text(
        json.dumps(
            {
                "dataset": "benchcad-2.1-harbor",
                "count": len(built),
                "agent_image": agent_image,
                "verifier_image": verifier_image,
                "tasks": built,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return built


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--staged-dir",
        type=Path,
        required=True,
        help="Directory of staged BenchCAD 2.1 cases (taskN_caseMMM subdirectories).",
    )
    parser.add_argument(
        "--upstream-dir",
        type=Path,
        default=None,
        help="Optional BenchCAD-org/benchcad-2-main checkout for verifier_memory.json and ECAD helpers.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for generated Harbor tasks.",
    )
    parser.add_argument(
        "--agent-image",
        required=True,
        help="Prebuilt BenchCAD Harbor agent Docker image reference.",
    )
    parser.add_argument(
        "--verifier-image",
        required=True,
        help="Prebuilt BenchCAD Harbor separate-verifier Docker image reference.",
    )
    parser.add_argument(
        "--cases",
        default="",
        help="Optional comma-separated subset (e.g. t1-case001,t3-case009).",
    )
    parser.add_argument("--agent-timeout-sec", type=float, default=3600.0)
    parser.add_argument("--verifier-timeout-sec", type=float, default=3600.0)
    args = parser.parse_args()

    wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
    built = generate_tasks(
        staged_dir=args.staged_dir,
        out_dir=args.out,
        agent_image=args.agent_image,
        verifier_image=args.verifier_image,
        upstream_dir=args.upstream_dir,
        cases=wanted or None,
        agent_timeout_sec=args.agent_timeout_sec,
        verifier_timeout_sec=args.verifier_timeout_sec,
    )
    print(f"Generated {len(built)} Harbor tasks in {args.out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
