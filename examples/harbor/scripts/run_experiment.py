# SPDX-License-Identifier: Apache-2.0
"""Run the native Harbor one-GPU checks or the fixed 25-update TB1 experiment."""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from examples.harbor.scripts import compare_tbench_alignment as audit

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
TB1 = "tbench1_grpo_qwen35_4b_1gpu.yaml"


def _fixture(root: Path, name: str, instruction: str, check: str) -> Path:
    """Create a small, standalone Harbor task with a binary workspace verdict."""
    task = root / name
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "task.toml").write_text(
        'schema_version = "1.4"\n[agent]\ntimeout_sec = 180.0\n'
        "[verifier]\ntimeout_sec = 60.0\n[environment]\nbuild_timeout_sec = 300.0\n"
    )
    (task / "instruction.md").write_text(instruction + "\n")
    (task / "environment/Dockerfile").write_text(
        "FROM ubuntu:24.04\nWORKDIR /app\n"
        "RUN apt-get update && apt-get install -y --no-install-recommends tmux asciinema\n"
    )
    script = task / "tests/test.sh"
    script.write_text(
        "#!/bin/bash\nset -eu\nmkdir -p /logs/verifier\n"
        f"if {check}; then grade=1; else grade=0; fi\n"
        'echo "$grade" > /logs/verifier/reward.txt\n'
    )
    script.chmod(0o755)
    return task


def prepare(
    mode: str, root: Path, data: Path | None
) -> tuple[list[str], dict[str, str]]:
    """Use new directories per run. Never reuse trial data across policies."""
    baseline = mode == "baseline"
    args = ["--config", str(CONFIGS / ("harbor_1gpu.yaml" if baseline else TB1))]
    env = {"AREAL_FILEROOT": str(root)}
    if mode == "curve":
        if data is None or not (data / "inventory.json").is_file():
            raise ValueError("Pass --data pointing at the output of prepare_tb1.sh")
        from examples.harbor.tasks import freeze_inventory, load_tasks

        train, valid = data / "split/train", data / "split/eval"
        freeze_inventory(
            load_tasks(str(train)), load_tasks(str(valid)), data / "inventory.json"
        )
        shutil.copyfile(data / "inventory.json", root / "inventory.json")
    else:
        valid = _fixture(
            root,
            "smoke-marker",
            "Write the word ready to /app/marker.",
            'test "$(cat /app/marker 2>/dev/null)" = ready',
        )
        # Each draw is independent of model correctness, solely to exercise GRPO.
        # Missing answers still fail. The matched control always grades zero.
        train = (
            valid
            if baseline
            else _fixture(
                root,
                "smoke-draw",
                "Choose either 0 or 1. Write only your chosen digit to /app/guess.",
                'test "$(cat /app/guess 2>/dev/null)" = "$((RANDOM % 2))"'
                if mode == "smoke"
                else "false",
            )
        )
        args += [
            "total_train_steps=1",
            "train_dataset.batch_size=1",
            "train_dataset.shuffle=false",
            "saver.freq_steps=1",
        ]
        if not baseline:
            (root / "eval_ids.txt").write_text(valid.name + "\n")
            args += [
                "require_tb1_split=false",
                "gconfig.n_samples=4",
                "eval_gconfig.n_samples=2",
                "valid_dataset.batch_size=1",
                "evaluator.freq_steps=1",
                "actor.optimizer.warmup_steps=0",
                "actor.optimizer.weight_decay=0.0",
                "max_collection_stall_seconds=600",
                "max_consecutive_rejections=8",
                "max_consecutive_unusable_groups=4",
                "trial_timeout_sec=300",
            ]
            if mode == "control":
                args.append("filter_mixed_rewards=false")
    env.update(HARBOR_TASKS_DIR=str(train), HARBOR_EVAL_TASKS_DIR=str(valid))
    return args, env


def verify_verdicts(logs: Path, trials: Path, *, control: bool = False) -> int:
    """Join each exported episode to its retained Harbor result and workspace grade."""
    from areal.experimental.env.harbor import HarborBackend

    verified = 0
    for split, directory in (("rollout", trials), ("eval-rollout", trials / "eval")):
        seen = set()
        for row in audit.load_rollout_records(logs / split):
            metadata = row["metadata"]
            name = metadata["harbor_trial_name"]
            if (
                not name
                or Path(name).name != name
                or name in {".", ".."}
                or name in seen
            ):
                raise ValueError(f"Invalid or repeated Harbor trial {name!r}")
            seen.add(name)
            # HarborBackend embeds the task and the first 24 sanitized characters
            # of the proxy session in the trial name. Check that join too, so
            # exchanging two entire metadata dictionaries cannot swap grades.
            sid = audit._session_id(row)
            task = HarborBackend._sanitize_token(metadata["harbor_task_id"])
            session = HarborBackend._sanitize_token(sid, max_len=24)
            if not sid or not name.startswith(f"{task}-{session}-"):
                raise ValueError(f"Trial {name} does not belong to proxy session")
            trial = directory / name
            result = json.loads((trial / "result.json").read_text())
            grade = result["verifier_result"]["rewards"]["all_passed"]
            raw = (trial / "verifier/reward.txt").read_text().strip()
            if (
                result["trial_name"] != name
                or result["task_name"] != metadata["harbor_task_id"]
                or result.get("reward_valid") is False
                or raw not in ("0", "1")
                or grade != int(raw)
                or row["reward"] != grade
                or metadata["harbor_rewards"]["all_passed"] != grade
            ):
                raise ValueError(f"Trial and exported grade disagree for {name}")
            if split == "rollout" and control and grade != 0:
                raise ValueError("Control must have all-zero rewards")
            if (
                split == "eval-rollout"
                and control
                and audit._tb1_error(row, row["_version_dir"])
            ):
                raise ValueError("Control evaluation version or reward mismatch")
            verified += 1
        if not seen:
            raise ValueError(f"No completed {split} episodes")
    return verified


def audit_args(mode: str, root: Path, logs: Path) -> list[str]:
    curve = mode == "curve"
    return [
        "--rollout-dir",
        str(logs / "rollout"),
        "--eval-rollout-dir",
        str(logs / "eval-rollout"),
        "--session-tracer-file",
        str(logs / "session_tracer/rollout/sessions-r0.jsonl"),
        "--main-log",
        str(root / "console.log"),
        "--expected-eval-tasks-file",
        str(CONFIGS / "eval_core10_tasks.txt" if curve else root / "eval_ids.txt"),
        "--expected-eval-tasks",
        "10" if curve else "1",
        "--expected-eval-repeats",
        "3" if curve else "2",
        "--expected-eval-checkpoints",
        "0,5,10,15,20,25" if curve else "0,1",
        "--expected-min-versions",
        "25" if curve else "1",
        "--expected-accepted-groups",
        "100" if curve else "1",
        "--expected-group-size",
        "8" if curve else "4",
        "--output-dir",
        str(root / "audit"),
        *([] if curve else ["--no-plot"]),
    ]


def check_run(mode: str, root: Path, model: Path, experiment: str) -> dict:
    logs = root / "logs" / getpass.getuser() / experiment / "trial0"
    trials = root / experiment / "trial0/harbor_trials"
    if mode == "baseline":
        rows = audit.load_rollout_records(logs / "rollout")
        if not rows or not any(row["reward"] == 1 for row in rows):
            raise ValueError("No successful graded Terminus-2 marker task")
        return {"turns": len(rows)}
    if mode == "curve":
        if audit.main(audit_args(mode, root, logs)):
            raise ValueError(
                "Incomplete or inconsistent curve. Inspect the audit report."
            )
        return {"curve": str(root / "audit/harbor_tbench_reward.png")}

    from examples.harbor.scripts.update_evidence import verify_update

    control = mode == "control"
    count = verify_verdicts(logs, trials, control=control)
    if control:
        # The all-zero control deliberately disables mixed-group filtering.
        # Its training groups must be admitted even though their spread is zero.
        results = audit.summarize_eval_rollouts(
            logs / "eval-rollout",
            expected_tasks={"smoke-marker"},
            expected_repeats=2,
            strict_tb1=True,
        )
        if [r["update"] for r in results] != [0, 1] or any(
            r["audit_errors"] for r in results
        ):
            raise ValueError("Incomplete control evaluation before or after training")
        traces = audit.load_session_tracer_groups(
            logs / "session_tracer/rollout/sessions-r0.jsonl"
        )
        accepted = [g for g in traces.values() if g["status"] == "accepted"]
        if len(accepted) != 1 or accepted[0]["requested_slots"] != 4:
            raise ValueError("Expected exactly one accepted control group of four")
    elif audit.main(audit_args(mode, root, logs)):
        raise ValueError("Invalid mixed-group smoke result")
    return {
        "verified_episodes": count,
        **verify_update(
            model, root / "checkpoints", root / "console.log", control=control
        ),
    }


def model_files(snapshot: Path) -> dict[str, str]:
    """Identify a local snapshot by content, including sharded weights and tokenizer."""
    files = sorted(snapshot.glob("*.safetensors"))
    if not files:
        raise ValueError("Expected a local Hugging Face safetensors checkpoint")
    result = {}
    for file in [
        *files,
        *sorted(snapshot.glob("*.json")),
        *sorted(snapshot.glob("*.jinja")),
    ]:
        with file.open("rb") as stream:
            result[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["baseline", "smoke", "control", "curve"])
    parser.add_argument(
        "--output", type=Path, required=True, help="New absolute run directory"
    )
    parser.add_argument(
        "--data", type=Path, help="Prepared dataset root for curve mode"
    )
    parser.add_argument(
        "--model", type=Path, help="Local Qwen3.5-4B snapshot directory"
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs and trainer configuration on CPU",
    )
    args = parser.parse_args()
    if not args.check_only and (
        not args.model or not (args.model / "config.json").is_file()
    ):
        parser.error("GPU runs require --model /path/to/local/Qwen3.5-4B")
    root = args.output.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    options, env = prepare(args.mode, root, args.data.resolve() if args.data else None)
    os.environ.update(env)
    os.environ["HARBOR_MODEL_PATH"] = (
        str(args.model.resolve()) if args.model else "Qwen/Qwen3.5-4B"
    )
    os.environ["AREAL_PROXY_ADMIN_KEY"] = secrets.token_urlsafe(32)
    from examples.harbor.train import (
        HarborTrainConfig,
        load_expr_config,
        prepare_datasets,
    )

    config, _ = load_expr_config(options, HarborTrainConfig)
    train, valid = prepare_datasets(config)
    report = {
        "mode": args.mode,
        "check_only": args.check_only,
        "experiment": config.experiment_name,
        "train_tasks": len(train),
        "eval_tasks": len(valid) if valid is not None else 0,
        "model": config.actor.path,
        "options": options,
        "packages": {pkg: version(pkg) for pkg in ("harbor", "torch", "transformers")},
    }
    if args.model:
        report["model_sha256"] = model_files(args.model)
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], text=True, capture_output=True, check=False
    )
    if revision.returncode == 0:
        report["git_commit"] = revision.stdout.strip()
    (root / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if args.check_only:
        return
    subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"], check=True)
    cmd = [sys.executable, "-u", "-m", "examples.harbor.train", *options]
    with (
        (root / "console.log").open("w") as log,
        subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as proc,
    ):
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    if args.mode == "curve":
        # Revalidate after the run to catch changes to the source task directories.
        from examples.harbor.tasks import freeze_inventory

        train, valid = prepare_datasets(config)
        freeze_inventory(train, valid, root / "inventory.json")
    result = check_run(args.mode, root, args.model, config.experiment_name)
    (root / "verified.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
