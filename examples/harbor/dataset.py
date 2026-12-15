# SPDX-License-Identifier: Apache-2.0

"""Dataset loader for local Harbor task directories (Terminal-Bench 2, CodeContests, SWE-bench)."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _is_harbor_task_dir(path: Path) -> bool:
    """Return True if *path* is a valid Harbor task directory.

    Delegates to ``harbor.models.task.task.Task.is_valid_dir`` when the Harbor
    SDK is installed; otherwise validates ``task.toml`` plus Harbor's required
    instruction/environment/verifier layout.
    """
    if not path.is_dir():
        return False

    try:
        from harbor.models.task.task import Task
    except ImportError:
        Task = None  # type: ignore[assignment]

    if Task is not None and callable(getattr(Task, "is_valid_dir", None)):
        try:
            return bool(Task.is_valid_dir(path))
        except Exception:
            return False

    config_path = path / "task.toml"
    if not config_path.is_file():
        return False
    try:
        config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return False
    if not isinstance(config, dict):
        return False

    env_cfg = config.get("environment")
    has_docker_image = isinstance(env_cfg, dict) and bool(env_cfg.get("docker_image"))
    if not has_docker_image and not (path / "environment").is_dir():
        return False

    has_steps = isinstance(config.get("steps"), list) and len(config["steps"]) > 0
    if not has_steps and not (path / "instruction.md").is_file():
        return False

    verifier_cfg = config.get("verifier")
    verifier_disabled = isinstance(verifier_cfg, dict) and bool(
        verifier_cfg.get("disable")
    )
    if not verifier_disabled and not (path / "tests").is_dir():
        return False

    return True


def load_harbor_tasks(
    tasks_dir: str | Path | None = None,
    *,
    task_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Discover Harbor task directories under *tasks_dir*.

    Can be used directly from ``areal eval run`` via
    ``dataset = "examples/harbor/dataset.py:load_harbor_tasks"`` with
    ``[dataset_args]`` or imported from ``examples/harbor/train.py``.

    Parameters
    ----------
    tasks_dir:
        Directory containing one subdirectory per Harbor task (each validated as
        a Harbor task with ``task.toml``, environment, instruction, and verifier
        files), or a single task directory. Falls back to the
        ``HARBOR_TASKS_DIR`` environment variable when omitted.
    task_ids:
        Optional allowlist of task directory names (preserves requested order).
    limit:
        Optional maximum number of tasks to return.
    """
    raw_dir = tasks_dir if tasks_dir is not None else os.environ.get("HARBOR_TASKS_DIR")
    if not raw_dir:
        raise ValueError(
            "Harbor tasks directory is required: pass `tasks_dir` (e.g. in "
            "[dataset_args]) or export HARBOR_TASKS_DIR."
        )

    root = Path(raw_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Harbor tasks directory not found: {root}")

    if _is_harbor_task_dir(root):
        discovered = {root.name: root}
    else:
        discovered = {
            child.name: child
            for child in sorted(root.iterdir(), key=lambda p: p.name)
            if _is_harbor_task_dir(child)
        }

    if not discovered:
        raise ValueError(
            f"No valid Harbor task directories (containing task.toml, "
            f"instruction.md, environment/, and tests/) found under {root}"
        )

    if task_ids is not None:
        missing = [tid for tid in task_ids if tid not in discovered]
        if missing:
            raise ValueError(
                f"Requested Harbor task_ids not found under {root}: {', '.join(missing)}"
            )
        ordered = [(tid, discovered[tid]) for tid in task_ids]
    else:
        ordered = list(discovered.items())

    if limit is not None:
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        ordered = ordered[:limit]

    return [{"task_id": tid, "task_path": str(task_path)} for tid, task_path in ordered]
