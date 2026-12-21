# SPDX-License-Identifier: Apache-2.0

"""Dataset loader for local Harbor task directories (CodeContests, Terminal-Bench 2, SWE-bench)."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasets import Dataset


class HarborDatasetLoader:
    """Discover and validate Harbor task directories for RL training."""

    @classmethod
    def is_task_dir(cls, path: str | Path) -> bool:
        """Return True if *path* is a valid Harbor task directory.

        Delegates to ``harbor.models.task.task.Task.is_valid_dir`` when the
        Harbor SDK is installed; otherwise validates ``task.toml`` plus Harbor's
        required instruction/environment/verifier layout.
        """
        task_path = Path(path)
        if not task_path.is_dir():
            return False

        try:
            from harbor.models.task.task import Task
        except ImportError:
            Task = None  # type: ignore[assignment]

        if Task is not None and callable(getattr(Task, "is_valid_dir", None)):
            try:
                return bool(Task.is_valid_dir(task_path))
            except Exception:
                return False

        config_path = task_path / "task.toml"
        if not config_path.is_file():
            return False
        try:
            config = tomllib.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            return False
        if not isinstance(config, dict):
            return False

        env_cfg = config.get("environment")
        has_docker_image = isinstance(env_cfg, dict) and bool(
            env_cfg.get("docker_image")
        )
        if not has_docker_image and not (task_path / "environment").is_dir():
            return False

        has_steps = isinstance(config.get("steps"), list) and len(config["steps"]) > 0
        if not has_steps and not (task_path / "instruction.md").is_file():
            return False

        verifier_cfg = config.get("verifier")
        verifier_disabled = isinstance(verifier_cfg, dict) and bool(
            verifier_cfg.get("disable")
        )
        if not verifier_disabled and not (task_path / "tests").is_dir():
            return False

        return True

    @classmethod
    def is_dataset_dir(cls, path: str | Path) -> bool:
        """Return True if *path* is a Harbor task dir or contains at least one."""
        root = Path(path).expanduser()
        if not root.is_dir():
            return False
        if cls.is_task_dir(root):
            return True
        try:
            return any(cls.is_task_dir(child) for child in root.iterdir())
        except OSError:
            return False

    @classmethod
    def load_rows(
        cls,
        tasks_dir: str | Path | None = None,
        *,
        task_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return ``[{"task_id": ..., "task_path": ...}, ...]`` for valid tasks."""
        raw_dir = (
            tasks_dir if tasks_dir is not None else os.environ.get("HARBOR_TASKS_DIR")
        )
        if not raw_dir:
            raise ValueError(
                "Harbor tasks directory is required: pass `path` or export "
                "HARBOR_TASKS_DIR."
            )

        root = Path(raw_dir).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Harbor tasks directory not found: {root}")

        if cls.is_task_dir(root):
            discovered = {root.name: root}
        else:
            discovered = {
                child.name: child
                for child in sorted(root.iterdir(), key=lambda p: p.name)
                if cls.is_task_dir(child)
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
                    f"Requested Harbor task_ids not found under {root}: "
                    f"{', '.join(missing)}"
                )
            ordered = [(tid, discovered[tid]) for tid in task_ids]
        else:
            ordered = list(discovered.items())

        if limit is not None:
            if limit < 0:
                raise ValueError(f"limit must be >= 0, got {limit}")
            ordered = ordered[:limit]

        return [
            {"task_id": tid, "task_path": str(task_path)} for tid, task_path in ordered
        ]

    @classmethod
    def load(
        cls,
        tasks_dir: str | Path | None = None,
        *,
        task_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> Dataset:
        """Load Harbor tasks into a HuggingFace ``Dataset``."""
        return Dataset.from_list(
            cls.load_rows(tasks_dir, task_ids=task_ids, limit=limit)
        )


def get_harbor_rl_dataset(
    path: str,
    split: str = "train",
    *,
    task_ids: Sequence[str] | None = None,
    limit: int | None = None,
    **kwargs: Any,
) -> Dataset:
    """Standard AReaL dataset entrypoint for local Harbor task directories."""
    del split, kwargs
    return HarborDatasetLoader.load(path, task_ids=task_ids, limit=limit)
