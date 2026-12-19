# SPDX-License-Identifier: Apache-2.0

"""Configuration, override resolution, and entrypoint command building."""

from __future__ import annotations

import getpass
import os
import posixpath
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RAY_ADDRESS = "http://127.0.0.1:8265"
ENV_RAY_ADDRESS = "AREAL_RAY_ADDRESS"
ENV_REMOTE_USER = "AREAL_REMOTE_USER"
DEFAULT_FILEROOT = "/tmp/areal"

# Ray Job metadata keys populated by AReaL submissions.
META_MANAGED = "areal_managed"
META_SCRIPT = "areal_script"
META_CONFIG = "areal_config"
META_EXPERIMENT_NAME = "areal_experiment_name"
META_TRIAL_NAME = "areal_trial_name"
META_FILEROOT = "areal_fileroot"
META_LOG_DIR = "areal_log_dir"
META_MAIN_LOG = "areal_main_log"
META_CHECKPOINT_DIR = "areal_checkpoint_dir"


@dataclass(frozen=True)
class SubmitSpec:
    """Resolved Ray Jobs API submission payload for an AReaL training run."""

    entrypoint: str
    script: str
    config_path: str
    overrides: tuple[str, ...] = ()
    runtime_env: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, str] = field(default_factory=dict)

    def to_ray_payload(self) -> dict[str, Any]:
        """Serialize to the JSON body expected by Ray ``POST /api/jobs/``."""
        payload: dict[str, Any] = {
            "entrypoint": self.entrypoint,
            "metadata": dict(self.metadata),
        }
        if self.runtime_env:
            payload["runtime_env"] = dict(self.runtime_env)
        return payload


def resolve_ray_address(ray_address: str | None = None) -> str:
    """Resolve the Ray Dashboard HTTP base URL.

    Priority: explicit argument > ``AREAL_RAY_ADDRESS`` env var > localhost default.
    Accepts bare ``host:port`` and normalizes to ``http://host:port``.
    """
    raw = (
        ray_address or os.environ.get(ENV_RAY_ADDRESS) or DEFAULT_RAY_ADDRESS
    ).strip()
    if not raw:
        raw = DEFAULT_RAY_ADDRESS
    if raw.startswith("ray://"):
        raise ValueError(
            "Ray Jobs API requires the Ray Dashboard HTTP address "
            f"(e.g. 'http://<head-ip>:8265'), got Ray Client URL: {raw!r}"
        )
    if "://" not in raw:
        raw = f"http://{raw}"
    return raw.rstrip("/")


def parse_env_pairs(env_items: list[str] | tuple[str, ...] | None) -> dict[str, str]:
    """Parse repeatable ``KEY=VALUE`` strings into a dictionary."""
    result: dict[str, str] = {}
    for item in env_items or ():
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --env, got: {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Empty environment variable name in: {item!r}")
        result[key] = value
    return result


def parse_hydra_overrides(
    overrides: list[str] | tuple[str, ...] | None,
) -> dict[str, str]:
    """Extract simple dotted ``key=value`` pairs from Hydra override tokens."""
    parsed: dict[str, str] = {}
    for token in overrides or ():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        clean_key = key.lstrip("+~").strip()
        if not clean_key:
            continue
        parsed[clean_key] = _strip_quotes(value.strip())
    return parsed


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def _is_unresolved_interpolation(value: Any) -> bool:
    return isinstance(value, str) and "${" in value and "}" in value


def _lookup_nested(data: dict[str, Any], dotted_key: str) -> Any:
    current: Any = data
    for part in dotted_key.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def load_yaml_config_with_status(
    config_path: str | Path,
) -> tuple[dict[str, Any], bool]:
    """Best-effort load of a local YAML config file.

    Returns ``(data, True)`` when the file exists locally and is parsed, or
    ``({}, False)`` when the config lives only on the remote cluster.
    """
    path = Path(config_path)
    if not path.is_file():
        return {}, False
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {path}: {exc}") from exc
    if raw is None:
        return {}, True
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {path}, got {type(raw).__name__}")
    return raw, True


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Best-effort load of a local YAML config file.

    Returns an empty dict when the config lives only on the remote cluster.
    """
    data, _ = load_yaml_config_with_status(config_path)
    return data


def resolve_experiment_paths(
    config_data: dict[str, Any],
    overrides: list[str] | tuple[str, ...] | None = None,
    *,
    config_loaded: bool = True,
) -> dict[str, str]:
    """Resolve experiment metadata and AReaL log/checkpoint paths.

    Follows AReaL's standard directory conventions:
    - ``<stats_logger.fileroot or cluster.fileroot>/logs/<user>/<experiment_name>/<trial_name>``
    - ``<saver.fileroot or cluster.fileroot>/checkpoints/<user>/<experiment_name>/<trial_name>``

    When *config_loaded* is False (the YAML config lives only on the remote cluster),
    ``DEFAULT_FILEROOT`` is not assumed unless an explicit ``*.fileroot`` override is
    provided, avoiding stale local ``/tmp/areal`` path mismatches.

    Set ``AREAL_REMOTE_USER`` when submitting from a machine whose local username
    differs from the cluster container user (e.g. ``root``).
    """
    ov = parse_hydra_overrides(overrides)

    def pick(*keys: str, default: str = "") -> str:
        for key in keys:
            if key in ov and ov[key] and not _is_unresolved_interpolation(ov[key]):
                return ov[key]
        for key in keys:
            val = _lookup_nested(config_data, key)
            if val is not None and str(val) and not _is_unresolved_interpolation(val):
                return str(val)
        return default

    default_fileroot = DEFAULT_FILEROOT if config_loaded else ""
    experiment_name = pick("experiment_name")
    trial_name = pick("trial_name")
    log_fileroot = pick(
        "stats_logger.fileroot",
        "cluster.fileroot",
        default=default_fileroot,
    ).rstrip("/")
    ckpt_fileroot = pick(
        "saver.fileroot",
        "cluster.fileroot",
        default=default_fileroot,
    ).rstrip("/")
    fileroot = pick(
        "cluster.fileroot",
        "stats_logger.fileroot",
        "saver.fileroot",
        default=default_fileroot,
    ).rstrip("/")
    user = (os.environ.get(ENV_REMOTE_USER) or getpass.getuser()).strip()

    resolved: dict[str, str] = {}
    if experiment_name:
        resolved[META_EXPERIMENT_NAME] = experiment_name
    if trial_name:
        resolved[META_TRIAL_NAME] = trial_name
    if fileroot:
        resolved[META_FILEROOT] = fileroot

    if user and experiment_name and trial_name:
        if log_fileroot:
            log_dir = posixpath.join(
                log_fileroot, "logs", user, experiment_name, trial_name
            )
            resolved[META_LOG_DIR] = log_dir
            resolved[META_MAIN_LOG] = posixpath.join(log_dir, "main.log")
        if ckpt_fileroot:
            resolved[META_CHECKPOINT_DIR] = posixpath.join(
                ckpt_fileroot, "checkpoints", user, experiment_name, trial_name
            )

    return resolved


def build_entrypoint(
    script: str,
    config_path: str,
    overrides: list[str] | tuple[str, ...] | None = None,
) -> str:
    """Build the shell command executed by Ray on the cluster head."""
    script = script.strip()
    if not script:
        raise ValueError("Training script path must be non-empty.")

    argv = [
        "python",
        script,
        "--config",
        config_path,
        *(overrides or ()),
    ]
    return shlex.join(argv)


def build_submit_spec(
    *,
    script: str | Path,
    config: str | Path,
    overrides: list[str] | tuple[str, ...] | None = None,
    env_vars: dict[str, str] | None = None,
    extra_metadata: dict[str, str] | None = None,
) -> SubmitSpec:
    """Build a complete :class:`SubmitSpec` from CLI or SDK arguments."""
    override_tuple = tuple(overrides or ())
    script_str = str(script)
    config_str = str(config)
    config_data, config_loaded = load_yaml_config_with_status(config_str)

    entrypoint = build_entrypoint(script_str, config_str, override_tuple)

    metadata: dict[str, str] = {
        META_MANAGED: "true",
        META_SCRIPT: script_str,
        META_CONFIG: config_str,
    }
    metadata.update(
        resolve_experiment_paths(
            config_data, override_tuple, config_loaded=config_loaded
        )
    )
    if extra_metadata:
        metadata.update({str(k): str(v) for k, v in extra_metadata.items()})

    runtime_env: dict[str, Any] = {}
    if env_vars:
        runtime_env["env_vars"] = dict(env_vars)

    return SubmitSpec(
        entrypoint=entrypoint,
        script=script_str,
        config_path=config_str,
        overrides=override_tuple,
        runtime_env=runtime_env,
        metadata=metadata,
    )
