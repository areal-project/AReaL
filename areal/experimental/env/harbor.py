# SPDX-License-Identifier: Apache-2.0

"""Harbor ``EnvBackend`` adapter for AReaL RL training.

Delegates sandbox lifecycle, agent harness execution (``terminus-2``, ``codex``,
``claude-code``, ``openhands``, ``oracle``, etc.), and task verification to
Harbor's ``Trial`` runner while injecting AReaL's ``ProxyEndpoint`` as the
model endpoint via ``OpenAIProxyWorkflow``.
"""

from __future__ import annotations

import asyncio
import copy
import math
import os
import re
import tomllib
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

import yaml

from areal.api.env_api import EpisodeOutcome, ProxyEndpoint
from areal.utils.logging import getLogger

logger = getLogger("HarborBackend")

_NON_LLM_AGENTS = frozenset({"oracle", "nop"})
_TERMINUS_AGENTS = frozenset({"terminus", "terminus-1", "terminus-2"})
_MODEL_ERROR_TYPES = frozenset(
    {
        "AgentTimeoutError",
        "ContextLengthExceededError",
    }
)
_RESERVED_PROXY_ENV_KEYS = frozenset(
    {
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_API_KEY",
        "AREAL_SESSION_ID",
    }
)
_RESERVED_TERMINUS_KWARGS = frozenset({"api_base", "session_id"})
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def is_terminus_agent(agent_name: str | None) -> bool:
    """Return True if *agent_name* refers to a host-side Harbor Terminus harness."""
    return isinstance(agent_name, str) and agent_name.lower() in _TERMINUS_AGENTS


def _import_harbor() -> tuple[Any, Any, Any, Any, Any]:
    """Lazily import Harbor SDK classes so Harbor remains an optional dependency."""
    try:
        from harbor.models.trial.config import (
            AgentConfig,
            EnvironmentConfig,
            TaskConfig,
            TrialConfig,
        )
        from harbor.trial.trial import Trial
    except ImportError as exc:
        raise ImportError(
            "HarborBackend requires the optional 'harbor' package. "
            "Install it with `pip install harbor`."
        ) from exc
    return Trial, TrialConfig, AgentConfig, EnvironmentConfig, TaskConfig


def _sanitize_token(value: str, *, max_len: int = 32) -> str:
    cleaned = _SAFE_NAME_RE.sub("-", value).strip("-.")
    return (cleaned or "task")[:max_len]


def _extract_host(base_url: str) -> str | None:
    try:
        parsed = urlparse(base_url)
    except ValueError:
        return None
    return parsed.hostname


def _load_base_trial_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Harbor trial config not found: {file_path}")
    raw = yaml.safe_load(file_path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"Expected a mapping in Harbor trial config {file_path}, "
            f"got {type(raw).__name__}"
        )
    return copy.deepcopy(raw)


def _merge_nested_dicts(
    base: Mapping[str, Any], override: Mapping[str, Any]
) -> dict[str, Any]:
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _merge_nested_dicts(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _validate_no_reserved_proxy_overrides(
    *,
    agent_dict: Mapping[str, Any],
    agent_kwargs: Mapping[str, Any],
    agent_env: Mapping[str, Any],
    is_terminus: bool,
    inject_proxy_env: bool,
) -> None:
    for field_name in ("base_url", "model_api_key_name"):
        if agent_dict.get(field_name) is not None:
            raise ValueError(
                f"Harbor agent.{field_name} is managed per episode by HarborBackend "
                f"and cannot be set in trial_config_path."
            )

    if is_terminus:
        for key in _RESERVED_TERMINUS_KWARGS:
            if key in agent_kwargs and agent_kwargs[key] is not None:
                raise ValueError(
                    f"Harbor agent_kwargs[{key!r}] is managed per episode by "
                    f"HarborBackend and cannot be overridden."
                )
        llm_kwargs = agent_kwargs.get("llm_kwargs")
        if isinstance(llm_kwargs, Mapping) and llm_kwargs.get("api_key") is not None:
            raise ValueError(
                "Harbor agent_kwargs['llm_kwargs']['api_key'] is managed per episode "
                "by HarborBackend and must not be set in config (doing so would "
                "serialize credentials into Harbor trial artifacts)."
            )
    elif inject_proxy_env:
        conflicting = sorted(_RESERVED_PROXY_ENV_KEYS.intersection(agent_env))
        if conflicting:
            raise ValueError(
                "Harbor agent_env cannot override proxy-managed keys when "
                f"inject_proxy_env=True: {', '.join(conflicting)}"
            )


def _bind_host_llm_api_key(trial: Any, api_key: str) -> None:
    """Attach *api_key* to a host-side Harbor LLM instance without serializing it.

    Harbor writes ``TrialConfig`` to ``lock.json`` during ``Trial.__init__`` before
    running the agent. Mutating the live ``trial.agent._llm._llm_kwargs`` dict
    after construction keeps credentials out of both ``lock.json`` and the task
    container while supporting concurrent episodes with distinct session keys.
    """
    agent = getattr(trial, "agent", None)
    llm = getattr(agent, "_llm", None)
    llm_kwargs = getattr(llm, "_llm_kwargs", None)
    if isinstance(llm_kwargs, dict):
        llm_kwargs["api_key"] = api_key


def _extract_reward(
    rewards: Mapping[str, Any] | None,
    *,
    reward_key: str,
) -> tuple[float | None, dict[str, float]]:
    if not rewards:
        return None, {}

    numeric_rewards: dict[str, float] = {}
    for key, val in rewards.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            continue
        fval = float(val)
        if math.isfinite(fval):
            numeric_rewards[str(key)] = fval

    if not numeric_rewards:
        return None, {}

    if reward_key in numeric_rewards:
        primary = numeric_rewards[reward_key]
    elif len(numeric_rewards) == 1:
        primary = next(iter(numeric_rewards.values()))
    else:
        primary = sum(numeric_rewards.values()) / len(numeric_rewards)

    return primary, numeric_rewards


def _timing_seconds(timing: Any) -> float | None:
    if timing is None:
        return None
    started = getattr(timing, "started_at", None)
    finished = getattr(timing, "finished_at", None)
    if isinstance(started, datetime) and isinstance(finished, datetime):
        delta = (finished - started).total_seconds()
        if math.isfinite(delta) and delta >= 0.0:
            return delta
    return None


def _collect_exceptions(result: Any) -> list[Any]:
    recorded_fn = getattr(result, "recorded_exceptions", None)
    if callable(recorded_fn):
        excs = recorded_fn()
        if excs:
            return list(excs)
    exc = getattr(result, "exception_info", None)
    return [exc] if exc is not None else []


class HarborBackend:
    """Run Harbor tasks as an AReaL ``EnvBackend``.

    Each episode constructs a Harbor ``TrialConfig`` pointing at the task
    directory/package and AReaL's ``ProxyEndpoint``, executes ``Trial.run()``,
    and normalizes the resulting ``TrialResult`` into an ``EpisodeOutcome``.

    Parameters
    ----------
    agent_name:
        Harbor agent name (e.g. ``"terminus-2"``, ``"codex"``, ``"claude-code"``,
        ``"openhands"``, ``"oracle"``).
    agent_import_path:
        Optional custom Harbor agent import path (``pkg.mod:ClassName``).
    model:
        Model identifier passed to Harbor's ``AgentConfig.model_name``
        (e.g. ``"openai/default"`` for LiteLLM-based ``terminus-2``, or
        ``"default"`` for CLI agents).
    environment_type:
        Harbor sandbox runtime (``"docker"``, ``"daytona"``, ``"modal"``,
        ``"e2b"``, ``"opensandbox"``, ``"gke"``, etc.).
    trials_dir:
        Directory where Harbor writes per-trial logs and artifacts.
    timeout_multiplier:
        Global timeout multiplier passed to ``TrialConfig``.
    override_timeout_sec:
        Optional per-trial agent timeout override in seconds.
    override_cpus, override_memory_mb, override_storage_mb:
        Optional per-sandbox integer resource overrides passed to
        ``EnvironmentConfig``.
    delete_environment:
        Whether Harbor should delete the sandbox container/VM after each trial.
    force_build:
        Whether to rebuild the task environment image on every trial.
    agent_kwargs, agent_env:
        Extra ``AgentConfig.kwargs`` and ``AgentConfig.env`` entries.
    terminus_kwargs:
        Optional ``AgentConfig.kwargs`` defaults applied only when the effective
        agent is a Terminus harness (merged underneath ``agent_kwargs``).
    environment_kwargs, environment_env:
        Extra ``EnvironmentConfig.kwargs`` and ``EnvironmentConfig.env`` entries.
    trial_config_path:
        Optional base Harbor ``TrialConfig`` YAML/JSON file preloaded at init
        time and merged underneath explicit constructor arguments.
    reward_key:
        Preferred key in ``TrialResult.verifier_result.rewards`` (default ``"reward"``).
    inject_proxy_env:
        Inject ``OPENAI_*`` / ``ANTHROPIC_*`` / ``AREAL_SESSION_ID`` into
        ``AgentConfig.env`` for in-sandbox LLM harnesses (such as ``codex`` or
        ``claude-code``). Ignored for host-side Terminus agents so host
        credentials are never exposed to task shell commands.
    """

    name = "harbor"

    def __init__(
        self,
        *,
        agent_name: str | None = "terminus-2",
        agent_import_path: str | None = None,
        model: str | None = None,
        environment_type: str = "docker",
        trials_dir: str | Path = "/tmp/areal/harbor_trials",
        timeout_multiplier: float = 1.0,
        override_timeout_sec: float | None = None,
        override_cpus: int | None = None,
        override_memory_mb: int | None = None,
        override_storage_mb: int | None = None,
        delete_environment: bool = True,
        force_build: bool = False,
        agent_kwargs: Mapping[str, Any] | None = None,
        terminus_kwargs: Mapping[str, Any] | None = None,
        agent_env: Mapping[str, str] | None = None,
        environment_kwargs: Mapping[str, Any] | None = None,
        environment_env: Mapping[str, str] | None = None,
        trial_config_path: str | Path | None = None,
        reward_key: str = "reward",
        inject_proxy_env: bool = True,
    ) -> None:
        if override_cpus is not None and (
            isinstance(override_cpus, bool)
            or not isinstance(override_cpus, int)
            or override_cpus <= 0
        ):
            raise ValueError(
                f"override_cpus must be a positive int or None, got {override_cpus!r}"
            )
        self.agent_name = agent_name
        self.agent_import_path = agent_import_path
        self.model = model
        self.environment_type = environment_type
        self.trials_dir = str(trials_dir)
        self.timeout_multiplier = float(timeout_multiplier)
        self.override_timeout_sec = override_timeout_sec
        self.override_cpus = override_cpus
        self.override_memory_mb = override_memory_mb
        self.override_storage_mb = override_storage_mb
        self.delete_environment = bool(delete_environment)
        self.force_build = bool(force_build)
        self.agent_kwargs = copy.deepcopy(dict(agent_kwargs or {}))
        self.terminus_kwargs = copy.deepcopy(dict(terminus_kwargs or {}))
        self.agent_env = {str(k): str(v) for k, v in (agent_env or {}).items()}
        self.environment_kwargs = copy.deepcopy(dict(environment_kwargs or {}))
        self.environment_env = {
            str(k): str(v) for k, v in (environment_env or {}).items()
        }
        self.trial_config_path = (
            str(trial_config_path) if trial_config_path is not None else None
        )
        # Preload at construction time so run_episode never performs blocking
        # filesystem reads on the async rollout event loop.
        self._base_trial_config = _load_base_trial_config(self.trial_config_path)
        self.reward_key = reward_key
        self.inject_proxy_env = bool(inject_proxy_env)

    def _build_task_dict(self, task: Mapping[str, Any]) -> tuple[dict[str, Any], str]:
        task_path = task.get("task_path") or task.get("path")
        task_name = task.get("task_name") or task.get("name")
        git_url = task.get("git_url")
        git_commit_id = task.get("git_commit_id")
        ref = task.get("ref")

        if task_path is not None:
            path_obj = Path(str(task_path))
            task_dict: dict[str, Any] = {"path": path_obj}
            if git_url is not None:
                task_dict["git_url"] = str(git_url)
            if git_commit_id is not None:
                task_dict["git_commit_id"] = str(git_commit_id)
            label = str(task.get("task_id") or path_obj.name)
            return task_dict, label

        if task_name is not None:
            name_str = str(task_name)
            task_dict = {"name": name_str}
            if ref is not None:
                task_dict["ref"] = str(ref)
            label = str(task.get("task_id") or name_str)
            return task_dict, label

        raise ValueError(
            "Harbor task dict must specify either 'task_path'/'path' (local task dir) "
            "or 'task_name'/'name' (Harbor registry package)."
        )

    def _build_trial_config(
        self,
        task: Mapping[str, Any],
        proxy: ProxyEndpoint,
        *,
        trial_config_cls: Any,
        agent_config_cls: Any,
        env_config_cls: Any,
        task_config_cls: Any,
    ) -> tuple[Any, str | None, bool, str | None, str]:
        base_cfg = copy.deepcopy(self._base_trial_config)
        task_dict, task_label = self._build_task_dict(task)
        trial_name = (
            f"{_sanitize_token(task_label)}-"
            f"{_sanitize_token(proxy.session_id, max_len=24)}-"
            f"{uuid4().hex[:8]}"
        )

        # ---- AgentConfig ----
        agent_dict = copy.deepcopy(base_cfg.get("agent") or {})
        effective_agent_name = (
            task.get("agent_name")
            if task.get("agent_name") is not None
            else (
                self.agent_name
                if self.agent_name is not None
                else agent_dict.get("name")
            )
        )
        if effective_agent_name is not None:
            agent_dict["name"] = effective_agent_name
        if self.agent_import_path is not None:
            agent_dict["import_path"] = self.agent_import_path
        if self.override_timeout_sec is not None:
            agent_dict["override_timeout_sec"] = self.override_timeout_sec

        effective_model = (
            task.get("model")
            if task.get("model") is not None
            else (
                self.model if self.model is not None else agent_dict.get("model_name")
            )
        )
        is_non_llm = (
            isinstance(effective_agent_name, str)
            and effective_agent_name.lower() in _NON_LLM_AGENTS
        )
        is_terminus = is_terminus_agent(effective_agent_name)
        if not is_non_llm and effective_model is not None:
            agent_dict["model_name"] = str(effective_model)

        agent_fields = getattr(agent_config_cls, "model_fields", {})
        base_agent_kwargs = copy.deepcopy(agent_dict.get("kwargs") or {})
        if is_terminus and self.terminus_kwargs:
            merged_agent_kwargs = _merge_nested_dicts(
                self.terminus_kwargs, base_agent_kwargs
            )
            merged_agent_kwargs = _merge_nested_dicts(
                merged_agent_kwargs, self.agent_kwargs
            )
        else:
            merged_agent_kwargs = _merge_nested_dicts(
                base_agent_kwargs, self.agent_kwargs
            )

        base_agent_env = {
            str(k): str(v) for k, v in (agent_dict.get("env") or {}).items()
        }
        explicit_agent_env = {**base_agent_env, **self.agent_env}

        scoped_api_key_env_var: str | None = None
        if not is_non_llm:
            _validate_no_reserved_proxy_overrides(
                agent_dict=agent_dict,
                agent_kwargs=merged_agent_kwargs,
                agent_env=explicit_agent_env,
                is_terminus=is_terminus,
                inject_proxy_env=self.inject_proxy_env,
            )

            if "base_url" in agent_fields:
                agent_dict["base_url"] = proxy.base_url

            needs_scoped_env_var = "model_api_key_name" in agent_fields or (
                not is_terminus and "env" in agent_fields and self.inject_proxy_env
            )
            if needs_scoped_env_var:
                # Reference a per-episode host env var by name/template only so
                # TrialConfig / lock.json never contains the plaintext secret.
                scoped_api_key_env_var = f"AREAL_HARBOR_API_KEY_{uuid4().hex}"
                if "model_api_key_name" in agent_fields:
                    agent_dict["model_api_key_name"] = scoped_api_key_env_var

            if is_terminus:
                # Terminus executes LLM calls host-side. Never inject proxy
                # credentials into AgentConfig.env (which Harbor forwards into
                # the task shell) and never place api_key in AgentConfig.kwargs
                # (which Harbor serializes in plaintext to lock.json).
                merged_agent_kwargs["api_base"] = proxy.base_url
                merged_agent_kwargs["session_id"] = proxy.session_id
                if "env" in agent_fields and explicit_agent_env:
                    agent_dict["env"] = explicit_agent_env
            elif "env" in agent_fields:
                if self.inject_proxy_env:
                    api_key_ref = f"${{{scoped_api_key_env_var}}}"
                    merged_agent_env = {
                        **explicit_agent_env,
                        "OPENAI_BASE_URL": proxy.base_url,
                        "OPENAI_API_KEY": api_key_ref,
                        "ANTHROPIC_BASE_URL": proxy.base_url,
                        "ANTHROPIC_API_KEY": api_key_ref,
                        "AREAL_SESSION_ID": proxy.session_id,
                    }
                    agent_dict["env"] = merged_agent_env
                elif explicit_agent_env:
                    agent_dict["env"] = explicit_agent_env

            if "extra_allowed_hosts" in agent_fields:
                host = _extract_host(proxy.base_url)
                if host:
                    allowed = list(agent_dict.get("extra_allowed_hosts") or [])
                    if host not in allowed:
                        allowed.append(host)
                    agent_dict["extra_allowed_hosts"] = allowed
        elif "env" in agent_fields and explicit_agent_env:
            agent_dict["env"] = explicit_agent_env

        if merged_agent_kwargs:
            agent_dict["kwargs"] = merged_agent_kwargs
        else:
            agent_dict.pop("kwargs", None)

        # ---- EnvironmentConfig ----
        env_dict = copy.deepcopy(base_cfg.get("environment") or {})
        effective_env_type = str(task.get("environment_type") or self.environment_type)
        env_dict["type"] = effective_env_type
        env_dict["delete"] = self.delete_environment
        env_dict["force_build"] = self.force_build
        if self.override_cpus is not None:
            env_dict["override_cpus"] = self.override_cpus
        if self.override_memory_mb is not None:
            env_dict["override_memory_mb"] = self.override_memory_mb
        if self.override_storage_mb is not None:
            env_dict["override_storage_mb"] = self.override_storage_mb
        merged_env_kwargs = _merge_nested_dicts(
            env_dict.get("kwargs") or {}, self.environment_kwargs
        )
        if merged_env_kwargs:
            env_dict["kwargs"] = merged_env_kwargs
        env_fields = getattr(env_config_cls, "model_fields", {})
        if "env" in env_fields and self.environment_env:
            merged_env_vars = dict(env_dict.get("env") or {})
            merged_env_vars.update(self.environment_env)
            env_dict["env"] = merged_env_vars

        # ---- TrialConfig ----
        trial_dict = copy.deepcopy(base_cfg)
        trial_dict["task"] = task_config_cls(**task_dict)
        trial_dict["trial_name"] = trial_name
        trial_dict["trials_dir"] = Path(self.trials_dir)
        trial_dict["timeout_multiplier"] = self.timeout_multiplier
        trial_dict["agent"] = agent_config_cls(**agent_dict)
        trial_dict["environment"] = env_config_cls(**env_dict)
        return (
            trial_config_cls(**trial_dict),
            scoped_api_key_env_var,
            is_terminus,
            effective_agent_name,
            effective_env_type,
        )

    def _result_to_outcome(
        self,
        result: Any,
        *,
        effective_agent: str | None = None,
        effective_environment: str | None = None,
    ) -> EpisodeOutcome:
        verifier_result = getattr(result, "verifier_result", None)
        raw_rewards = (
            getattr(verifier_result, "rewards", None)
            if verifier_result is not None
            else None
        )
        primary_reward, all_rewards = _extract_reward(
            raw_rewards, reward_key=self.reward_key
        )

        exceptions = _collect_exceptions(result)
        primary_exc = exceptions[0] if exceptions else None
        exc_type = (
            str(getattr(primary_exc, "exception_type", ""))
            if primary_exc is not None
            else None
        ) or None
        exc_msg = (
            str(getattr(primary_exc, "exception_message", ""))
            if primary_exc is not None
            else None
        ) or None

        # Harbor >= 0.28 sets ``reward_valid`` explicitly. Harbor 0.23 does not,
        # and SingleStepTrial still runs the verifier after NonZeroAgentExitCodeError
        # (including auth/network errors). Only accept a score alongside an
        # exception when Harbor explicitly marks it valid or when the exception
        # is a graded model-limit error (e.g. AgentTimeoutError).
        reward_valid = getattr(result, "reward_valid", None)
        if primary_reward is None or reward_valid is False:
            has_valid_reward = False
        elif reward_valid is True:
            has_valid_reward = True
        else:
            has_valid_reward = exc_type is None or exc_type in _MODEL_ERROR_TYPES

        metrics: dict[str, float] = {}
        for key, val in all_rewards.items():
            metrics[f"harbor_reward_{key}"] = val
        for field_name in (
            "environment_setup",
            "agent_setup",
            "agent_execution",
            "verifier",
        ):
            secs = _timing_seconds(getattr(result, field_name, None))
            if secs is not None:
                metrics[f"harbor_{field_name}_seconds"] = secs

        metadata: dict[str, Any] = {
            "harbor_trial_name": getattr(result, "trial_name", None),
            "harbor_trial_uri": getattr(result, "trial_uri", None),
            "harbor_task_name": getattr(result, "task_name", None),
            "harbor_agent": effective_agent
            or self.agent_name
            or self.agent_import_path,
            "harbor_environment": effective_environment or self.environment_type,
        }
        if exc_type is not None:
            metadata["harbor_exception_type"] = exc_type
        if exc_msg is not None:
            metadata["harbor_exception_message"] = exc_msg

        if has_valid_reward:
            return EpisodeOutcome(
                status="ok",
                reward=primary_reward,
                reason=exc_type,
                metrics=metrics,
                metadata=metadata,
            )

        if exc_type in _MODEL_ERROR_TYPES:
            return EpisodeOutcome(
                status="model_error",
                reward=None,
                reason=exc_type,
                metrics=metrics,
                metadata=metadata,
            )

        return EpisodeOutcome(
            status="env_error",
            reward=None,
            reason=exc_type or "missing_verifier_reward",
            metrics=metrics,
            metadata=metadata,
        )

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        """Execute one Harbor trial against *proxy* and return an ``EpisodeOutcome``."""
        trial_cls, trial_cfg_cls, agent_cfg_cls, env_cfg_cls, task_cfg_cls = (
            _import_harbor()
        )
        (
            config,
            scoped_api_key_env_var,
            is_terminus,
            effective_agent,
            effective_environment,
        ) = self._build_trial_config(
            task,
            proxy,
            trial_config_cls=trial_cfg_cls,
            agent_config_cls=agent_cfg_cls,
            env_config_cls=env_cfg_cls,
            task_config_cls=task_cfg_cls,
        )

        if scoped_api_key_env_var is not None:
            os.environ[scoped_api_key_env_var] = proxy.api_key

        try:
            create_fn = getattr(trial_cls, "create", None)
            if callable(create_fn):
                trial = await create_fn(config)
            else:
                trial = trial_cls(config)
            if is_terminus:
                _bind_host_llm_api_key(trial, proxy.api_key)
            result = await trial.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Harbor trial %s failed before producing a TrialResult: %s",
                getattr(config, "trial_name", "<unknown>"),
                exc,
                exc_info=True,
            )
            return EpisodeOutcome(
                status="env_error",
                reward=None,
                reason=f"{type(exc).__name__}: {exc}",
                metadata={
                    "harbor_trial_name": getattr(config, "trial_name", None),
                    "harbor_agent": effective_agent
                    or self.agent_name
                    or self.agent_import_path,
                    "harbor_environment": effective_environment,
                },
            )
        finally:
            if scoped_api_key_env_var is not None:
                os.environ.pop(scoped_api_key_env_var, None)

        return self._result_to_outcome(
            result,
            effective_agent=effective_agent,
            effective_environment=effective_environment,
        )

    async def aclose(self) -> None:
        """Each Harbor trial manages and tears down its own sandbox."""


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
            "Harbor tasks directory is required: pass `tasks_dir` or export "
            "HARBOR_TASKS_DIR."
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
