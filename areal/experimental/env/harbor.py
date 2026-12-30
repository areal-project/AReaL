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
import importlib
import math
import os
import re
import sys
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

import yaml

from areal.api.env_api import EpisodeOutcome, ProxyEndpoint
from areal.utils.logging import getLogger

logger = getLogger("HarborBackend")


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
        ``"e2b"``, ``"opensandbox"``, ``"gke"``, etc.). Mutually exclusive with
        ``environment_import_path``.
    environment_import_path:
        Optional custom Harbor ``BaseEnvironment`` import path
        (``pkg.mod:ClassName``).
    proxy_bridge_import_path:
        Optional per-episode proxy bridge import path (``pkg.mod:ClassName`` or
        ``pkg.mod.ClassName``). When configured, the instantiated bridge must
        expose ``bind(proxy, *, model=None)`` returning an async context manager
        that yields ``(effective_proxy, effective_model)`` and cleans up any
        ephemeral route on exit, plus an optional ``aclose()`` coroutine.
    proxy_bridge_kwargs:
        Optional keyword arguments forwarded when instantiating
        ``proxy_bridge_import_path``.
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
    reward_weights:
        Optional weighted sum over named verifier metrics, taking precedence over
        ``reward_key``. Every configured component must have a finite grade. No
        normalization is applied. An empty mapping preserves the default selector.
    reward_aggregation:
        Fallback policy when ``reward_key`` is absent from a multi-metric
        ``rewards`` dict: ``"strict"`` (default) rejects ambiguous multi-metric
        outputs as unscored instead of averaging unrelated metrics; ``"mean"``
        averages all finite numeric metrics. When ``reward_key`` is explicitly
        present with an invalid (non-finite / non-numeric) value, the episode
        is always rejected regardless of ``reward_aggregation``.
    inject_proxy_env:
        Inject ``OPENAI_*`` / ``ANTHROPIC_*`` / ``AREAL_SESSION_ID`` into
        ``AgentConfig.env`` for in-sandbox LLM harnesses (such as ``codex`` or
        ``claude-code``). Ignored for host-side Terminus agents so host
        credentials are never exposed to task shell commands.
    """

    name = "harbor"

    _UNSET: Any = object()
    _DEFAULT_AGENT_NAME = "terminus-2"
    _DEFAULT_ENVIRONMENT_TYPE = "docker"
    _DEFAULT_TRIALS_DIR = "/tmp/areal/harbor_trials"
    _DEFAULT_TIMEOUT_MULTIPLIER = 1.0
    _DEFAULT_DELETE_ENVIRONMENT = True
    _DEFAULT_FORCE_BUILD = False
    _VALID_REWARD_AGGREGATIONS = frozenset({"strict", "mean"})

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

    def __init__(
        self,
        *,
        agent_name: str | None = _UNSET,
        agent_import_path: str | None = None,
        model: str | None = None,
        environment_type: str | None = _UNSET,
        environment_import_path: str | None = None,
        proxy_bridge_import_path: str | None = None,
        proxy_bridge_kwargs: Mapping[str, Any] | None = None,
        trials_dir: str | Path = _UNSET,
        timeout_multiplier: float = _UNSET,
        override_timeout_sec: float | None = None,
        override_cpus: int | None = None,
        override_memory_mb: int | None = None,
        override_storage_mb: int | None = None,
        delete_environment: bool = _UNSET,
        force_build: bool = _UNSET,
        agent_kwargs: Mapping[str, Any] | None = None,
        terminus_kwargs: Mapping[str, Any] | None = None,
        agent_env: Mapping[str, str] | None = None,
        environment_kwargs: Mapping[str, Any] | None = None,
        environment_env: Mapping[str, str] | None = None,
        trial_config_path: str | Path | None = None,
        reward_key: str = "reward",
        reward_weights: Mapping[str, float] | None = None,
        reward_aggregation: Literal["strict", "mean"] = "strict",
        inject_proxy_env: bool = True,
        inject_extra_allowed_hosts: bool = True,
    ) -> None:
        if override_cpus is not None and (
            isinstance(override_cpus, bool)
            or not isinstance(override_cpus, int)
            or override_cpus <= 0
        ):
            raise ValueError(
                f"override_cpus must be a positive int or None, got {override_cpus!r}"
            )
        if reward_aggregation not in self._VALID_REWARD_AGGREGATIONS:
            raise ValueError(
                "reward_aggregation must be 'strict' or 'mean', "
                f"got {reward_aggregation!r}"
            )

        explicit_agent_name = agent_name is not self._UNSET and agent_name is not None
        if explicit_agent_name and agent_import_path is not None:
            raise ValueError(
                "Cannot specify both 'agent_name' and 'agent_import_path'; "
                "provide only one agent selector."
            )

        explicit_env_type = (
            environment_type is not self._UNSET and environment_type is not None
        )
        if explicit_env_type and environment_import_path is not None:
            raise ValueError(
                "Cannot specify both 'environment_type' and 'environment_import_path'; "
                "provide only one environment selector."
            )

        self.trial_config_path = (
            str(trial_config_path) if trial_config_path is not None else None
        )
        # Preload at construction time so run_episode never performs blocking
        # filesystem reads on the async rollout event loop.
        self._base_trial_config = self._load_base_trial_config(self.trial_config_path)
        base_agent = self._base_trial_config.get("agent") or {}
        base_env = self._base_trial_config.get("environment") or {}

        # Preserve base trial_config_path values when constructor kwargs are omitted;
        # apply defaults only when neither explicit arg nor base config supplies one.
        # An explicit agent_import_path clears any inherited agent.name (and vice versa).
        if agent_import_path is not None:
            resolved_agent_name = None
            resolved_agent_import_path: str | None = agent_import_path
        elif explicit_agent_name:
            resolved_agent_name = agent_name
            resolved_agent_import_path = None
        elif agent_name is None:
            resolved_agent_name = None
            resolved_agent_import_path = base_agent.get("import_path")
        elif base_agent.get("name") is not None:
            resolved_agent_name = base_agent["name"]
            resolved_agent_import_path = None
        elif base_agent.get("import_path") is not None:
            resolved_agent_name = None
            resolved_agent_import_path = base_agent["import_path"]
        else:
            resolved_agent_name = self._DEFAULT_AGENT_NAME
            resolved_agent_import_path = None

        if environment_import_path is not None:
            resolved_env_type: str | None = None
            resolved_env_import_path: str | None = environment_import_path
        elif explicit_env_type:
            resolved_env_type = str(environment_type)
            resolved_env_import_path = None
        elif environment_type is None:
            resolved_env_type = None
            resolved_env_import_path = base_env.get("import_path")
        elif base_env.get("type") is not None:
            resolved_env_type = str(base_env["type"])
            resolved_env_import_path = None
        elif base_env.get("import_path") is not None:
            resolved_env_type = None
            resolved_env_import_path = base_env["import_path"]
        else:
            resolved_env_type = self._DEFAULT_ENVIRONMENT_TYPE
            resolved_env_import_path = None

        if trials_dir is self._UNSET:
            resolved_trials_dir = str(
                self._base_trial_config.get("trials_dir") or self._DEFAULT_TRIALS_DIR
            )
        else:
            resolved_trials_dir = str(trials_dir)

        if timeout_multiplier is self._UNSET:
            base_tm = self._base_trial_config.get("timeout_multiplier")
            resolved_timeout_multiplier = float(
                base_tm if base_tm is not None else self._DEFAULT_TIMEOUT_MULTIPLIER
            )
        else:
            resolved_timeout_multiplier = float(timeout_multiplier)

        if delete_environment is self._UNSET:
            base_delete = base_env.get("delete")
            resolved_delete_environment = bool(
                base_delete
                if base_delete is not None
                else self._DEFAULT_DELETE_ENVIRONMENT
            )
        else:
            resolved_delete_environment = bool(delete_environment)

        if force_build is self._UNSET:
            base_force_build = base_env.get("force_build")
            resolved_force_build = bool(
                base_force_build
                if base_force_build is not None
                else self._DEFAULT_FORCE_BUILD
            )
        else:
            resolved_force_build = bool(force_build)

        self.agent_name = resolved_agent_name
        self.agent_import_path = resolved_agent_import_path
        self.model = model
        self.environment_type = resolved_env_type
        self.environment_import_path = resolved_env_import_path
        self.proxy_bridge_import_path = (
            str(proxy_bridge_import_path).strip()
            if proxy_bridge_import_path is not None
            and str(proxy_bridge_import_path).strip()
            else None
        )
        self.proxy_bridge_kwargs = copy.deepcopy(dict(proxy_bridge_kwargs or {}))
        self._proxy_bridge: Any = None
        self.trials_dir = resolved_trials_dir
        self.timeout_multiplier = resolved_timeout_multiplier
        self.override_timeout_sec = override_timeout_sec
        self.override_cpus = override_cpus
        self.override_memory_mb = override_memory_mb
        self.override_storage_mb = override_storage_mb
        self.delete_environment = resolved_delete_environment
        self.force_build = resolved_force_build
        self.agent_kwargs = copy.deepcopy(dict(agent_kwargs or {}))
        self.terminus_kwargs = copy.deepcopy(dict(terminus_kwargs or {}))
        self.agent_env = {str(k): str(v) for k, v in (agent_env or {}).items()}
        self.environment_kwargs = copy.deepcopy(dict(environment_kwargs or {}))
        self.environment_env = {
            str(k): str(v) for k, v in (environment_env or {}).items()
        }
        self.reward_weights = dict(reward_weights or {})
        for key, weight in self.reward_weights.items():
            if (
                not isinstance(key, str)
                or not key.strip()
                or isinstance(weight, bool)
                or not isinstance(weight, (int, float))
                or not math.isfinite(weight)
            ):
                raise ValueError(
                    "reward_weights must map named metrics to finite numbers"
                )
        self.reward_key = reward_key
        self.reward_aggregation = reward_aggregation
        self.inject_proxy_env = bool(inject_proxy_env)
        self.inject_extra_allowed_hosts = bool(inject_extra_allowed_hosts)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_proxy_bridge"] = None
        return state

    @staticmethod
    def _import_object(import_path: str) -> Any:
        raw = import_path.strip()
        if ":" in raw:
            module_name, attr_name = raw.split(":", 1)
        elif "." in raw:
            module_name, attr_name = raw.rsplit(".", 1)
        else:
            raise ValueError(
                f"Invalid import path {import_path!r}; expected 'pkg.mod:ClassName' or 'pkg.mod.ClassName'."
            )
        module = importlib.import_module(module_name)
        obj: Any = module
        for part in attr_name.split("."):
            obj = getattr(obj, part)
        return obj

    def _get_proxy_bridge(self) -> Any:
        if self._proxy_bridge is None:
            assert self.proxy_bridge_import_path is not None
            bridge_cls = self._import_object(self.proxy_bridge_import_path)
            self._proxy_bridge = bridge_cls(**copy.deepcopy(self.proxy_bridge_kwargs))
        return self._proxy_bridge

    def _resolve_agent_selector(
        self, task: Mapping[str, Any]
    ) -> tuple[str | None, str | None]:
        task_agent_name = task.get("agent_name")
        task_agent_import_path = task.get("agent_import_path")
        if task_agent_name is not None and task_agent_import_path is not None:
            raise ValueError(
                "Harbor task dict cannot specify both 'agent_name' and "
                "'agent_import_path'."
            )
        if task_agent_name is not None:
            return str(task_agent_name), None
        if task_agent_import_path is not None:
            return None, str(task_agent_import_path)
        return self.agent_name, self.agent_import_path

    def _resolve_requested_model(self, task: Mapping[str, Any]) -> str | None:
        if task.get("model") is not None:
            return str(task["model"])
        if self.model is not None:
            return str(self.model)
        base_agent = self._base_trial_config.get("agent") or {}
        base_model = base_agent.get("model_name")
        return str(base_model) if base_model is not None else None

    @asynccontextmanager
    async def _bind_proxy(
        self,
        task: Mapping[str, Any],
        proxy: ProxyEndpoint,
    ) -> AsyncIterator[tuple[ProxyEndpoint, str | None]]:
        effective_agent_name, _ = self._resolve_agent_selector(task)
        is_non_llm = (
            isinstance(effective_agent_name, str)
            and effective_agent_name.lower() in self._NON_LLM_AGENTS
        )
        if self.proxy_bridge_import_path is None or is_non_llm:
            yield proxy, None
            return
        bridge = self._get_proxy_bridge()
        requested_model = self._resolve_requested_model(task)
        async with bridge.bind(proxy, model=requested_model) as bound:
            effective_proxy, bridged_model = bound
            yield effective_proxy, bridged_model

    @classmethod
    def is_terminus_agent(cls, agent_name: str | None) -> bool:
        """Return True if *agent_name* refers to a host-side Harbor Terminus harness."""
        return (
            isinstance(agent_name, str) and agent_name.lower() in cls._TERMINUS_AGENTS
        )

    @staticmethod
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

    @classmethod
    def _sanitize_token(cls, value: str, *, max_len: int = 32) -> str:
        cleaned = cls._SAFE_NAME_RE.sub("-", value).strip("-.")
        return (cleaned or "task")[:max_len]

    @staticmethod
    def _extract_host(base_url: str) -> str | None:
        try:
            parsed = urlparse(base_url)
        except ValueError:
            return None
        return parsed.hostname

    @staticmethod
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

    @classmethod
    def _merge_nested_dicts(
        cls, base: Mapping[str, Any], override: Mapping[str, Any]
    ) -> dict[str, Any]:
        merged: dict[str, Any] = copy.deepcopy(dict(base))
        for key, val in override.items():
            if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
                merged[key] = cls._merge_nested_dicts(merged[key], val)
            else:
                merged[key] = copy.deepcopy(val)
        return merged

    @classmethod
    def _validate_no_reserved_proxy_overrides(
        cls,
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
            for key in cls._RESERVED_TERMINUS_KWARGS:
                if key in agent_kwargs and agent_kwargs[key] is not None:
                    raise ValueError(
                        f"Harbor agent_kwargs[{key!r}] is managed per episode by "
                        f"HarborBackend and cannot be overridden."
                    )
            llm_kwargs = agent_kwargs.get("llm_kwargs")
            if (
                isinstance(llm_kwargs, Mapping)
                and llm_kwargs.get("api_key") is not None
            ):
                raise ValueError(
                    "Harbor agent_kwargs['llm_kwargs']['api_key'] is managed per episode "
                    "by HarborBackend and must not be set in config (doing so would "
                    "serialize credentials into Harbor trial artifacts)."
                )
        elif inject_proxy_env:
            conflicting = sorted(cls._RESERVED_PROXY_ENV_KEYS.intersection(agent_env))
            if conflicting:
                raise ValueError(
                    "Harbor agent_env cannot override proxy-managed keys when "
                    f"inject_proxy_env=True: {', '.join(conflicting)}"
                )

    @staticmethod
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
        self, rewards: Mapping[str, Any] | None
    ) -> tuple[float | None, dict[str, float], bool]:
        """Extract ``(primary_reward, numeric_rewards, reward_rejected)``.

        ``reward_rejected`` is ``True`` only when the verifier produced a
        non-empty ``rewards`` payload that was invalid (non-numeric / non-finite
        primary key, no finite numeric values) or ambiguous (multiple numeric
        metrics without ``reward_key`` under ``strict`` mode). An absent or
        empty ``rewards`` payload returns ``reward_rejected=False`` so callers
        can distinguish an unscored timeout from a broken verifier.
        """
        if rewards is None:
            return None, {}, False
        if not isinstance(rewards, Mapping):
            return None, {}, True
        if not rewards:
            return None, {}, False

        numeric_rewards: dict[str, float] = {}
        raw_has_reward_key = False
        for key, val in rewards.items():
            key_str = str(key)
            if key_str == self.reward_key:
                raw_has_reward_key = True
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                continue
            fval = float(val)
            if math.isfinite(fval):
                numeric_rewards[key_str] = fval

        if self.reward_weights:
            if not self.reward_weights.keys() <= numeric_rewards.keys():
                return None, numeric_rewards, True
            weighted = sum(
                weight * numeric_rewards[key]
                for key, weight in self.reward_weights.items()
            )
            if not math.isfinite(weighted):
                return None, numeric_rewards, True
            return weighted, numeric_rewards, False

        # If the configured primary reward key was explicitly emitted with an
        # invalid (non-finite / non-numeric) value, never substitute another metric.
        if raw_has_reward_key:
            primary = numeric_rewards.get(self.reward_key)
            return primary, numeric_rewards, primary is None

        if not numeric_rewards:
            return None, {}, True

        if len(numeric_rewards) == 1:
            return next(iter(numeric_rewards.values())), numeric_rewards, False

        if self.reward_aggregation == "mean":
            return (
                sum(numeric_rewards.values()) / len(numeric_rewards),
                numeric_rewards,
                False,
            )

        # Strict mode: refuse to silently average multi-metric outputs with
        # potentially unrelated semantics or scales when reward_key is absent.
        return None, numeric_rewards, True

    @staticmethod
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

    @staticmethod
    def _collect_exceptions(result: Any) -> list[Any]:
        recorded_fn = getattr(result, "recorded_exceptions", None)
        if callable(recorded_fn):
            excs = recorded_fn()
            if excs:
                return list(excs)
        exc = getattr(result, "exception_info", None)
        return [exc] if exc is not None else []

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
        model_override: str | None = None,
    ) -> tuple[Any, str | None, bool, str | None, str]:
        base_cfg = copy.deepcopy(self._base_trial_config)
        task_dict, task_label = self._build_task_dict(task)
        trial_name = (
            f"{self._sanitize_token(task_label)}-"
            f"{self._sanitize_token(proxy.session_id, max_len=24)}-"
            f"{uuid4().hex[:8]}"
        )

        # ---- AgentConfig ----
        agent_dict = copy.deepcopy(base_cfg.get("agent") or {})
        effective_agent_name, effective_import_path = self._resolve_agent_selector(task)

        if effective_agent_name is not None:
            agent_dict["name"] = effective_agent_name
            agent_dict.pop("import_path", None)
        elif effective_import_path is not None:
            agent_dict.pop("name", None)
            agent_dict["import_path"] = effective_import_path
        else:
            agent_dict.pop("name", None)
            agent_dict.pop("import_path", None)
        if self.override_timeout_sec is not None:
            agent_dict["override_timeout_sec"] = self.override_timeout_sec

        effective_model = (
            model_override
            if model_override is not None
            else (
                task.get("model")
                if task.get("model") is not None
                else (
                    self.model
                    if self.model is not None
                    else agent_dict.get("model_name")
                )
            )
        )
        is_non_llm = (
            isinstance(effective_agent_name, str)
            and effective_agent_name.lower() in self._NON_LLM_AGENTS
        )
        is_terminus = self.is_terminus_agent(effective_agent_name)
        if not is_non_llm and effective_model is not None:
            agent_dict["model_name"] = str(effective_model)

        agent_fields = getattr(agent_config_cls, "model_fields", {})
        base_agent_kwargs = copy.deepcopy(agent_dict.get("kwargs") or {})
        if is_terminus and self.terminus_kwargs:
            merged_agent_kwargs = self._merge_nested_dicts(
                self.terminus_kwargs, base_agent_kwargs
            )
            merged_agent_kwargs = self._merge_nested_dicts(
                merged_agent_kwargs, self.agent_kwargs
            )
        else:
            merged_agent_kwargs = self._merge_nested_dicts(
                base_agent_kwargs, self.agent_kwargs
            )

        base_agent_env = {
            str(k): str(v) for k, v in (agent_dict.get("env") or {}).items()
        }
        explicit_agent_env = {**base_agent_env, **self.agent_env}

        scoped_api_key_env_var: str | None = None
        if not is_non_llm:
            self._validate_no_reserved_proxy_overrides(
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

            if (
                self.inject_extra_allowed_hosts
                and "extra_allowed_hosts" in agent_fields
            ):
                host = self._extract_host(proxy.base_url)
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
        task_env_type = task.get("environment_type")
        task_env_import_path = task.get("environment_import_path")
        if task_env_type is not None and task_env_import_path is not None:
            raise ValueError(
                "Harbor task dict cannot specify both 'environment_type' and "
                "'environment_import_path'."
            )
        if task_env_type is not None:
            effective_env_type: str | None = str(task_env_type)
            effective_env_import_path: str | None = None
        elif task_env_import_path is not None:
            effective_env_type = None
            effective_env_import_path = str(task_env_import_path)
        else:
            effective_env_type = self.environment_type
            effective_env_import_path = self.environment_import_path

        if effective_env_import_path is not None:
            env_dict.pop("type", None)
            env_dict["import_path"] = effective_env_import_path
        elif effective_env_type is not None:
            env_dict["type"] = effective_env_type
            env_dict.pop("import_path", None)
        else:
            env_dict.pop("type", None)
            env_dict.pop("import_path", None)

        effective_env_label = (
            effective_env_type
            or effective_env_import_path
            or self._DEFAULT_ENVIRONMENT_TYPE
        )
        env_dict["delete"] = self.delete_environment
        env_dict["force_build"] = self.force_build
        if self.override_cpus is not None:
            env_dict["override_cpus"] = self.override_cpus
        if self.override_memory_mb is not None:
            env_dict["override_memory_mb"] = self.override_memory_mb
        if self.override_storage_mb is not None:
            env_dict["override_storage_mb"] = self.override_storage_mb
        merged_env_kwargs = self._merge_nested_dicts(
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
            effective_agent_name or effective_import_path,
            effective_env_label,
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
        primary_reward, all_rewards, reward_rejected = self._extract_reward(raw_rewards)

        exceptions = self._collect_exceptions(result)
        parsed_exceptions: list[tuple[str | None, str | None]] = [
            (
                str(getattr(exc, "exception_type", "")) or None,
                str(getattr(exc, "exception_message", "")) or None,
            )
            for exc in exceptions
        ]
        non_model_exceptions = [
            (etype, emsg)
            for etype, emsg in parsed_exceptions
            if etype not in self._MODEL_ERROR_TYPES
        ]
        has_non_model_exc = bool(non_model_exceptions)

        # Prefer the first non-model (infrastructure) exception when reporting
        # failures so infra errors following a timeout are never masked.
        if non_model_exceptions:
            exc_type, exc_msg = non_model_exceptions[0]
        elif parsed_exceptions:
            exc_type, exc_msg = parsed_exceptions[0]
        else:
            exc_type, exc_msg = None, None

        # Harbor >= 0.28 sets ``reward_valid`` explicitly. Harbor 0.23 does not,
        # and SingleStepTrial still runs the verifier after NonZeroAgentExitCodeError
        # (including auth/network errors). Only accept a score alongside exceptions
        # when Harbor explicitly marks it valid or when every recorded exception
        # is a graded model-limit error (e.g. AgentTimeoutError).
        reward_valid = getattr(result, "reward_valid", None)
        if primary_reward is None or reward_valid is False:
            has_valid_reward = False
        elif reward_valid is True:
            has_valid_reward = True
        else:
            has_valid_reward = not has_non_model_exc

        metrics: dict[str, float] = {}
        for key, val in all_rewards.items():
            metrics[f"harbor_reward_{key}"] = val
        for field_name in (
            "environment_setup",
            "agent_setup",
            "agent_execution",
            "verifier",
        ):
            secs = self._timing_seconds(getattr(result, field_name, None))
            if secs is not None:
                metrics[f"harbor_{field_name}_seconds"] = secs

        metadata: dict[str, Any] = {
            "harbor_trial_name": getattr(result, "trial_name", None),
            "harbor_trial_uri": getattr(result, "trial_uri", None),
            "harbor_task_name": getattr(result, "task_name", None),
            "harbor_agent": effective_agent
            or self.agent_name
            or self.agent_import_path,
            "harbor_environment": effective_environment
            or self.environment_type
            or self.environment_import_path,
        }
        if exc_type is not None:
            metadata["harbor_exception_type"] = exc_type
        if exc_msg is not None:
            metadata["harbor_exception_message"] = exc_msg
        if len(parsed_exceptions) > 1:
            metadata["harbor_exception_types"] = [
                etype for etype, _ in parsed_exceptions if etype is not None
            ]

        if has_valid_reward:
            return EpisodeOutcome(
                status="ok",
                reward=primary_reward,
                reason=exc_type,
                metrics=metrics,
                metadata=metadata,
            )

        if reward_rejected:
            return EpisodeOutcome(
                status="env_error",
                reward=None,
                reason=(
                    exc_type
                    if has_non_model_exc and exc_type
                    else "invalid_verifier_reward"
                ),
                metrics=metrics,
                metadata=metadata,
            )

        if parsed_exceptions and not has_non_model_exc:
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
            self._import_harbor()
        )
        config: Any = None
        effective_agent: str | None = self.agent_name or self.agent_import_path
        effective_environment: str | None = (
            self.environment_type or self.environment_import_path
        )
        bridge_cm = self._bind_proxy(task, proxy)
        try:
            effective_proxy, bridged_model = await bridge_cm.__aenter__()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Harbor proxy bridge bind failed before starting trial: %s",
                exc,
                exc_info=True,
            )
            return EpisodeOutcome(
                status="env_error",
                reward=None,
                reason=f"{type(exc).__name__}: {exc}",
                metadata={
                    "harbor_trial_name": None,
                    "harbor_agent": effective_agent,
                    "harbor_environment": effective_environment,
                },
            )

        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            (
                config,
                scoped_api_key_env_var,
                is_terminus,
                effective_agent,
                effective_environment,
            ) = self._build_trial_config(
                task,
                effective_proxy,
                trial_config_cls=trial_cfg_cls,
                agent_config_cls=agent_cfg_cls,
                env_config_cls=env_cfg_cls,
                task_config_cls=task_cfg_cls,
                model_override=bridged_model,
            )

            if scoped_api_key_env_var is not None:
                os.environ[scoped_api_key_env_var] = effective_proxy.api_key

            try:
                create_fn = getattr(trial_cls, "create", None)
                if callable(create_fn):
                    trial = await create_fn(config)
                else:
                    trial = trial_cls(config)
                if is_terminus:
                    self._bind_host_llm_api_key(trial, effective_proxy.api_key)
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
        except BaseException:
            exc_info = sys.exc_info()
            raise
        finally:
            await bridge_cm.__aexit__(*exc_info)

        outcome = self._result_to_outcome(
            result,
            effective_agent=effective_agent,
            effective_environment=effective_environment,
        )

        if task.get("task_id") is not None:
            outcome.metadata["harbor_task_id"] = str(task["task_id"])
        if task.get("manifest_index") is not None:
            outcome.metadata["harbor_manifest_index"] = int(task["manifest_index"])
        return outcome

    def get_episode_reward_for_export(
        self, data: dict[str, Any], reward: float, *, export_style: str
    ) -> float | None:
        """Opt concat exports into episode-level reward propagation.

        Harbor grades the workspace once at episode end; propagating the
        terminal reward keeps every split concat segment (for example, across
        context compaction or auxiliary requests) and its normalization
        reference consistent.
        """
        return reward if export_style == "concat" and math.isfinite(reward) else None

    def get_failure_reward_for_export(
        self, data: dict[str, Any], *, export_style: str
    ) -> float | None:
        """Propagate zero reward across concat segments on recovered model failures."""
        return 0.0 if export_style == "concat" else None

    def get_response_validation_policy_for_export(
        self, data: dict[str, Any], reward: float, *, export_style: str
    ) -> Literal["artifact_reward", "final_response"]:
        """Trust graded workspace artifacts even if the final turn has no text."""
        if (
            self.get_episode_reward_for_export(data, reward, export_style=export_style)
            is not None
        ):
            return "artifact_reward"
        return "final_response"

    def get_deduplicate_shared_ancestors_for_export(
        self, data: dict[str, Any], *, export_style: str
    ) -> bool:
        """Mask shared-ancestor prefixes on sibling leaves during concat export."""
        del data
        return export_style == "concat"

    async def aclose(self) -> None:
        """Close any shared proxy bridge; each Harbor trial tears down its own sandbox."""
        bridge = self._proxy_bridge
        self._proxy_bridge = None
        if bridge is not None:
            aclose_fn = getattr(bridge, "aclose", None)
            if callable(aclose_fn):
                await aclose_fn()
