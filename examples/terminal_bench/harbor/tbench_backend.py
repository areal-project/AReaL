# SPDX-License-Identifier: Apache-2.0
"""Terminal-Bench's agent, verifier and admission policy for the native Harbor backend."""

from __future__ import annotations

import asyncio
import math
import threading
import weakref
from collections.abc import Mapping
from typing import Any, Literal

from areal.api.env_api import EpisodeOutcome, ProxyEndpoint
from areal.experimental.env.harbor import HarborBackend

_CAMEL_AGENT = "examples.terminal_bench.harbor.camel_harbor_agent:CamelHarborAgent"
_TB1_VERIFIER = (
    "examples.terminal_bench.harbor.tb1_pass_ratio_verifier:TB1PassRatioVerifier"
)


class TerminalBenchBackend(HarborBackend):
    """Run Camel on the host and accept only complete binary TB1 verdicts."""

    # Model-limit errors may coexist with a valid grade. Missing timeout grades
    # are rejected below, including on Harbor versions without reward_valid.
    _LIMIT_ERRORS = frozenset(
        {
            "ContextWindowExceededError",
            "ContextLengthExceededError",
            "OutputTokenExceededError",
            "OutputLengthExceededError",
            "AgentSafetyRefusalError",
        }
    )
    _MODEL_ERROR_TYPES = _LIMIT_ERRORS | {
        "AgentTimeoutError",
        "NonZeroAgentExitCodeError",
    }

    # Agents can be constructed separately for each group on a rollout worker.
    _limits: weakref.WeakKeyDictionary[
        asyncio.AbstractEventLoop, dict[int, asyncio.Semaphore]
    ] = weakref.WeakKeyDictionary()
    _streaks: dict[str, int] = {}
    _lock = threading.Lock()

    def __init__(
        self,
        *,
        agent_name: str = "camel-harbor-agent",
        reward_key: str = "all_passed",
        verifier_kwargs: dict[str, Any] | None = None,
        trial_timeout_sec: float = 600,
        max_concurrent_trials: int = 12,
        max_consecutive_unusable_groups: int = 32,
        run_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        if agent_name != "camel-harbor-agent":
            raise ValueError(
                "TerminalBenchBackend requires agent_name=camel-harbor-agent"
            )
        if reward_key != "all_passed" or kwargs.get("reward_weights"):
            raise ValueError(
                "TerminalBenchBackend requires an unweighted all_passed reward"
            )
        if not math.isfinite(trial_timeout_sec) or trial_timeout_sec <= 0:
            raise ValueError("trial_timeout_sec must be positive and finite")
        if max_concurrent_trials < 1 or max_consecutive_unusable_groups < 0:
            raise ValueError("Invalid trial concurrency or unusable group limit")
        super().__init__(
            agent_import_path=_CAMEL_AGENT,
            inject_proxy_env=False,
            reward_key=reward_key,
            **kwargs,
        )
        self.verifier_kwargs = dict(verifier_kwargs or {})
        self.trial_timeout_sec = trial_timeout_sec
        self.max_concurrent_trials = max_concurrent_trials
        self.max_consecutive_unusable_groups = max_consecutive_unusable_groups
        self.run_key = run_key or self.trials_dir

    def _build_trial_config(
        self, task: Mapping[str, Any], proxy: ProxyEndpoint, **classes: Any
    ) -> tuple[Any, None, bool, str, str]:
        if (
            task.get("agent_name") is not None
            or task.get("agent_import_path") is not None
        ):
            raise ValueError("Per-task agents cannot override the TB1 host agent")
        config, _, _, agent, environment = super()._build_trial_config(
            task, proxy, **classes
        )
        if agent != _CAMEL_AGENT:
            raise ValueError("Unexpected agent in the Terminal-Bench trial")
        options = config.agent.kwargs
        if (
            config.agent.env
            or {
                "credential_ref",
                "llm_kwargs",
                "api_base",
                "base_url",
                "api_key",
                "model_api_key_name",
            }
            & options.keys()
        ):
            raise ValueError("TB1 credentials and routing are managed by the session")
        # The base backend normally stages a unique environment variable for
        # installed agents. Camel uses a short-lived host-only handle instead.
        if hasattr(config.agent, "model_api_key_name"):
            config.agent.model_api_key_name = None
        if not hasattr(config.agent, "base_url"):
            options["api_base"] = proxy.base_url
        options["credential_ref"] = task["_credential_ref"]
        options["task_name"] = str(task["task_id"])
        config.verifier.import_path = _TB1_VERIFIER
        config.verifier.kwargs = dict(self.verifier_kwargs)
        if task.get("parser_name"):
            config.verifier.kwargs["parser_name"] = str(task["parser_name"])
        return config, None, False, agent, environment

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        from examples.terminal_bench.harbor.camel_harbor_agent import (
            register_ephemeral_credential,
            release_ephemeral_credential,
        )

        loop = asyncio.get_running_loop()
        with self._lock:
            limits = self._limits.setdefault(loop, {})
            bound = self.max_concurrent_trials
            if bound not in limits:
                limits[bound] = asyncio.Semaphore(bound)
        start = loop.time()
        async with limits[bound]:
            wait = loop.time() - start
            credential = register_ephemeral_credential(proxy.api_key)
            try:
                # Include trial construction in the deadline. Harbor's run()
                # finalizer tears down the environment on cancellation.
                async with asyncio.timeout(self.trial_timeout_sec):
                    outcome = await super().run_episode(
                        {**task, "_credential_ref": credential}, proxy
                    )
            except TimeoutError:
                outcome = EpisodeOutcome(
                    status="env_error", reason="TrialWallClockTimeout"
                )
            finally:
                release_ephemeral_credential(credential)
        outcome.metrics["harbor_semaphore_wait_sec"] = wait
        return outcome

    @classmethod
    def _invalid_trial_reason(cls, result: Any) -> str | None:
        """Check attempted steps even when Harbor omitted them from its aggregate."""
        for part in (result, *(getattr(result, "step_results", None) or [])):
            for exc in cls._collect_exceptions(part):
                kind = getattr(exc, "exception_type", "UnknownError")
                if kind not in cls._MODEL_ERROR_TYPES:
                    return kind or "UnknownError"
            metadata = getattr(getattr(part, "agent_result", None), "metadata", None)
            if isinstance(metadata, Mapping) and metadata.get(
                "harbor_infra_error_code"
            ):
                return str(metadata["harbor_infra_error_code"])
            if getattr(part, "reward_valid", None) is False:
                return "InvalidVerifierReward"
            if part is result:
                continue
            verifier_result = getattr(part, "verifier_result", None)
            if getattr(part, "verifier", None) is None and verifier_result is None:
                continue
            grades = getattr(verifier_result, "rewards", None)
            if not grades:
                return "MissingStepVerifierReward"
            if not isinstance(grades, Mapping) or any(
                isinstance(value, bool)
                or not isinstance(value, (float, int))
                or not math.isfinite(value)
                for value in grades.values()
            ):
                return "InvalidStepVerifierReward"
        return None

    def _result_to_outcome(self, result: Any, **kwargs: Any) -> EpisodeOutcome:
        outcome = super()._result_to_outcome(result, **kwargs)
        reason = self._invalid_trial_reason(result)
        rewards = getattr(getattr(result, "verifier_result", None), "rewards", None)
        # Older Harbor versions can report pre-verifier model limits without
        # a reward validity flag. Keep the proxy's model-only recovery path.
        if (
            not rewards
            and reason is None
            and outcome.status == "model_error"
            and outcome.reason in self._LIMIT_ERRORS
            and getattr(result, "verifier", None) is None
            and getattr(result, "reward_valid", None) is None
        ):
            return outcome

        # The native selector permits a sole numeric field when the primary
        # metric is absent. A diagnostic such as pass_ratio cannot stand in
        # for an authoritative all_passed verdict in this recipe.
        if (
            reason is None
            and outcome.status == "ok"
            and isinstance(rewards, Mapping)
            and rewards.get("all_passed") in (0, 1)
            and all(
                not isinstance(v, bool)
                and isinstance(v, (float, int))
                and math.isfinite(v)
                for v in rewards.values()
            )
        ):
            outcome.metadata["harbor_rewards"] = dict(rewards)
            return outcome

        return EpisodeOutcome(
            status="env_error",
            reason=reason or "MissingOrInvalidBinaryGrade",
            metrics=outcome.metrics,
            metadata=outcome.metadata,
        )

    def record_group_metrics(
        self, data: dict[str, Any], rewards: list[float | None], group_size: int
    ) -> None:
        """Stop repeated empty or singleton groups before the mixed filter runs."""
        limit = self.max_consecutive_unusable_groups
        if not limit:
            return
        usable = sum(value is not None for value in rewards)
        with self._lock:
            if usable >= min(2, group_size):
                self._streaks.pop(self.run_key, None)
                return
            streak = self._streaks.get(self.run_key, 0) + 1
            if streak < limit:
                self._streaks[self.run_key] = streak
                return
            self._streaks.pop(self.run_key, None)
        from areal.infra.workflow_executor import WorkflowContractError

        raise WorkflowContractError(
            f"Terminal-Bench collected {streak} consecutive unusable groups "
            f"(last group had {usable}/{group_size} usable slots)"
        )

    def preserve_reward_on_context_overflow(
        self, outcome: EpisodeOutcome, *, export_style: str
    ) -> bool:
        """Keep a verified TB1 workspace grade for an overflow alone."""
        grade = outcome.metadata.get("harbor_rewards", {}).get("all_passed")
        exceptions = outcome.metadata.get("harbor_exception_types", ())
        context_errors = {"ContextWindowExceededError", "ContextLengthExceededError"}
        return (
            export_style == "concat"
            and outcome.status == "ok"
            and (outcome.reason is None or outcome.reason in context_errors)
            and all(kind in context_errors for kind in exceptions)
            and type(grade) in (float, int)
            and grade in (0, 1)
            and grade == outcome.reward
        )

    def get_episode_reward_for_export(
        self, data: dict[str, Any], reward: float, *, export_style: str
    ) -> float | None:
        return reward if export_style == "concat" and math.isfinite(reward) else None

    def get_response_validation_policy_for_export(
        self, data: dict[str, Any], reward: float, *, export_style: str
    ) -> Literal["artifact_reward", "final_response"]:
        """A final empty assistant turn cannot undo a graded workspace."""
        if (
            self.get_episode_reward_for_export(data, reward, export_style=export_style)
            is not None
        ):
            return "artifact_reward"
        return "final_response"
