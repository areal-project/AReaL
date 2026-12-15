# SPDX-License-Identifier: Apache-2.0

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from types import TracebackType
from typing import Any, Literal, Protocol, Self

from areal.api.env_api import EpisodeOutcome, ProxyEndpoint

Decide = Callable[[Any], Awaitable[tuple[str, Any]]]
RewardMode = Literal["episode", "dense"]
MissingRewardPolicy = Literal["reject", "ignore", "zero", "terminal_fallback"]
TruncationPolicy = Literal["drop", "retain_terminal", "retain_zero"]


@dataclass(slots=True)
class StepResult:
    """Environment outcome for the action just taken."""

    observation: Any
    reward: float | None = None
    terminated: bool = False
    truncated: bool = False
    stop_reason: str | None = None
    error: str | None = None
    info: dict[str, Any] = field(default_factory=dict)


class StepSession(Protocol):
    """One rollout's environment lease, managed with ``async with``."""

    async def reset(self, seed: int | None = None, **kwargs: Any) -> Any: ...

    async def step(self, action: Any) -> StepResult: ...

    async def aclose(self) -> None: ...

    async def __aenter__(self) -> Self: ...

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None: ...


class StepSessionFactory(Protocol):
    """Allocate an independent session for each rollout."""

    async def acquire(self, task_data: Mapping[str, Any]) -> StepSession: ...


class EnvRolloutRejected(RuntimeError):
    """A rollout policy declined to export the episode for training."""


@dataclass(slots=True)
class EnvRolloutResult:
    """Environment outcome and reward in the form consumed by the proxy."""

    reward: float | dict[str, float] | None
    turns: int
    terminated: bool
    truncated: bool
    stop_reason: str | None
    terminal_reward_omitted: bool = False

    def proxy_reward(self) -> float | dict[str, float]:
        if self.reward is None:
            raise EnvRolloutRejected(
                f"Environment rollout was dropped (truncated={self.truncated}, "
                f"stop_reason={self.stop_reason!r})"
            )
        return self.reward


def _resolve_rewards(
    rewards: dict[str, float | None],
    reward_mode: RewardMode,
    missing_reward_policy: MissingRewardPolicy,
) -> float | dict[str, float] | None:
    terminal_reward = rewards[next(reversed(rewards))]
    if reward_mode == "episode":
        return terminal_reward

    dense = {}
    for completion_id, reward in rewards.items():
        if reward is not None:
            dense[completion_id] = reward
        elif missing_reward_policy == "zero":
            dense[completion_id] = 0.0
        elif (
            missing_reward_policy == "terminal_fallback" and terminal_reward is not None
        ):
            dense[completion_id] = terminal_reward
        elif missing_reward_policy != "ignore":
            return None
    return dense


async def run_environment(
    session_factory: StepSessionFactory,
    task_data: Mapping[str, Any],
    decide: Decide,
    *,
    max_turns: int,
    reward_mode: RewardMode = "episode",
    missing_reward_policy: MissingRewardPolicy = "reject",
    truncation_policy: TruncationPolicy = "drop",
    seed: int | None = None,
    reset_kwargs: Mapping[str, Any] | None = None,
) -> EnvRolloutResult:
    """Run one session and associate each reward with its generating completion.

    ``episode`` uses the final step's reward. Callers passing a ``dense`` reward
    map to the proxy must use individual export, which handles omitted assignments
    during reward discounting. ``ignore`` omits missing entries, returning an empty
    map if every entry is missing. ``terminal_fallback`` fills missing entries with
    the final step's reward when available.

    ``retain_terminal`` requires a reward on the last step of a truncated episode.
    ``retain_zero`` assigns zero to that step and still applies the missing-reward
    policy to earlier dense steps.
    """
    if max_turns < 1:
        raise ValueError("max_turns must be positive")
    if reward_mode not in ("episode", "dense"):
        raise ValueError(f"Unknown reward mode: {reward_mode!r}")
    if missing_reward_policy not in ("reject", "ignore", "zero", "terminal_fallback"):
        raise ValueError(f"Unknown missing reward policy: {missing_reward_policy!r}")
    if truncation_policy not in ("drop", "retain_terminal", "retain_zero"):
        raise ValueError(f"Unknown truncation policy: {truncation_policy!r}")

    extra_reset = dict(reset_kwargs) if reset_kwargs else {}
    if "seed" in extra_reset:
        kw_seed = extra_reset.pop("seed")
        if kw_seed is not None:
            kw_seed_int = int(kw_seed)
            if seed is not None and seed != kw_seed_int:
                raise ValueError(
                    f"Conflicting 'seed' values in seed={seed!r} and "
                    f"reset_kwargs['seed']={kw_seed!r}"
                )
            seed = kw_seed_int

    rewards: dict[str, float | None] = {}
    async with await session_factory.acquire(task_data) as session:
        observation = (
            await session.reset(seed=seed, **extra_reset)
            if extra_reset
            else await session.reset(seed=seed)
        )
        for _ in range(max_turns):
            completion_id, action = await decide(observation)
            if completion_id in rewards:
                raise ValueError(f"Duplicate completion ID: {completion_id!r}")
            step = await session.step(action)
            if step.error is not None:
                raise RuntimeError(f"Environment step failed: {step.error}")
            if step.reward is not None and not isfinite(step.reward):
                raise ValueError("Environment reward must be finite")
            rewards[completion_id] = None if step.reward is None else float(step.reward)
            if step.terminated or step.truncated:
                break
            observation = step.observation

    terminated = step.terminated
    truncated = step.truncated or not terminated
    stop_reason = step.stop_reason if terminated or step.truncated else "max_turns"
    rewards_for_proxy = None
    if not truncated or truncation_policy != "drop":
        if truncated and truncation_policy == "retain_zero":
            rewards[completion_id] = 0.0
        if not truncated or rewards[completion_id] is not None:
            rewards_for_proxy = _resolve_rewards(
                rewards, reward_mode, missing_reward_policy
            )
    terminal_reward_omitted = (
        isinstance(rewards_for_proxy, dict) and completion_id not in rewards_for_proxy
    )
    return EnvRolloutResult(
        rewards_for_proxy,
        len(rewards),
        terminated,
        truncated,
        stop_reason,
        terminal_reward_omitted=terminal_reward_omitted,
    )


class StepEnvAdapter:
    """Run a step environment through the episode-level backend interface."""

    def __init__(
        self,
        name: str,
        session_factory: StepSessionFactory,
        decide_factory: Callable[[dict[str, Any], ProxyEndpoint], Decide],
        *,
        max_turns: int,
        reward_mode: RewardMode = "episode",
        truncation_policy: TruncationPolicy = "drop",
        missing_reward_policy: MissingRewardPolicy = "reject",
        reset_kwargs_fn: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    ):
        self.name = name
        self._session_factory = session_factory
        self._decide_factory = decide_factory
        self._max_turns = max_turns
        self._reward_mode = reward_mode
        self._truncation_policy = truncation_policy
        self._missing_reward_policy = missing_reward_policy
        self._reset_kwargs_fn = reset_kwargs_fn

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        if self._reward_mode == "dense" and proxy.export_style != "individual":
            raise ValueError(
                'Dense environment rewards require export_style="individual"'
            )

        seed: int | None = None
        extra_reset_kwargs: dict[str, Any] | None = None
        if self._reset_kwargs_fn is not None:
            raw_kwargs = dict(self._reset_kwargs_fn(task))
            raw_seed = raw_kwargs.pop("seed", None)
            seed = int(raw_seed) if raw_seed is not None else None
            extra_reset_kwargs = raw_kwargs or None

        result = await run_environment(
            self._session_factory,
            task,
            self._decide_factory(task, proxy),
            max_turns=self._max_turns,
            reward_mode=self._reward_mode,
            truncation_policy=self._truncation_policy,
            missing_reward_policy=self._missing_reward_policy,
            seed=seed,
            reset_kwargs=extra_reset_kwargs,
        )
        reason = result.stop_reason
        if result.reward is None and not reason:
            reason = "rollout_rejected"
        metadata: dict[str, Any] = {
            "env_terminated": result.terminated,
            "env_truncated": result.truncated,
            "env_stop_reason": result.stop_reason,
        }
        if result.terminal_reward_omitted:
            metadata["env_terminal_reward"] = 0.0
        return EpisodeOutcome(
            status="env_error" if result.reward is None else "ok",
            reward=result.reward,
            reason=reason,
            metrics={"env_truncated": float(result.truncated)},
            metadata=metadata,
        )

    async def aclose(self) -> None:
        """Each rollout closes its own session."""
