# SPDX-License-Identifier: Apache-2.0

"""Rollout response policy, applied after selection and before reward propagation."""

import math
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel

from areal.experimental.openai.cache import ExportValidationError, InteractionCache
from areal.experimental.openai.types import InteractionWithTokenLogpReward

ResponseValidator = Callable[[InteractionWithTokenLogpReward], str | None]
ResponseValidationPolicy = Literal["final_response", "artifact_reward", "all_leaves"]
EPISODE_TERMINAL_FILTERED = "episode_terminal_filtered"


class EpisodeRewardError(ExportValidationError):
    """The requested episode reward cannot be applied to this export."""


def validate_episode_reward(
    style: str, episode_reward: float | None, *, reset_task_reward: bool
) -> None:
    """Validate before waiting for a session or modifying the task score."""
    if episode_reward is None:
        return
    if style != "concat":
        raise EpisodeRewardError("Episode reward assignment requires concat export")
    if not math.isfinite(episode_reward):
        raise EpisodeRewardError("Episode reward must be finite")
    if reset_task_reward and episode_reward != 0.0:
        raise EpisodeRewardError(
            "Task reward reset requires a zero or absent episode reward"
        )


class ExportOptions(BaseModel):
    """Common proxy export policy. Training and legacy evaluation use discounted rewards."""

    discount: float = 1.0
    style: Literal["individual", "concat"] = "individual"
    drop_retry_orphans: bool = False
    is_eval: bool = False
    eval_suite: str | None = None
    collect_eval_scores: bool = False

    @property
    def score_responses(self) -> bool:
        return self.is_eval and self.collect_eval_scores

    @property
    def reward_discount(self) -> float | None:
        # Discounting would replace an unscored answer with a zero.
        return None if self.score_responses else self.discount


def final_response_error(interaction: InteractionWithTokenLogpReward) -> str | None:
    """Require usable text or tools in the retained final assistant response.

    The client records parsing facts, not task success. Reasoning alone is
    allowed by the API but does not satisfy this rollout termination policy.
    Older or external interactions without parsing facts remain unclassified;
    do not infer a model failure from missing metadata.
    """
    facts = (interaction.metadata or {}).get("response_parse")
    if facts is None:
        return None
    if facts["tool_call_parse_failed"]:
        return "invalid_tool_call"
    if not facts["has_content"] and not facts["has_tool_calls"]:
        return "empty_assistant_response"
    return None


def artifact_response_error(interaction: InteractionWithTokenLogpReward) -> str | None:
    """Trust an external artifact score without requiring a final text answer.

    Some artifact Harnesses finish with an auxiliary request, such as a title.
    Its lack of visible text does not invalidate the evaluated artifact.
    Malformed tool calls retain the strict policy's model-failure semantics.
    """
    error = final_response_error(interaction)
    return None if error == "empty_assistant_response" else error


def response_validator_for_policy(
    policy: ResponseValidationPolicy,
) -> ResponseValidator:
    """Resolve an explicit export policy; unknown values must not relax validation."""
    if policy in ("final_response", "all_leaves"):
        return final_response_error
    if policy == "artifact_reward":
        return artifact_response_error
    raise ValueError(f"Unknown response validation policy: {policy!r}")


def _retained_episode_reference(
    interactions: dict[str, InteractionWithTokenLogpReward],
    recorded_id: str | None,
    reward: float | None,
    validate_all_leaves: bool,
) -> float | None:
    """Keep completed branches available for scoring when the terminal was filtered."""
    if reward is None:
        return None
    if recorded_id is None and not validate_all_leaves:
        # Legacy callers can identify the terminal by a unique scored leaf.
        return reward
    if (
        recorded_id is not None
        and recorded_id in interactions
        and (not validate_all_leaves or interactions[recorded_id].reward is not None)
    ):
        return reward
    for interaction in interactions.values():
        interaction.metadata = {
            **(interaction.metadata or {}),
            EPISODE_TERMINAL_FILTERED: True,
        }
    return None


def _resolve_episode_terminal(
    interactions: dict[str, InteractionWithTokenLogpReward],
    recorded_id: str | None,
) -> str | None:
    if recorded_id is not None:
        return recorded_id
    if len(interactions) == 1:
        return next(iter(interactions))
    scored = [key for key, value in interactions.items() if value.reward is not None]
    return scored[0] if len(scored) == 1 else None


def _find_response_failures(
    interactions: dict[str, InteractionWithTokenLogpReward],
    validator: ResponseValidator,
    episode_terminal_id: str | None,
    validate_all_leaves: bool,
) -> dict[str, str]:
    if episode_terminal_id is not None:
        error = validator(interactions[episode_terminal_id])
        if error is not None:
            return dict.fromkeys(interactions, error)

    failures = {}
    for key, interaction in interactions.items():
        if key == episode_terminal_id:
            continue
        error = validator(interaction)
        # Compaction summaries may be empty. Malformed tool calls still
        # invalidate their own segment, even when the episode succeeded.
        if error is not None and (
            episode_terminal_id is None
            or validate_all_leaves
            or error == "invalid_tool_call"
        ):
            failures[key] = error
    return failures


def _apply_response_failures(
    cache: InteractionCache,
    failures: dict[str, str],
    episode_terminal_id: str | None,
) -> None:
    episode_failed = episode_terminal_id is not None and episode_terminal_id in failures
    for interaction_id, error in failures.items():
        interaction = cache[interaction_id]
        metadata = dict(interaction.metadata or {})
        metadata["reward_validation_error"] = error
        metadata.setdefault(
            "reward_before_response_validation",
            interaction.original_reward
            if interaction.original_reward is not None
            else interaction.reward,
        )
        if episode_failed:
            metadata["reward_validation_scope"] = "episode"
            metadata["reward_validation_final_response_id"] = episode_terminal_id
            interaction.rollout_reward = 0.0
        interaction.metadata = metadata
        interaction.original_reward = 0.0
        cache.set_reward(interaction_id, 0.0)


def finalize_interactions(
    cache: InteractionCache,
    *,
    style: str,
    reward_discount: float | None = None,
    drop_retry_orphans: bool = False,
    response_validator: ResponseValidator | None = final_response_error,
    episode_reward: float | None = None,
    reset_task_reward: bool = False,
    validate_all_leaves: bool = False,
    scope_to_task: bool = False,
) -> dict[str, InteractionWithTokenLogpReward]:
    """Select retained responses, apply task policy, then propagate rewards.

    Concat trajectories are validated only at their completed leaves. In
    individual style each exported response is validated before discounting.
    A caller with a different termination policy can replace or disable the
    validator without changing parsing or cache behavior. With an episode
    reward, callers can opt into applying it to every retained leaf.

    This must run before discounting, shaping, normalization, or serialization.
    Explicit discounting through ArealOpenAI also uses this entry point; later
    exports preserve its discounted returns instead of applying the gate again.
    An explicit episode return also supplies the normalization reference when
    row scores already exist or cannot safely be filled. Existing references
    and branch-local returns retain their own semantics.

    A proxy workflow can mark its final scalar score to scope the export.
    Ordinary set_last_reward calls are per-turn writes, including online.
    """
    validate_episode_reward(style, episode_reward, reset_task_reward=reset_task_reward)
    if scope_to_task:
        task_cache = cache.task_export_view()
        if not task_cache:
            return {}
        cache = task_cache
    terminal_id = cache.terminal_reward_id(episode_reward=episode_reward)
    interactions = cache.export_interactions(
        style=style, drop_retry_orphans=drop_retry_orphans
    )
    if reset_task_reward and not cache.reset_task_reward(interactions):
        return {}
    if (
        scope_to_task
        and episode_reward is None
        and terminal_id is not None
        and terminal_id not in interactions
    ):
        # A filtered task response cannot be replaced by another retained row.
        return {}
    episode_reference = _retained_episode_reference(
        interactions, terminal_id, episode_reward, validate_all_leaves
    )
    if cache.reward_discount_applied:
        if (
            episode_reference is not None
            and interactions
            and all(value.rollout_reward is None for value in interactions.values())
        ):
            raise EpisodeRewardError(
                "Episode rollout_reward must be established before reward discounting"
            )
        return interactions

    episode_terminal_id = None
    if episode_reference is not None and interactions:
        # One explicit task return may span independent compaction segments.
        # Identify its terminal response from reward assignment, not leaf order.
        terminal_id = _resolve_episode_terminal(interactions, terminal_id)
        if terminal_id is None and response_validator is not None:
            raise EpisodeRewardError(
                "Episode response validation requires a final response ID"
            )
        cache = InteractionCache.from_dict(interactions)
        if cache.assign_episode_reward(episode_reference):
            episode_terminal_id = terminal_id

    if response_validator is not None:
        failures = _find_response_failures(
            interactions, response_validator, episode_terminal_id, validate_all_leaves
        )
        _apply_response_failures(cache, failures, episode_terminal_id)
        if episode_reference is not None and terminal_id in failures:
            episode_reference = 0.0

    # Filling unscored segments requires a safe disjoint graph; carrying the
    # caller's episode reference does not. Keep missing/explicit row rewards
    # intact, and use the terminal response policy rather than the raw score.
    if episode_reference is not None and all(
        value.rollout_reward is None for value in interactions.values()
    ):
        for interaction in interactions.values():
            interaction.rollout_reward = episode_reference

    if style == "individual":
        if (
            scope_to_task
            and terminal_id is not None
            and all(row.rollout_reward is None for row in interactions.values())
        ):
            terminal = interactions[terminal_id]
            terminal.rollout_reward = terminal.reward
        if reward_discount is not None:
            cache.apply_reward_discount(turn_discount=reward_discount)
    return interactions
