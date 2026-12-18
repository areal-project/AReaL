# SPDX-License-Identifier: Apache-2.0

"""Rollout response policy, applied after selection and before reward propagation."""

from collections.abc import Callable
from typing import Literal

import torch
from pydantic import BaseModel

from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.types import InteractionWithTokenLogpReward

ResponseValidator = Callable[[InteractionWithTokenLogpReward], str | None]
ResponseValidationPolicy = Literal["final_response", "artifact_reward"]


class ExportOptions(BaseModel):
    """Common proxy export policy. Training and legacy evaluation use discounted rewards."""

    discount: float = 1.0
    style: str = "individual"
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
    if policy == "final_response":
        return final_response_error
    if policy == "artifact_reward":
        return artifact_response_error
    raise ValueError(f"Unknown response validation policy: {policy!r}")


def finalize_interactions(
    cache: InteractionCache,
    *,
    style: str,
    reward_discount: float | None = None,
    drop_retry_orphans: bool = False,
    response_validator: ResponseValidator | None = final_response_error,
    episode_reward: float | None = None,
) -> dict[str, InteractionWithTokenLogpReward]:
    """Select retained responses, apply task policy, then propagate rewards.

    Concat trajectories are validated only at their completed leaves. In
    individual style each exported response is validated before discounting.
    A caller with a different termination policy can replace or disable the
    validator without changing parsing or cache behavior.

    This must run before discounting, shaping, normalization, or serialization.
    Explicit discounting through ArealOpenAI also uses this entry point; later
    exports preserve its discounted returns instead of applying the gate again.
    An explicit episode return also supplies the normalization reference when
    row scores already exist or cannot safely be filled. Existing references
    and branch-local returns retain their own semantics.
    """
    if episode_reward is not None and style != "concat":
        raise ValueError("Episode reward assignment requires concat export")
    terminal_id = getattr(cache, "_last_task_reward_id", None)
    interactions = cache.export_interactions(
        style=style, drop_retry_orphans=drop_retry_orphans
    )
    if cache.reward_discount_applied:
        if (
            episode_reward is not None
            and interactions
            and all(value.rollout_reward is None for value in interactions.values())
        ):
            raise ValueError(
                "Episode rollout_reward must be established before reward discounting"
            )
        return interactions

    episode_scope = False
    episode_reference = episode_reward
    if episode_reward is not None and interactions:
        # One explicit task return may span independent compaction segments.
        # Identify its terminal response from reward assignment, not leaf order.
        if terminal_id not in interactions:
            scored = [
                key for key, value in interactions.items() if value.reward is not None
            ]
            terminal_id = (
                next(iter(interactions))
                if len(interactions) == 1
                else scored[0]
                if len(scored) == 1
                else None
            )
        if terminal_id is None and response_validator is not None:
            raise ValueError("Episode response validation requires a final response ID")
        cache = InteractionCache.from_dict(interactions)
        episode_scope = cache._can_assign_episode_reward(episode_reward)
        cache.assign_episode_reward(episode_reward)

    if response_validator is not None:
        if episode_scope:
            error = response_validator(interactions[terminal_id])
            failures = (
                [(key, value, error) for key, value in interactions.items()]
                if error is not None
                else []
            )
        else:
            failures = []
            for interaction_id, interaction in interactions.items():
                error = response_validator(interaction)
                if error is not None:
                    failures.append((interaction_id, interaction, error))
        for interaction_id, interaction, error in failures:
            if episode_reward is not None and interaction_id == terminal_id:
                episode_reference = 0.0
            metadata = dict(interaction.metadata or {})
            metadata["reward_validation_error"] = error
            metadata.setdefault(
                "reward_before_response_validation",
                interaction.original_reward
                if interaction.original_reward is not None
                else interaction.reward,
            )
            if episode_scope:
                metadata["reward_validation_scope"] = "episode"
                metadata["reward_validation_final_response_id"] = terminal_id
                interaction.rollout_reward = 0.0
            interaction.metadata = metadata
            interaction.original_reward = 0.0
            cache.set_reward(interaction_id, 0.0)
            if interaction._cache is not None:
                interaction._cache = {
                    **interaction._cache,
                    "rewards": torch.zeros_like(interaction._cache["rewards"]),
                    "original_rewards": torch.zeros_like(
                        interaction._cache["original_rewards"]
                    ),
                }

    # Filling unscored segments requires a safe disjoint graph; carrying the
    # caller's episode reference does not. Keep missing/explicit row rewards
    # intact, and use the terminal response policy rather than the raw score.
    if episode_reference is not None and all(
        value.rollout_reward is None for value in interactions.values()
    ):
        for interaction in interactions.values():
            interaction.rollout_reward = episode_reference

    if style == "individual" and reward_discount is not None:
        cache.apply_reward_discount(turn_discount=reward_discount)
    return interactions
