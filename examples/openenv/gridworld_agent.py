# SPDX-License-Identifier: Apache-2.0

"""Run the OpenEnv GridWorld environment with an OpenAI proxy agent."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Any

from areal.api import EpisodeOutcome, ProxyEndpoint
from areal.experimental.env import StepEnvAdapter
from areal.experimental.env.openenv import OpenEnvSessionFactory
from areal.experimental.env.rollout import (
    Decide,
    MissingRewardPolicy,
    RewardMode,
    TruncationPolicy,
)

if TYPE_CHECKING:
    from grid_world_env import GridWorldEnv
    from grid_world_env.models import GridWorldAction, GridWorldObservation


def _gridworld_client(_task: Mapping[str, Any], *, url: str) -> GridWorldEnv:
    from grid_world_env import GridWorldEnv

    return GridWorldEnv(base_url=url)


def parse_gridworld_move(text: str) -> GridWorldAction:
    """Use the last direction word in a completion, defaulting to RIGHT."""
    from grid_world_env.models import GridWorldAction, MoveAction

    matches = re.findall(r"\b(UP|DOWN|LEFT|RIGHT)\b", text.upper())
    choice = matches[-1] if matches else "RIGHT"
    return GridWorldAction(action=MoveAction(choice))


class GridWorldAgent:
    """Navigate a 5x5 GridWorld and assign each step's reward to its completion."""

    name = "openenv_gridworld"

    def __init__(
        self,
        max_turns: int = 10,
        *,
        env_url: str | None = None,
        reward_mode: RewardMode = "dense",
        missing_reward_policy: MissingRewardPolicy = "reject",
        truncation_policy: TruncationPolicy = "retain_terminal",
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
    ) -> None:
        url = os.environ["OPENENV_BASE_URL"] if env_url is None else env_url
        self.temperature = temperature
        self.top_p = top_p
        if max_completion_tokens is not None:
            self.max_completion_tokens = max_completion_tokens
        elif max_tokens is not None:
            self.max_completion_tokens = max_tokens
        else:
            self.max_completion_tokens = 16
        self._adapter = StepEnvAdapter(
            self.name,
            OpenEnvSessionFactory(partial(_gridworld_client, url=url)),
            self._make_decide,
            max_turns=max_turns,
            reward_mode=reward_mode,
            missing_reward_policy=missing_reward_policy,
            truncation_policy=truncation_policy,
        )

    def _make_decide(self, task: dict[str, Any], proxy: ProxyEndpoint) -> Decide:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            base_url=proxy.base_url,
            api_key=proxy.api_key,
            http_client=proxy.http_client,
            max_retries=0,
        )
        messages = [dict(message) for message in task["messages"]]

        async def decide(
            observation: GridWorldObservation,
        ) -> tuple[str, GridWorldAction]:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Current position: ({observation.x}, {observation.y}). "
                        f"{observation.message} Next move (UP/DOWN/LEFT/RIGHT)?"
                    ),
                }
            )
            response = await client.chat.completions.create(
                model="default",
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_completion_tokens=self.max_completion_tokens,
            )
            # A completion without text also has no direction word.
            content = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": content})
            return response.id, parse_gridworld_move(content)

        return decide

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        if proxy.http_client is not None:
            return await self._adapter.run_episode(task, proxy)

        from openai import DefaultAsyncHttpxClient

        async with DefaultAsyncHttpxClient() as http_client:
            return await self._adapter.run_episode(
                task, replace(proxy, http_client=http_client)
            )

    async def aclose(self) -> None:
        await self._adapter.aclose()
