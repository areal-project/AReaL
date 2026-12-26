# SPDX-License-Identifier: Apache-2.0

"""Run the OpenEnv Echo environment with an OpenAI proxy agent."""

from __future__ import annotations

import argparse
import asyncio
import os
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
    run_environment,
)

if TYPE_CHECKING:
    from echo_env import EchoEnv


def _echo_client(_task: Mapping[str, Any], *, url: str) -> EchoEnv:
    from echo_env import EchoEnv

    return EchoEnv(base_url=url)


def echo_session_factory(url: str) -> OpenEnvSessionFactory:
    return OpenEnvSessionFactory(partial(_echo_client, url=url))


def echo_action(message: str) -> Any:
    from echo_env import CallToolAction

    return CallToolAction(tool_name="echo_message", arguments={"message": message})


class EchoAgent:
    name = "openenv_echo"

    def __init__(
        self,
        max_turns: int = 1,
        *,
        reward_mode: RewardMode = "episode",
        missing_reward_policy: MissingRewardPolicy = "reject",
        truncation_policy: TruncationPolicy = "retain_zero",
        temperature: float = 1.0,
        top_p: float = 1.0,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
    ):
        self.temperature = temperature
        self.top_p = top_p
        self.max_completion_tokens = (
            max_completion_tokens if max_completion_tokens is not None else max_tokens
        )
        self._adapter = StepEnvAdapter(
            self.name,
            echo_session_factory(os.environ["OPENENV_BASE_URL"]),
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

        async def decide(observation: Any) -> tuple[str, Any]:
            messages.append({"role": "user", "content": str(observation)})
            response = await client.chat.completions.create(
                model="default",
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_completion_tokens=self.max_completion_tokens,
            )
            message = response.choices[0].message
            content = message.content
            if content is None:
                raise ValueError("EchoAgent expects a text completion")
            messages.append(message.model_dump(exclude_none=True))
            return response.id, echo_action(content)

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


async def demo(url: str, message: str) -> None:
    async def decide(_observation: Any) -> tuple[str, Any]:
        return "echo-demo", echo_action(message)

    result = await run_environment(
        echo_session_factory(url),
        {},
        decide,
        max_turns=1,
        truncation_policy="retain_zero",
    )
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one OpenEnv Echo rollout")
    parser.add_argument("--env-url", required=True)
    parser.add_argument("--message", default="Hello, OpenEnv")
    args = parser.parse_args()
    asyncio.run(demo(args.env_url, args.message))
