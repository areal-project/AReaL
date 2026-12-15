# SPDX-License-Identifier: Apache-2.0

"""Run a BrowserGym web agent as an AReaL ``EnvBackend`` with a pluggable session backend."""

from __future__ import annotations

import asyncio
import base64
import importlib
import importlib.util
import io
import re
import sys
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from areal.api import EpisodeOutcome, ProxyEndpoint
from areal.experimental.env import StepEnvAdapter, StepSessionFactory
from areal.experimental.env.openenv import create_openenv_session_factory
from areal.experimental.env.rollout import (
    Decide,
    MissingRewardPolicy,
    RewardMode,
    TruncationPolicy,
)

if TYPE_CHECKING:
    from browsergym_env.models import BrowserGymAction, BrowserGymObservation

_SYSTEM_PROMPT = (
    "You are a web navigation agent operating inside BrowserGym. "
    "On each turn, inspect the goal and page accessibility tree and reply with "
    "exactly one BrowserGym action call, such as click('12'), fill('13', 'hello'), "
    "send_keys('Enter'), scroll('down'), or noop()."
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]*)?\s*(.*?)```", re.DOTALL)
_ACTION_NAME_RE = re.compile(
    r"\b(?:click|dblclick|fill|select_option|send_keys|press|scroll|goto|go_back|"
    r"go_forward|hover|focus|clear|noop|mouse_click|mouse_move|keyboard_type|"
    r"keyboard_press)\s*\("
)
_EPISODE_STEPS: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "_browsergym_episode_steps", default=None
)

_BUILTIN_ENV_BACKENDS: dict[str, Any] = {
    "openenv": create_openenv_session_factory,
}


def _load_target(target: str) -> Any:
    if ":" in target:
        source, attr_path = target.rsplit(":", 1)
        source_path = Path(source)
        if source.endswith(".py") or source_path.is_file():
            resolved = source_path.resolve()
            module_name = f"_areal_env_backend_{abs(hash(resolved))}"
            module = sys.modules.get(module_name)
            if module is None:
                spec = importlib.util.spec_from_file_location(module_name, resolved)
                if spec is None or spec.loader is None:
                    raise ImportError(f"Cannot load module from {source_path}")
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                try:
                    spec.loader.exec_module(module)
                except BaseException:
                    sys.modules.pop(module_name, None)
                    raise
        else:
            module = importlib.import_module(source)
    else:
        mod_path, attr_path = target.rsplit(".", 1)
        module = importlib.import_module(mod_path)

    obj: Any = module
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    return obj


def _resolve_env_backend(
    spec: StepSessionFactory | str | Mapping[str, Any],
) -> StepSessionFactory:
    if callable(getattr(spec, "acquire", None)):
        return spec  # type: ignore[return-value]

    if isinstance(spec, str):
        key = spec.strip()
        factory = _BUILTIN_ENV_BACKENDS.get(key.lower()) or _load_target(key)
        built = factory() if callable(factory) else factory
    elif isinstance(spec, Mapping):
        backend_type = spec.get("type")
        if not isinstance(backend_type, str) or not backend_type.strip():
            raise ValueError(
                "env_backend mapping must include a non-empty 'type' "
                "(e.g. 'openenv' or 'my_env.py:make_env')"
            )
        kwargs = {k: v for k, v in spec.items() if k != "type"}
        key = backend_type.strip()
        factory = _BUILTIN_ENV_BACKENDS.get(key.lower()) or _load_target(key)
        built = factory(**kwargs)
    else:
        raise TypeError(
            "env_backend must be a StepSessionFactory, type string, or config mapping, "
            f"got {type(spec).__name__}"
        )

    if not callable(getattr(built, "acquire", None)):
        raise TypeError(
            "Resolved env_backend does not implement StepSessionFactory.acquire(task)"
        )
    return built


def _extract_reset_kwargs(task: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if task.get("task_name"):
        kwargs["task_name"] = str(task["task_name"])
    if task.get("seed") is not None:
        kwargs["seed"] = int(task["seed"])
    return kwargs


def _extract_action_calls(text: str) -> list[str]:
    """Scan *text* for balanced, quote-aware BrowserGym action calls."""
    calls: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _ACTION_NAME_RE.search(text, pos)
        if match is None:
            break
        start = match.start()
        idx = match.end()  # index right after '('
        depth = 1
        quote: str | None = None
        escaped = False
        while idx < n and depth > 0:
            ch = text[idx]
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
            else:
                if ch in ("'", '"'):
                    quote = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
            idx += 1
        if depth == 0:
            calls.append(text[start:idx].strip())
            pos = idx
        else:
            pos = match.end()
    return calls


def parse_browsergym_action_str(text: str) -> str:
    """Extract a BrowserGym action call string from a model completion."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    fence_matches = _CODE_FENCE_RE.findall(cleaned)
    candidate = fence_matches[-1].strip() if fence_matches else cleaned

    action_matches = _extract_action_calls(candidate)
    if action_matches:
        return action_matches[-1]
    non_empty = [line.strip() for line in candidate.splitlines() if line.strip()]
    return non_empty[-1] if non_empty else "noop()"


def parse_browsergym_action(text: str) -> BrowserGymAction:
    """Extract a ``BrowserGymAction`` model from a completion (OpenEnv helper)."""
    from browsergym_env.models import BrowserGymAction

    return BrowserGymAction(action_str=parse_browsergym_action_str(text))


def _encode_screenshot_data_url(screenshot: Any) -> str | None:
    if screenshot is None:
        return None
    import numpy as np
    from PIL import Image

    arr = np.asarray(screenshot, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


async def _format_observation_message(
    observation: BrowserGymObservation,
    *,
    max_axtree_chars: int,
    include_screenshot: bool,
) -> dict[str, Any]:
    page_text = (
        getattr(observation, "axtree_txt", "") or getattr(observation, "text", "") or ""
    )
    if max_axtree_chars > 0 and len(page_text) > max_axtree_chars:
        page_text = page_text[:max_axtree_chars] + "\n...[truncated]"

    parts = []
    goal = getattr(observation, "goal", "")
    url = getattr(observation, "url", "")
    error = getattr(observation, "error", "")
    if goal:
        parts.append(f"Goal: {goal}")
    if url:
        parts.append(f"URL: {url}")
    if getattr(observation, "last_action_error", False) and error:
        parts.append(f"Previous action error: {error}")
    parts.append(f"Page observation:\n{page_text}")
    parts.append("Respond with the next BrowserGym action call only.")
    prompt_text = "\n\n".join(parts)

    if include_screenshot:
        screenshot = getattr(observation, "screenshot", None)
        if screenshot is None:
            raise RuntimeError(
                "BrowserGymAgent(include_screenshot=True) received "
                "observation.screenshot=None; start the BrowserGym server with "
                "BROWSERGYM_INCLUDE_SCREENSHOT=true."
            )
        data_url = await asyncio.to_thread(_encode_screenshot_data_url, screenshot)
        if data_url is not None:
            return {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }

    return {"role": "user", "content": prompt_text}


class BrowserGymAgent:
    """Evaluate or train an LLM/VLM web agent with an injected ``env_backend``."""

    name = "openenv_browsergym"

    def __init__(
        self,
        max_turns: int = 10,
        *,
        env_backend: StepSessionFactory | str | Mapping[str, Any] | None = None,
        env_url: str | None = None,
        model: str = "default",
        reward_mode: RewardMode = "episode",
        missing_reward_policy: MissingRewardPolicy = "reject",
        truncation_policy: TruncationPolicy = "retain_zero",
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_completion_tokens: int | None = 128,
        max_axtree_chars: int = 8000,
        include_screenshot: bool = False,
        record_trajectory: bool = False,
    ) -> None:
        session_factory = (
            _resolve_env_backend(env_backend)
            if env_backend is not None
            else create_openenv_session_factory(env="browsergym", url=env_url)
        )
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_completion_tokens = max_completion_tokens
        self.max_axtree_chars = max_axtree_chars
        self.include_screenshot = include_screenshot
        self.record_trajectory = record_trajectory
        self._adapter = StepEnvAdapter(
            self.name,
            session_factory,
            self._make_decide,
            max_turns=max_turns,
            reward_mode=reward_mode,
            missing_reward_policy=missing_reward_policy,
            truncation_policy=truncation_policy,
            reset_kwargs_fn=_extract_reset_kwargs,
        )

    def _make_decide(self, task: dict[str, Any], proxy: ProxyEndpoint) -> Decide:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(
            base_url=proxy.base_url,
            api_key=proxy.api_key,
            http_client=proxy.http_client,
            max_retries=0,
        )
        initial_messages = task.get("messages")
        if initial_messages:
            messages = [dict(message) for message in initial_messages]
        else:
            messages = [{"role": "system", "content": _SYSTEM_PROMPT}]

        async def decide(observation: Any) -> tuple[str, str]:
            messages.append(
                await _format_observation_message(
                    observation,
                    max_axtree_chars=self.max_axtree_chars,
                    include_screenshot=self.include_screenshot,
                )
            )
            response = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_completion_tokens=self.max_completion_tokens,
            )
            content = response.choices[0].message.content or ""
            messages.append({"role": "assistant", "content": content})
            action_str = parse_browsergym_action_str(content)
            steps = _EPISODE_STEPS.get()
            if steps is not None:
                steps.append(
                    {
                        "turn": len(steps) + 1,
                        "goal": getattr(observation, "goal", ""),
                        "url": getattr(observation, "url", ""),
                        "last_action_error": bool(
                            getattr(observation, "last_action_error", False)
                        ),
                        "response": content,
                        "action": action_str,
                    }
                )
            return response.id, action_str

        return decide

    async def _run_adapter(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        if proxy.http_client is not None:
            return await self._adapter.run_episode(task, proxy)

        from openai import DefaultAsyncHttpxClient

        async with DefaultAsyncHttpxClient() as http_client:
            return await self._adapter.run_episode(
                task, replace(proxy, http_client=http_client)
            )

    async def run_episode(
        self, task: dict[str, Any], proxy: ProxyEndpoint
    ) -> EpisodeOutcome:
        if not self.record_trajectory:
            return await self._run_adapter(task, proxy)

        steps: list[dict[str, Any]] = []
        token = _EPISODE_STEPS.set(steps)
        try:
            outcome = await self._run_adapter(task, proxy)
        finally:
            _EPISODE_STEPS.reset(token)
        return replace(outcome, metadata={**outcome.metadata, "trajectory": steps})

    async def aclose(self) -> None:
        await self._adapter.aclose()
