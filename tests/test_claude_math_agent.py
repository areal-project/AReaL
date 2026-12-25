# SPDX-License-Identifier: Apache-2.0
"""Tests for the output-token cap that the Claude MathToolAgent hands to the SDK."""

import pytest

pytest.importorskip("claude_agent_sdk")

from areal.workflow.anthropic import claude_math_agent  # noqa: E402

DATA = {"messages": [{"role": "user", "content": "What is 2+2?"}], "answer": "4"}


class _RecordingClient:
    """Stands in for ClaudeSDKClient: records options, returns no messages."""

    created: list = []

    def __init__(self, options):
        self.options = options
        _RecordingClient.created.append(options)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def query(self, prompt):
        pass

    async def receive_response(self):
        return
        yield


class _InlineRewardWrapper:
    """Runs the real reward function in-process instead of a process pool."""

    def __init__(self, fn):
        self.fn = fn

    async def __call__(self, **kwargs):
        return self.fn(**kwargs)


@pytest.fixture
def sdk_options(monkeypatch):
    _RecordingClient.created = []
    monkeypatch.setattr(claude_math_agent, "ClaudeSDKClient", _RecordingClient)
    monkeypatch.setattr(claude_math_agent, "AsyncRewardWrapper", _InlineRewardWrapper)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_STREAM_CLOSE_TIMEOUT", raising=False)
    return _RecordingClient.created


async def _run(agent_kwargs, **run_kwargs):
    agent = claude_math_agent.MathToolAgent(**agent_kwargs)
    return await agent.run(DATA, **run_kwargs)


@pytest.mark.asyncio
async def test_constructor_max_completion_tokens_reaches_sdk_env(sdk_options):
    await _run(
        {"max_completion_tokens": 384, "max_turns": 3},
        base_url="http://proxy.invalid",
        api_key="placeholder",
    )
    (options,) = sdk_options
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "384"
    assert options.max_turns == 3


@pytest.mark.asyncio
async def test_constructor_cap_used_when_base_url_comes_from_env(
    sdk_options, monkeypatch
):
    # subproc mode calls ``agent.run(data)`` with no kwargs; the proxy address
    # arrives through ANTHROPIC_BASE_URL instead.
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://proxy.invalid")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder")
    await _run({"max_completion_tokens": 384})
    (options,) = sdk_options
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "384"


@pytest.mark.asyncio
async def test_run_time_max_completion_tokens_overrides_constructor(sdk_options):
    await _run(
        {"max_completion_tokens": 384},
        base_url="http://proxy.invalid",
        api_key="placeholder",
        max_completion_tokens=256,
    )
    (options,) = sdk_options
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "256"


@pytest.mark.asyncio
async def test_run_time_max_completion_tokens_without_constructor_value(sdk_options):
    await _run(
        {},
        base_url="http://proxy.invalid",
        api_key="placeholder",
        max_completion_tokens=256,
    )
    (options,) = sdk_options
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "256"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_kwargs", "run_kwargs", "expected"),
    [
        ({"max_completion_tokens": None}, {}, "1024"),
        ({"max_completion_tokens": 384}, {"max_completion_tokens": None}, "384"),
        ({}, {"max_completion_tokens": None}, "1024"),
    ],
    ids=["constructor-none", "run-time-none", "both-unset"],
)
async def test_none_max_completion_tokens_counts_as_unset(
    sdk_options, agent_kwargs, run_kwargs, expected
):
    await _run(
        agent_kwargs,
        base_url="http://proxy.invalid",
        api_key="placeholder",
        **run_kwargs,
    )
    (options,) = sdk_options
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == expected


@pytest.mark.asyncio
async def test_default_cap_without_configuration(sdk_options):
    await _run({}, base_url="http://proxy.invalid", api_key="placeholder")
    (options,) = sdk_options
    assert options.env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "1024"
    assert options.max_turns == 10


@pytest.mark.asyncio
async def test_no_base_url_leaves_sdk_env_empty(sdk_options):
    reward = await _run({"max_completion_tokens": 384})
    (options,) = sdk_options
    assert options.env == {}
    assert reward == 0.0
