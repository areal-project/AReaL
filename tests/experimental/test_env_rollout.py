# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
from types import MappingProxyType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from areal.api import EnvBackend, EpisodeOutcome, ProxyEndpoint
from areal.experimental.env import (
    StepEnvAdapter,
    StepResult,
    StepSessionFactory,
    openenv,
)
from areal.experimental.env.openenv import OpenEnvSession, OpenEnvSessionFactory
from areal.experimental.env.rollout import EnvRolloutRejected, run_environment


class FakeSession:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.closed = False
        self.actions = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        await self.aclose()

    async def aclose(self):
        self.closed = True

    async def reset(self, seed=None):
        self.seed = seed
        return 0

    async def step(self, action):
        self.actions.append(action)
        return next(self.steps)


class FakeSessionFactory(StepSessionFactory):
    def __init__(self, steps):
        self.session = FakeSession(steps)

    async def acquire(self, task_data):
        self.task_data = task_data
        return self.session


async def decide(observation):
    return f"turn-{observation}", observation + 10


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steps, adapter_kwargs, export_style, reward, reason, terminated, stop_reason",
    [
        pytest.param(
            [
                StepResult(1, 0.25),
                StepResult(2, 0.0, terminated=True, stop_reason="goal"),
            ],
            {},
            "concat",
            0.0,
            "goal",
            True,
            "goal",
            id="terminal-zero",
        ),
        pytest.param(
            [StepResult(1, 0.25), StepResult(2, 0.5, terminated=True)],
            {"reward_mode": "dense"},
            "individual",
            {"turn-0": 0.25, "turn-1": 0.5},
            None,
            True,
            None,
            id="dense",
        ),
        pytest.param(
            [StepResult(1), StepResult(2, terminated=True)],
            {"reward_mode": "dense", "missing_reward_policy": "ignore"},
            "individual",
            {},
            None,
            True,
            None,
            id="dense-empty",
        ),
        pytest.param(
            [StepResult(1, 0.25), StepResult(2, 0.5)],
            {},
            "concat",
            None,
            "max_turns",
            False,
            "max_turns",
            id="truncation-rejected",
        ),
        pytest.param(
            [StepResult(1), StepResult(2, 0.5, terminated=True)],
            {"reward_mode": "dense"},
            "individual",
            None,
            "rollout_rejected",
            True,
            None,
            id="missing-reward-rejected",
        ),
    ],
)
async def test_step_env_adapter_returns_episode_outcome(
    steps, adapter_kwargs, export_style, reward, reason, terminated, stop_reason
):
    """The episode backend preserves helper scores and environment stop details."""
    session_factory = FakeSessionFactory(steps)
    policy_factory = Mock(return_value=decide)
    adapter = StepEnvAdapter(
        "sample", session_factory, policy_factory, max_turns=2, **adapter_kwargs
    )
    task = {"task": "sample"}
    proxy = ProxyEndpoint(
        "http://proxy.invalid", "key", "session", export_style=export_style
    )

    outcome = await adapter.run_episode(task, proxy)

    assert isinstance(adapter, EnvBackend)
    assert adapter.name == "sample"
    assert outcome == EpisodeOutcome(
        status="env_error" if reward is None else "ok",
        reward=reward,
        reason=reason,
        metrics={"env_truncated": float(not terminated)},
        metadata={
            "env_terminated": terminated,
            "env_truncated": not terminated,
            "env_stop_reason": stop_reason,
        },
    )
    policy_factory.assert_called_once_with(task, proxy)
    assert policy_factory.call_args.args[0] is task
    assert policy_factory.call_args.args[1] is proxy
    assert session_factory.task_data is task
    assert session_factory.session.actions == [10, 11]
    assert session_factory.session.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("export_style", [None, "concat"])
async def test_step_env_adapter_rejects_incompatible_dense_export_before_rollout(
    export_style, monkeypatch
):
    """Invalid dense export fails before constructing a policy or acquiring a session."""
    session_factory = FakeSessionFactory([])
    acquire = AsyncMock(wraps=session_factory.acquire)
    monkeypatch.setattr(session_factory, "acquire", acquire)
    policy_factory = Mock(return_value=decide)
    adapter = StepEnvAdapter(
        "sample", session_factory, policy_factory, max_turns=1, reward_mode="dense"
    )
    proxy = ProxyEndpoint(
        "http://proxy.invalid", "key", "session", export_style=export_style
    )

    with pytest.raises(ValueError, match='export_style="individual"'):
        await adapter.run_episode({}, proxy)

    policy_factory.assert_not_called()
    acquire.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode, missing_policy, expected",
    [
        ("episode", "reject", 0.25),
        ("dense", "reject", None),
        ("dense", "ignore", {"turn-1": 0.0, "turn-2": 0.25}),
        ("dense", "zero", {"turn-0": 0.0, "turn-1": 0.0, "turn-2": 0.25}),
        ("dense", "terminal_fallback", {"turn-0": 0.25, "turn-1": 0.0, "turn-2": 0.25}),
    ],
)
async def test_run_environment_assigns_rewards_by_completion(
    mode, missing_policy, expected
):
    session_factory = FakeSessionFactory(
        [StepResult(1), StepResult(2, reward=0.0), StepResult(3, 0.25, terminated=True)]
    )
    data = {"task": "sample"}

    result = await run_environment(
        session_factory,
        data,
        decide,
        max_turns=5,
        reward_mode=mode,
        missing_reward_policy=missing_policy,
        seed=42,
    )

    assert result.reward == expected
    assert result.terminated and not result.truncated
    assert result.turns == 3
    assert session_factory.session.actions == [10, 11, 12]
    assert session_factory.session.seed == 42
    assert session_factory.task_data is data
    assert session_factory.session.closed


@pytest.mark.asyncio
async def test_run_environment_ignores_all_missing_dense_rewards():
    """An episode with no assignments still has a valid proxy reward map."""
    session_factory = FakeSessionFactory(
        [StepResult(1), StepResult(2, terminated=True)]
    )

    result = await run_environment(
        session_factory,
        {},
        decide,
        max_turns=2,
        reward_mode="dense",
        missing_reward_policy="ignore",
    )

    assert result.terminated
    assert result.proxy_reward() == {}
    assert session_factory.session.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("native_stop", [True, False])
@pytest.mark.parametrize(
    "policy, last_reward, expected",
    [
        ("drop", 0.5, None),
        ("retain_terminal", 0.5, {"turn-0": 0.25, "turn-1": 0.5}),
        ("retain_terminal", None, None),
        ("retain_zero", None, {"turn-0": 0.25, "turn-1": 0.0}),
        ("retain_zero", 0.5, {"turn-0": 0.25, "turn-1": 0.0}),
    ],
)
async def test_run_environment_applies_truncation_policy(
    native_stop, policy, last_reward, expected
):
    session_factory = FakeSessionFactory(
        [
            StepResult(1, 0.25),
            StepResult(
                2,
                last_reward,
                truncated=native_stop,
                stop_reason="time_limit" if native_stop else None,
            ),
        ]
    )

    result = await run_environment(
        session_factory,
        {},
        decide,
        max_turns=4 if native_stop else 2,
        reward_mode="dense",
        missing_reward_policy="zero",
        truncation_policy=policy,
    )

    assert result.truncated and not result.terminated
    assert result.stop_reason == ("time_limit" if native_stop else "max_turns")
    if expected is None:
        with pytest.raises(EnvRolloutRejected, match=result.stop_reason):
            result.proxy_reward()
    else:
        assert result.proxy_reward() == expected
    assert session_factory.session.closed


@pytest.mark.asyncio
async def test_run_environment_closes_session_on_cancellation():
    session_factory = FakeSessionFactory([])
    waiting = asyncio.Event()

    async def cancelled_decision(_observation):
        waiting.set()
        await asyncio.Future()

    task = asyncio.create_task(
        run_environment(session_factory, {}, cancelled_decision, max_turns=1)
    )
    await waiting.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert session_factory.session.closed


@pytest.mark.asyncio
async def test_run_environment_propagates_step_error_and_closes_session():
    session_factory = FakeSessionFactory(
        [StepResult(1, terminated=True, error="lost session")]
    )

    with pytest.raises(RuntimeError, match="lost session"):
        await run_environment(session_factory, {}, decide, max_turns=1)

    assert session_factory.session.closed


@pytest.mark.asyncio
async def test_openenv_session_factory_owns_distinct_clients_and_maps_done():
    closed = []

    class Client:
        def __init__(self, task):
            self.task = task

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, *_exc):
            closed.append((self.task, exc_type))

        async def reset(self, **kwargs):
            return SimpleNamespace(observation=kwargs, done=False)

        async def step(self, action):
            return SimpleNamespace(
                observation=action,
                reward=2.0,
                done=True,
                metadata={"backend": "openenv"},
            )

    session_factory = OpenEnvSessionFactory(lambda task: Client(task["name"]))
    session_a = await session_factory.acquire({"name": "a"})
    session_b = await session_factory.acquire({"name": "b"})

    async with session_a, session_b:
        assert await session_a.reset(seed=7) == {"seed": 7}
        assert await session_b.reset() == {}
        assert await session_b.step("move") == StepResult(
            "move", reward=2.0, terminated=True, info={"backend": "openenv"}
        )
        await session_a.aclose()

    assert closed == [("a", None), ("b", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "done, attributes, metadata, terminated, truncated, stop_reason",
    [
        pytest.param(False, {}, None, False, False, None, id="no-metadata"),
        pytest.param(
            True, {}, {"terminated": False}, True, False, None, id="done-wins"
        ),
        pytest.param(
            True,
            {},
            {"truncated": True, "stop_reason": "time_limit", "backend": "openenv"},
            False,
            True,
            "time_limit",
            id="done-with-metadata-truncation",
        ),
        pytest.param(
            False,
            {"terminated": None, "truncated": None, "stop_reason": None},
            {"terminated": True, "truncated": False, "stop_reason": "goal"},
            False,
            False,
            "goal",
            id="none-attributes-use-metadata",
        ),
        pytest.param(
            True,
            {"terminated": False, "truncated": False, "stop_reason": ""},
            {"terminated": True, "truncated": True, "stop_reason": "time_limit"},
            True,
            False,
            "",
            id="false-and-empty-attributes-override-metadata",
        ),
        pytest.param(
            True,
            {"truncated": True, "stop_reason": "time_limit"},
            {"truncated": False, "stop_reason": "goal"},
            False,
            True,
            "time_limit",
            id="done-with-explicit-truncation",
        ),
        pytest.param(
            True,
            {"truncated": True, "stop_reason": "time_limit"},
            None,
            False,
            True,
            "time_limit",
            id="truncation-without-metadata",
        ),
        pytest.param(
            False,
            {},
            {"truncated": "false"},
            None,
            None,
            None,
            id="non-boolean-truncation",
        ),
    ],
)
async def test_openenv_session_maps_step_stop_details(
    done, attributes, metadata, terminated, truncated, stop_reason
):
    """OpenEnv flags and metadata survive normalization into a step result."""
    response = SimpleNamespace(
        observation="observation", reward=0.25, done=done, **attributes
    )
    if metadata is not None:
        response.metadata = MappingProxyType(metadata)
    step = AsyncMock(return_value=response)
    session = OpenEnvSession(SimpleNamespace(step=step))

    if truncated is None:
        with pytest.raises(TypeError, match="truncated flag must be a bool, got str"):
            await session.step("move")
        step.assert_awaited_once_with("move")
        return

    result = await session.step("move")

    step.assert_awaited_once_with("move")
    assert result == StepResult(
        "observation",
        reward=0.25,
        terminated=terminated,
        truncated=truncated,
        stop_reason=stop_reason,
        info={} if metadata is None else metadata,
    )
    assert isinstance(result.info, dict)
    assert result.info is not metadata


@pytest.mark.asyncio
async def test_openenv_session_factory_closes_client_when_connect_fails():
    """A failed handshake closes the client and propagates its original error."""
    connect_error = RuntimeError("connect failed")
    client = AsyncMock()
    client.__aenter__.side_effect = connect_error
    session_factory = OpenEnvSessionFactory(lambda _task: client)

    with pytest.raises(RuntimeError, match="connect failed") as exc_info:
        await run_environment(session_factory, {}, decide, max_turns=1)

    assert exc_info.value is connect_error
    client.close.assert_awaited_once_with()
    client.__aexit__.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("close_mock", [AsyncMock, Mock], ids=["async", "sync"])
async def test_openenv_session_factory_warns_when_close_after_connect_fails(
    close_mock, caplog, monkeypatch
):
    """A failing cleanup is logged and leaves the handshake error intact."""
    connect_error = RuntimeError("connect failed")
    close_error = RuntimeError("close failed")
    client = AsyncMock(close=close_mock(side_effect=close_error))
    client.__aenter__.side_effect = connect_error
    session_factory = OpenEnvSessionFactory(lambda _task: client)
    monkeypatch.setattr(
        openenv.logger, "handlers", [*openenv.logger.handlers, caplog.handler]
    )

    with pytest.raises(RuntimeError, match="connect failed") as exc_info:
        await run_environment(session_factory, {}, decide, max_turns=1)

    assert exc_info.value is connect_error
    client.close.assert_called_once_with()
    client.__aexit__.assert_not_called()
    assert any(
        record.levelno == logging.WARNING
        and record.exc_info
        and record.exc_info[1] is close_error
        for record in caplog.records
    )


@pytest.mark.asyncio
async def test_openenv_session_factory_closes_client_when_connect_is_cancelled():
    """A second cancellation leaves cleanup running and preserves the first one."""
    connecting = asyncio.Event()
    closing = asyncio.Event()
    allow_close = asyncio.Event()
    closed = asyncio.Event()

    class Client:
        async def __aenter__(self):
            connecting.set()
            await asyncio.Future()

        async def __aexit__(self, *_exc):
            pytest.fail("The client context did not finish entering")

        async def close(self):
            closing.set()
            await allow_close.wait()
            closed.set()

    session_factory = OpenEnvSessionFactory(lambda _task: Client())
    task = asyncio.create_task(
        run_environment(session_factory, {}, decide, max_turns=1)
    )
    await asyncio.wait_for(connecting.wait(), timeout=5)
    task.cancel("connect cancelled")
    try:
        await asyncio.wait_for(closing.wait(), timeout=5)
        task.cancel("cancel during close")
        await asyncio.sleep(0)
        waiting_for_close = not task.done()
    finally:
        allow_close.set()

    with pytest.raises(asyncio.CancelledError, match="^connect cancelled$"):
        await task
    assert waiting_for_close
    assert closed.is_set()


@pytest.mark.asyncio
async def test_step_env_adapter_forwards_task_reset_kwargs_to_openenv_session():
    """StepEnvAdapter forwards per-task seed and extra kwargs (e.g. task_name) to reset."""
    reset_calls = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return None

        async def reset(self, **kwargs):
            reset_calls.append(kwargs)
            return SimpleNamespace(observation=0, done=False)

        async def step(self, _action):
            return SimpleNamespace(observation=1, reward=1.0, done=True, metadata=None)

    adapter = StepEnvAdapter(
        "browsergym",
        OpenEnvSessionFactory(lambda _task: Client()),
        lambda _task, _proxy: decide,
        max_turns=1,
        reset_kwargs_fn=lambda task: {
            "task_name": task["task_name"],
            "seed": task["seed"],
        },
    )
    proxy = ProxyEndpoint("http://proxy.invalid", "key", "session")

    outcome = await adapter.run_episode({"task_name": "click-test", "seed": 7}, proxy)

    assert reset_calls == [{"task_name": "click-test", "seed": 7}]
    assert outcome.status == "ok"
    assert outcome.reward == 1.0
