"""Unit tests for data proxy chat/session endpoints (Plan 3b)."""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock

import httpx
import numpy as np
import pytest
import pytest_asyncio

from areal.api import ModelResponse
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra.rpc.serialization import deserialize_value
from areal.utils.errors import ContextLengthExceededError
from areal.utils.seeding import derive_deterministic_seed
from areal.v2.inference_service.data_proxy.app import (
    _create_inf_bridge,
    _flush_ready_trajectories,
    _remotize_trajectory,
    create_app,
)
from areal.v2.inference_service.data_proxy.config import DataProxyConfig
from areal.v2.inference_service.data_proxy.pause import PauseState
from areal.v2.inference_service.data_proxy.session import (
    SessionData,
    SessionStore,
)
from areal.v2.inference_service.router.state import SessionRegistry

# =============================================================================
# Fixtures
# =============================================================================

ADMIN_KEY = "areal-admin-key"


@pytest.fixture
def config():
    return DataProxyConfig(
        host="127.0.0.1",
        port=18082,
        backend_addr="http://mock-sglang:30000",
        tokenizer_path="mock-tokenizer",
        request_timeout=10.0,
    )


@pytest.fixture
def mock_tokenizer():
    tok = MagicMock()
    tok.tokenize = AsyncMock(return_value=[101, 102, 103])
    tok.decode_token = MagicMock(side_effect=lambda tid: f"tok_{tid}")
    tok.decode_tokens = MagicMock(return_value="hello world")
    tok.apply_chat_template = AsyncMock(return_value=[100, 200, 300])
    tok.eos_token_id = 2
    tok.pad_token_id = 0
    # Expose underlying _tok for ModelResponse.output_tokens_without_stop
    tok._tok = MagicMock()
    tok._tok.eos_token_id = 2
    tok._tok.pad_token_id = 0
    return tok


@pytest.fixture
def mock_areal_client():
    """Mock ArealOpenAI client that returns a valid ChatCompletion.
    Also stores the interaction in the session's InteractionCache.

    The mock has `.chat.completions.create()` as an AsyncMock to match
    the ArealOpenAI interface used by the data proxy app.
    """
    from openai.types.chat import ChatCompletion, ChatCompletionMessage
    from openai.types.chat.chat_completion import Choice
    from openai.types.completion_usage import CompletionUsage

    from areal.experimental.openai.types import InteractionWithTokenLogpReward

    mock_client = MagicMock()

    call_index = 0

    async def _mock_create(*, areal_cache=None, **kwargs):
        """Mock create that stores the interaction in session cache via areal_cache."""
        import torch

        nonlocal call_index

        completion = ChatCompletion(
            id=f"chatcmpl-test{call_index}",
            choices=[
                Choice(
                    finish_reason="stop",
                    index=0,
                    logprobs=None,
                    message=ChatCompletionMessage(content="Hello!", role="assistant"),
                )
            ],
            created=1234567890 + call_index,
            model="sglang",
            object="chat.completion",
            usage=CompletionUsage(completion_tokens=3, prompt_tokens=5, total_tokens=8),
        )
        call_index += 1

        messages = kwargs.get("messages", [])

        interaction = InteractionWithTokenLogpReward(
            messages=messages if isinstance(messages, list) else list(messages),
            completion=completion,
            output_message_list=[{"role": "assistant", "content": "Hello!"}],
        )
        # Pre-populate _cache so to_tensor_dict() works without ModelResponse
        interaction._cache = {
            "input_ids": torch.tensor([[100, 200, 300, 1234, 5678, 2]]),
            "loss_mask": torch.tensor([[0, 0, 0, 1, 1, 1]]),
            "logprobs": torch.tensor([[0.0, 0.0, 0.0, -0.5, -0.3, -0.1]]),
            "versions": torch.tensor([[-1, -1, -1, 0, 0, 0]]),
            "attention_mask": torch.ones(6, dtype=torch.bool).unsqueeze(0),
            "rewards": torch.tensor([0.0]),
        }
        if areal_cache is not None:
            areal_cache[completion.id] = interaction
        return completion

    mock_client.chat.completions.create = AsyncMock(side_effect=_mock_create)
    return mock_client


@pytest_asyncio.fixture
async def client(config, mock_tokenizer, mock_areal_client):
    """Create app with mocked deps and yield an httpx async client."""
    from areal.v2.inference_service.data_proxy.pause import PauseState
    from areal.v2.inference_service.inf_bridge import InfBridge
    from areal.v2.inference_service.sglang.bridge import SGLangBridgeBackend

    app = create_app(config)
    # Bypass lifespan — inject mocks directly into app.state
    pause_state = PauseState()
    inf_bridge = InfBridge(
        backend=SGLangBridgeBackend(),
        backend_addr=config.backend_addr,
        pause_state=pause_state,
        request_timeout=config.request_timeout,
        max_resubmit_retries=5,
        resubmit_wait=0.01,
    )
    app.state.tokenizer = mock_tokenizer
    app.state.inf_bridge = inf_bridge
    app.state.areal_client = mock_areal_client
    app.state.pause_state = pause_state
    app.state.config = config
    store = SessionStore()
    store.set_admin_key(config.admin_api_key)
    app.state.session_store = store
    app.state.version = 0
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def admin_headers():
    return {"Authorization": f"Bearer {ADMIN_KEY}"}


@pytest.fixture
def inline_export_tensors(monkeypatch):
    """Exercise export serialization without starting a remote tensor server."""
    monkeypatch.setattr(
        "areal.v2.inference_service.data_proxy.app.RTensor.remotize",
        lambda obj, node_addr: obj,
    )


def session_headers(api_key: str):
    return {"Authorization": f"Bearer {api_key}"}


def test_create_inf_bridge_requires_r3_shape_when_routing_requested(config):
    config.return_routed_experts = True

    with pytest.raises(ValueError, match="r3_num_moe_layers and r3_topk"):
        _create_inf_bridge(config.backend_addr, PauseState(), config)


def anthropic_headers(api_key: str):
    return {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
    }


# =============================================================================
# SessionStore unit tests
# =============================================================================


class TestSessionStore:
    def test_start_session_returns_ids(self):
        store = SessionStore()
        session_id, api_key = store.start_session("task-1")
        assert session_id.startswith("task-1-")
        assert isinstance(api_key, str)
        assert len(api_key) > 0

    def test_get_session_by_api_key(self):
        store = SessionStore()
        session_id, api_key = store.start_session("task-1")
        session = store.get_session_by_api_key(api_key)
        assert session is not None
        assert session.session_id == session_id

    def test_get_session_by_api_key_not_found(self):
        store = SessionStore()
        assert store.get_session_by_api_key("nonexistent") is None

    def test_set_reward_marks_trajectory_ready(self):
        store = SessionStore()
        session_id, _ = store.start_session("task-1")
        session = store.get_session(session_id)
        assert isinstance(session, SessionData)
        assert not session.has_ready_trajectories
        # Populate with a fake interaction so set_reward succeeds
        from areal.experimental.openai.types import InteractionWithTokenLogpReward

        interaction = InteractionWithTokenLogpReward(
            messages=[{"role": "user", "content": "hi"}]
        )
        interaction.interaction_id = "fake-id"
        interaction.output_message_list = [{"role": "assistant", "content": "hello"}]
        session.active_completions["fake-id"] = interaction
        result = session.set_reward(interaction_id="fake-id", reward=1.0)
        assert session.has_ready_trajectories
        assert result.ready_transition is True

    def test_set_reward_waits_for_timeout_before_ready(self):
        store = SessionStore(set_reward_finish_timeout=5.0)
        session_id, _ = store.start_session("task-1")
        session = store.get_session(session_id)
        assert isinstance(session, SessionData)

        from areal.experimental.openai.types import InteractionWithTokenLogpReward

        interaction = InteractionWithTokenLogpReward(
            messages=[{"role": "user", "content": "hi"}]
        )
        interaction.interaction_id = "fake-id"
        interaction.output_message_list = [{"role": "assistant", "content": "hello"}]
        session.active_completions["fake-id"] = interaction

        pending = session.set_reward(interaction_id="fake-id", reward=1.0)
        assert pending.ready_transition is False
        assert pending.trajectory_id is None
        assert not session.has_ready_trajectories

        not_ready = session.finalize_if_reward_timeout_elapsed()
        assert not_ready is None

        ready = session.finalize_if_reward_timeout_elapsed(
            now=session._last_access_time + 6.0
        )
        assert ready is not None
        assert ready.ready_transition is True
        assert ready.trajectory_id == 0
        assert session.has_ready_trajectories

    def test_multiple_set_reward_calls_update_same_trajectory_before_timeout(self):
        session = SessionData("task-1", set_reward_finish_timeout=5.0)

        from areal.experimental.openai.types import InteractionWithTokenLogpReward

        interaction = InteractionWithTokenLogpReward(
            messages=[{"role": "user", "content": "hi"}]
        )
        interaction.interaction_id = "fake-id"
        interaction.output_message_list = [{"role": "assistant", "content": "hello"}]
        session.active_completions["fake-id"] = interaction

        first = session.set_reward(interaction_id="fake-id", reward=1.0)
        second = session.set_reward(interaction_id="fake-id", reward=2.0)

        assert first.ready_transition is False
        assert second.ready_transition is False
        assert second.trajectory_id is None

        ready = session.finalize_if_reward_timeout_elapsed(
            now=session._last_access_time + 6.0
        )
        assert ready is not None
        assert ready.trajectory_id == 0

        _, interactions = session.export_trajectory(discount=1.0, style="individual")
        assert interactions["fake-id"].reward == 2.0

    def test_set_rewards_applies_every_interaction_before_finalizing(self):
        # Default timeout: the first reward would otherwise finalize the
        # trajectory and empty the active cache, so the remaining interactions
        # could never be rewarded.
        session = SessionData("task-1")

        from areal.experimental.openai.types import InteractionWithTokenLogpReward

        for interaction_id in ("turn-1", "turn-2"):
            interaction = InteractionWithTokenLogpReward(
                messages=[{"role": "user", "content": "hi"}]
            )
            interaction.interaction_id = interaction_id
            interaction.output_message_list = [
                {"role": "assistant", "content": "hello"}
            ]
            session.active_completions[interaction_id] = interaction

        result = session.set_rewards({"turn-1": -0.25, "turn-2": 1.0})

        assert result.ready_transition is True
        assert result.trajectory_id == 0
        assert result.interaction_count == 2

        ready = session._ready_trajectories[0]
        assert ready.completions["turn-1"].reward == -0.25
        assert ready.completions["turn-2"].reward == 1.0

    def test_sequential_set_reward_cannot_reward_second_interaction(self):
        session = SessionData("task-1")

        from areal.experimental.openai.types import InteractionWithTokenLogpReward

        for interaction_id in ("turn-1", "turn-2"):
            interaction = InteractionWithTokenLogpReward(
                messages=[{"role": "user", "content": "hi"}]
            )
            interaction.interaction_id = interaction_id
            interaction.output_message_list = [
                {"role": "assistant", "content": "hello"}
            ]
            session.active_completions[interaction_id] = interaction

        session.set_reward(interaction_id="turn-1", reward=-0.25)

        with pytest.raises(ValueError, match="No interactions in session"):
            session.set_reward(interaction_id="turn-2", reward=1.0)

    def test_finish_session_not_found(self):
        store = SessionStore()
        session = store.get_session("nonexistent")
        assert session is None

    def test_session_count(self):
        store = SessionStore()
        assert store.session_count == 0
        store.start_session("task-1")
        assert store.session_count == 1
        store.start_session("task-2")
        assert store.session_count == 2

    def test_remove_session(self):
        store = SessionStore()
        session_id, api_key = store.start_session("task-1")
        store.remove_session(session_id)
        assert store.get_session(session_id) is None
        assert store.get_session_by_api_key(api_key) is None

    def test_start_session_does_not_reuse_id_for_same_task(self):
        """A new session for the same task gets a distinct ID after cleanup."""
        store = SessionStore()
        sid1, _ = store.start_session("task-1")
        sid2, _ = store.start_session("task-1")
        store.remove_session(sid1)
        sid3, _ = store.start_session("task-1")
        assert len({sid1, sid2, sid3}) == 3

    @pytest.mark.asyncio
    async def test_late_registration_preserves_retry_route(self) -> None:
        first_id, first_key = SessionStore().start_session("task-1")
        retry_id, retry_key = SessionStore().start_session("task-1")
        registry = SessionRegistry()

        await registry.register_session(retry_key, retry_id, "proxy-b")
        await registry.register_session(first_key, first_id, "proxy-a")

        assert await registry.lookup_by_id(retry_id) == "proxy-b"
        assert await registry.revoke_session(retry_id)
        assert await registry.lookup_by_id(first_id) == "proxy-a"

    def test_get_or_create_hitl_session_reuses_same_session(self):
        store = SessionStore()
        store.set_admin_key(ADMIN_KEY)
        online_session1 = store.get_or_create_hitl_session()
        online_session2 = store.get_or_create_hitl_session()
        assert online_session1 is online_session2
        assert online_session1.session_id == "__hitl__"

    def test_prefix_matcher_is_preserved_when_active_cache_rotates(self):
        from examples.swe.prefix_matchers import swe_prefix_matcher

        from areal.experimental.openai.types import InteractionWithTokenLogpReward

        store = SessionStore(prefix_matcher=swe_prefix_matcher)
        session_id, _ = store.start_session("task-prefix")
        session = store.get_session(session_id)
        assert isinstance(session, SessionData)
        assert session.active_completions._prefix_matcher is swe_prefix_matcher

        interaction = InteractionWithTokenLogpReward(
            messages=[{"role": "user", "content": "hi"}],
        )
        interaction.interaction_id = "interaction-1"
        interaction.output_message_list = [{"role": "assistant", "content": "hello"}]
        session.active_completions["interaction-1"] = interaction

        session.set_reward("interaction-1", 1.0)

        assert session.active_completions._prefix_matcher is swe_prefix_matcher

    def test_online_session_count(self):
        store = SessionStore()
        store.set_admin_key(ADMIN_KEY)
        store.get_or_create_hitl_session()
        assert store.session_count == 1


def test_remotize_trajectory_keeps_reward_metadata_inline(monkeypatch):
    import torch

    rewards = torch.tensor([1.0])
    original_rewards = torch.tensor([3.0])
    captured = {}

    def _remotize(payload, node_addr):
        captured["payload"] = payload
        captured["node_addr"] = node_addr
        return {"input_ids": "remote-input-ids"}

    monkeypatch.setattr(
        "areal.v2.inference_service.data_proxy.app.RTensor.remotize",
        _remotize,
    )

    result = _remotize_trajectory(
        {
            "input_ids": torch.tensor([[1, 2]]),
            "rewards": rewards,
            "original_rewards": original_rewards,
        },
        node_addr="127.0.0.1:1234",
    )

    assert set(captured["payload"]) == {"input_ids"}
    assert captured["node_addr"] == "127.0.0.1:1234"
    assert result["input_ids"] == "remote-input-ids"
    assert result["rewards"] is rewards
    assert result["original_rewards"] is original_rewards


# =============================================================================
# Endpoint tests: /rl/start_session
# =============================================================================


@pytest.mark.asyncio
async def test_start_session_with_admin_key(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "test-task"},
        headers=admin_headers(),
    )
    assert resp.status_code == 201
    data = resp.json()
    assert "group_id" in data
    assert "sessions" in data
    assert len(data["sessions"]) == 1
    assert data["sessions"][0]["session_id"].startswith("test-task-")
    assert "session_api_key" in data["sessions"][0]


@pytest.mark.asyncio
async def test_start_session_without_admin_key(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "test-task"},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_anthropic_messages_applies_preprocessors_and_uses_session_cache(
    config,
    mock_areal_client,
):
    from examples.swe.prefix_matchers import swe_prefix_matcher

    cc_config = DataProxyConfig(
        **{
            **config.__dict__,
            "message_preprocessors": (
                "examples.swe.preprocessors.StripAnthropicBillingHeader",
                "examples.swe.preprocessors.StripAllSystemReminders",
            ),
            "prefix_matcher": "examples.swe.prefix_matchers.swe_prefix_matcher",
        }
    )
    app = create_app(cc_config)
    store = SessionStore(prefix_matcher=swe_prefix_matcher)
    store.set_admin_key(cc_config.admin_api_key)
    store.set_capacity(1)
    app.state.session_store = store
    app.state.areal_client = mock_areal_client

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        start = await c.post(
            "/rl/start_session",
            json={"task_id": "cc-task"},
            headers=admin_headers(),
        )
        session_key = start.json()["sessions"][0]["session_api_key"]
        response = await c.post(
            "/v1/messages",
            json={
                "model": "claude-compatible",
                "max_tokens": 64,
                "system": (
                    "x-anthropic-billing-header: volatile\n"
                    "stable<system-reminder>volatile</system-reminder>"
                ),
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "hello"}],
                    }
                ],
            },
            headers=anthropic_headers(session_key),
        )

    assert response.status_code == 200
    assert response.json()["type"] == "message"
    call_kwargs = mock_areal_client.chat.completions.create.await_args.kwargs
    messages = call_kwargs["messages"]
    serialized_messages = str(messages)
    assert "x-anthropic-billing-header" not in serialized_messages
    assert "system-reminder" not in serialized_messages
    assert "stable" in serialized_messages

    session = store.get_session_by_api_key(session_key)
    assert session is not None
    assert session.active_completions._prefix_matcher is swe_prefix_matcher
    assert len(session.active_completions) == 1


@pytest.mark.asyncio
async def test_anthropic_messages_streams_translated_events(
    config,
    mock_areal_client,
    monkeypatch,
):
    app = create_app(config)
    store = SessionStore()
    store.set_admin_key(config.admin_api_key)
    store.set_capacity(1)
    app.state.session_store = store
    app.state.areal_client = mock_areal_client

    async def _translated_stream():
        yield "event: message_start\ndata: {}\n\n"
        yield "event: message_stop\ndata: {}\n\n"

    monkeypatch.setattr(
        "areal.v2.inference_service.data_proxy.app.translate_anthropic_stream",
        lambda _stream, model: _translated_stream(),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        start = await c.post(
            "/rl/start_session",
            json={"task_id": "cc-stream"},
            headers=admin_headers(),
        )
        session_key = start.json()["sessions"][0]["session_api_key"]
        response = await c.post(
            "/v1/messages",
            json={
                "model": "claude-compatible",
                "max_tokens": 64,
                "stream": True,
                "messages": [{"role": "user", "content": "hello"}],
            },
            headers=anthropic_headers(session_key),
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert "event: message_start" in response.text
    assert "event: message_stop" in response.text
    assert mock_areal_client.chat.completions.create.await_args.kwargs["stream"] is True


@pytest.mark.asyncio
async def test_start_session_wrong_admin_key(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "test-task"},
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert resp.status_code == 403


# =============================================================================
# Endpoint tests: /chat/completions
# =============================================================================


@pytest.mark.asyncio
async def test_chat_completions_with_session_key(client, mock_areal_client):
    # Start session first
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "chat-test"},
        headers=admin_headers(),
    )
    api_key = resp.json()["sessions"][0]["session_api_key"]

    # Call chat/completions (OpenAI-compatible format)
    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["content"] == "Hello!"
    mock_areal_client.chat.completions.create.assert_called_once()


@pytest.mark.asyncio
async def test_exhausted_context_returns_client_error(client, mock_areal_client):
    mock_areal_client.chat.completions.create.side_effect = ContextLengthExceededError(
        "No space for generation"
    )
    resp = await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 400
    assert resp.json()["detail"]["type"] == "context_length_exceeded"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 500])
async def test_backend_prompt_limit_rejection(client, mock_areal_client, status):
    message = (
        "Input length (128 tokens) exceeds the maximum allowed length (64 tokens). "
        "Use a shorter input or enable --allow-auto-truncate."
    )
    request = httpx.Request("POST", "http://backend.invalid/generate")
    response = httpx.Response(
        status, request=request, json={"error": {"message": message}}
    )
    mock_areal_client.chat.completions.create.side_effect = httpx.HTTPStatusError(
        "backend error", request=request, response=response
    )
    resp = await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == status
    if status == 400:
        assert resp.json()["detail"] == {
            "type": "context_length_exceeded",
            "message": message,
        }


_MALFORMED_TOOL_CALL = (
    "<tool_call><function=read><parameter=path>README.md</function></tool_call>"
)
_READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
        },
    },
}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_strict_invalid_tool_call_is_not_retried_by_openai_sdk(stream):
    """A mocked engine's malformed tool call must not be retried as HTTP 500.

    Recovery-disabled parsing raises InvalidToolCallError after one generation
    and caches that interaction. The OpenAI SDK retries HTTP 500, so the data
    proxy has to answer with V1's non-retryable HTTP 422.
    """
    from openai import APIStatusError, AsyncOpenAI

    from areal.experimental.openai.client import ArealOpenAI
    from areal.experimental.openai.tool_call_parser import InvalidToolCallError

    tokenizer = MagicMock(eos_token_id=2, pad_token_id=0)
    tokenizer.apply_chat_template.return_value = {"input_ids": [1]}
    tokenizer.decode.return_value = _MALFORMED_TOOL_CALL

    class Engine:
        def __init__(self):
            self.calls = 0

        async def agenerate(self, request):
            self.calls += 1
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=[3, 2],
                output_logprobs=[-0.1, -0.1],
                output_versions=[0, 0],
                stop_reason="stop",
                tokenizer=request.tokenizer,
            )

    engine = Engine()
    config = DataProxyConfig(
        backend_addr="http://mock-engine",
        tokenizer_path="mock-tokenizer",
        tool_call_parser="qwen3_coder",
        tool_call_parser_allow_recovery=False,
        reasoning_parser="",
    )
    areal_client = ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        api_key="test",
        tool_call_parser=config.tool_call_parser,
        tool_call_parser_allow_recovery=False,
        reasoning_parser=config.reasoning_parser,
    )
    app = create_app(config)
    app.state.areal_client = areal_client
    app.state.config = config
    store = SessionStore()
    store.set_admin_key(config.admin_api_key)
    app.state.session_store = store
    app.state.version = 0

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            started = await c.post(
                "/rl/start_session",
                json={"task_id": "invalid-tool"},
                headers=admin_headers(),
            )
            assert started.status_code == 201
            api_key = started.json()["sessions"][0]["session_api_key"]
            sdk = AsyncOpenAI(
                base_url="http://test/",
                api_key=api_key,
                http_client=c,
                max_retries=2,
            )
            with pytest.raises(APIStatusError) as error:
                await sdk.chat.completions.create(
                    model="default",
                    messages=[{"role": "user", "content": "call a tool"}],
                    tools=[_READ_TOOL],
                    stream=stream,
                )
    finally:
        await areal_client.close()

    assert error.value.status_code == 422
    assert error.value.code == InvalidToolCallError.code
    assert error.value.response.headers["x-should-retry"] == "false"
    assert error.value.response.json() == {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "code": "invalid_tool_json",
            "message": InvalidToolCallError.message,
        },
    }
    assert engine.calls == 1
    session = store.get_session_by_api_key(api_key)
    assert session is not None
    assert len(session.active_completions) == 1


@pytest.mark.asyncio
async def test_chat_completions_without_session_key(client):
    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
    )
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_chat_completions_with_invalid_key(client):
    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers={"Authorization": "Bearer fake-key"},
    )
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_offline_chat_unknown_token_falls_through_to_standalone(client):
    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=session_headers(f"{ADMIN_KEY}:agent-online"),
    )
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_chat_completions_passes_sampling_params(client, mock_areal_client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "sp-test"},
        headers=admin_headers(),
    )
    api_key = resp.json()["sessions"][0]["session_api_key"]

    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.5,
            "top_p": 0.9,
            "max_tokens": 100,
        },
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200

    call_kwargs = mock_areal_client.chat.completions.create.call_args
    kw = call_kwargs.kwargs if call_kwargs.kwargs else call_kwargs[1]
    assert kw["temperature"] == 0.5
    assert kw["top_p"] == 0.9
    assert kw["max_tokens"] == 100
    assert "seed" not in kw


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_id", "seed_identities"),
    [
        pytest.param("seed-test", ["seed-test:0", "seed-test:1"], id="group"),
        pytest.param("", [""], id="empty-task-id"),
    ],
)
async def test_chat_completions_deterministic_seed_uses_task_identity(
    client, config, mock_areal_client, task_id, seed_identities
):
    """Derive seeds from logical task identities independently of session IDs."""
    config.deterministic_sampling = True
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": task_id, "group_size": len(seed_identities)},
        headers=admin_headers(),
    )
    sessions = resp.json()["sessions"]

    for session in sessions:
        resp = await client.post(
            "/chat/completions",
            json={
                "model": "sglang",
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers=session_headers(session["session_api_key"]),
        )
        assert resp.status_code == 200

    seeds = [
        call.kwargs["seed"]
        for call in mock_areal_client.chat.completions.create.call_args_list
    ]
    assert seeds == [
        derive_deterministic_seed(identity, 0) for identity in seed_identities
    ]
    assert len(set(seeds)) == len(seed_identities)


@pytest.mark.asyncio
async def test_chat_completions_preserves_explicit_seed(
    client, config, mock_areal_client
):
    config.deterministic_sampling = True
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "explicit-seed"},
        headers=admin_headers(),
    )
    api_key = resp.json()["sessions"][0]["session_api_key"]

    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
            "seed": 12345,
        },
        headers=session_headers(api_key),
    )

    assert resp.status_code == 200
    assert mock_areal_client.chat.completions.create.call_args.kwargs["seed"] == 12345

    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "again"}],
        },
        headers=session_headers(api_key),
    )

    assert resp.status_code == 200
    assert mock_areal_client.chat.completions.create.call_args.kwargs[
        "seed"
    ] == derive_deterministic_seed("explicit-seed", 1)


# =============================================================================
# Endpoint tests: /rl/set_reward
# =============================================================================


@pytest.mark.asyncio
async def test_set_reward_success(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "reward-test"},
        headers=admin_headers(),
    )
    api_key = resp.json()["sessions"][0]["session_api_key"]

    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200

    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200
    assert resp.json()["message"] == "success"
    data = resp.json()
    assert data["interaction_count"] == 1
    assert data["session_id"].startswith("reward-test-")
    assert data["trajectory_id"] == 0
    assert data["trajectory_ready"] is True
    assert data["ready_transition"] is True


@pytest.mark.asyncio
async def test_set_reward_no_interactions(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "reward-empty"},
        headers=admin_headers(),
    )
    api_key = resp.json()["sessions"][0]["session_api_key"]

    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(api_key),
    )
    assert resp.status_code == 400
    assert "No interactions" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_set_reward_without_session_key(client):
    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
    )
    assert resp.status_code == 401


# =============================================================================
# Endpoint tests: /rl/set_reward
# =============================================================================


@pytest.mark.asyncio
async def test_set_reward_auto_finishes(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "end-test"},
        headers=admin_headers(),
    )
    api_key = resp.json()["sessions"][0]["session_api_key"]

    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200

    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 0.0},
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["message"] == "success"
    assert "interaction_count" in data
    assert data["session_id"].startswith("end-test-")
    assert data["trajectory_id"] == 0
    assert data["trajectory_ready"] is True
    assert data["ready_transition"] is True


@pytest.mark.asyncio
async def test_set_reward_only_once_allowed(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "twice-test"},
        headers=admin_headers(),
    )
    api_key = resp.json()["sessions"][0]["session_api_key"]

    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200

    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200
    assert resp.json()["ready_transition"] is True

    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 2.0},
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200
    assert resp.json()["ready_transition"] is False
    assert resp.json()["trajectory_ready"] is True


@pytest.mark.asyncio
async def test_set_reward_timeout_delays_readiness_and_direct_callback(
    client, monkeypatch
):
    app = client._transport.app
    app.state.config.set_reward_finish_timeout = 5.0
    app.state.config.callback_server_addr = "http://controller"
    app.state.session_store = SessionStore(set_reward_finish_timeout=5.0)
    app.state.session_store.set_admin_key(ADMIN_KEY)

    callback_calls = []

    async def _mock_post_callback(
        callback_server_addr, admin_api_key, notification, timeout, **kwargs
    ):
        callback_calls.append(
            (
                callback_server_addr,
                admin_api_key,
                notification.session_id,
                notification.trajectory_id,
            )
        )
        return True

    monkeypatch.setattr(
        "areal.v2.inference_service.data_proxy.app._post_online_ready_callback",
        _mock_post_callback,
    )

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hi"}]},
        headers=session_headers(ADMIN_KEY),
    )

    reward_resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(ADMIN_KEY),
    )
    assert reward_resp.status_code == 200
    assert reward_resp.json()["ready_transition"] is False
    assert reward_resp.json()["trajectory_ready"] is False

    await _flush_ready_trajectories(app)
    assert callback_calls == []

    hitl_session = app.state.session_store.get_session("__hitl__")
    assert hitl_session is not None
    hitl_session.finalize_if_reward_timeout_elapsed(now=time.time() + 6.0)
    await _flush_ready_trajectories(app)

    assert callback_calls == [("http://controller", ADMIN_KEY, "__hitl__", 0)]


@pytest.mark.asyncio
async def test_set_reward_without_key(client):
    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 0.0},
    )
    assert resp.status_code == 401


# =============================================================================
# HITL tests — admin key → single persistent session
# =============================================================================


@pytest.mark.asyncio
async def test_hitl_admin_key_creates_single_persistent_session(client):
    resp = await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hi"}]},
        headers=session_headers(ADMIN_KEY),
    )
    assert resp.status_code == 200

    resp2 = await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "bye"}]},
        headers=session_headers(ADMIN_KEY),
    )
    assert resp2.status_code == 200

    health = await client.get("/health")
    assert health.json()["sessions"] == 1


@pytest.mark.asyncio
async def test_hitl_reuses_same_session_across_multiple_chat_requests(client):
    store: SessionStore = client._transport.app.state.session_store

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "a"}]},
        headers=session_headers(ADMIN_KEY),
    )
    session1 = store.get_session("__hitl__")
    assert session1 is not None

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "b"}]},
        headers=session_headers(ADMIN_KEY),
    )
    session2 = store.get_session("__hitl__")
    assert session1 is session2


@pytest.mark.asyncio
async def test_hitl_online_set_reward_separates_trajectories(client):
    token = ADMIN_KEY

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "t0"}]},
        headers=session_headers(token),
    )
    r0 = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(token),
    )
    assert r0.status_code == 200
    assert r0.json()["trajectory_id"] == 0

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "t1"}]},
        headers=session_headers(token),
    )
    r1 = await client.post(
        "/rl/set_reward",
        json={"reward": 2.0},
        headers=session_headers(token),
    )
    assert r1.status_code == 200
    assert r1.json()["trajectory_id"] == 1


@pytest.mark.asyncio
async def test_hitl_ready_transition_after_each_online_set_reward(client):
    token = ADMIN_KEY

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hi"}]},
        headers=session_headers(token),
    )
    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(token),
    )
    assert resp.json()["ready_transition"] is True
    assert resp.json()["trajectory_ready"] is True


# =============================================================================
# =============================================================================
@pytest.mark.asyncio
async def test_online_start_session_returns_generated_session_key(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "batch-1"},
        headers=admin_headers(),
    )
    assert resp.status_code == 201
    data = resp.json()
    assert "group_id" in data
    assert "sessions" in data
    assert len(data["sessions"]) == 1
    assert data["sessions"][0]["session_id"].startswith("batch-1-")
    assert len(data["sessions"][0]["session_api_key"]) > 0


@pytest.mark.asyncio
async def test_batch_session_produces_single_trajectory(client):
    start = await client.post(
        "/rl/start_session",
        json={"task_id": "batch-traj"},
        headers=admin_headers(),
    )
    session_api_key = start.json()["sessions"][0]["session_api_key"]
    session_id = start.json()["sessions"][0]["session_id"]

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hi"}]},
        headers=session_headers(session_api_key),
    )
    reward_resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(session_api_key),
    )
    assert reward_resp.status_code == 200
    assert reward_resp.json()["trajectory_id"] == 0
    assert reward_resp.json()["session_id"] == session_id
    assert reward_resp.json()["ready_transition"] is True


@pytest.mark.asyncio
async def test_batch_online_set_reward_completes_that_session(client):
    start = await client.post(
        "/rl/start_session",
        json={"task_id": "batch-complete"},
        headers=admin_headers(),
    )
    session_api_key = start.json()["sessions"][0]["session_api_key"]
    session_id = start.json()["sessions"][0]["session_id"]

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "q"}]},
        headers=session_headers(session_api_key),
    )
    await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(session_api_key),
    )

    export_resp = await client.post(
        "/export_trajectories",
        json={
            "session_ids": [session_id],
            "trajectory_id": 0,
            "discount": 1.0,
            "style": "individual",
        },
        headers=admin_headers(),
    )
    assert export_resp.status_code == 200
    assert "traj" in export_resp.json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raw_rewards", "normalized_rewards"),
    [
        ((1.0, 3.0), (-1.0, 1.0)),
        ((1.0, 1.0), (0.0, 0.0)),
        ((3.0,), (3.0,)),
    ],
)
async def test_export_trajectories_normalizes_rewards_within_group(
    client, monkeypatch, raw_rewards, normalized_rewards
):
    import torch

    from areal.infra.rpc.serialization import deserialize_value

    monkeypatch.setattr(
        "areal.v2.inference_service.data_proxy.app.RTensor.remotize",
        lambda obj, node_addr: obj,
    )
    start = await client.post(
        "/rl/start_session",
        json={"task_id": "normalized-group", "group_size": len(raw_rewards)},
        headers=admin_headers(),
    )
    sessions = start.json()["sessions"]
    for session, reward in zip(sessions, raw_rewards):
        await client.post(
            "/chat/completions",
            json={"model": "sglang", "messages": [{"role": "user", "content": "q"}]},
            headers=session_headers(session["session_api_key"]),
        )
        reward_response = await client.post(
            "/rl/set_reward",
            json={"reward": reward},
            headers=session_headers(session["session_api_key"]),
        )
        assert reward_response.status_code == 200

    export_response = await client.post(
        "/export_trajectories",
        json={
            "session_ids": [session["session_id"] for session in sessions],
            "discount": 1.0,
            "style": "individual",
            "reward_normalization": True,
        },
        headers=admin_headers(),
    )

    assert export_response.status_code == 200
    trajectory = deserialize_value(export_response.json()["traj"])
    torch.testing.assert_close(
        trajectory["rewards"].flatten(),
        torch.tensor(normalized_rewards),
    )
    torch.testing.assert_close(
        trajectory["original_rewards"].flatten(),
        torch.tensor(raw_rewards),
    )


@pytest.mark.asyncio
async def test_export_trajectories_normalizes_selected_sessions_and_cleans_group(
    client, monkeypatch
):
    import torch

    from areal.infra.rpc.serialization import deserialize_value

    monkeypatch.setattr(
        "areal.v2.inference_service.data_proxy.app.RTensor.remotize",
        lambda obj, node_addr: obj,
    )
    start = await client.post(
        "/rl/start_session",
        json={"task_id": "incomplete-group", "group_size": 3},
        headers=admin_headers(),
    )
    sessions = start.json()["sessions"]
    for session, reward in zip(sessions[:2], (1.0, 3.0)):
        await client.post(
            "/chat/completions",
            json={
                "model": "sglang",
                "messages": [{"role": "user", "content": "q"}],
            },
            headers=session_headers(session["session_api_key"]),
        )
        await client.post(
            "/rl/set_reward",
            json={"reward": reward},
            headers=session_headers(session["session_api_key"]),
        )

    export_response = await client.post(
        "/export_trajectories",
        json={
            "session_ids": [session["session_id"] for session in sessions],
            "export_session_ids": [session["session_id"] for session in sessions],
            "min_usable_group_size": 2,
            "reward_normalization": True,
        },
        headers=admin_headers(),
    )

    assert export_response.status_code == 200
    trajectory = deserialize_value(export_response.json()["traj"])
    torch.testing.assert_close(
        trajectory["rewards"].flatten(), torch.tensor([-1.0, 1.0])
    )
    assert trajectory["rollout_group"].validate_rows(2).row_counts == (1, 1)
    for session in sessions:
        response = await client.post(
            "/rl/set_reward",
            json={"reward": 0.0},
            headers=session_headers(session["session_api_key"]),
        )
        assert response.status_code == 401


# =============================================================================
# Coexistence tests — HITL and batch running simultaneously
# =============================================================================


@pytest.mark.asyncio
async def test_hitl_and_batch_can_run_simultaneously(client):
    start = await client.post(
        "/rl/start_session",
        json={"task_id": "coexist-batch"},
        headers=admin_headers(),
    )
    batch_key = start.json()["sessions"][0]["session_api_key"]

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hitl"}]},
        headers=session_headers(ADMIN_KEY),
    )
    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "batch"}]},
        headers=session_headers(batch_key),
    )

    hitl_reward = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(ADMIN_KEY),
    )
    batch_reward = await client.post(
        "/rl/set_reward",
        json={"reward": 2.0},
        headers=session_headers(batch_key),
    )

    assert hitl_reward.status_code == 200
    assert batch_reward.status_code == 200
    assert hitl_reward.json()["session_id"] == "__hitl__"
    assert (
        batch_reward.json()["session_id"] == start.json()["sessions"][0]["session_id"]
    )

    health = await client.get("/health")
    assert health.json()["sessions"] == 2


@pytest.mark.asyncio
async def test_admin_key_still_only_maps_to_hitl_session_while_batch_uses_session_key(
    client,
):
    store: SessionStore = client._transport.app.state.session_store

    start = await client.post(
        "/rl/start_session",
        json={"task_id": "mapping"},
        headers=admin_headers(),
    )
    batch_key = start.json()["sessions"][0]["session_api_key"]
    batch_id = start.json()["sessions"][0]["session_id"]

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hitl"}]},
        headers=session_headers(ADMIN_KEY),
    )

    hitl_session = store.get_session("__hitl__")
    batch_session = store.get_session(batch_id)
    assert hitl_session is not None
    assert batch_session is not None
    assert hitl_session is not batch_session

    batch_by_key = store.get_session_by_api_key(batch_key)
    assert batch_by_key is batch_session


# =============================================================================
# Negative tests
# =============================================================================


@pytest.mark.asyncio
async def test_online_start_session_rejects_wrong_admin_key(client):
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "reject"},
        headers={"Authorization": "Bearer wrong-key"},
    )
    assert resp.status_code == 403


@pytest.mark.asyncio
async def test_online_set_reward_rejects_unknown_session_key(client):
    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers={"Authorization": "Bearer unknown-token-xyz"},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_chat_completion_without_valid_token_falls_through_to_standalone(
    client,
):
    resp = await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": [{"role": "user", "content": "hi"}]},
        headers={"Authorization": "Bearer unknown-token-xyz"},
    )
    assert resp.status_code == 200


@pytest.mark.asyncio
async def test_export_trajectories_not_found(client):
    resp = await client.post(
        "/export_trajectories",
        json={"session_ids": ["nonexistent"], "discount": 1.0, "style": "individual"},
        headers=admin_headers(),
    )
    assert resp.status_code == 200
    assert resp.json()["traj"] == {}


@pytest.mark.asyncio
async def test_export_trajectories_without_admin_key(client):
    resp = await client.post(
        "/export_trajectories",
        json={"session_ids": ["x"], "discount": 1.0, "style": "individual"},
    )
    assert resp.status_code == 401


@pytest.mark.asyncio
async def test_export_trajectories_drops_retry_orphans_before_discount(
    client, monkeypatch
):
    from areal.infra.rpc.serialization import deserialize_value

    monkeypatch.setattr(
        "areal.v2.inference_service.data_proxy.app.RTensor.remotize",
        lambda obj, node_addr: obj,
    )
    start = await client.post(
        "/rl/start_session",
        json={"task_id": "retry-orphan"},
        headers=admin_headers(),
    )
    session = start.json()["sessions"][0]
    headers = session_headers(session["session_api_key"])
    initial_messages = [{"role": "user", "content": "hi"}]

    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": initial_messages},
        headers=headers,
    )
    await client.post(
        "/chat/completions",
        json={"model": "sglang", "messages": initial_messages},
        headers=headers,
    )
    await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": initial_messages
            + [
                {"role": "assistant", "content": "Hello!"},
                {"role": "user", "content": "more"},
            ],
        },
        headers=headers,
    )
    reward_response = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=headers,
    )
    assert reward_response.status_code == 200

    app = client._transport.app
    session_data = app.state.session_store.get_session(session["session_id"])
    assert session_data is not None
    ready = next(iter(session_data._ready_trajectories.values()))
    for interaction in ready.completions.values():
        interaction.chat_template_type = "concat"

    export_response = await client.post(
        "/export_trajectories",
        json={
            "session_ids": [session["session_id"]],
            "discount": 1.0,
            "style": "concat",
            "drop_retry_orphans": True,
        },
        headers=admin_headers(),
    )

    assert export_response.status_code == 200
    trajectory = deserialize_value(export_response.json()["traj"])
    assert trajectory["input_ids"].shape[0] == 1


# =============================================================================
# =============================================================================
@pytest.mark.asyncio
async def test_online_chat_completion_implicitly_binds_session(client):
    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=session_headers(ADMIN_KEY),
    )
    assert resp.status_code == 200

    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json()["sessions"] == 1


@pytest.mark.asyncio
async def test_online_set_reward_returns_trajectory_metadata(client):
    token = ADMIN_KEY
    await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=session_headers(token),
    )

    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(token),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == "__hitl__"
    assert data["trajectory_id"] == 0
    assert data["trajectory_ready"] is True
    assert data["ready_transition"] is True


@pytest.mark.asyncio
async def test_online_set_reward_duplicate_is_idempotent(client):
    token = ADMIN_KEY
    await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=session_headers(token),
    )

    first = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(token),
    )
    second = await client.post(
        "/rl/set_reward",
        json={"reward": 2.0},
        headers=session_headers(token),
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["trajectory_id"] == second.json()["trajectory_id"] == 0
    assert first.json()["ready_transition"] is True
    assert second.json()["ready_transition"] is False


@pytest.mark.asyncio
async def test_online_export_latest_ready_without_trajectory_id(
    client, inline_export_tensors
):
    import torch

    from areal.infra.rpc.serialization import deserialize_value

    token = ADMIN_KEY

    await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "first"}],
        },
        headers=session_headers(token),
    )
    first_reward = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(token),
    )
    assert first_reward.status_code == 200

    await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "second"}],
        },
        headers=session_headers(token),
    )
    second_reward = await client.post(
        "/rl/set_reward",
        json={"reward": 2.0},
        headers=session_headers(token),
    )
    assert second_reward.status_code == 200
    assert second_reward.json()["trajectory_id"] == 1

    export_resp = await client.post(
        "/export_trajectories",
        json={"session_ids": ["__hitl__"], "discount": 1.0, "style": "individual"},
        headers=admin_headers(),
    )
    assert export_resp.status_code == 200
    trajectory = deserialize_value(export_resp.json()["traj"])
    torch.testing.assert_close(
        trajectory["rewards"], torch.tensor([2.0]), rtol=0, atol=0
    )
    assert trajectory["input_ids"].shape == (1, 6)
    health = await client.get("/health")
    assert health.json()["sessions"] == 0


@pytest.mark.asyncio
async def test_online_export_explicit_trajectory_id(client, inline_export_tensors):
    import torch

    from areal.infra.rpc.serialization import deserialize_value

    token = ADMIN_KEY

    await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "first"}],
        },
        headers=session_headers(token),
    )
    first_reward = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(token),
    )
    assert first_reward.status_code == 200

    await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "second"}],
        },
        headers=session_headers(token),
    )
    second_reward = await client.post(
        "/rl/set_reward",
        json={"reward": 2.0},
        headers=session_headers(token),
    )
    assert second_reward.status_code == 200

    export_resp = await client.post(
        "/export_trajectories",
        json={
            "session_ids": ["__hitl__"],
            "trajectory_id": 0,
            "discount": 1.0,
            "style": "individual",
            "remove_session": False,
        },
        headers=admin_headers(),
    )
    assert export_resp.status_code == 200
    trajectory = deserialize_value(export_resp.json()["traj"])
    torch.testing.assert_close(
        trajectory["rewards"], torch.tensor([1.0]), rtol=0, atol=0
    )

    health = await client.get("/health")
    assert health.status_code == 200
    assert health.json()["sessions"] == 1

    # Exporting one ready trajectory must not consume the other one.
    second_export = await client.post(
        "/export_trajectories",
        json={"session_ids": ["__hitl__"], "trajectory_id": 1},
        headers=admin_headers(),
    )
    assert second_export.status_code == 200
    trajectory = deserialize_value(second_export.json()["traj"])
    torch.testing.assert_close(
        trajectory["rewards"], torch.tensor([2.0]), rtol=0, atol=0
    )
    health = await client.get("/health")
    assert health.json()["sessions"] == 0


# =============================================================================
# Endpoint tests: /health (updated with sessions count)
# =============================================================================


@pytest.mark.asyncio
async def test_health_includes_sessions(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "sessions" in data
    assert data["sessions"] == 0


@pytest.mark.asyncio
async def test_health_sessions_count_after_start(client):
    # Start a session
    await client.post(
        "/rl/start_session",
        json={"task_id": "health-test"},
        headers=admin_headers(),
    )
    resp = await client.get("/health")
    assert resp.json()["sessions"] == 1


# =============================================================================
# Full lifecycle test
# =============================================================================


@pytest.mark.asyncio
async def test_full_session_lifecycle(client, inline_export_tensors):
    """Test the complete flow: start → chat → set_reward → export."""
    import torch

    from areal.infra.rpc.serialization import deserialize_value

    # 1. Start session
    resp = await client.post(
        "/rl/start_session",
        json={"task_id": "lifecycle"},
        headers=admin_headers(),
    )
    assert resp.status_code == 201
    session_id = resp.json()["sessions"][0]["session_id"]
    api_key = resp.json()["sessions"][0]["session_api_key"]

    # 2. Chat completion
    resp = await client.post(
        "/chat/completions",
        json={
            "model": "sglang",
            "messages": [{"role": "user", "content": "What is 2+2?"}],
        },
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200
    assert resp.json()["object"] == "chat.completion"

    # 3. Set reward (auto-finishes session)
    resp = await client.post(
        "/rl/set_reward",
        json={"reward": 1.0},
        headers=session_headers(api_key),
    )
    assert resp.status_code == 200
    assert resp.json()["interaction_count"] == 1
    assert resp.json()["ready_transition"] is True

    # 4. Export trajectories
    resp = await client.post(
        "/export_trajectories",
        json={"session_ids": [session_id], "discount": 1.0, "style": "individual"},
        headers=admin_headers(),
    )
    assert resp.status_code == 200
    data = resp.json()
    assert set(data) == {"traj"}
    trajectory = deserialize_value(data["traj"])
    torch.testing.assert_close(
        trajectory["input_ids"],
        torch.tensor([[100, 200, 300, 1234, 5678, 2]]),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        trajectory["loss_mask"], torch.tensor([[0, 0, 0, 1, 1, 1]]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        trajectory["rewards"], torch.tensor([1.0]), rtol=0, atol=0
    )
    health = await client.get("/health")
    assert health.json()["sessions"] == 0


@pytest.mark.asyncio
async def test_export_trajectories_preserves_r3_routing_rtensors(client):
    app = client._transport.app
    app.state.config.return_routed_experts = True
    app.state.config.r3_num_moe_layers = 2
    app.state.config.r3_topk = 2
    app.state.config.serving_addr = "127.0.0.1:18082"

    start = await client.post(
        "/rl/start_session",
        json={"task_id": "r3-export"},
        headers=admin_headers(),
    )
    session_api_key = start.json()["sessions"][0]["session_api_key"]
    session_id = start.json()["sessions"][0]["session_id"]

    store: SessionStore = app.state.session_store
    session = store.get_session(session_id)
    assert session is not None

    routed = np.arange(1, 1 + 3 * 4, dtype=np.int32).reshape(3, 4)
    interaction = InteractionWithTokenLogpReward(
        model_response=ModelResponse(
            input_tokens=[1, 2],
            output_tokens=[3, 4],
            output_logprobs=[-0.2, -0.1],
            output_versions=[0, 0],
            routed_experts=routed,
        ),
        messages=[{"role": "user", "content": "route"}],
        output_message_list=[{"role": "assistant", "content": "ok"}],
    )
    interaction.interaction_id = "r3-interaction"
    session.active_completions["r3-interaction"] = interaction

    reward_resp = await client.post(
        "/rl/set_reward",
        json={"interaction_id": "r3-interaction", "reward": 1.0},
        headers=session_headers(session_api_key),
    )
    assert reward_resp.status_code == 200

    export_resp = await client.post(
        "/export_trajectories",
        json={
            "session_ids": [session_id],
            "trajectory_id": 0,
            "discount": 1.0,
            "style": "individual",
        },
        headers=admin_headers(),
    )

    assert export_resp.status_code == 200
    traj = deserialize_value(export_resp.json()["traj"])
    assert set(("routed_experts", "r3_routing_valid")).issubset(traj)
    assert traj["routed_experts"].shape == (1, 4, 2, 2)
    assert traj["r3_routing_valid"].shape == (1,)
