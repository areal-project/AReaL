"""Unit tests for the proxy rollout server's session key handling."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
import torch
import uvloop

from areal.api import ModelResponse
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.client import ContextLengthExceededError
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.proxy import workflow as proxy_workflow
from areal.experimental.openai.proxy.server import (
    SessionData,
    derive_session_gateway_api_key,
    derive_session_gateway_token,
    deserialize_interactions,
)
from areal.experimental.openai.proxy.tensor_reference import GroupTensorStoreRegistry
from areal.experimental.openai.tool_call_parser import InvalidToolCallError
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra.processor_cache import ProcessorCacheRegistry
from areal.infra.remote_inf_engine import GroupedRolloutWorkflow
from areal.infra.rpc.serialization import deserialize_value
from areal.infra.workflow_context import WorkflowContext
from areal.reward.prm import BaseScorer, PRMConfig, PRMRunner
from areal.utils import stats_tracker
from areal.utils.session_request_ids import SessionRequestIds

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ADMIN_KEY = "test-admin-key"


@pytest.mark.asyncio
@pytest.mark.parametrize("exclude_auxiliary", [False, True])
@pytest.mark.parametrize("content_blocks", [False, True])
async def test_auxiliary_title_cannot_replace_successful_task_reward(
    monkeypatch, exclude_auxiliary, content_blocks
):
    """A reasoning-only title after a valid solve must not zero its reward."""
    title_prompt = "Generate a session title from the completed conversation."
    metadata = {"auxiliary_system_prompts": [title_prompt]} if exclude_auxiliary else {}
    session = SessionData(session_id="task", metadata=metadata)
    monkeypatch.setattr(srv, "_openai_client", object())
    monkeypatch.setattr(srv, "_session_cache", {"task": session})

    async def create_fn(messages, areal_cache, **kwargs):
        is_title = messages[0]["content"] == title_prompt
        key = "title" if is_title else "solve"
        interaction = _prm_interaction(key, [1], [2], messages)
        interaction.reward = None
        interaction.metadata["response_parse"] = {
            "tool_call_parse_failed": False,
            "has_content": not is_title,
            "has_tool_calls": False,
        }
        areal_cache[key] = interaction
        return key

    assert (
        await srv._call_client_create(
            create_fn,
            {"messages": [{"role": "user", "content": "Write verifier.py"}]},
            "task",
        )
        == "solve"
    )
    assert (
        await srv._call_client_create(
            create_fn,
            {
                "messages": [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": title_prompt}]
                        if content_blocks
                        else title_prompt,
                    }
                ]
            },
            "task",
        )
        == "title"
    )
    session.completions.set_reward("solve" if exclude_auxiliary else "title", 1.0)
    exported = session.export_interactions(
        discount=1.0, style="concat", episode_reward=1.0
    )
    assert set(exported) == ({"solve"} if exclude_auxiliary else {"solve", "title"})
    assert exported["solve"].reward == (1.0 if exclude_auxiliary else 0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
async def test_auxiliary_failure_is_isolated_only_for_tool_free_matching_requests(
    monkeypatch, with_tools
):
    from fastapi import HTTPException

    session = SessionData(
        session_id="task", metadata={"auxiliary_system_prompts": ["Title request"]}
    )
    monkeypatch.setattr(srv, "_openai_client", object())
    monkeypatch.setattr(srv, "_session_cache", {"task": session})

    async def create_fn(messages, tools=None, **kwargs):
        raise RuntimeError("generation failed")

    request = {"messages": [{"role": "system", "content": "Title request"}]}
    if with_tools:
        request["tools"] = [{"type": "function", "function": {"name": "solve"}}]
    with pytest.raises(HTTPException):
        await srv._call_client_create(create_fn, request, "task")
    assert session.system_error is with_tools


@pytest.mark.asyncio
@pytest.mark.parametrize("exclude_auxiliary", [False, True])
@pytest.mark.parametrize("title_shape", ["instructions", "input_system"])
async def test_responses_auxiliary_title_preserves_task_reward(
    monkeypatch, exclude_auxiliary, title_shape
):
    metadata = {"auxiliary_system_prompts": ["Title"]} if exclude_auxiliary else {}
    session = SessionData(session_id="task", metadata=metadata)
    monkeypatch.setattr(srv, "_session_cache", {"task": session})

    async def create_fn(input, areal_cache, instructions=None, **kwargs):
        is_title = instructions == "Title" or isinstance(input, list)
        key = "title" if is_title else "solve"
        messages = [{"role": "user", "content": "request"}]
        interaction = _prm_interaction(key, [1], [2], messages)
        interaction.reward = None
        interaction.metadata["response_parse"] = {
            "tool_call_parse_failed": False,
            "has_content": not is_title,
            "has_tool_calls": False,
        }
        areal_cache[key] = interaction
        return key

    monkeypatch.setattr(
        srv,
        "_openai_client",
        SimpleNamespace(responses=SimpleNamespace(create=create_fn)),
    )
    assert await srv.responses({"input": "Write verifier.py"}, "task") == "solve"
    title_request = (
        {"instructions": "Title", "input": "Summarize"}
        if title_shape == "instructions"
        else {
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": "Title"}],
                }
            ]
        }
    )
    assert await srv.responses(title_request, "task") == "title"
    session.completions.set_reward("solve" if exclude_auxiliary else "title", 1.0)
    exported = session.export_interactions(
        discount=1.0, style="concat", episode_reward=1.0
    )
    assert set(exported) == ({"solve"} if exclude_auxiliary else {"solve", "title"})
    assert exported["solve"].reward == (1.0 if exclude_auxiliary else 0.0)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses"])
@pytest.mark.parametrize("disable_default_tools", [False, True])
async def test_auxiliary_policy_checks_effective_session_tools(
    monkeypatch, protocol, disable_default_tools
):
    tools = [{"type": "function", "function": {"name": "solve"}}]
    session = SessionData(
        session_id="task",
        metadata={
            "auxiliary_system_prompts": ["Title"],
            "generation_args": {"tools": tools},
        },
    )
    monkeypatch.setattr(srv, "_openai_client", object())
    monkeypatch.setattr(srv, "_session_cache", {"task": session})
    observed = []

    async def create_fn(
        areal_cache, messages=None, instructions=None, tools=None, **kwargs
    ):
        observed.append((areal_cache, tools))

    request = (
        {"messages": [{"role": "system", "content": "Title"}]}
        if protocol == "chat"
        else {"instructions": "Title", "input": "Summarize"}
    )
    if disable_default_tools:
        request["tools"] = []
    await srv._call_client_create(
        create_fn, request, "task", responses_api=protocol == "responses"
    )
    cache, effective_tools = observed[0]
    assert effective_tools == ([] if disable_default_tools else tools)
    assert (cache is session.completions) is not disable_default_tools


@pytest.mark.asyncio
@pytest.mark.parametrize("with_tools", [False, True])
async def test_responses_http_auxiliary_materializes_tools(monkeypatch, with_tools):
    """FastAPI's lazy tools iterator must retain both emptiness and tool values."""
    from fastapi.responses import JSONResponse

    tool = {
        "type": "function",
        "name": "solve",
        "parameters": {"type": "object"},
        "strict": False,
    }
    session = SessionData(
        session_id="task",
        metadata={
            "auxiliary_system_prompts": ["Title"],
            "generation_args": {"tools": [tool]},
        },
    )
    session.completions["solve"] = _prm_interaction("solve", [1], [2], [])
    observed = []

    async def create(input, areal_cache, tools=None, **kwargs):
        observed.append(list(tools))
        interaction = _prm_interaction("title", [3], [4], [])
        interaction.reward = None
        interaction.metadata["response_parse"] = {
            "has_content": with_tools,
            "has_tool_calls": False,
            "tool_call_parse_failed": False,
        }
        areal_cache["title"] = interaction
        return JSONResponse({"id": "title"})

    monkeypatch.setattr(
        srv, "_openai_client", SimpleNamespace(responses=SimpleNamespace(create=create))
    )
    srv._session_cache["task"] = session
    srv._api_key_to_session["task-key"] = "task"
    headers = {"Authorization": "Bearer task-key"}
    async with _client() as client:
        response = await client.post(
            "/responses",
            headers=headers,
            json={
                "model": "test",
                "instructions": "Title",
                "input": "Summarize",
                "tools": [tool] if with_tools else [],
            },
        )
        assert response.status_code == 200, response.text
        rewarded = await client.post(
            "/rl/set_reward", headers=headers, json={"reward": 1.0}
        )
    assert rewarded.status_code == 200
    assert observed == [[tool] if with_tools else []]
    exported = session.export_interactions(
        discount=1.0, style="concat", episode_reward=1.0
    )
    assert set(exported) == ({"solve", "title"} if with_tools else {"solve"})
    assert exported["title" if with_tools else "solve"].reward == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint,payload,auxiliary",
    [
        (
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": "Title"},
                    {"role": "system", "content": "Solve"},
                ]
            },
            False,
        ),
        (
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": "Title"},
                    {"role": "developer", "content": "Solve"},
                ]
            },
            False,
        ),
        (
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": "Title"},
                    {"role": "system", "content": ""},
                ]
            },
            True,
        ),
        (
            "/v1/chat/completions",
            {
                "messages": [
                    {"role": "user", "content": "Solve"},
                    {"role": "system", "content": "Title"},
                ]
            },
            False,
        ),
        (
            "/responses",
            {
                "instructions": "Title",
                "input": [{"role": "system", "content": "Solve"}],
            },
            False,
        ),
        (
            "/responses",
            {
                "instructions": "Title",
                "input": [{"role": "developer", "content": "Solve"}],
            },
            False,
        ),
        (
            "/responses",
            {
                "instructions": "",
                "input": [
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": "Title"}],
                    }
                ],
            },
            True,
        ),
        (
            "/responses",
            {"instructions": "  ", "input": [{"role": "system", "content": "Title"}]},
            True,
        ),
        ("/responses", {"input": [{"role": "system", "content": "Title"}]}, True),
    ],
)
async def test_auxiliary_http_requires_one_unambiguous_instruction(
    monkeypatch, endpoint, payload, auxiliary
):
    """Extra instructions retain training; empty instructions cannot hide a title."""
    from fastapi.responses import JSONResponse

    session = SessionData(
        session_id="task", metadata={"auxiliary_system_prompts": ["Title"]}
    )
    session.completions["solve"] = _prm_interaction("solve", [1], [2], [])

    async def create(
        areal_cache, messages=None, input=None, instructions=None, **kwargs
    ):
        interaction = _prm_interaction("followup", [3], [4], [])
        interaction.reward = None
        interaction.metadata["response_parse"] = {
            "has_content": not auxiliary,
            "has_tool_calls": False,
            "tool_call_parse_failed": False,
        }
        areal_cache["followup"] = interaction
        return JSONResponse({"id": "followup"})

    monkeypatch.setattr(
        srv,
        "_openai_client",
        SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            responses=SimpleNamespace(create=create),
        ),
    )
    srv._session_cache["task"] = session
    srv._api_key_to_session["task-key"] = "task"
    headers = {"Authorization": "Bearer task-key"}
    async with _client() as client:
        response = await client.post(
            endpoint, headers=headers, json={"model": "test", **payload}
        )
        assert response.status_code == 200
        rewarded = await client.post(
            "/rl/set_reward", headers=headers, json={"reward": 1.0}
        )
    assert rewarded.status_code == 200
    exported = session.export_interactions(
        discount=1.0, style="concat", episode_reward=1.0
    )
    assert set(exported) == ({"solve"} if auxiliary else {"solve", "followup"})
    assert exported["solve" if auxiliary else "followup"].reward == 1.0


@pytest.mark.asyncio
async def test_chat_auxiliary_policy_ignores_responses_only_session_instructions(
    monkeypatch,
):
    """Unsupported Responses defaults cannot hide an ordinary Chat training call."""
    session = SessionData(
        session_id="task",
        metadata={
            "auxiliary_system_prompts": ["Title"],
            "generation_args": {"instructions": "Title"},
        },
    )
    monkeypatch.setattr(srv, "_openai_client", object())
    monkeypatch.setattr(srv, "_session_cache", {"task": session})

    async def create(messages, areal_cache, temperature=1.0, top_p=1.0):
        return areal_cache

    cache = await srv._call_client_create(
        create, {"messages": [{"role": "user", "content": "Solve task"}]}, "task"
    )
    assert cache is session.completions


@pytest.mark.asyncio
@pytest.mark.parametrize("default_prompt", ["Title", "Solve"])
@pytest.mark.parametrize("request_prompt", ["Title", "Solve"])
@pytest.mark.parametrize("use_input_system", [False, True])
async def test_responses_http_ignores_chat_message_defaults(
    monkeypatch, default_prompt, request_prompt, use_input_system
):
    """Only instructions consumed by Responses may select an auxiliary cache."""
    from fastapi.responses import JSONResponse

    session = SessionData(
        session_id="task",
        metadata={
            "auxiliary_system_prompts": ["Title"],
            "generation_args": {
                "messages": [{"role": "system", "content": default_prompt}]
            },
        },
    )
    session.completions["previous"] = _prm_interaction("previous", [1], [2], [])
    observed = []

    async def create(input, areal_cache, instructions=None, temperature=1.0, top_p=1.0):
        observed.append((input, instructions))
        interaction = _prm_interaction("current", [3], [4], [])
        interaction.reward = None
        interaction.metadata["response_parse"] = {
            "has_content": request_prompt != "Title",
            "has_tool_calls": False,
            "tool_call_parse_failed": False,
        }
        areal_cache["current"] = interaction
        return JSONResponse({"id": "current"})

    monkeypatch.setattr(
        srv, "_openai_client", SimpleNamespace(responses=SimpleNamespace(create=create))
    )
    srv._session_cache["task"] = session
    srv._api_key_to_session["task-key"] = "task"
    headers = {"Authorization": "Bearer task-key"}
    payload = (
        {"input": [{"role": "system", "content": request_prompt}]}
        if use_input_system
        else {"instructions": request_prompt, "input": "task"}
    )
    async with _client() as client:
        response = await client.post(
            "/responses",
            headers=headers,
            json={"model": "test", **payload},
        )
        assert response.status_code == 200, response.text
        rewarded = await client.post(
            "/rl/set_reward", headers=headers, json={"reward": 1.0}
        )
    assert rewarded.status_code == 200
    assert observed == [(payload["input"], payload.get("instructions"))]
    exported = session.export_interactions(
        discount=1.0, style="concat", episode_reward=1.0
    )
    auxiliary = request_prompt == "Title"
    assert set(exported) == ({"previous"} if auxiliary else {"previous", "current"})
    assert exported["previous" if auxiliary else "current"].reward == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("allowlist", [[], ["Title"]])
async def test_responses_http_lazy_validation_records_system_error(
    monkeypatch, allowlist
):
    """Validation before classification must preserve JSON errors and task flags."""
    session = SessionData(
        session_id="task", metadata={"auxiliary_system_prompts": allowlist}
    )
    calls = []

    async def create(input, areal_cache, **kwargs):
        calls.append(input)

    monkeypatch.setattr(
        srv, "_openai_client", SimpleNamespace(responses=SimpleNamespace(create=create))
    )
    srv._session_cache["task"] = session
    srv._api_key_to_session["task-key"] = "task"
    transport = httpx.ASGITransport(app=srv.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/responses",
            headers={"Authorization": "Bearer task-key"},
            json={
                "model": "test",
                "instructions": "Title",
                "input": "task",
                "tools": [{"type": "function", "parameters": {"type": "object"}}],
            },
        )
    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    assert "detail" in response.json()
    assert session.system_error
    assert "ValidationError" in session.system_error_message
    assert calls == []
    assert len(session.completions) == 0


@pytest.mark.asyncio
async def test_auxiliary_stream_does_not_register_training_completion_alias(
    monkeypatch,
):
    """Concurrent streams may only alias interactions in the real training cache."""
    from openai.types.chat import ChatCompletionChunk

    session = SessionData(
        session_id="task", metadata={"auxiliary_system_prompts": ["Title"]}
    )

    async def create(messages, areal_cache, **kwargs):
        key = "title" if messages[0]["role"] == "system" else "solve"
        areal_cache[key] = _prm_interaction(key, [1], [2], messages)

        async def chunks():
            yield ChatCompletionChunk(
                id=key,
                created=0,
                model="test",
                object="chat.completion.chunk",
                choices=[
                    {"index": 0, "delta": {"content": key}, "finish_reason": "stop"}
                ],
            )

        return chunks()

    monkeypatch.setattr(
        srv,
        "_openai_client",
        SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    srv._session_cache["task"] = session
    srv._api_key_to_session["task-key"] = "task"
    async with _client() as client:
        replies = await asyncio.gather(
            *[
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": "Bearer task-key"},
                    json={"model": "test", "messages": [message], "stream": True},
                )
                for message in [
                    {"role": "user", "content": "Solve"},
                    {"role": "system", "content": "Title"},
                ]
            ]
        )
    assert all(response.status_code == 200 for response in replies)
    assert all("[DONE]" in response.text for response in replies)
    assert set(session.completions) == {"solve"}
    assert list(session.stream_completion_aliases.values()) == ["solve"]


@pytest.mark.asyncio
async def test_auxiliary_invalid_tool_call_does_not_poison_task_session(monkeypatch):
    session = SessionData(
        session_id="task", metadata={"auxiliary_system_prompts": ["Title request"]}
    )
    monkeypatch.setattr(srv, "_openai_client", object())
    monkeypatch.setattr(srv, "_session_cache", {"task": session})

    async def create_fn(messages, **kwargs):
        raise InvalidToolCallError("invalid title output")

    with pytest.raises(InvalidToolCallError):
        await srv._call_client_create(
            create_fn,
            {"messages": [{"role": "system", "content": "Title request"}]},
            "task",
        )
    assert "task" not in srv._session_invalid_tool_errors


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_form", ["flat", "nested", "both"])
async def test_template_options_survive_proxy_filtering(monkeypatch, wire_form):
    options = {"enable_thinking": True, "reasoning_effort": "medium"}
    request = {"unsupported_option": "ignored"}
    if wire_form in ("flat", "both"):
        request["chat_template_kwargs"] = options
    if wire_form in ("nested", "both"):
        request["extra_body"] = {
            "chat_template_kwargs": {"reasoning_effort": "low"},
            "other_extension": 1,
        }
    original = deepcopy(request)
    monkeypatch.setattr(srv, "_openai_client", object())
    srv._session_cache["session"] = SessionData(session_id="session")

    async def create_fn(extra_body=None, **kwargs):
        assert "unsupported_option" not in kwargs
        return extra_body

    result = await srv._call_client_create(create_fn, request, "session")
    expected = dict(options) if wire_form != "nested" else {}
    if wire_form != "flat":
        if wire_form == "nested":
            expected["reasoning_effort"] = "low"
        assert result["other_extension"] == 1
    assert result["chat_template_kwargs"] == expected
    assert request == original


@pytest.mark.asyncio
async def test_template_precedence_preserves_session_thinking(monkeypatch):
    monkeypatch.setattr(srv, "_openai_client", object())
    monkeypatch.setattr(
        srv,
        "_engine",
        SimpleNamespace(
            config=SimpleNamespace(
                agent=SimpleNamespace(
                    chat_template_kwargs={
                        "thinking_option": "off",
                        "reasoning_effort": "low",
                        "custom_default": 42,
                    }
                )
            )
        ),
    )
    srv._session_cache["session"] = SessionData(
        session_id="session",
        metadata={"chat_template_kwargs": {"enable_thinking": True}},
    )

    async def create_fn(extra_body=None, **kwargs):
        return extra_body

    result = await srv._call_client_create(
        create_fn,
        {
            "extra_body": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
            "chat_template_kwargs": {"thinking": False, "reasoning_effort": "high"},
        },
        "session",
    )
    assert result["chat_template_kwargs"] == {
        "custom_default": 42,
        "reasoning_effort": "high",
        "enable_thinking": True,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [[], "medium", 1])
async def test_invalid_template_options_return_bad_request(monkeypatch, invalid):
    from fastapi import HTTPException

    monkeypatch.setattr(srv, "_openai_client", object())
    srv._session_cache["session"] = SessionData(session_id="session")

    async def create_fn(extra_body=None, **kwargs):
        pytest.fail("Invalid template options reached the client")

    with pytest.raises(HTTPException) as exc:
        await srv._call_client_create(
            create_fn, {"chat_template_kwargs": invalid}, "session"
        )
    assert exc.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize("use_model", [False, True])
@pytest.mark.parametrize(
    "explicit_limit", [None, "max_tokens", "max_completion_tokens"]
)
async def test_session_generation_defaults_respect_explicit_limits(
    monkeypatch, use_model, explicit_limit
):
    from pydantic import BaseModel

    class Request(BaseModel):
        max_tokens: int | None = None
        max_completion_tokens: int | None = None
        temperature: float = 1.0

    monkeypatch.setattr(srv, "_openai_client", object())
    srv._session_cache["session"] = SessionData(
        session_id="session",
        metadata={"generation_args": {"max_tokens": 128, "temperature": 0.6}},
    )
    payload = {explicit_limit: 32} if explicit_limit else {}
    request = Request(**payload) if use_model else payload

    async def create_fn(
        max_tokens=None,
        max_completion_tokens=None,
        temperature=None,
        top_p=None,
        areal_cache=None,
        processor_cache=None,
    ):
        return max_tokens, max_completion_tokens, temperature

    result = await srv._call_client_create(create_fn, request, "session")
    assert result == (
        (32 if explicit_limit == "max_tokens" else None) if explicit_limit else 128,
        32 if explicit_limit == "max_completion_tokens" else None,
        0.6,
    )


@pytest.fixture(autouse=True)
def _reset_server_globals(monkeypatch):
    """Reset all module-level globals before each test."""
    monkeypatch.setattr(srv, "_session_cache", {})
    monkeypatch.setattr(srv, "_pending_backend_closes", {})
    monkeypatch.setattr(srv, "_retired_groups", {})
    monkeypatch.setattr(srv, "_api_key_to_session", {})
    monkeypatch.setattr(srv, "_session_to_api_key", {})
    monkeypatch.setattr(srv, "_session_invalid_tool_errors", {})
    monkeypatch.setattr(srv, "_capacity", 0)
    monkeypatch.setattr(srv, "_admin_api_key", _ADMIN_KEY)
    monkeypatch.setattr(srv, "_lock", threading.Lock())
    monkeypatch.setattr(srv, "_last_cleanup_time", 0.0)
    monkeypatch.setattr(srv, "_worker_role", None)
    monkeypatch.setattr(srv, "_worker_index", None)
    monkeypatch.setattr(srv, "_engine", None)
    monkeypatch.setattr(srv, "_openai_client", None)
    monkeypatch.setattr(srv, "_processor_cache_registry", ProcessorCacheRegistry())
    monkeypatch.setattr(srv, "_group_tensor_store_registry", GroupTensorStoreRegistry())


httpx = pytest.importorskip("httpx")

_transport = httpx.ASGITransport(app=srv.app)


def _client():
    return httpx.AsyncClient(transport=_transport, base_url="http://testserver")


def _admin_headers():
    return {"Authorization": f"Bearer {_ADMIN_KEY}"}


@pytest.mark.asyncio
async def test_auxiliary_call_records_parent_server_timing_with_isolated_cache(
    monkeypatch,
):
    trace = srv.ProxySessionTrace()
    monkeypatch.setattr(srv, "_capacity", 1)
    monkeypatch.setattr(srv, "_session_trace", trace)
    monkeypatch.setattr(srv, "_openai_client", object())
    async with _client() as client:
        started = await client.post(
            "/rl/start_session",
            headers=_admin_headers(),
            json={
                "task_id": "task",
                "metadata": {"auxiliary_system_prompts": ["Title"]},
            },
        )
    started.raise_for_status()
    session = srv._session_cache[started.json()["session_id"]]
    session_uuid = session.sglang_request_ids.session_uuid

    async def create_fn(messages, areal_cache, **kwargs):
        ids = SessionRequestIds.current()
        assert ids is session.sglang_request_ids
        assert ids.session_uuid == session_uuid
        assert areal_cache is not session.completions
        index = ids.next_call_index()
        rid = ids.request_rid(index, 1)
        ids.record_server_timing(
            rid, 2.0, 10.0, call_index=index, attempt=1, backend="worker"
        )
        return rid

    rid = await srv._call_client_create(
        create_fn,
        {"messages": [{"role": "system", "content": "Title"}]},
        session.session_id,
    )
    events = trace.events_after(0)["events"]
    assert all(
        e["session_uuid"] == session_uuid and e["session_id"] == session.session_id
        for e in events
    )
    (timing,) = [e for e in events if e["kind"] == "server_generate"]
    assert (
        timing["source_id"],
        timing["started_at"],
        timing["ended_at"],
    ) == (rid, 8.0, 10.0)
    assert (timing["call_index"], timing["attempt"], timing["backend"]) == (
        1,
        1,
        "worker",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("tensor_payload", [False, True])
async def test_export_restores_session_and_interaction_metadata(
    monkeypatch, tensor_payload
):
    """Session metadata survives the actual HTTP export for both trajectory formats."""
    monkeypatch.setattr(srv, "_capacity", 1)
    async with _client() as client:
        started = await client.post(
            "/rl/start_session",
            headers=_admin_headers(),
            json={
                "task_id": "metadata-test",
                "metadata": {"arena_task_id": "arena-a", "label": "session"},
            },
        )
        assert started.status_code == 200
        session_id = started.json()["session_id"]
        session = srv._session_cache[session_id]
        interaction = InteractionWithTokenLogpReward(
            messages=[{"role": "user", "content": "question"}],
            output_message_list=[{"role": "assistant", "content": "answer"}],
            reward=1.0,
        )
        # Assignment lets the old code reach the missing serialization path.
        interaction.metadata = {"label": "interaction"}
        interaction.interaction_id = "turn"
        if tensor_payload:
            interaction._cache = {"input_ids": torch.tensor([[1, 2]])}
        session.completions["turn"] = interaction
        session.finish()
        response = await client.post(
            "/export_trajectories",
            headers=_admin_headers(),
            json={"session_id": session_id, "style": "individual"},
        )

    assert response.status_code == 200
    restored = deserialize_interactions(response.json()["interactions"])["turn"]
    assert restored.metadata == {"arena_task_id": "arena-a", "label": "interaction"}
    assert session.metadata["label"] == "session"
    assert restored.has_tensor_data is tensor_payload
    if tensor_payload:
        torch.testing.assert_close(
            restored.to_tensor_dict()["input_ids"],
            torch.tensor([[1, 2]]),
            rtol=0,
            atol=0,
        )
    else:
        assert restored.messages == interaction.messages
    legacy_payload = response.json()["interactions"]
    legacy_payload["turn"].pop("metadata", None)
    assert deserialize_interactions(legacy_payload)["turn"].metadata == {}


@pytest.mark.asyncio
async def test_finalized_group_discards_unexported_sessions_only(monkeypatch):
    """Completed exports survive while a pruned member's cache and keys are released."""
    monkeypatch.setattr(srv, "_capacity", 5)
    async with _client() as client:

        async def start(task_id, group):
            return await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={
                    "task_id": task_id,
                    "processor_cache_group_id": group,
                    "processor_cache_group_size": 2,
                },
            )

        async def end(started):
            response = await client.post(
                "/rl/end_session",
                headers={"Authorization": "Bearer " + started["api_key"]},
            )
            assert response.status_code == 200

        group = "train:10:original"
        completed = (await start("10:0", group)).json()
        abandoned = (await start("10:1", group)).json()
        survivor = (await start("10:1", "train:10:retry")).json()
        for row in (completed, abandoned, survivor):
            session = srv._session_cache[row["session_id"]]
            item = InteractionWithTokenLogpReward(
                messages=[{"role": "user", "content": "question"}],
                output_message_list=[{"role": "assistant", "content": "answer"}],
                reward=1.0,
            )
            item.interaction_id = "turn"
            session.completions["turn"] = item
            await end(row)

        async def export(row):
            response = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": row["session_id"]},
            )
            assert response.status_code == 200
            return deserialize_interactions(response.json()["interactions"])[
                "turn"
            ].reward

        assert await export(completed) == 1.0
        sid = abandoned["session_id"]
        srv._session_invalid_tool_errors[sid] = "invalid"
        for _ in range(2):
            response = await client.post(
                "/rl/end_processor_cache_group",
                headers=_admin_headers(),
                json={"group_id": group, "discard_sessions": True},
            )
            assert response.status_code == 200
            assert sid not in srv._session_cache
            assert sid not in srv._session_to_api_key
            assert abandoned["api_key"] not in srv._api_key_to_session
            assert sid not in srv._session_invalid_tool_errors
            assert not srv._pending_backend_closes

        late = await start("10:late", group)
        assert late.status_code == 200
        late_id = late.json()["session_id"]
        assert srv._session_to_api_key[late_id] == late.json()["api_key"]
        # Expire only the late member, then trigger the regular start-time sweep.
        late_session = srv._session_cache[late_id]
        router = SimpleNamespace(
            route_client=MagicMock(), close_backend_session=AsyncMock()
        )
        monkeypatch.setattr(srv, "_engine", router)
        monkeypatch.setattr(late_session, "_last_access_time", 0.0)
        monkeypatch.setattr(srv, "_last_cleanup_time", 0.0)
        assert (await start("11:0", "next-group")).status_code == 200
        assert late_id not in srv._session_cache
        assert late_id not in srv._session_to_api_key
        assert late.json()["api_key"] not in srv._api_key_to_session
        router.close_backend_session.assert_awaited_once_with(
            late_session.backend_session_id
        )
        assert not srv._pending_backend_closes
        assert srv._api_key_to_session[survivor["api_key"]] == survivor["session_id"]
        assert await export(survivor) == 1.0


@pytest.mark.asyncio
async def test_group_cleanup_retries_backend_close_without_retaining_trajectory(
    monkeypatch,
):
    """A transient router failure retains only the close operation, not the session."""
    monkeypatch.setattr(srv, "_capacity", 2)
    engine = SimpleNamespace(
        route_client=MagicMock(),
        close_backend_session=AsyncMock(
            side_effect=[RuntimeError("busy"), RuntimeError("still busy"), None]
        ),
    )
    monkeypatch.setattr(srv, "_engine", engine)
    group = "interrupted-start"
    async with _client() as client:
        response = await client.post(
            "/rl/start_session",
            headers=_admin_headers(),
            json={
                "task_id": "prompt:0",
                "processor_cache_group_id": group,
                "processor_cache_group_size": 2,
            },
        )
        started = response.json()
        sid = started["session_id"]
        session = srv._session_cache[sid]
        for expected_status in (503, 200, 200):
            response = await client.post(
                "/rl/end_processor_cache_group",
                headers=_admin_headers(),
                json={
                    "group_id": group,
                    "discard_sessions": True,
                },
            )
            assert response.status_code == expected_status
            assert session.is_completed
            assert sid not in srv._session_cache
            assert started["api_key"] not in srv._api_key_to_session
            if expected_status == 503:
                # The next regular sweep retries the close even before session TTL.
                monkeypatch.setattr(srv, "_last_cleanup_time", 0)
                other = await client.post(
                    "/rl/start_session",
                    headers=_admin_headers(),
                    json={"task_id": "other"},
                )
                assert other.status_code == 200
                assert engine.close_backend_session.await_count == 2
                assert srv._pending_backend_closes == {
                    session.backend_session_id: group
                }
            else:
                assert not srv._pending_backend_closes
    assert [call.args for call in engine.close_backend_session.await_args_list] == [
        (session.backend_session_id,)
    ] * 3


@pytest.mark.asyncio
async def test_export_in_progress_cannot_recreate_finalized_group(monkeypatch):
    """A late scoring reply cannot revive discarded tensor or session state."""
    group = "interrupted-export"
    entered, release = asyncio.Event(), asyncio.Event()

    async def score(interactions, *args, **kwargs):
        entered.set()
        await release.wait()
        return interactions

    monkeypatch.setattr(srv, "_prm_runner", object())
    monkeypatch.setattr(srv, "_score_prm_branches", score)
    session = SessionData("old", processor_cache_group_id=group)
    session.completions["turn"] = _prm_interaction("turn", [1], [2], [])
    session.finish()
    srv._session_cache["old"] = session
    async with _client() as client:
        export = asyncio.create_task(
            client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={
                    "session_id": "old",
                    "supports_shared_tensor_references": True,
                },
            )
        )
        try:
            await asyncio.wait_for(entered.wait(), 2)
            finalized = await client.post(
                "/rl/end_processor_cache_group",
                headers=_admin_headers(),
                json={
                    "group_id": group,
                    "discard_sessions": True,
                },
            )
            assert finalized.status_code == 200
        finally:
            release.set()
            response = await asyncio.wait_for(export, 2)
    assert response.status_code == 410
    with pytest.raises(KeyError):
        srv._group_tensor_store_registry.fetch(group, [])


@pytest.mark.asyncio
async def test_grouped_rollout_retires_the_attempt_used_by_its_members(monkeypatch):
    proxy = proxy_workflow.OpenAIProxyWorkflow(
        mode="inline", agent=SimpleNamespace(run=AsyncMock())
    )
    groups = []

    async def member(engine, data):
        groups.append(
            proxy._processor_cache_group_id(proxy_workflow.workflow_context.get())
        )
        return None

    monkeypatch.setattr(proxy, "arun_episode", member)
    monkeypatch.setattr(
        proxy_workflow.workflow_context, "get_aiohttp_session", AsyncMock()
    )
    send = AsyncMock()
    monkeypatch.setattr(proxy_workflow, "post_json_with_retry", send)
    proxy_workflow.workflow_context.set(WorkflowContext(task_id=7, attempt_id="retry"))
    await GroupedRolloutWorkflow(proxy, 2, MagicMock()).arun_episode(None, {})

    assert groups == ["attempt:train:7:retry"] * 2
    send.assert_awaited_once()
    retirement = send.await_args.kwargs["payload"]
    assert retirement.group_id == groups[0]
    assert retirement.retire_sessions


@pytest.mark.asyncio
async def test_cancelling_finalizer_drains_one_group_cleanup(monkeypatch):
    """Repeated parent cancellation must still deliver the owned group's finalizer."""
    group_id = "draining"
    context = WorkflowContext(task_id=7, group_size=2, group_execution_id=group_id)
    proxy = proxy_workflow.OpenAIProxyWorkflow(
        mode="inline", agent=AsyncMock(run=AsyncMock()), admin_api_key=_ADMIN_KEY
    )
    srv._session_cache["leftover"] = SessionData(
        "leftover", processor_cache_group_id=group_id
    )
    started, release = asyncio.Event(), asyncio.Event()
    async with _client() as client:

        async def post(session, *, url, payload, headers):
            started.set()
            await release.wait()
            response = await client.post(
                url, json=payload.model_dump(), headers=headers
            )
            response.raise_for_status()

        send = AsyncMock(side_effect=post)
        monkeypatch.setattr(proxy_workflow, "post_json_with_retry", send)
        monkeypatch.setattr(
            proxy_workflow.workflow_context,
            "get_aiohttp_session",
            AsyncMock(return_value=client),
        )
        task = asyncio.create_task(proxy._afinalize_processor_cache_group(context))
        try:
            await asyncio.wait_for(started.wait(), 2)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
        finally:
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
    send.assert_awaited_once()
    assert "leftover" not in srv._session_cache


@pytest.mark.asyncio
async def test_group_finalizer_bounds_retry_time_and_discards_local_tensors(
    monkeypatch,
):
    """A stalled proxy must release the caller and its local tensor cache."""
    proxy = proxy_workflow.OpenAIProxyWorkflow(
        mode="inline", agent=SimpleNamespace(run=AsyncMock())
    )
    context = WorkflowContext(group_size=2, group_execution_id="stalled")
    cancelled = asyncio.Event()
    release = asyncio.Event()

    async def stalled_post(*args, **kwargs):
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(proxy_workflow, "_GROUP_FINALIZE_TIMEOUT_SECONDS", 0.02)
    monkeypatch.setattr(
        proxy_workflow.workflow_context, "get_aiohttp_session", AsyncMock()
    )
    monkeypatch.setattr(proxy_workflow, "post_json_with_retry", stalled_post)
    discard = MagicMock()
    monkeypatch.setattr(proxy._shared_tensor_resolver, "discard", discard)

    finalizer = asyncio.create_task(proxy._afinalize_processor_cache_group(context))
    try:
        done, _ = await asyncio.wait({finalizer}, timeout=1)
        assert finalizer in done
        with pytest.raises(TimeoutError):
            await finalizer
        assert cancelled.is_set()
        discard.assert_called_once_with("stalled")
    finally:
        release.set()
        await asyncio.gather(finalizer, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["active", "cancelled"])
async def test_group_finalizer_failure_respects_parent_cancellation(
    monkeypatch, cancel
):
    """A cleanup error must not release completed trajectories from a cancelled group."""
    started, release = asyncio.Event(), asyncio.Event()
    rpc_error = RuntimeError("proxy unavailable")
    proxy = proxy_workflow.OpenAIProxyWorkflow(
        mode="inline", agent=SimpleNamespace(run=AsyncMock())
    )

    async def finalize(*args, **kwargs):
        started.set()
        await release.wait()
        raise rpc_error

    async def finished_member(engine, data):
        index = proxy_workflow.workflow_context.get().sample_idx
        return {str(index): InteractionWithTokenLogpReward(reward=float(index))}

    monkeypatch.setattr(proxy, "arun_episode", finished_member)
    monkeypatch.setattr(proxy_workflow, "post_json_with_retry", finalize)
    monkeypatch.setattr(
        proxy_workflow.workflow_context, "get_aiohttp_session", AsyncMock()
    )
    group = GroupedRolloutWorkflow(proxy, 2, MagicMock(), min_usable_group_size=2)
    task = asyncio.create_task(group.arun_episode(None, {}))
    try:
        await asyncio.wait_for(started.wait(), 2)
        if cancel:
            task.cancel()
            await asyncio.sleep(0)
        release.set()
        if cancel:
            with pytest.raises(asyncio.CancelledError) as caught:
                await asyncio.wait_for(task, 2)
            assert caught.value.__cause__ is rpc_error
        else:
            assert set(await asyncio.wait_for(task, 2)) == {"0", "1"}
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


class _Request:
    def __init__(self, headers: dict[str, str]):
        self.headers = headers
        self.url = SimpleNamespace(path="/v1/chat/completions")


def test_require_session_key_accepts_active_session_key():
    srv._api_key_to_session["session-key"] = "task-1-0"

    session_id = srv._require_session_key(
        _Request({"authorization": "Bearer session-key"})
    )

    assert session_id == "task-1-0"


def test_require_session_key_accepts_gateway_capability_for_active_session():
    srv._session_to_api_key["task-1-0"] = "session-key"
    gateway_key = derive_session_gateway_api_key(_ADMIN_KEY)
    session_token = derive_session_gateway_token(_ADMIN_KEY, "task-1-0")

    session_id = srv._require_session_key(
        _Request(
            {
                "authorization": "Bearer arena-gateway-key",
                "x-api-key": gateway_key,
                "x-session-id": "task-1-0",
                "x-session-token": session_token,
            }
        )
    )

    assert session_id == "task-1-0"


@pytest.mark.parametrize("session_id", [None, "missing-session"])
def test_require_session_key_rejects_gateway_without_active_session(session_id):
    headers = {
        "authorization": (f"Bearer {derive_session_gateway_api_key(_ADMIN_KEY)}")
    }
    if session_id is not None:
        headers["x-session-id"] = session_id
        headers["x-session-token"] = derive_session_gateway_token(
            _ADMIN_KEY, session_id
        )

    with pytest.raises(srv.HTTPException) as exc_info:
        srv._require_session_key(_Request(headers))

    assert exc_info.value.status_code == 401


def test_require_session_key_rejects_capability_for_another_active_session():
    srv._session_to_api_key["task-1-0"] = "session-key-1"
    srv._session_to_api_key["task-2-0"] = "session-key-2"

    with pytest.raises(srv.HTTPException) as exc_info:
        srv._require_session_key(
            _Request(
                {
                    "x-api-key": derive_session_gateway_api_key(_ADMIN_KEY),
                    "x-session-id": "task-2-0",
                    "x-session-token": derive_session_gateway_token(
                        _ADMIN_KEY, "task-1-0"
                    ),
                }
            )
        )

    assert exc_info.value.status_code == 401


@pytest.mark.parametrize("path", ["/rl/set_reward", "/rl/end_session"])
def test_gateway_capability_cannot_mutate_session(path):
    """A public gateway must not assign rewards or close a training session."""
    srv._session_to_api_key["task-1-0"] = "session-key"
    request = _Request(
        {
            "x-api-key": derive_session_gateway_api_key(_ADMIN_KEY),
            "x-session-id": "task-1-0",
            "x-session-token": derive_session_gateway_token(_ADMIN_KEY, "task-1-0"),
        }
    )
    request.url = SimpleNamespace(path=path)

    with pytest.raises(srv.HTTPException) as exc_info:
        srv._require_session_key(request)

    assert exc_info.value.status_code == 403


# ---------------------------------------------------------------------------
# Tests: health reports forked worker identity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_health_with_worker_identity_returns_exact_role_and_index(monkeypatch):
    """Health identifies the forked worker that owns the listening port."""
    monkeypatch.setattr(srv, "_worker_role", "proxy-rollout")
    monkeypatch.setattr(srv, "_worker_index", 7)

    async with _client() as client:
        response = await client.get("/health")

    loop_type = type(asyncio.get_running_loop())
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "initialized": False,
        "role": "proxy-rollout",
        "worker_index": 7,
        "event_loop": f"{loop_type.__module__}.{loop_type.__qualname__}",
    }


def test_proxy_main_uses_selector_loop_with_uvloop_policy(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "proxy_rollout_server",
            "--experiment-name",
            "test",
            "--trial-name",
            "test",
            "--role",
            "proxy-rollout",
            "--worker-index",
            "0",
            "--host",
            "127.0.0.1",
            "--port",
            "12345",
        ],
    )
    for name in (
        "_experiment_name",
        "_trial_name",
        "_name_resolve_type",
        "_nfs_record_root",
        "_etcd3_addr",
        "_server_host",
        "_server_port",
        "_worker_role",
        "_worker_index",
    ):
        monkeypatch.setattr(srv, name, getattr(srv, name))
    monkeypatch.setattr(srv, "_allocated_ports", set())
    monkeypatch.setattr(srv.name_resolve, "reconfigure", MagicMock())
    monkeypatch.setattr(srv.name_resolve, "add", MagicMock())
    monkeypatch.setattr(srv, "cleanup_engine", MagicMock())

    async def serve():
        assert isinstance(asyncio.get_running_loop(), asyncio.SelectorEventLoop)

    server = SimpleNamespace(serve=AsyncMock(side_effect=serve), started=True)
    monkeypatch.setattr(srv.uvicorn, "Server", MagicMock(return_value=server))
    previous_policy = asyncio.get_event_loop_policy()
    try:
        uvloop.install()
        srv.main()
    finally:
        asyncio.set_event_loop_policy(previous_policy)

    server.serve.assert_awaited_once()
    srv.cleanup_engine.assert_called_once()


def test_explicit_proxy_worker_index_wins_over_stale_slurm_env(monkeypatch):
    """A local proxy keeps the identity supplied by its scheduler."""
    monkeypatch.setenv("SLURM_PROCID", "0")

    assert srv._resolve_worker_index(7) == 7


def test_proxy_worker_index_falls_back_to_slurm_env(monkeypatch):
    """A Slurm proxy can still obtain its identity from the task environment."""
    monkeypatch.setenv("SLURM_PROCID", "5")

    assert srv._resolve_worker_index(-1) == 5


# ---------------------------------------------------------------------------
# Tests: message preprocessing
# ---------------------------------------------------------------------------


def test_preprocess_messages_flattens_text_blocks_and_preserves_images(monkeypatch):
    """OpenAI-routed Claude text blocks should be flattened before inference."""

    class RemoveReminder:
        def __call__(self, messages):
            for message in messages:
                if isinstance(message.get("content"), str):
                    message["content"] = message["content"].replace(
                        "reminder", "processed"
                    )
            return messages

    monkeypatch.setattr(srv, "_message_preprocessors", [RemoveReminder()])
    image_content = [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "https://example/image.png"}},
    ]
    messages = [
        {"role": "system", "content": image_content},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {
                    "type": "tool_result",
                    "content": [{"type": "text", "text": "reminder"}],
                },
            ],
        },
        {"role": "user", "content": image_content},
    ]

    result = srv._preprocess_messages(messages)

    assert isinstance(result[0]["content"], str)
    assert result[1]["content"] == "hello\nprocessed"
    assert result[2]["content"] == image_content


def test_prepare_request_messages_normalizes_tuple_and_system_content(monkeypatch):
    """Tuple-backed request messages should not bypass system normalization."""
    monkeypatch.setattr(srv, "_message_preprocessors", [])
    messages = (
        {
            "role": "system",
            "content": ({"type": "text", "text": "system prompt"},),
        },
        {"role": "user", "content": "hello"},
    )

    result = srv._prepare_request_messages(messages)

    assert isinstance(result, list)
    assert result[0]["content"] == "system prompt"


def test_prepare_request_messages_preserves_generator_after_unsupported_item(
    monkeypatch,
):
    """Unsupported generator items must not leave a partially consumed iterator."""
    monkeypatch.setattr(srv, "_message_preprocessors", [])
    unsupported = object()

    def message_generator():
        yield {"role": "user", "content": "hello"}
        yield unsupported

    result = srv._prepare_request_messages(message_generator())

    assert isinstance(result, list)
    assert result == [{"role": "user", "content": "hello"}, unsupported]


@pytest.mark.asyncio
async def test_chat_completions_accepts_image_content_in_tool_message(monkeypatch):
    """FastAPI must not lazily validate gateway image blocks as text-only."""
    captured_messages = None

    async def create(
        *, messages, areal_cache, model="areal", temperature=1.0, top_p=1.0
    ):
        nonlocal captured_messages
        del areal_cache, model, temperature, top_p
        captured_messages = messages
        return {"ok": True}

    monkeypatch.setattr(
        srv,
        "_openai_client",
        SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    srv._session_cache["image-session"] = SessionData(session_id="image-session")
    srv._api_key_to_session["image-key"] = "image-session"
    image_part = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,aW1hZ2U="},
    }

    async with _client() as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer image-key"},
            json={
                "model": "areal",
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": "tool-1",
                        "content": [image_part],
                    }
                ],
            },
        )

    assert response.status_code == 200
    assert captured_messages[0]["content"] == [image_part]


@pytest.mark.asyncio
async def test_internal_generation_failure_is_reported_when_session_ends(monkeypatch):
    """A proxy-side 500 must remain distinguishable from model behavior."""

    async def create(
        *, messages, areal_cache, model="areal", temperature=1.0, top_p=1.0
    ):
        del messages, areal_cache, model, temperature, top_p
        raise RuntimeError("backend unavailable")

    monkeypatch.setattr(
        srv,
        "_openai_client",
        SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        ),
    )
    srv._session_cache["failed-session"] = SessionData(session_id="failed-session")
    srv._api_key_to_session["failed-key"] = "failed-session"

    async with _client() as client:
        generation = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": "Bearer failed-key"},
            json={
                "model": "areal",
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        ended = await client.post(
            "/rl/end_session",
            headers={"Authorization": "Bearer failed-key"},
            json={},
        )

    assert generation.status_code == 500
    assert ended.json()["system_error"] is True
    assert "backend unavailable" in ended.json()["system_error_message"]


# ---------------------------------------------------------------------------
# Tests: start_session with provided api_key
# ---------------------------------------------------------------------------


class TestStartSessionApiKey:
    @pytest.mark.asyncio
    async def test_uses_provided_api_key(self, monkeypatch):
        """Worker returns the caller-provided key instead of generating one."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t", "api_key": "my-preferred-key"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["api_key"] == "my-preferred-key"
        assert srv._api_key_to_session["my-preferred-key"] == data["session_id"]

    @pytest.mark.asyncio
    async def test_generates_key_when_none(self, monkeypatch):
        """No api_key → worker generates a random key (current behaviour)."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t"},
            )
        assert resp.status_code == 200
        key = resp.json()["api_key"]
        assert key != _ADMIN_KEY
        assert len(key) > 10  # random token

    @pytest.mark.asyncio
    async def test_rejects_admin_key_as_session_key(self, monkeypatch):
        """Cannot use the admin key as a session key."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t", "api_key": _ADMIN_KEY},
            )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_cleans_up_finished_session_conflict(self, monkeypatch):
        """Key reuse after a finished session cleans up old mappings."""
        # Pre-seed a finished session with the same key.
        sid_old = "old-session"
        old_session = SessionData(session_id=sid_old)
        old_session.finish()
        srv._session_cache[sid_old] = old_session
        srv._api_key_to_session["reuse-me"] = sid_old
        srv._session_to_api_key[sid_old] = "reuse-me"
        monkeypatch.setattr(srv, "_capacity", 1)

        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t", "api_key": "reuse-me"},
            )
        assert resp.status_code == 200
        data = resp.json()
        assert data["api_key"] == "reuse-me"
        # Old session mapping should be gone; new one present.
        assert srv._api_key_to_session["reuse-me"] == data["session_id"]
        assert data["session_id"] != sid_old

    @pytest.mark.asyncio
    async def test_rejects_active_session_conflict(self, monkeypatch):
        """Key bound to an active (unfinished) session → 409."""
        sid_active = "active-session"
        active_session = SessionData(session_id=sid_active)
        srv._session_cache[sid_active] = active_session
        srv._api_key_to_session["busy-key"] = sid_active
        srv._session_to_api_key[sid_active] = "busy-key"
        monkeypatch.setattr(srv, "_capacity", 1)

        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t", "api_key": "busy-key"},
            )
        assert resp.status_code == 409


# ---------------------------------------------------------------------------
# Tests: end_session returns interaction_count
# ---------------------------------------------------------------------------


class TestEndSessionInteractionCount:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("overflow_first", [False, True])
    async def test_backend_overflow_does_not_clear_system_failure(
        self, monkeypatch, overflow_first
    ):
        from fastapi import HTTPException

        session = SessionData(session_id="mixed")
        monkeypatch.setattr(srv, "_session_cache", {"mixed": session})
        failures = [400, 500] if overflow_first else [500, 400]

        async def create(**_kwargs):
            raise aiohttp.ClientResponseError(
                request_info=SimpleNamespace(
                    real_url="http://backend.invalid/generate"
                ),
                history=(),
                status=failures.pop(0),
                message="Bad Request. Response body: "
                + json.dumps(
                    {
                        "error": {
                            "message": "Requested token count exceeds the model's maximum context "
                            "length of 262144 tokens. You requested a total of 262199 tokens: "
                            "202751 tokens from the input messages and 59448 tokens for the completion."
                        }
                    }
                ),
            )

        monkeypatch.setattr(
            srv,
            "_openai_client",
            SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=create))
            ),
        )
        for _ in range(2):
            with pytest.raises(HTTPException):
                await srv._call_client_create(
                    create, {"model": "areal", "messages": []}, "mixed"
                )
        assert session.context_overflow
        assert session.system_error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    @pytest.mark.parametrize(
        "failure, context_overflow",
        [
            ("local_context", True),
            ("backend_context", True),
            ("backend_multimodal_context", True),
            ("backend_prompt_limit", True),
            ("backend_prompt_limit_500", False),
            ("backend_multimodal_500", False),
            ("backend_multimodal_other_400", False),
            ("backend_other_400", False),
            ("backend_500", False),
        ],
    )
    async def test_context_error_classification_survives_http_and_sse(
        self, monkeypatch, stream, failure, context_overflow
    ):
        message = (
            "Requested token count exceeds the model's maximum context length "
            "of 262144 tokens. You requested a total of 262152 tokens: "
            "207963 tokens from the input messages and 54189 tokens for the "
            "completion."
        )
        if failure in ("backend_multimodal_context", "backend_multimodal_500"):
            message = (
                "Multimodal prompt is too long after expanding multimodal tokens. "
                "After expanding len(req.origin_input_ids_unpadded)=131070 "
                "=> 131070 >= 131066."
            )
        elif failure in ("backend_prompt_limit", "backend_prompt_limit_500"):
            message = (
                "Input length (262138 tokens) exceeds the maximum allowed length "
                "(262138 tokens). Use a shorter input or enable --allow-auto-truncate."
            )
        elif failure == "backend_multimodal_other_400":
            message = "Multimodal image decoding failed"

        async def fail_create(*, areal_cache, **_kwargs):
            del areal_cache
            if failure == "local_context":
                raise ContextLengthExceededError(message)
            backend_message = (
                "Invalid sampling parameter"
                if failure == "backend_other_400"
                else message
            )
            backend_error = aiohttp.ClientResponseError(
                request_info=SimpleNamespace(
                    real_url="http://backend.invalid/generate"
                ),
                history=(),
                status=(500 if failure.endswith("_500") else 400),
                message="Bad Request. Response body: "
                + json.dumps({"error": {"message": backend_message}}),
            )
            raise RuntimeError("Generation request failed") from backend_error

        monkeypatch.setattr(
            srv,
            "_openai_client",
            SimpleNamespace(
                chat=SimpleNamespace(completions=SimpleNamespace(create=fail_create))
            ),
        )
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            start = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "context-error"},
            )
            headers = {"Authorization": f"Bearer {start.json()['api_key']}"}
            response = await client.post(
                "/chat/completions",
                headers=headers,
                json={
                    "model": "areal",
                    "messages": [{"role": "user", "content": "long prompt"}],
                    "stream": stream,
                },
            )
            ended = await client.post("/rl/end_session", headers=headers, json={})

        if stream:
            assert response.status_code == 200
            events = [
                json.loads(line.removeprefix("data: "))
                for line in response.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            error = next(event["error"] for event in events if "error" in event)
            assert error["type"] == (
                "context_length_exceeded" if context_overflow else "server_error"
            )
            if context_overflow:
                assert error["code"] == "context_length_exceeded"
                assert error["message"] == message
            else:
                assert error["message"] == "AReaL stream generation failed"
        else:
            assert response.status_code == (400 if context_overflow else 500)
            if context_overflow:
                assert response.json()["detail"]["type"] == "context_length_exceeded"
        assert ended.json()["context_overflow"] is context_overflow
        assert ended.json()["system_error"] is not context_overflow

    @pytest.mark.asyncio
    async def test_end_session_returns_interaction_count(self, monkeypatch):
        """end_session response includes interaction_count field."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            # Start a session.
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t"},
            )
            assert resp.status_code == 200
            api_key = resp.json()["api_key"]

            # End it immediately (0 interactions).
            resp_end = await client.post(
                "/rl/end_session",
                headers={"Authorization": f"Bearer {api_key}"},
                json={},
            )
            assert resp_end.status_code == 200
            data = resp_end.json()
            assert data["interaction_count"] == 0

    @pytest.mark.asyncio
    async def test_context_overflow_is_reported_when_session_ends(self, monkeypatch):
        """A context error should persist on the session for workflow recovery."""

        async def overflow_create(*, areal_cache, **_kwargs):
            del areal_cache
            raise ContextLengthExceededError("prompt exceeds context window")

        monkeypatch.setattr(
            srv,
            "_openai_client",
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=overflow_create)
                )
            ),
        )
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            start = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "overflow"},
            )
            api_key = start.json()["api_key"]
            headers = {"Authorization": f"Bearer {api_key}"}

            generation = await client.post(
                "/chat/completions",
                headers=headers,
                json={
                    "model": "areal",
                    "messages": [{"role": "user", "content": "long prompt"}],
                },
            )
            ended = await client.post("/rl/end_session", headers=headers, json={})

        assert generation.status_code == 400
        assert generation.json()["detail"]["type"] == "context_length_exceeded"
        assert ended.json()["context_overflow"] is True
        assert ended.json()["context_overflow_message"] == (
            "prompt exceeds context window"
        )

    @pytest.mark.asyncio
    async def test_anthropic_streaming_context_overflow_returns_400(self, monkeypatch):
        """Anthropic streaming must preserve the structured context error."""

        async def overflow_create(*, areal_cache, **_kwargs):
            del areal_cache
            raise ContextLengthExceededError("prompt exceeds context window")

        monkeypatch.setattr(
            srv,
            "_openai_client",
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=overflow_create)
                )
            ),
        )
        monkeypatch.setattr(
            srv,
            "_translate_anthropic_to_openai_request",
            lambda _request: {
                "model": "areal",
                "messages": [{"role": "user", "content": "long prompt"}],
            },
        )
        monkeypatch.setattr(srv, "_capacity", 1)

        async with _client() as client:
            start = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "anthropic-stream-overflow"},
            )
            api_key = start.json()["api_key"]
            response = await client.post(
                "/v1/messages",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "areal",
                    "messages": [{"role": "user", "content": "long prompt"}],
                    "stream": True,
                },
            )

        assert response.status_code == 400
        assert response.json()["detail"] == {
            "type": "context_length_exceeded",
            "message": "prompt exceeds context window",
        }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_anthropic_invalid_tool_call_rejects_retries(
        self, monkeypatch, stream
    ):
        generation_count = 0

        async def invalid_tool_create(*, areal_cache, **_kwargs):
            nonlocal generation_count
            del areal_cache
            generation_count += 1
            raise InvalidToolCallError("model emitted malformed tool JSON")

        monkeypatch.setattr(
            srv,
            "_openai_client",
            SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=invalid_tool_create)
                )
            ),
        )
        monkeypatch.setattr(
            srv,
            "_translate_anthropic_to_openai_request",
            lambda _request: {
                "model": "areal",
                "messages": [{"role": "user", "content": "call a tool"}],
            },
        )
        monkeypatch.setattr(srv, "_capacity", 1)

        async with _client() as client:
            start = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "invalid-tool"},
            )
            assert start.status_code == 200
            headers = {"Authorization": f"Bearer {start.json()['api_key']}"}
            request = {
                "model": "areal",
                "messages": [{"role": "user", "content": "call a tool"}],
                "stream": stream,
            }
            first = await client.post("/v1/messages", headers=headers, json=request)
            retry = await client.post("/v1/messages", headers=headers, json=request)
            cross_endpoint_retry = await client.post(
                "/v1/chat/completions", headers=headers, json=request
            )
            ended = await client.post("/rl/end_session", headers=headers, json={})

        for response in (first, retry, cross_endpoint_retry):
            assert response.status_code == 422
            assert response.headers["x-should-retry"] == "false"
            assert response.json()["error"] == {
                "type": "invalid_request_error",
                "code": "invalid_tool_json",
                "message": "model emitted malformed tool JSON",
            }
        assert generation_count == 1
        assert ended.json()["invalid_tool_json"] is True


@pytest.mark.asyncio
async def test_setup_openai_client_loads_and_passes_vlm_processor(monkeypatch):
    """The v1 proxy should reuse the model processor for trajectory export."""
    processor = SimpleNamespace(image_processor=object())
    tokenizer = object()
    agent_config = SimpleNamespace(
        tool_call_parser="qwen25",
        reasoning_parser="qwen3",
        engine_max_tokens=4096,
        chat_template_type="concat",
        session_timeout_seconds=60,
        admin_api_key="test-admin-key",
        message_preprocessors=[],
        prefix_matcher=None,
        prm=PRMConfig(),
    )
    engine_config = SimpleNamespace(
        tokenizer_path="test-vlm",
        agent=agent_config,
        lora_name="",
    )
    monkeypatch.setattr(srv, "_engine", SimpleNamespace(config=engine_config))
    monkeypatch.setattr(
        srv,
        "load_hf_processor_and_tokenizer",
        lambda _path: (processor, tokenizer),
    )
    client_cls = MagicMock()
    monkeypatch.setattr(srv, "ArealOpenAI", client_cls)
    monkeypatch.setattr(srv, "validate_admin_api_key", lambda *_args, **_kwargs: None)

    await srv._setup_openai_client()

    assert client_cls.call_args.kwargs["processor"] is processor
    assert client_cls.call_args.kwargs["tokenizer"] is tokenizer


def _prm_interaction(
    interaction_id: str,
    input_tokens: list[int],
    output_tokens: list[int],
    messages: list[dict],
    *,
    parent: InteractionWithTokenLogpReward | None = None,
) -> InteractionWithTokenLogpReward:
    interaction = InteractionWithTokenLogpReward(
        model_response=ModelResponse(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            output_logprobs=[0.0] * len(output_tokens),
            output_versions=[0] * len(output_tokens),
        ),
        reward=0.0,
        parent=parent,
        chat_template_type="concat",
        messages=messages,
        output_message_list=[
            {"role": "assistant", "content": f"output-{interaction_id}"}
        ],
    )
    interaction._interaction_id = interaction_id
    return interaction


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure,target",
    [
        ("context_overflow", "retained"),
        ("invalid_tool_json", "retained"),
        ("context_overflow", "late_incomplete"),
        ("context_overflow", "incomplete"),
        ("context_overflow", "retry"),
        ("context_overflow", "linked"),
        ("context_overflow", "scored"),
        ("context_overflow", "retry_write"),
        ("context_overflow", "ambiguous"),
        ("context_overflow", "old_server"),
    ],
)
async def test_recovered_task_reward_stays_on_original_response(
    monkeypatch, failure, target
):
    """A late request must not take the zero intended for the scored response."""
    monkeypatch.setattr(srv, "_capacity", 1)
    monkeypatch.setattr(srv, "_prm_runner", None)

    class Agent:
        async def run(self, data, **kwargs):
            session = next(iter(srv._session_cache.values()))
            session.completions["solve"] = _prm_interaction(
                "solve", [1], [2], [{"role": "user", "content": "task"}]
            )
            return 1.0

        def get_failure_reward_for_export(self, data, *, export_style):
            return 0.0

    class Transport:
        @asynccontextmanager
        async def post(self, url, *, json, headers, **kwargs):
            if url.endswith("/rl/end_session"):
                session = next(iter(srv._session_cache.values()))
                solve = session.completions["solve"]
                assert solve.reward == 1.0
                solve.to_tensor_dict()
                if target == "incomplete":
                    solve.output_message_list = None
                messages = (
                    solve.messages
                    if target == "retry"
                    else [{"role": "user", "content": "background"}]
                )
                late = _prm_interaction("late", [3], [4], messages)
                late.reward = None
                if target == "late_incomplete":
                    late.output_message_list = None
                session.completions["late"] = late
                if target == "linked":
                    late.parent = solve
                if target == "scored":
                    session.completions.set_reward("late", 0.25)
                if target == "retry_write":
                    # Repeat the initial scalar write after a lost acknowledgement.
                    session.completions.set_last_reward(1.0, final_task_reward=True)
                    assert late.reward is None
                if target == "ambiguous":
                    session.completions["solve"] = _prm_interaction(
                        "solve", [5], [6], []
                    )
                if failure == "context_overflow":
                    session.mark_context_overflow("overflow")
                else:
                    srv._session_invalid_tool_errors[session.session_id] = "invalid"
            if target == "old_server":
                json.pop("reset_task_reward", None)
            response = await client.post(url, json=json, headers=headers)
            body = response.json()
            if target == "old_server":
                body.pop("task_reward_reset", None)
            yield SimpleNamespace(
                raise_for_status=response.raise_for_status,
                json=AsyncMock(return_value=body),
            )

    workflow = proxy_workflow.OpenAIProxyWorkflow(
        mode="inline",
        agent=Agent(),
        proxy_addr="http://testserver",
        admin_api_key=_ADMIN_KEY,
        export_style="concat",
        drop_retry_orphans=True,
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    context = proxy_workflow.workflow_context
    monkeypatch.setattr(
        context, "get_aiohttp_session", AsyncMock(return_value=Transport())
    )
    context.set(WorkflowContext(task_id=1))
    try:
        async with _client() as client:
            rows = await workflow.arun_episode(None, {})
    finally:
        context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert not srv._session_cache
    if target not in ("retained", "late_incomplete", "retry", "retry_write"):
        assert rows is None
        return
    assert list(rows) == ["solve"]
    for row in rows.values():
        assert row.reward == row.rollout_reward == 0.0
        torch.testing.assert_close(
            row.to_tensor_dict()["rewards"], torch.zeros(1), rtol=0, atol=0
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deferred,has_task,policy",
    [
        (False, False, "final_response"),
        (False, False, "artifact_reward"),
        (False, False, "all_leaves"),
        (True, False, "final_response"),
        (True, True, "final_response"),
    ],
)
async def test_late_request_cannot_receive_final_score(
    monkeypatch, deferred, has_task, policy
):
    monkeypatch.setattr(srv, "_capacity", 1)
    monkeypatch.setattr(srv, "_prm_runner", None)
    writes = []

    class Agent:
        async def run(self, data, **kwargs):
            if has_task:
                session = next(iter(srv._session_cache.values()))
                session.completions["solve"] = _prm_interaction("solve", [1], [2], [])
            return 1.0

        def get_episode_reward_for_export(self, data, reward, **kwargs):
            return reward

        def get_response_validation_policy_for_export(self, *args, **kwargs):
            return policy

    class Transport:
        @asynccontextmanager
        async def post(self, url, *, json, headers, **kwargs):
            if url.endswith("/export_trajectories") and not has_task:
                assert json.get("discard") is True and "episode_reward" not in json
            response = await client.post(url, json=json, headers=headers)
            if url.endswith("/rl/set_reward"):
                writes.append(response.status_code)
            if url.endswith("/rl/end_session" if deferred else "/rl/set_reward"):
                session = next(iter(srv._session_cache.values()))
                late = _prm_interaction(
                    "late", [3], [4], [{"role": "user", "content": "title"}]
                )
                late.reward = None
                session.completions["late"] = late

            def check_status():
                if response.status_code == 400:
                    raise aiohttp.ClientResponseError(
                        None, (), status=400, message="No interactions"
                    )
                response.raise_for_status()

            yield SimpleNamespace(
                raise_for_status=check_status,
                json=AsyncMock(return_value=response.json()),
            )

    workflow = proxy_workflow.OpenAIProxyWorkflow(
        mode="inline",
        agent=Agent(),
        proxy_addr="http://testserver",
        admin_api_key=_ADMIN_KEY,
        export_style="concat",
    )
    if deferred:
        workflow.group_recovery = MagicMock()
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    context = proxy_workflow.workflow_context
    monkeypatch.setattr(
        context, "get_aiohttp_session", AsyncMock(return_value=Transport())
    )
    context.set(WorkflowContext(task_id=1))
    try:
        async with _client() as client:
            rows = await workflow.arun_episode(None, {})
    finally:
        context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert writes == [200 if has_task else 400]
    assert not srv._session_cache and not srv._api_key_to_session
    if has_task:
        assert list(rows) == ["solve"]
        assert rows["solve"].reward == rows["solve"].rollout_reward == 1.0
    else:
        assert rows is None


@pytest.mark.parametrize("scoring", ["by_id", "final", "deferred"])
@pytest.mark.parametrize("outcome", ["removed", "completed"])
def test_background_placeholder_preserves_scored_task(scoring, outcome):
    """A request pending at the task boundary can fail or finish before export."""
    session = SessionData("task")
    cache = session.completions
    pending = InteractionWithTokenLogpReward(
        messages=[{"role": "user", "content": "background"}],
        chat_template_type="concat",
    )
    cache["pending"] = pending
    cache["solve"] = _prm_interaction(
        "solve", [1], [2], [{"role": "user", "content": "solve"}]
    )
    if scoring == "by_id":
        session.set_reward("solve", 0.75)
    elif scoring == "final":
        session.set_reward(None, 0.75, final_task_reward=True)
    session.finish()
    if outcome == "removed":
        del cache["pending"]
    else:
        pending.interaction_id = "pending"
        pending.output_message_list = [{"role": "assistant", "content": "title"}]
    if scoring == "deferred":
        session.set_reward(None, 0.75, final_task_reward=True)

    online = scoring == "by_id"
    rows = session.export_interactions(
        discount=0.5,
        style="individual" if online else "concat",
        episode_reward=None if online else 0.75,
    )
    assert list(rows) == ["solve"]
    assert rows["solve"].reward == 0.75
    assert rows["solve"].rollout_reward == (None if online else 0.75)
    assert pending.reward is None and pending.rollout_reward is None


def test_late_completion_keeps_explicit_branch_reward():
    session = SessionData("task")
    cache = session.completions
    pending = InteractionWithTokenLogpReward(
        messages=[{"role": "user", "content": "other"}], chat_template_type="concat"
    )
    cache["other"] = pending
    cache["solve"] = _prm_interaction(
        "solve", [1], [2], [{"role": "user", "content": "solve"}]
    )
    session.finish()
    pending.interaction_id = "other"
    pending.output_message_list = [{"role": "assistant", "content": "answer"}]
    session.set_reward("other", 0.0)
    session.set_reward(None, 0.75, final_task_reward=True)

    rows = session.export_interactions(
        discount=1.0, style="concat", episode_reward=0.75
    )

    assert [row.reward for row in rows.values()] == [0.0, 0.75]


def test_frozen_placeholder_cannot_displace_task_during_retry_pruning():
    session = SessionData("task")
    cache = session.completions
    messages = [{"role": "user", "content": "solve"}]
    cache["solve"] = _prm_interaction("solve", [1], [2], messages)
    session.set_reward("solve", 0.75)
    pending = InteractionWithTokenLogpReward(messages=messages)
    cache["retry"] = pending
    session.finish()
    pending.interaction_id = "retry"
    pending.output_message_list = [{"role": "assistant", "content": "late"}]

    rows = session.export_interactions(
        discount=1.0, style="individual", drop_retry_orphans=True
    )

    assert list(rows) == ["solve"]
    assert rows["solve"].reward == 0.75


@pytest.mark.parametrize(
    "case",
    [
        "complete",
        "scored",
        "linked",
        "parent",
        "late_score",
        "late_completion",
        "replaced",
        "target",
    ],
)
def test_missing_task_member_requires_an_independent_unscored_placeholder(case):
    session = SessionData("task")
    cache = session.completions
    solve = _prm_interaction("solve", [1], [2], [{"role": "user", "content": "solve"}])
    cache["solve"] = solve
    pending = InteractionWithTokenLogpReward(
        messages=[{"role": "user", "content": "background"}]
    )
    cache["pending"] = pending
    if case == "complete":
        pending.output_message_list = []
    elif case == "scored":
        session.set_reward("pending", 0.0)
    elif case == "linked":
        pending.parent = solve
    elif case == "parent":
        solve.parent = pending
    elif case == "target":
        session.set_reward(None, 0.75, final_task_reward=True)
    session.finish()
    if case == "late_score":
        pending.rollout_reward = 0.0
    elif case == "late_completion":
        pending.output_message_list = []
    elif case == "complete":
        pending.output_message_list = None
    if case == "replaced":
        cache["pending"] = InteractionWithTokenLogpReward(messages=pending.messages)
    else:
        del cache["pending"]
    assert session.export_interactions(discount=1.0, style="individual") == {}


@pytest.mark.parametrize("terminal", ["valid", "invalid", "filtered", "explicit"])
def test_individual_task_reference_uses_validated_response_before_discount(terminal):
    session = SessionData("task")
    cache = session.completions
    cache["other"] = _prm_interaction(
        "other", [1], [2], [{"role": "user", "content": "other"}]
    )
    cache.set_last_reward(0.5)
    cache["solve"] = _prm_interaction(
        "solve", [1], [2], [{"role": "user", "content": "solve"}]
    )
    cache.set_last_reward(1.0, final_task_reward=True)
    if terminal == "invalid":
        cache["solve"].metadata["response_parse"] = {"tool_call_parse_failed": True}
    elif terminal == "filtered":
        cache["solve"].output_message_list = None
    elif terminal == "explicit":
        cache["other"].rollout_reward = 0.75
    cache.move_to_end("other")

    rows = session.export_interactions(discount=0.5, style="individual")

    if terminal == "filtered":
        assert not rows
        return
    assert list(rows) == ["solve", "other"]
    expected = 0.0 if terminal == "invalid" else 1.0
    assert rows["solve"].reward == expected + 0.25
    if terminal == "explicit":
        assert rows["other"].rollout_reward == 0.75
        assert rows["solve"].rollout_reward is None
    else:
        assert rows["solve"].rollout_reward == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["success", "fallback", "cancel"])
async def test_prm_export_rejects_late_reward_writes_and_duplicate_export(
    monkeypatch, mode
):
    session = SessionData("task")
    for name in ("first", "terminal"):
        row = _prm_interaction(name, [1], [2], [{"role": "user", "content": name}])
        row.reward = None
        session.completions[name] = row
    session.stream_completion_aliases["stream"] = "terminal"
    srv._session_cache["task"] = session
    srv._api_key_to_session["key"] = "task"
    srv._session_to_api_key["task"] = "key"
    headers = {"Authorization": "Bearer key"}
    started, release = asyncio.Event(), asyncio.Event()

    async def score(branch, **kwargs):
        if branch.last_interaction_id == "first":
            started.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            if mode == "fallback":
                raise RuntimeError("scorer failed")
        return []

    runner = SimpleNamespace(
        run=score, config=SimpleNamespace(error_policy="keep_original")
    )
    monkeypatch.setattr(srv, "_prm_runner", runner)
    request = dict(
        session_id="task", style="concat", episode_reward=0.0, reset_task_reward=True
    )
    async with _client() as client:
        # Group recovery can legitimately assign a reward after end_session.
        session.finish()
        initial = await client.post(
            "/rl/set_reward",
            headers=headers,
            json={"reward": 1.0, "final_task_reward": True},
        )
        assert initial.status_code == 200
        export = asyncio.create_task(
            client.post("/export_trajectories", headers=_admin_headers(), json=request)
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert session.completions["terminal"].reward == 0.0
            for target in (None, "terminal", "stream"):
                response = await client.post(
                    "/rl/set_reward",
                    headers=headers,
                    json={"interaction_id": target, "reward": 1.0},
                )
                assert response.status_code == 409
            duplicate = await client.post(
                "/export_trajectories", headers=_admin_headers(), json=request
            )
            assert duplicate.status_code == 409
        finally:
            if mode == "cancel":
                export.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await export
            else:
                release.set()
                result = await asyncio.wait_for(export, timeout=5)
            stats_tracker.export_all(reset=True)

    assert not srv._session_cache
    assert not srv._api_key_to_session
    assert not srv._session_to_api_key
    if mode == "cancel":
        return
    assert result.status_code == 200
    assert result.json()["task_reward_reset"]
    rows = deserialize_interactions(result.json()["interactions"])
    assert list(rows) == ["first", "terminal"]
    assert all(row.reward == row.rollout_reward == 0.0 for row in rows.values())


def test_concat_session_export_keeps_sibling_outcomes_independent():
    """The real session export path must not discount across sibling leaves."""
    root = _prm_interaction("root", [1], [2], [{"role": "user", "content": "task"}])
    leaf_a = _prm_interaction(
        "leaf-a", [1, 2, 3], [4], [{"role": "tool", "content": "branch-a"}], parent=root
    )
    leaf_b = _prm_interaction(
        "leaf-b", [1, 2, 5], [6], [{"role": "tool", "content": "branch-b"}], parent=root
    )
    root.reward = 0.25
    leaf_a.reward = 1.0
    leaf_b.reward = 2.0
    session = SessionData(session_id="branch-outcomes")
    session._completions = InteractionCache.from_dict(
        {"root": root, "leaf-a": leaf_a, "leaf-b": leaf_b},
        session_id=session.session_id,
    )

    exported = session.export_interactions(discount=0.5, style="concat")

    assert list(exported) == ["leaf-a", "leaf-b"]
    assert exported["leaf-a"].reward == pytest.approx(1.0)
    assert exported["leaf-b"].reward == pytest.approx(2.0)


@pytest.mark.asyncio
async def test_prm_scores_shared_ancestors_independently_per_branch():
    """Each exported leaf must carry rewards derived from its own later context."""

    class _BranchScorer(BaseScorer):
        name = "branch"

        async def evaluate(self, interaction, ctx):
            messages = ctx["messages"]
            branch = next(
                message["content"]
                for message in messages
                if message.get("role") == "tool"
            )
            scale = 1.0 if branch == "branch-a" else 2.0
            return scale if interaction.interaction_id == "root" else scale * 10

    root = _prm_interaction(
        "root",
        [1],
        [2],
        [{"role": "user", "content": "task"}],
    )
    leaf_a = _prm_interaction(
        "leaf-a",
        [1, 2, 3],
        [4],
        [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "root-output"},
            {"role": "tool", "content": "branch-a"},
        ],
        parent=root,
    )
    leaf_b = _prm_interaction(
        "leaf-b",
        [1, 2, 5],
        [6],
        [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "root-output"},
            {"role": "tool", "content": "branch-b"},
        ],
        parent=root,
    )
    runner = PRMRunner(PRMConfig(scorers=[_BranchScorer()]))
    stats_tracker.export_all(reduce_group=None)

    scored = await srv._score_prm_branches(
        {"leaf-a": leaf_a, "leaf-b": leaf_b},
        runner,
        session_id="branch-session",
        is_eval=False,
    )

    assert list(scored) == ["leaf-a", "leaf-b"]
    assert scored["leaf-a"].parent is not scored["leaf-b"].parent
    assert root.token_rewards is None
    assert leaf_a.token_rewards is None
    assert leaf_b.token_rewards is None
    torch.testing.assert_close(
        scored["leaf-a"].to_tensor_dict()["token_rewards"].squeeze(0),
        torch.tensor([0.0, 1.0, 0.0, 10.0]),
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        scored["leaf-b"].to_tensor_dict()["token_rewards"].squeeze(0),
        torch.tensor([0.0, 2.0, 0.0, 20.0]),
        rtol=0.0,
        atol=0.0,
    )
    metrics = stats_tracker.export_all(reduce_group=None)
    assert metrics["rollout/prm_turn_reward/branch"] == pytest.approx(8.25)
    assert metrics["rollout/prm_trajectory_reward/branch"] == pytest.approx(16.5)


@pytest.mark.asyncio
async def test_prm_branch_failure_does_not_publish_partial_metrics():
    class _FailSecondBranchScorer(BaseScorer):
        name = "branch_failure"

        async def evaluate(self, interaction, ctx):
            if any(
                message.get("content") == "branch-b"
                for message in ctx["messages"]
                if isinstance(message, dict)
            ):
                raise RuntimeError("second branch failed")
            return 1.0

    root = _prm_interaction("root", [1], [2], [{"role": "user", "content": "task"}])
    leaf_a = _prm_interaction(
        "leaf-a",
        [1, 2, 3],
        [4],
        [{"role": "tool", "content": "branch-a"}],
        parent=root,
    )
    leaf_b = _prm_interaction(
        "leaf-b",
        [1, 2, 5],
        [6],
        [{"role": "tool", "content": "branch-b"}],
        parent=root,
    )
    runner = PRMRunner(PRMConfig(scorers=[_FailSecondBranchScorer()]))
    stats_tracker.export_all(reduce_group=None)

    with pytest.raises(RuntimeError, match="second branch failed"):
        await srv._score_prm_branches(
            {"leaf-a": leaf_a, "leaf-b": leaf_b},
            runner,
            session_id="failing-branch-session",
            is_eval=False,
        )

    metrics = stats_tracker.export_all(reduce_group=None)
    assert "rollout/prm_turn_reward/branch_failure" not in metrics
    assert "rollout/prm_trajectory_reward/branch_failure" not in metrics


# ---------------------------------------------------------------------------
# Tests: export_trajectories (requires session_id + admin auth)
# ---------------------------------------------------------------------------


class TestExportTrajectories:
    """Tests for the export_trajectories endpoint.

    The endpoint requires an explicit ``session_id`` in the request body
    and admin-key authentication.  This eliminates routing ambiguity when
    an API key has been reused across sessions.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("first", ["A", None])
    @pytest.mark.parametrize("second", ["B", None])
    async def test_online_turn_rewards_do_not_end_task(self, first, second):
        session = SessionData("task")
        srv._session_cache["task"] = session
        srv._api_key_to_session["key"] = "task"
        srv._session_to_api_key["task"] = "key"
        headers = {"Authorization": "Bearer key"}
        async with _client() as client:
            for name, target, reward in [("A", first, 0.25), ("B", second, 1.0)]:
                session.completions[name] = _prm_interaction(name, [1], [2], [])
                response = await client.post(
                    "/rl/set_reward",
                    headers=headers,
                    json={"interaction_id": target, "reward": reward},
                )
                assert response.status_code == 200
            ended = await client.post("/rl/end_session", headers=headers, json={})
            assert ended.status_code == 200
            response = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": "task", "style": "individual", "discount": 0.5},
            )
        assert response.status_code == 200
        rows = deserialize_interactions(response.json()["interactions"])
        assert list(rows) == ["A", "B"]
        assert [row.reward for row in rows.values()] == [0.75, 1.0]
        assert all(row.rollout_reward is None for row in rows.values())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("score", [1.0, -0.5])
    async def test_nonzero_episode_reset_can_be_corrected(self, score):
        session = SessionData("task")
        srv._session_cache["task"] = session
        row = _prm_interaction("turn", [1], [2], [])
        session.completions["turn"] = row
        session.set_reward(None, 1.0, final_task_reward=True)
        session.finish()
        request = dict(session_id="task", style="concat", reset_task_reward=True)
        async with _client() as client:
            bad = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={**request, "episode_reward": score},
            )
            assert bad.status_code == 400
            assert row.reward == 1.0 and row.rollout_reward is None
            retry = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={**request, "episode_reward": 0.0},
            )
        assert retry.status_code == 200 and retry.json()["task_reward_reset"]
        exported = deserialize_interactions(retry.json()["interactions"])["turn"]
        assert exported.reward == exported.rollout_reward == 0.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("episode_reward", [None, 0.0])
    @pytest.mark.parametrize("conflict", ["other", "turn"])
    async def test_task_reset_rejects_existing_nonzero_reference(
        self, episode_reward, conflict
    ):
        session = SessionData("task")
        srv._session_cache["task"] = session
        for key in ("other", "turn"):
            session.completions[key] = _prm_interaction(key, [1], [2], [])
        session.completions[conflict].rollout_reward = 1.0
        session.set_reward(None, 1.0, final_task_reward=True)
        session.finish()
        result = await srv.export_trajectories(
            srv.ExportTrajectoriesRequest(
                session_id="task",
                style="concat",
                reset_task_reward=True,
                episode_reward=episode_reward,
            )
        )
        assert not result.task_reward_reset and not result.interactions
        assert session.completions["turn"].reward == 1.0
        assert not srv._session_cache

    @pytest.mark.asyncio
    async def test_per_turn_reward_cannot_acknowledge_task_reset(self):
        session = SessionData("task")
        srv._session_cache["task"] = session
        session.completions["turn"] = _prm_interaction("turn", [1], [2], [])
        session.set_reward(None, 1.0)
        session.finish()
        async with _client() as client:
            response = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": "task", "reset_task_reward": True},
            )
        assert response.status_code == 200
        assert not response.json()["task_reward_reset"]
        assert not response.json()["interactions"]
        assert session.completions["turn"].reward == 1.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("style,status", [("unknown", 422), ("concat", 400)])
    async def test_invalid_export_can_retry_without_losing_orphans(self, style, status):
        session = SessionData("task")
        srv._session_cache["task"] = session
        for key in ("A", "B"):
            row = _prm_interaction(key, [1], [2], [{"role": "user", "content": "same"}])
            row.chat_template_type = "hf"
            session.completions[key] = row
        session.set_reward("A", 0.25)
        session.set_reward("B", 1.0)
        session.finish()
        async with _client() as client:
            response = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": "task", "style": style, "drop_retry_orphans": True},
            )
            assert response.status_code == status
            assert list(session.completions) == ["A", "B"]
            assert not session.completions.reward_discount_applied
            retry = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": "task", "style": "individual", "discount": 0.5},
            )
        assert retry.status_code == 200
        rows = deserialize_interactions(retry.json()["interactions"])
        assert [row.reward for row in rows.values()] == [0.75, 1.0]
        assert not srv._session_cache

    @pytest.mark.asyncio
    async def test_failure_after_discount_retires_session(self, monkeypatch):
        session = SessionData("task")
        srv._session_cache["task"] = session
        srv._api_key_to_session["key"] = "task"
        srv._session_to_api_key["task"] = "key"
        session.completions["A"] = _prm_interaction("A", [1], [2], [])
        session.finish()
        discount = InteractionCache.apply_reward_discount

        def fail_after_discount(cache, **kwargs):
            discount(cache, **kwargs)
            raise ValueError("failed after discount")

        monkeypatch.setattr(
            InteractionCache, "apply_reward_discount", fail_after_discount
        )
        async with _client() as client:
            with pytest.raises(ValueError, match="failed after discount"):
                await client.post(
                    "/export_trajectories",
                    headers=_admin_headers(),
                    json={"session_id": "task"},
                )
        assert not srv._session_cache
        assert not srv._api_key_to_session
        assert not srv._session_to_api_key

    @pytest.mark.asyncio
    async def test_export_with_session_id_and_admin_auth(self, monkeypatch):
        """Export succeeds with required session_id + admin key."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t"},
            )
            assert resp.status_code == 200
            session_id = resp.json()["session_id"]
            api_key = resp.json()["api_key"]

            # End the session so export doesn't block.
            await client.post(
                "/rl/end_session",
                headers={"Authorization": f"Bearer {api_key}"},
                json={},
            )

            resp_export = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": session_id},
            )
            assert resp_export.status_code == 200
            assert "interactions" in resp_export.json()

    @pytest.mark.asyncio
    async def test_group_exports_share_multimodal_tensor_reference(self):
        """Two grouped sessions should export refs and fetch one tensor payload."""
        group_id = "train:task-1"
        pixel_values = torch.arange(12).reshape(1, 3, 2, 2)

        for sample_idx in range(2):
            session_id = f"task-1:{sample_idx}-0"
            session = SessionData(
                session_id=session_id,
                processor_cache_group_id=group_id,
            )
            interaction = InteractionWithTokenLogpReward()
            interaction.interaction_id = f"interaction-{sample_idx}"
            interaction.messages = [{"role": "user", "content": "question"}]
            interaction.output_message_list = [
                {"role": "assistant", "content": "answer"}
            ]
            interaction.reward = 1.0
            interaction._cache = {
                "input_ids": torch.tensor([[sample_idx, 2]]),
                "multi_modal_input": [{"pixel_values": pixel_values}],
            }
            session.completions[interaction.interaction_id] = interaction
            session.finish()
            srv._session_cache[session_id] = session

        async with _client() as client:
            responses = []
            for sample_idx in range(2):
                response = await client.post(
                    "/export_trajectories",
                    headers=_admin_headers(),
                    json={
                        "session_id": f"task-1:{sample_idx}-0",
                        "supports_shared_tensor_references": True,
                    },
                )
                assert response.status_code == 200
                responses.append(response.json())

            first_item = next(iter(responses[0]["interactions"].values()))
            second_item = next(iter(responses[1]["interactions"].values()))
            first_ref = first_item["tensor_dict"]["multi_modal_input"][0][
                "pixel_values"
            ]
            second_ref = second_item["tensor_dict"]["multi_modal_input"][0][
                "pixel_values"
            ]
            assert first_ref == second_ref
            assert responses[0]["tensor_reference_group_id"] == group_id
            assert "data" not in first_ref

            fetch_response = await client.post(
                "/rl/fetch_shared_tensors",
                headers=_admin_headers(),
                json={"group_id": group_id, "ref_ids": [first_ref["ref_id"]]},
            )

        assert fetch_response.status_code == 200
        fetched = deserialize_value(fetch_response.json()["tensors"])
        assert list(fetched) == [first_ref["ref_id"]]
        torch.testing.assert_close(
            fetched[first_ref["ref_id"]], pixel_values, rtol=0, atol=0
        )

    @pytest.mark.asyncio
    async def test_group_export_without_reference_capability_keeps_inline_tensor(self):
        """Legacy clients should continue receiving inline multimodal tensors."""
        pixel_values = torch.arange(4)
        session = SessionData(
            session_id="legacy-session",
            processor_cache_group_id="train:legacy-task",
        )
        interaction = InteractionWithTokenLogpReward()
        interaction.interaction_id = "legacy-interaction"
        interaction.messages = [{"role": "user", "content": "question"}]
        interaction.output_message_list = [{"role": "assistant", "content": "answer"}]
        interaction.reward = 1.0
        interaction._cache = {
            "input_ids": torch.tensor([[1, 2]]),
            "multi_modal_input": [{"pixel_values": pixel_values}],
        }
        session.completions[interaction.interaction_id] = interaction
        session.finish()
        srv._session_cache[session.session_id] = session

        async with _client() as client:
            response = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": session.session_id},
            )

        assert response.status_code == 200
        data = response.json()
        item = next(iter(data["interactions"].values()))
        serialized_image = item["tensor_dict"]["multi_modal_input"][0]["pixel_values"]
        assert serialized_image["type"] == "tensor"
        assert serialized_image["data"] is not None
        assert data["tensor_reference_group_id"] is None

    @pytest.mark.asyncio
    async def test_export_rejects_non_admin_key(self, monkeypatch):
        """Export requires admin auth; a session key must be rejected."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "t"},
            )
            assert resp.status_code == 200
            session_id = resp.json()["session_id"]
            api_key = resp.json()["api_key"]

            await client.post(
                "/rl/end_session",
                headers={"Authorization": f"Bearer {api_key}"},
                json={},
            )

            resp_export = await client.post(
                "/export_trajectories",
                headers={"Authorization": f"Bearer {api_key}"},
                json={"session_id": session_id},
            )
            assert resp_export.status_code == 403

    @pytest.mark.asyncio
    async def test_export_rejects_missing_session_id(self, monkeypatch):
        """Omitting session_id from body triggers a validation error (422)."""
        monkeypatch.setattr(srv, "_capacity", 1)
        async with _client() as client:
            resp_export = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={},
            )
            assert resp_export.status_code == 422

    @pytest.mark.asyncio
    async def test_export_survives_key_remap(self, monkeypatch):
        """Explicit session_id resolves correctly even after key remapping.

        After a session refresh the API key maps to the NEW session.
        Because export uses the explicit session_id, it still targets
        the OLD (completed) session without blocking.
        """
        monkeypatch.setattr(srv, "_capacity", 2)
        async with _client() as client:
            # Start first session with a specific key.
            resp1 = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "task-0", "api_key": "shared-key"},
            )
            assert resp1.status_code == 200
            session_id_old = resp1.json()["session_id"]

            # End the first session.
            await client.post(
                "/rl/end_session",
                headers={"Authorization": "Bearer shared-key"},
                json={},
            )

            # Start a second session reusing the same key.
            resp2 = await client.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "task-1", "api_key": "shared-key"},
            )
            assert resp2.status_code == 200
            session_id_new = resp2.json()["session_id"]
            assert session_id_new != session_id_old

            # API key now points to the NEW session.
            assert srv._api_key_to_session["shared-key"] == session_id_new

            # Export the OLD session by session_id — unaffected by the remap.
            resp_export = await client.post(
                "/export_trajectories",
                headers=_admin_headers(),
                json={"session_id": session_id_old},
            )
            assert resp_export.status_code == 200
            assert "interactions" in resp_export.json()


@pytest.mark.asyncio
@pytest.mark.parametrize("last_id", ["second", "unknown"])
async def test_dense_reward_write(monkeypatch, last_id):
    monkeypatch.setattr(srv, "_capacity", 1)
    statuses = []
    export_payloads = []

    class Transport:
        @asynccontextmanager
        async def post(self, url, *, json, headers, **kwargs):
            if url.endswith("/export_trajectories"):
                export_payloads.append(dict(json))
            response = await http.post(url, json=json, headers=headers)
            if url.endswith("/rl/set_reward"):
                statuses.append(response.status_code)

            def check():
                if response.status_code == 400:
                    raise aiohttp.ClientResponseError(
                        None, (), status=400, message=response.json()["detail"]
                    )
                response.raise_for_status()

            yield SimpleNamespace(
                raise_for_status=check, json=AsyncMock(return_value=response.json())
            )

    async with _client() as http:
        client = proxy_workflow.OpenAIProxyClient(
            Transport(), "http://testserver", "task", _ADMIN_KEY
        )
        async with client:
            session = srv._session_cache[client.session_id]
            for i, key in enumerate(("first", "second")):
                row = _prm_interaction(
                    key, [i + 1], [3], [{"role": "user", "content": key}]
                )
                row.reward = None
                session.completions[key] = row
            await proxy_workflow.OpenAIProxyWorkflow._assign_rewards(
                client, {"first": 0.0, last_id: 1.0}
            )
        rows = await client.export_interactions(style="individual", discount=1.0)

    scores = {k: row.to_tensor_dict()["rewards"].item() for k, row in rows.items()}
    if last_id == "second":
        assert statuses == [200, 200]
        assert scores == {"first": 1.0, "second": 1.0}
        assert not export_payloads[0].get("discard", False)
    else:
        assert statuses == [200, 400]
        assert scores == {}
        assert export_payloads == [{"session_id": client.session_id, "discard": True}]
        assert not srv._session_cache


@pytest.mark.asyncio
async def test_dense_reward_preserves_omitted_and_allows_manual_correction(monkeypatch):
    monkeypatch.setattr(srv, "_capacity", 2)
    statuses = []

    class Transport:
        @asynccontextmanager
        async def post(self, url, *, json, headers, **kwargs):
            response = await http.post(url, json=json, headers=headers)
            if url.endswith("/rl/set_reward"):
                statuses.append(response.status_code)

            def check():
                if response.status_code == 400:
                    raise aiohttp.ClientResponseError(
                        None, (), status=400, message=response.json()["detail"]
                    )
                response.raise_for_status()

            yield SimpleNamespace(
                raise_for_status=check, json=AsyncMock(return_value=response.json())
            )

    async with _client() as http:
        # 1. Intentionally omitted dense step (e.g. missing_reward_policy="ignore")
        omitted_client = proxy_workflow.OpenAIProxyClient(
            Transport(), "http://testserver", "task-omitted", _ADMIN_KEY
        )
        async with omitted_client:
            session = srv._session_cache[omitted_client.session_id]
            for i, key in enumerate(("first", "second")):
                row = _prm_interaction(
                    key, [i + 1], [3], [{"role": "user", "content": key}]
                )
                row.reward = None
                session.completions[key] = row
            await proxy_workflow.OpenAIProxyWorkflow._assign_rewards(
                omitted_client, {"second": 1.0}
            )
        omitted_rows = await omitted_client.export_interactions(
            style="individual", discount=1.0
        )
        assert {
            k: row.to_tensor_dict()["rewards"].item() for k, row in omitted_rows.items()
        } == {"first": 1.0, "second": 1.0}

        # 2. Manual set_reward failure returns False and can be corrected before export
        statuses.clear()
        manual_client = proxy_workflow.OpenAIProxyClient(
            Transport(), "http://testserver", "task-manual", _ADMIN_KEY
        )
        async with manual_client:
            session = srv._session_cache[manual_client.session_id]
            for i, key in enumerate(("first", "second")):
                row = _prm_interaction(
                    key, [i + 1], [3], [{"role": "user", "content": key}]
                )
                row.reward = None
                session.completions[key] = row
            assert await manual_client.set_reward("unknown", 1.0) is False
            assert await manual_client.set_reward("second", 1.0) is True
        manual_rows = await manual_client.export_interactions(
            style="individual", discount=1.0
        )
        assert statuses == [400, 200]
        assert {
            k: row.to_tensor_dict()["rewards"].item() for k, row in manual_rows.items()
        } == {"first": 1.0, "second": 1.0}


@pytest.mark.asyncio
async def test_workflow_discards_episode_when_earlier_dense_reward_is_rejected(
    monkeypatch,
):
    monkeypatch.setattr(srv, "_capacity", 1)
    monkeypatch.setattr(srv, "_prm_runner", None)
    statuses = []

    class Agent:
        async def run(self, data, **kwargs):
            session = next(iter(srv._session_cache.values()))
            for i, key in enumerate(("first", "second")):
                row = _prm_interaction(
                    key, [i + 1], [3], [{"role": "user", "content": key}]
                )
                row.reward = None
                session.completions[key] = row
            return {"unknown": 0.5, "second": 1.0}

    class Transport:
        @asynccontextmanager
        async def post(self, url, *, json, headers, **kwargs):
            response = await http.post(url, json=json, headers=headers)
            if url.endswith("/rl/set_reward"):
                statuses.append(response.status_code)

            def check():
                if response.status_code == 400:
                    raise aiohttp.ClientResponseError(
                        None, (), status=400, message=response.json()["detail"]
                    )
                response.raise_for_status()

            yield SimpleNamespace(
                raise_for_status=check, json=AsyncMock(return_value=response.json())
            )

    workflow = proxy_workflow.OpenAIProxyWorkflow(
        mode="inline",
        agent=Agent(),
        proxy_addr="http://testserver",
        admin_api_key=_ADMIN_KEY,
        export_style="individual",
    )
    monkeypatch.setattr(workflow, "_grant_capacity", AsyncMock())
    context = proxy_workflow.workflow_context
    monkeypatch.setattr(
        context, "get_aiohttp_session", AsyncMock(return_value=Transport())
    )
    context.set(WorkflowContext(task_id=1))
    try:
        async with _client() as http:
            rows = await workflow.arun_episode(None, {})
    finally:
        context.set(WorkflowContext())
        stats_tracker.export_all(reset=True)

    assert statuses == [400, 200]
    assert rows is None
    assert not srv._session_cache and not srv._api_key_to_session
