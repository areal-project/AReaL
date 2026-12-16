# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import httpx
import pytest

from areal.api.io_struct import ModelResponse
from areal.experimental.openai import client
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.finalization import finalize_interactions
from areal.utils.generation_context import GenerationLimits


def _backend_error(transport, status=400):
    message = (
        "Input length (52 tokens) exceeds the maximum allowed length (52 tokens). "
        "Use a shorter input or enable --allow-auto-truncate."
    )
    if transport == "plain":
        return RuntimeError(message)
    body = {"error": {"message": message}}
    if transport == "aiohttp":
        error = RuntimeError("Generation request failed")
        error.__cause__ = aiohttp.ClientResponseError(
            request_info=SimpleNamespace(real_url="http://mock/generate"),
            history=(),
            status=status,
            message="Response body: " + json.dumps(body),
        )
        return error
    request = httpx.Request("POST", "http://mock/generate")
    return httpx.HTTPStatusError(
        "Generation request failed",
        request=request,
        response=httpx.Response(status, request=request, json=body),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("transport", ["aiohttp", "httpx"])
@pytest.mark.parametrize("overlap", [False, True])
async def test_backend_overflow_removes_only_rejected_interaction(
    monkeypatch, api, transport, overlap
):
    """A smaller KV pool can reject a locally valid turn after compaction."""
    cache = InteractionCache()
    tokenizer = SimpleNamespace(eos_token_id=0, pad_token_id=0, decode=lambda ids: "ok")
    prepare = AsyncMock()
    monkeypatch.setattr(client, "_prepare_prompt", prepare)
    started = asyncio.Event()
    release = asyncio.Event()
    failure = _backend_error(transport)

    async def serve(req):
        if len(req.input_ids) == 52:
            started.set()
            await release.wait()
            raise failure
        return ModelResponse(
            input_tokens=req.input_ids,
            output_tokens=[5, 0],
            output_logprobs=[-0.25, -0.5],
            output_versions=[7, 7],
            stop_reason="stop",
            tokenizer=tokenizer,
        )

    engine = SimpleNamespace(
        generation_limits=GenerationLimits(60, 58), agenerate=serve
    )
    async with client.ArealOpenAI(
        engine,
        tokenizer,
        engine_max_tokens=64,
        reasoning_parser="",
        chat_template_type="concat",
    ) as sdk:

        async def generate(n):
            prepare.return_value = client._PreparedPrompt(input_ids=[1] * n)
            if api == "chat":
                return await sdk.chat.completions.create(
                    messages=[{"role": "user", "content": str(n)}],
                    areal_cache=cache,
                )
            return await sdk.responses.create(input=str(n), areal_cache=cache)

        first = await generate(3)
        if not overlap:
            second = await generate(4)
        pending = asyncio.create_task(generate(52))
        await asyncio.wait_for(started.wait(), timeout=5)
        if overlap:
            second = await generate(4)
        release.set()
        with pytest.raises(type(failure)) as exc:
            await pending
        assert exc.value is failure
        assert list(cache) == [first.id, second.id]
        cache.set_last_reward(0.0)
        exported = finalize_interactions(
            cache, style="concat", episode_reward=0.0, drop_retry_orphans=True
        )
        assert [x.reward for x in exported.values()] == [0.0, 0.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["aiohttp", "httpx", "plain"])
async def test_unconfirmed_overflow_leaves_interaction_untouched(transport):
    """The same message in a server failure or unstructured exception is inconclusive."""
    failure = _backend_error(transport, status=500)
    engine = SimpleNamespace(agenerate=AsyncMock(side_effect=failure))
    pending = object()
    cache = {"pending": pending}
    with pytest.raises(type(failure)) as exc:
        await client._generate_for_interaction(engine, object(), cache, "pending")
    assert exc.value is failure
    assert cache == {"pending": pending}
