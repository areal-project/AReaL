# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from areal.api.cli_args import GenerationHyperparameters, InferenceEngineConfig
from areal.api.io_struct import ModelRequest
from areal.engine.sglang_remote import RemoteSGLangEngine
from areal.experimental.openai import client
from areal.infra import remote_inf_engine
from areal.utils.sglang_context import sglang_generation_context_limit
from areal.v2.inference_service.data_proxy.app import _create_inf_bridge
from areal.v2.inference_service.data_proxy.config import DataProxyConfig
from areal.v2.inference_service.data_proxy.pause import PauseState


@pytest.mark.parametrize(
    ("algorithm", "steps", "topk", "draft", "expected"),
    [
        ("EAGLE", 3, 1, 4, 60),
        ("NEXTN", 1, 1, 2, 62),
        ("EAGLE", 3, 1, 8, 60),  # SGLang normalizes a linear chain.
        ("EAGLE3", 5, 4, 8, 44),
        ("FROZEN_KV_MTP", 3, 1, None, 60),
        ("EAGLE", 3, 2, 9, 55),
        ("STANDALONE", 3, 1, 4, None),
        (None, 3, 1, 4, None),
        ("EAGLE", None, None, None, None),
    ],
)
def test_sglang_generation_context_limit(algorithm, steps, topk, draft, expected):
    args = dict(
        context_length=64,
        speculative_algorithm=algorithm,
        speculative_num_steps=steps,
        speculative_eagle_topk=topk,
        speculative_num_draft_tokens=draft,
    )
    assert sglang_generation_context_limit(args) == expected


def test_sglang_reserves_largest_draft_capacity():
    args = dict(
        context_length=64,
        speculative_algorithm="EAGLE",
        speculative_num_steps=3,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=4,
        max_speculative_num_draft_tokens=8,
    )
    assert sglang_generation_context_limit(args) == 56
    del args["context_length"]
    assert sglang_generation_context_limit(args) is None


@pytest.mark.parametrize(
    ("total", "requested", "expected"),
    [(16, 10, 6), (15, 9, 6), (12, 6, 6), (10, 10, 4), (16, 3, 3)],
)
def test_generation_budget_only_clips_at_usable_context(total, requested, expected):
    req = ModelRequest(
        input_ids=[1] * 6,
        gconfig=GenerationHyperparameters(max_tokens=total, max_new_tokens=requested),
    )
    assert req.effective_max_new_tokens(context_limit=12) == expected
    assert req.effective_max_new_tokens() == min(total - 6, requested)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_sglang_resume_reserves_once_before_image_compaction(
    monkeypatch, version
):
    req = ModelRequest(
        input_ids=[10, 99, 99, 99, 11],
        image_data=["image"],
        processor=SimpleNamespace(image_token_id=99),
        gconfig=GenerationHyperparameters(max_tokens=12, max_new_tokens=7),
    )
    calls = []

    async def send(http_req=None, **kwargs):
        payload = http_req.payload if http_req else kwargs["payload"]
        calls.append(
            (list(payload["input_ids"]), payload["sampling_params"]["max_new_tokens"])
        )
        first = len(calls) == 1
        return {
            "meta_info": {
                "finish_reason": {"type": "abort" if first else "length"},
                "output_token_logprobs": [(-0.5, 20)]
                if first
                else [(-0.3, 21), (-0.2, 22)],
            }
        }

    if version == "v1":
        engine = RemoteSGLangEngine(
            InferenceEngineConfig(backend="sglang:d1"), generation_context_limit=8
        )
        engine._engine.addresses = ["mock-server"]
        engine._engine._workflow_executor = SimpleNamespace(is_paused=lambda: False)
        monkeypatch.setattr(
            remote_inf_engine.workflow_context, "get_aiohttp_session", AsyncMock()
        )
        monkeypatch.setattr(remote_inf_engine, "arequest_with_retry", send)
        result = await engine.agenerate(req)
    else:
        bridge = _create_inf_bridge(
            "http://mock-server",
            PauseState(),
            DataProxyConfig(generation_context_limit=8),
        )
        monkeypatch.setattr(bridge, "_send_request", send)
        try:
            result = await bridge.agenerate(req)
        finally:
            await bridge.aclose()

    assert calls == [([10, 99, 11], 3), ([10, 99, 11, 20], 2)]
    assert result.output_tokens == [20, 21, 22]
    assert req.gconfig.max_new_tokens == 7
    assert req.input_ids == [10, 99, 99, 99, 11]


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_exhausted_context_rejects_before_dispatch_and_clears_cache(
    monkeypatch, api
):
    engine = RemoteSGLangEngine(
        InferenceEngineConfig(backend="sglang:d1"), generation_context_limit=3
    )
    tokenizer = SimpleNamespace(eos_token_id=0, pad_token_id=0)
    monkeypatch.setattr(
        client,
        "_prepare_prompt",
        AsyncMock(return_value=client._PreparedPrompt(input_ids=[1, 2, 3])),
    )
    cache = {}
    async with client.ArealOpenAI(engine, tokenizer, engine_max_tokens=7) as api_client:
        with pytest.raises(client.ContextLengthExceededError, match="usable context"):
            if api == "chat":
                await api_client.chat.completions.create(
                    messages=[{"role": "user", "content": "hello"}], areal_cache=cache
                )
            else:
                await api_client.responses.create(input="hello", areal_cache=cache)
    assert not cache
