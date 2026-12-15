# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from areal.api.cli_args import GenerationHyperparameters, InferenceEngineConfig
from areal.api.io_struct import ModelRequest, ModelResponse
from areal.engine import RemoteSGLangEngine, RemotevLLMEngine
from areal.experimental.openai import client
from areal.infra import remote_inf_engine
from areal.infra.rpc.serialization import deserialize_value, serialize_value
from areal.utils.generation_context import resolve_generation_context_limit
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
        ("STANDALONE", 3, 1, 4, 64),
        (None, 3, 1, 4, 64),
        ("EAGLE", None, None, None, 64),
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
    assert resolve_generation_context_limit("sglang", args) == expected


@pytest.mark.parametrize(
    ("backend", "server_args", "expected"),
    [
        ("sglang", {"context_length": 64}, 64),
        ("vllm", {"max_model_len": 64}, 64),
        (
            "vllm",
            {"max_model_len": 64, "speculative_config": {"num_speculative_tokens": 4}},
            64,
        ),
        ("vllm", {"max_model_len": -1}, None),
        ("vllm", {"max_model_len": None}, None),
        ("sglang", {"context_length": None}, None),
        ("sglang", None, None),
        (None, {"context_length": 64}, None),
    ],
)
def test_backend_context_limits(backend, server_args, expected):
    assert resolve_generation_context_limit(backend, server_args) == expected


def test_runtime_context_survives_rpc_and_leaves_shared_config_untouched():
    config = InferenceEngineConfig(backend="sglang:d2t2")
    resolved = config.with_server_context(
        dict(
            context_length=64,
            speculative_algorithm="NEXTN",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
        )
    )
    worker_config = deserialize_value(serialize_value(resolved))

    assert config.effective_context_length is None
    assert worker_config.effective_context_length == 60
    assert worker_config.with_server_context(None).effective_context_length is None


def test_sglang_reserves_largest_draft_capacity():
    args = dict(
        context_length=64,
        speculative_algorithm="EAGLE",
        speculative_num_steps=3,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=4,
        max_speculative_num_draft_tokens=8,
    )
    assert resolve_generation_context_limit("sglang", args) == 56
    del args["context_length"]
    assert resolve_generation_context_limit("sglang", args) is None


@pytest.mark.parametrize(
    ("total", "requested", "expected"),
    [(16, 10, 6), (15, 9, 6), (12, 6, 6), (10, 10, 4), (16, 3, 3)],
)
def test_generation_budget_only_clips_at_usable_context(total, requested, expected):
    req = ModelRequest(
        input_ids=[1] * 6,
        gconfig=GenerationHyperparameters(max_tokens=total, max_new_tokens=requested),
    )
    limited = req.copy_for_generation(context_limit=12)
    assert limited.effective_max_new_tokens() == expected
    assert req.gconfig.max_tokens == total
    assert req.effective_max_new_tokens() == min(total - 6, requested)


@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["v1", "v2"])
@pytest.mark.parametrize("backend", ["sglang", "vllm"])
async def test_resume_spends_only_remaining_context(monkeypatch, version, backend):
    # Use an expanded image prompt for SGLang and a text prompt for vLLM.
    is_sglang = backend == "sglang"
    req = ModelRequest(
        input_ids=[10, 99, 99, 99, 11],
        image_data=["image"] if is_sglang else None,
        processor=SimpleNamespace(image_token_id=99) if is_sglang else None,
        gconfig=GenerationHyperparameters(max_tokens=12, max_new_tokens=7),
    )
    calls = []

    async def send(http_req=None, **kwargs):
        payload = http_req.payload if http_req else kwargs["payload"]
        if not is_sglang:
            calls.append((list(payload["prompt"]), payload["max_tokens"]))
            first = len(calls) == 1
            return {
                "choices": [
                    {
                        "finish_reason": "abort" if first else "length",
                        "logprobs": {
                            "tokens": ["token:20"]
                            if first
                            else ["token:21", "token:22"],
                            "token_logprobs": [-0.5] if first else [-0.3, -0.2],
                        },
                    }
                ]
            }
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
        engine_cls = RemoteSGLangEngine if is_sglang else RemotevLLMEngine
        server_args = {"context_length": 8} if is_sglang else {"max_model_len": 8}
        config = InferenceEngineConfig(backend=f"{backend}:d1").with_server_context(
            server_args
        )
        engine = engine_cls(config)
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
            DataProxyConfig(backend_type=backend, generation_context_limit=8),
        )
        monkeypatch.setattr(bridge, "_send_request", send)
        try:
            result = await bridge.agenerate(req)
        finally:
            await bridge.aclose()

    wire_prompt = [10, 99, 11] if is_sglang else req.input_ids
    assert calls == [(wire_prompt, 3), (wire_prompt + [20], 2)]
    assert result.output_tokens == [20, 21, 22]
    assert req.gconfig.max_new_tokens == 7
    assert req.input_ids == [10, 99, 99, 99, 11]


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_client_respects_usable_window_before_engine_dispatch(
    monkeypatch, api, version
):
    config = InferenceEngineConfig(backend="sglang:d1").with_server_context(
        dict(
            context_length=8,
            speculative_algorithm="EAGLE",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
        )
    )
    if version == "v1":
        engine = RemoteSGLangEngine(config)
    else:
        engine = _create_inf_bridge(
            "http://mock-server",
            PauseState(),
            DataProxyConfig(generation_context_limit=config.effective_context_length),
        )
    tokenizer = SimpleNamespace(eos_token_id=0, pad_token_id=0, decode=lambda ids: "ok")
    prepare = AsyncMock()
    monkeypatch.setattr(client, "_prepare_prompt", prepare)
    cache = {}

    async def generate(api_client, requested=8):
        if api == "chat":
            return await api_client.chat.completions.create(
                messages=[{"role": "user", "content": "hello"}],
                max_completion_tokens=requested,
                areal_cache=cache,
            )
        return await api_client.responses.create(
            input="hello",
            max_output_tokens=requested,
            areal_cache=cache,
        )

    try:
        # Direct engine callers still get a context error without an HTTP call.
        with pytest.raises(client.ContextLengthExceededError):
            await engine.agenerate(ModelRequest(input_ids=[1, 2, 3, 4]))

        response = ModelResponse(
            input_tokens=[1, 2, 3],
            output_tokens=[5],
            stop_reason="length",
            output_logprobs=[-0.2],
            output_versions=[0],
            tokenizer=tokenizer,
        )
        dispatch = AsyncMock(return_value=response)
        monkeypatch.setattr(engine, "agenerate", dispatch)
        async with client.ArealOpenAI(
            engine, tokenizer, engine_max_tokens=8, reasoning_parser=""
        ) as api_client:
            prepare.return_value = client._PreparedPrompt(input_ids=[1, 2, 3])
            result = await generate(api_client)
            req = dispatch.await_args.args[0]
            assert (req.gconfig.max_tokens, req.gconfig.max_new_tokens) == (4, 1)
            assert req.copy_for_generation(4).effective_max_new_tokens() == 1

            with pytest.raises(ValueError, match="must be positive"):
                await generate(api_client, requested=0)

            prepare.return_value = client._PreparedPrompt(input_ids=[1, 2, 3, 4])
            with pytest.raises(
                client.ContextLengthExceededError, match="usable context"
            ):
                await generate(api_client)
            dispatch.assert_awaited_once()
            assert list(cache) == [result.id]
    finally:
        if version == "v2":
            await engine.aclose()
