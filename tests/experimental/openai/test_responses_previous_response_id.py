# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from types import SimpleNamespace

import aiohttp
import httpx
import pytest
from openai import BadRequestError
from openai.types.responses import ResponseFunctionToolCall
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from areal.api import ModelResponse
from areal.experimental.openai.client import (
    ArealOpenAI,
    ContextLengthExceededError,
    backend_context_length_message,
)
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.proxy.server import DEFAULT_ADMIN_API_KEY


def _make_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "[UNK]": 0,
        "[EOS]": 1,
        "system": 2,
        "user": 3,
        "assistant": 4,
        "tool": 5,
        "first": 6,
        "next": 7,
        "third": 8,
        "reply1": 9,
        "reply2": 10,
        "reply3": 11,
        "inst_a": 12,
        "inst_b": 13,
        "sys_in": 14,
        "result": 15,
        "long": 16,
        "call": 17,
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}"
        "{{ m.role if m.role is defined else m.type }} "
        "{{ m.content if m.content is defined else m.name }} [EOS] "
        "{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tokenizer


def _make_client(
    engine,
    tokenizer: PreTrainedTokenizerFast,
    *,
    chat_template_type: str = "hf",
    engine_max_tokens: int | None = None,
) -> ArealOpenAI:
    return ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        chat_template_type=chat_template_type,
        engine_max_tokens=engine_max_tokens,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )


def _http_400_error(body: dict | str, status: int = 400) -> RuntimeError:
    raw = body if isinstance(body, str) else json.dumps(body)
    cause = aiohttp.ClientResponseError(
        request_info=SimpleNamespace(real_url="http://backend.invalid/v1/completions"),
        history=(),
        status=status,
        message=f"Bad Request. Response body: {raw}",
    )
    err = RuntimeError("Backend generation failed")
    err.__cause__ = cause
    return err


def _make_proxy_client():
    transport = httpx.ASGITransport(app=srv.app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def _admin_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {DEFAULT_ADMIN_API_KEY}"}


def _reset_proxy_globals(monkeypatch, *, engine, openai_client, capacity: int) -> None:
    monkeypatch.setattr(srv, "_session_cache", {})
    monkeypatch.setattr(srv, "_pending_backend_closes", {})
    monkeypatch.setattr(srv, "_retired_groups", {})
    monkeypatch.setattr(srv, "_api_key_to_session", {})
    monkeypatch.setattr(srv, "_session_to_api_key", {})
    monkeypatch.setattr(srv, "_session_invalid_tool_errors", {})
    monkeypatch.setattr(srv, "_admin_api_key", DEFAULT_ADMIN_API_KEY)
    monkeypatch.setattr(srv, "_engine", engine)
    monkeypatch.setattr(srv, "_openai_client", openai_client)
    monkeypatch.setattr(srv, "_capacity", capacity)


@pytest.mark.asyncio
@pytest.mark.parametrize("template", ["hf", "concat"])
async def test_previous_response_id_replays_history_and_links_parent(template):
    tokenizer = _make_tokenizer()
    requests = []
    # Include repeated EOS tokens on turn 1 to verify concat preserves sampled actions.
    outputs = [
        [tokenizer.convert_tokens_to_ids("reply1"), 1, 1],
        [tokenizer.convert_tokens_to_ids("reply2"), 1],
        [tokenizer.convert_tokens_to_ids("reply3"), 1],
    ]

    class Engine:
        async def agenerate(self, request):
            idx = len(requests)
            requests.append(request)
            toks = outputs[idx]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=list(toks),
                output_logprobs=[-0.25 * (idx + 1)] * len(toks),
                output_versions=[idx + 1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer, chat_template_type=template)
    try:
        r1 = await client.responses.create(
            instructions="inst_a", input="first", max_output_tokens=8
        )
        r2 = await client.responses.create(
            instructions="inst_a",
            previous_response_id=r1.id,
            input="next",
            max_output_tokens=8,
        )
        r3 = await client.responses.create(
            instructions="inst_a",
            previous_response_id=r2.id,
            input="third",
            max_output_tokens=8,
        )

        assert r1.previous_response_id is None
        assert r2.previous_response_id == r1.id
        assert r3.previous_response_id == r2.id

        i1 = client.get_interaction(r1.id)
        i2 = client.get_interaction(r2.id)
        i3 = client.get_interaction(r3.id)
        assert i1 is not None and i2 is not None and i3 is not None
        assert i1.parent is None
        assert i2.parent is i1
        assert i3.parent is i2

        assert i2.messages == [
            {"role": "system", "content": "inst_a"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
        ]
        assert i3.messages == [
            {"role": "system", "content": "inst_a"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "reply2"},
            {"role": "user", "content": "third"},
        ]

        decoded_turn2 = tokenizer.decode(requests[1].input_ids)
        assert "first" in decoded_turn2
        assert "reply1" in decoded_turn2
        assert "next" in decoded_turn2

        if template == "concat":
            prefix_1 = requests[0].input_ids + outputs[0]
            assert requests[1].input_ids[: len(prefix_1)] == prefix_1
            prefix_2 = requests[1].input_ids + outputs[1]
            assert requests[2].input_ids[: len(prefix_2)] == prefix_2

            client.set_reward(r3.id, 1.0)
            exported = client.export_interactions(style="concat")
            assert list(exported.keys()) == [r3.id]
            tensors = exported[r3.id].to_tensor_dict()
            start_1 = len(requests[0].input_ids)
            assert tensors["logprobs"][
                0, start_1 : start_1 + len(outputs[0])
            ].tolist() == pytest.approx([-0.25] * len(outputs[0]))
        else:
            client.set_reward(r3.id, 1.0)
            exported = client.export_interactions(
                style="individual", reward_discount=0.5
            )
            assert exported[r3.id].reward == pytest.approx(1.0)
            assert exported[r2.id].reward == pytest.approx(0.5)
            assert exported[r1.id].reward == pytest.approx(0.25)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_previous_response_id_replay_preserves_input_system_messages_and_handles_handoffs():
    tokenizer = _make_tokenizer()
    reply_tokens = [
        [tokenizer.convert_tokens_to_ids("reply1"), 1],
        [tokenizer.convert_tokens_to_ids("reply2"), 1],
        [tokenizer.convert_tokens_to_ids("reply3"), 1],
        [tokenizer.convert_tokens_to_ids("reply1"), 1],
    ]
    call_idx = 0

    class Engine:
        async def agenerate(self, request):
            nonlocal call_idx
            toks = reply_tokens[call_idx]
            call_idx += 1
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=list(toks),
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer, chat_template_type="concat")
    try:
        # Turn 1: both instructions AND a system message inside input.
        r1 = await client.responses.create(
            instructions="inst_a",
            input=[
                {"role": "system", "content": "sys_in"},
                {"role": "user", "content": "first"},
            ],
            max_output_tokens=8,
        )
        # Turn 2 (handoff): instructions change from inst_a -> inst_b.
        # Only inst_a is dropped; sys_in stays in history; parent must be None.
        r2 = await client.responses.create(
            instructions="inst_b",
            previous_response_id=r1.id,
            input="next",
            max_output_tokens=8,
        )
        # Turn 3: continues under inst_b -> parent MUST link to Turn 2.
        r3 = await client.responses.create(
            instructions="inst_b",
            previous_response_id=r2.id,
            input="third",
            max_output_tokens=8,
        )
        # Turn 4 (handoff back to inst_a from Turn 2): prefix differs from Turn 2,
        # so parent must stay None (must NOT link back to Turn 1!).
        r4 = await client.responses.create(
            instructions="inst_a",
            previous_response_id=r2.id,
            input="third",
            max_output_tokens=8,
        )

        i1 = client.get_interaction(r1.id)
        i2 = client.get_interaction(r2.id)
        i3 = client.get_interaction(r3.id)
        i4 = client.get_interaction(r4.id)
        assert i1 is not None and i2 is not None and i3 is not None and i4 is not None

        assert r2.previous_response_id == r1.id
        assert r2.instructions == "inst_b"
        assert i2.parent is None
        assert i2.messages == [
            {"role": "system", "content": "inst_b"},
            {"role": "system", "content": "sys_in"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
        ]

        assert r3.previous_response_id == r2.id
        assert i3.parent is i2

        assert r4.previous_response_id == r2.id
        assert i4.parent is None
        assert i4.messages == [
            {"role": "system", "content": "inst_a"},
            {"role": "system", "content": "sys_in"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
            {"role": "assistant", "content": "reply2"},
            {"role": "user", "content": "third"},
        ]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_previous_response_id_omitting_instructions_drops_prior_instructions_only():
    tokenizer = _make_tokenizer()

    class Engine:
        async def agenerate(self, request):
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer)
    try:
        r1 = await client.responses.create(
            instructions="inst_a",
            input=[
                {"role": "system", "content": "sys_in"},
                {"role": "user", "content": "first"},
            ],
            max_output_tokens=8,
        )
        r2 = await client.responses.create(
            previous_response_id=r1.id,
            input="next",
            max_output_tokens=8,
        )
        i2 = client.get_interaction(r2.id)
        assert i2 is not None
        assert r2.previous_response_id == r1.id
        assert r2.instructions is None
        assert i2.parent is None
        assert i2.messages == [
            {"role": "system", "content": "sys_in"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
        ]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_previous_response_id_without_instructions_preserves_input_system_and_links_parent():
    tokenizer = _make_tokenizer()

    class Engine:
        async def agenerate(self, request):
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer, chat_template_type="concat")
    try:
        r1 = await client.responses.create(
            input=[
                {"role": "system", "content": "sys_in"},
                {"role": "user", "content": "first"},
            ],
            max_output_tokens=8,
        )
        r2 = await client.responses.create(
            previous_response_id=r1.id,
            input="next",
            max_output_tokens=8,
        )
        i1 = client.get_interaction(r1.id)
        i2 = client.get_interaction(r2.id)
        assert i1 is not None and i2 is not None
        assert r2.previous_response_id == r1.id
        assert i2.parent is i1
        assert i2.messages == [
            {"role": "system", "content": "sys_in"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
        ]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_previous_response_id_replays_tool_call_and_links_parent(monkeypatch):
    tokenizer = _make_tokenizer()
    requests = []

    class Engine:
        async def agenerate(self, request):
            requests.append(request)
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.2] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    tool_call = ResponseFunctionToolCall(
        id="fc_1",
        call_id="call_1",
        name="call",
        arguments="{}",
        type="function_call",
        status="completed",
    )
    calls = {"count": 0}

    def fake_process_tool_calls(text, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            return [tool_call], "", "tool_calls"
        return None, text, "stop"

    monkeypatch.setattr(
        "areal.experimental.openai.client.process_tool_calls", fake_process_tool_calls
    )

    tools = [{"type": "function", "name": "call", "parameters": {"type": "object"}}]
    client = _make_client(Engine(), tokenizer, chat_template_type="concat")
    try:
        r1 = await client.responses.create(
            instructions="inst_a", input="first", tools=tools, max_output_tokens=8
        )
        assert r1.output[0].type == "function_call"
        r2 = await client.responses.create(
            instructions="inst_a",
            previous_response_id=r1.id,
            input=[
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "result",
                }
            ],
            tools=tools,
            max_output_tokens=8,
        )
        i1 = client.get_interaction(r1.id)
        i2 = client.get_interaction(r2.id)
        assert i1 is not None and i2 is not None
        assert r2.previous_response_id == r1.id
        assert i2.parent is i1
        assert i2.messages[-2] == tool_call.model_dump(exclude_none=True)
        assert i2.messages[-1] == {
            "role": "tool",
            "content": "result",
            "tool_call_id": "call_1",
        }
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "unknown_id",
        "store_false",
        "conversation_str",
        "conversation_dict",
        "chat_completion_id",
    ],
)
async def test_unusable_previous_response_id_falls_back_and_keeps_longest_prefix_lookup(
    case,
):
    tokenizer = _make_tokenizer()
    requests = []
    sampled = [tokenizer.convert_tokens_to_ids("reply1"), 1, 1]

    class Engine:
        async def agenerate(self, request):
            requests.append(request)
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=list(sampled),
                output_logprobs=[-0.3] * len(sampled),
                output_versions=[2] * len(sampled),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer, chat_template_type="concat")
    try:
        r1 = await client.responses.create(
            input=[{"role": "user", "content": "first"}],
            store=(case != "store_false"),
            max_output_tokens=8,
        )

        extra_kwargs = {}
        if case == "unknown_id":
            prev_id = "resp-does-not-exist"
        elif case == "store_false":
            prev_id = r1.id
        elif case == "conversation_str":
            prev_id = r1.id
            extra_kwargs["conversation"] = "conv_123"
        elif case == "conversation_dict":
            prev_id = r1.id
            extra_kwargs["conversation"] = {"id": "conv_123"}
        elif case == "chat_completion_id":
            comp = await client.chat.completions.create(
                messages=[{"role": "user", "content": "first"}], max_tokens=8
            )
            prev_id = comp.id
        else:
            raise AssertionError(case)

        # Client sends full history alongside an unusable previous_response_id:
        # fallback must preserve longest-prefix parent lookup and sampled token reuse.
        r2 = await client.responses.create(
            previous_response_id=prev_id,
            input=[
                {"role": "user", "content": "first"},
                *r1.output,
                {"role": "user", "content": "next"},
            ],
            max_output_tokens=8,
            **extra_kwargs,
        )
        assert r2.previous_response_id is None
        i1 = client.get_interaction(r1.id)
        i2 = client.get_interaction(r2.id)
        assert i1 is not None and i2 is not None
        assert i2.parent is not None
        if case != "chat_completion_id":
            assert i2.parent is i1
            prefix = requests[0].input_ids + sampled
            assert requests[1].input_ids[: len(prefix)] == prefix

        # Sending only incremental input with an unusable ID still succeeds with 200.
        r3 = await client.responses.create(
            previous_response_id=prev_id,
            input="third",
            max_output_tokens=8,
            **extra_kwargs,
        )
        assert r3.previous_response_id is None
        i3 = client.get_interaction(r3.id)
        assert i3 is not None
        assert i3.parent is None
        assert i3.messages == [{"role": "user", "content": "third"}]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_previous_response_id_with_explicit_none_conversation_still_replays():
    tokenizer = _make_tokenizer()

    class Engine:
        async def agenerate(self, request):
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer)
    try:
        r1 = await client.responses.create(input="first", max_output_tokens=8)
        r2 = await client.responses.create(
            previous_response_id=r1.id,
            conversation=None,
            input="next",
            max_output_tokens=8,
        )
        assert r2.previous_response_id == r1.id
        assert client.get_interaction(r2.id).parent is client.get_interaction(r1.id)
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_previous_response_id_still_generating_falls_back_cleanly():
    tokenizer = _make_tokenizer()
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    call_count = 0

    class Engine:
        async def agenerate(self, request):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                first_started.set()
                await release_first.wait()
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer)
    try:
        task1 = asyncio.create_task(
            client.responses.create(input="first", max_output_tokens=8)
        )
        await first_started.wait()
        in_flight_id = next(iter(client._cache.keys()))

        # Second request references the still-generating response ID.
        r2 = await client.responses.create(
            previous_response_id=in_flight_id,
            input="next",
            max_output_tokens=8,
        )
        release_first.set()
        r1 = await task1

        assert r1.id == in_flight_id
        assert r2.previous_response_id is None
        i2 = client.get_interaction(r2.id)
        assert i2 is not None
        assert i2.parent is None
        assert i2.messages == [{"role": "user", "content": "next"}]
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_previous_response_id_engine_max_tokens_overflow_falls_back_to_current_input():
    tokenizer = _make_tokenizer()
    requests = []

    class Engine:
        async def agenerate(self, request):
            requests.append(request)
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    # Turn 1 prompt: "user first first first [EOS] assistant " -> 6 tokens.
    # Replayed Turn 2 prompt is > 10 tokens, while current input "next" is 4 tokens.
    client = _make_client(Engine(), tokenizer, engine_max_tokens=10)
    try:
        r1 = await client.responses.create(
            input="first first first", max_output_tokens=2
        )
        r2 = await client.responses.create(
            previous_response_id=r1.id, input="next", max_output_tokens=2
        )
        assert len(requests) == 2
        assert r2.previous_response_id is None
        i2 = client.get_interaction(r2.id)
        assert i2 is not None
        assert i2.parent is None
        assert i2.messages == [{"role": "user", "content": "next"}]

        # If even current input exceeds engine_max_tokens, raise ContextLengthExceededError
        # and leave no dangling interaction in cache.
        cache_size_before = len(client._cache)
        with pytest.raises(ContextLengthExceededError):
            await client.responses.create(
                previous_response_id=r1.id,
                input=" ".join(["long"] * 12),
                max_output_tokens=2,
            )
        assert len(client._cache) == cache_size_before
    finally:
        await client.close()


def _make_backend_context_error(kind: str) -> Exception:
    if kind == "sglang_requested":
        return _http_400_error(
            {
                "error": {
                    "message": "Requested token count exceeds the model's maximum context length of 4096 tokens."
                }
            }
        )
    if kind == "sglang_input_longer":
        return _http_400_error(
            {
                "error": {
                    "message": "The input (5000 tokens) is longer than the model's context length (4096 tokens)."
                }
            }
        )
    if kind == "sglang_multimodal":
        return _http_400_error(
            {
                "error": {
                    "message": (
                        "Multimodal prompt is too long after expanding multimodal tokens. "
                        "After expanding len(req.origin_input_ids_unpadded)=5000 >= 4096."
                    )
                }
            }
        )
    if kind == "openai_code_http":
        return _http_400_error(
            {
                "error": {
                    "code": "context_length_exceeded",
                    "message": "Your input exceeds the context window of this model.",
                }
            }
        )
    if kind == "openai_bad_request":
        response = httpx.Response(
            status_code=400,
            request=httpx.Request("POST", "http://backend.invalid/v1/responses"),
        )
        return BadRequestError(
            "context_length_exceeded",
            response=response,
            body={
                "code": "context_length_exceeded",
                "message": "Your input exceeds the context window of this model.",
            },
        )
    if kind == "vllm_nested":
        return _http_400_error(
            {
                "error": {
                    "object": "error",
                    "message": (
                        "This model's maximum context length is 4096 tokens. "
                        "However, you requested 5000 tokens."
                    ),
                    "type": "BadRequestError",
                    "code": 400,
                }
            }
        )
    if kind == "vllm_flat":
        return _http_400_error(
            {
                "object": "error",
                "message": (
                    "This model's maximum context length is 4096 tokens. "
                    "However, you requested 5000 tokens."
                ),
                "type": "BadRequestError",
                "code": 400,
            }
        )
    raise AssertionError(kind)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_kind",
    [
        "sglang_requested",
        "sglang_input_longer",
        "sglang_multimodal",
        "openai_code_http",
        "openai_bad_request",
        "vllm_nested",
        "vllm_flat",
    ],
)
async def test_previous_response_id_backend_context_overflow_falls_back(error_kind):
    tokenizer = _make_tokenizer()
    seen_prompt_lens = []

    class Engine:
        async def agenerate(self, request):
            seen_prompt_lens.append(len(request.input_ids))
            # Reject the longer replayed Turn 2 prompt, accept Turn 1 and fallback Turn 2.
            if len(seen_prompt_lens) == 2:
                raise _make_backend_context_error(error_kind)
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer, engine_max_tokens=None)
    try:
        r1 = await client.responses.create(input="first", max_output_tokens=8)
        r2 = await client.responses.create(
            previous_response_id=r1.id, input="next", max_output_tokens=8
        )
        assert len(seen_prompt_lens) == 3
        assert seen_prompt_lens[1] > seen_prompt_lens[2]
        assert r2.previous_response_id is None
        i2 = client.get_interaction(r2.id)
        assert i2 is not None
        assert i2.parent is None
        assert i2.messages == [{"role": "user", "content": "next"}]
        assert len(client._cache) == 2
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_factory",
    [
        lambda: _http_400_error({"error": {"message": "Invalid sampling parameter"}}),
        lambda: _http_400_error(
            {"error": {"message": "This model's maximum context length is 4096."}},
            status=500,
        ),
    ],
)
async def test_previous_response_id_non_context_error_does_not_fallback(error_factory):
    tokenizer = _make_tokenizer()
    calls = 0

    class Engine:
        async def agenerate(self, request):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise error_factory()
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = _make_client(Engine(), tokenizer)
    try:
        r1 = await client.responses.create(input="first", max_output_tokens=8)
        with pytest.raises(RuntimeError):
            await client.responses.create(
                previous_response_id=r1.id, input="next", max_output_tokens=8
            )
        assert calls == 2  # No fallback retry on non-context errors.
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_proxy_responses_previous_response_id_end_to_end_and_session_isolation(
    monkeypatch,
):
    tokenizer = _make_tokenizer()
    requests = []

    class Engine:
        config = SimpleNamespace(agent=SimpleNamespace(chat_template_kwargs={}))

        async def agenerate(self, request):
            requests.append(request)
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    engine = Engine()
    openai_client = _make_client(engine, tokenizer, chat_template_type="concat")
    _reset_proxy_globals(
        monkeypatch, engine=engine, openai_client=openai_client, capacity=2
    )
    try:
        async with _make_proxy_client() as http:
            s1 = await http.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "session-a"},
            )
            s2 = await http.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "session-b"},
            )
            h1 = {"Authorization": f"Bearer {s1.json()['api_key']}"}
            h2 = {"Authorization": f"Bearer {s2.json()['api_key']}"}
            sid1 = s1.json()["session_id"]
            sid2 = s2.json()["session_id"]

            resp1 = await http.post(
                "/responses",
                headers=h1,
                json={"model": "areal", "input": "first", "max_output_tokens": 8},
            )
            assert resp1.status_code == 200
            id1 = resp1.json()["id"]
            assert resp1.json()["previous_response_id"] is None

            resp2 = await http.post(
                "/responses",
                headers=h1,
                json={
                    "model": "areal",
                    "input": "next",
                    "previous_response_id": id1,
                    "max_output_tokens": 8,
                },
            )
            assert resp2.status_code == 200
            id2 = resp2.json()["id"]
            assert resp2.json()["previous_response_id"] == id1

            # Cross-session lookup must NOT replay session A's history.
            resp_cross = await http.post(
                "/responses",
                headers=h2,
                json={
                    "model": "areal",
                    "input": "third",
                    "previous_response_id": id1,
                    "max_output_tokens": 8,
                },
            )
            assert resp_cross.status_code == 200
            assert resp_cross.json()["previous_response_id"] is None

            session_a = srv._session_cache[sid1]
            session_b = srv._session_cache[sid2]
            assert session_a.completions[id2].parent is session_a.completions[id1]
            assert session_a.completions[id2].messages == [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "reply1"},
                {"role": "user", "content": "next"},
            ]
            cross_id = resp_cross.json()["id"]
            assert session_b.completions[cross_id].parent is None
            assert session_b.completions[cross_id].messages == [
                {"role": "user", "content": "third"}
            ]

            await http.post("/rl/end_session", headers=h1, json={})
            await http.post("/rl/end_session", headers=h2, json={})
    finally:
        await openai_client.close()


@pytest.mark.asyncio
async def test_proxy_responses_vllm_context_overflow_fallback_and_classification(
    monkeypatch,
):
    tokenizer = _make_tokenizer()
    call_idx = 0

    class Engine:
        config = SimpleNamespace(agent=SimpleNamespace(chat_template_kwargs={}))

        async def agenerate(self, request):
            nonlocal call_idx
            call_idx += 1
            # Call 1 (turn 1): succeeds.
            # Call 2 (turn 2 replay): vLLM 400 context overflow -> client falls back.
            # Call 3 (turn 2 fallback): succeeds -> HTTP 200, no overflow/system error.
            # Call 4 (turn 3 non-replay): vLLM 400 context overflow -> HTTP 400 overflow.
            if call_idx in (2, 4):
                raise _make_backend_context_error("vllm_nested")
            toks = [tokenizer.convert_tokens_to_ids("reply1"), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=toks,
                output_logprobs=[-0.1] * len(toks),
                output_versions=[1] * len(toks),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    engine = Engine()
    openai_client = _make_client(engine, tokenizer)
    _reset_proxy_globals(
        monkeypatch, engine=engine, openai_client=openai_client, capacity=1
    )
    try:
        async with _make_proxy_client() as http:
            start = await http.post(
                "/rl/start_session",
                headers=_admin_headers(),
                json={"task_id": "vllm-fallback"},
            )
            headers = {"Authorization": f"Bearer {start.json()['api_key']}"}

            r1 = await http.post(
                "/responses",
                headers=headers,
                json={"model": "areal", "input": "first", "max_output_tokens": 8},
            )
            assert r1.status_code == 200

            r2 = await http.post(
                "/responses",
                headers=headers,
                json={
                    "model": "areal",
                    "input": "next",
                    "previous_response_id": r1.json()["id"],
                    "max_output_tokens": 8,
                },
            )
            assert r2.status_code == 200
            assert r2.json()["previous_response_id"] is None

            session = srv._session_cache[start.json()["session_id"]]
            assert session.context_overflow is False
            assert session.system_error is False

            # Direct overflow without replay still classifies as context_overflow (400),
            # never system_error (500).
            r3 = await http.post(
                "/responses",
                headers=headers,
                json={"model": "areal", "input": "long", "max_output_tokens": 8},
            )
            assert r3.status_code == 400
            assert r3.json()["detail"]["type"] == "context_length_exceeded"

            ended = await http.post("/rl/end_session", headers=headers, json={})
            assert ended.json()["context_overflow"] is True
            assert ended.json()["system_error"] is False
    finally:
        await openai_client.close()


def test_backend_context_length_message_recognizes_vllm_and_rejects_unrelated_errors():
    vllm_err = _make_backend_context_error("vllm_nested")
    assert backend_context_length_message(vllm_err) == (
        "This model's maximum context length is 4096 tokens. "
        "However, you requested 5000 tokens."
    )
    vllm_flat_err = _make_backend_context_error("vllm_flat")
    assert backend_context_length_message(vllm_flat_err) == (
        "This model's maximum context length is 4096 tokens. "
        "However, you requested 5000 tokens."
    )
    assert (
        backend_context_length_message(
            _http_400_error({"error": {"message": "Unknown error"}})
        )
        is None
    )
    assert (
        backend_context_length_message(
            _http_400_error(
                {"error": {"message": "This model's maximum context length is 4096."}},
                status=500,
            )
        )
        is None
    )
