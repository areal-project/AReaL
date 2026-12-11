# SPDX-License-Identifier: Apache-2.0

import base64
from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace

import httpx
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from examples.swe.preprocessors import (
    NormalizeSystemReminder,
    StripAllSystemReminders,
    StripAnthropicCacheFields,
)

from areal.api import ModelResponse
from areal.experimental.openai import anthropic as anthropic_mod
from areal.experimental.openai.anthropic import (
    messages_contain_images,
    translate_anthropic_request,
)
from areal.experimental.openai.client import (
    ArealOpenAI,
    client_accepts_images,
)
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.proxy.server import DEFAULT_ADMIN_API_KEY
from areal.v2.inference_service.data_proxy.app import create_app
from areal.v2.inference_service.data_proxy.config import DataProxyConfig
from areal.v2.inference_service.data_proxy.session import SessionStore


def _png_base64(color=(255, 0, 0), size=(4, 4)) -> str:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _png_data_uri(color=(255, 0, 0), size=(4, 4)) -> str:
    return f"data:image/png;base64,{_png_base64(color=color, size=size)}"


def _make_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "[UNK]": 0,
        "[EOS]": 1,
        "system": 2,
        "user": 3,
        "assistant": 4,
        "tool": 5,
        "hello": 6,
        "describe": 7,
        "screenshot": 8,
        "reply": 9,
        "next": 10,
        "<image>": 11,
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role }} "
        "{% if m.content is string %}{{ m.content }}"
        "{% elif m.content is iterable %}"
        "{% for p in m.content %}"
        "{% if p.type == 'text' %}{{ p.text }} "
        "{% elif p.type == 'image' %}<image> {% endif %}"
        "{% endfor %}{% endif %}[EOS] {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tokenizer


class _FakeVLMProcessor:
    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        *,
        image_token_count: int = 2,
        error: Exception | None = None,
    ):
        self.tokenizer = tokenizer
        self.image_processor = object()
        self.image_token_count = image_token_count
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, *, text, images=None, padding=False, return_tensors="pt", **kw):
        del padding, return_tensors, kw
        self.calls.append({"text": list(text), "images": list(images or [])})
        if self.error is not None:
            raise self.error
        base_ids = self.tokenizer.encode(text[0], add_special_tokens=False)
        img_tokens = [11] * (self.image_token_count * len(images or []))
        input_ids = base_ids + img_tokens
        mm_types = [0] * len(base_ids) + [1] * len(img_tokens)
        return {
            "input_ids": torch.tensor([input_ids], dtype=torch.long),
            "mm_token_type_ids": torch.tensor([mm_types], dtype=torch.long),
            "pixel_values": torch.ones((max(1, len(images or [])), 3, 4, 4)),
        }


class _FakeSGLangEngine:
    config = SimpleNamespace(
        backend="sglang:d1",
        agent=SimpleNamespace(chat_template_kwargs={}),
    )

    def __init__(self, tokenizer: PreTrainedTokenizerFast):
        self.tokenizer = tokenizer
        self.requests: list = []

    async def agenerate(self, request):
        self.requests.append(request)
        toks = [self.tokenizer.convert_tokens_to_ids("reply"), 1]
        return ModelResponse(
            input_tokens=list(request.input_ids),
            output_tokens=toks,
            output_logprobs=[-0.1] * len(toks),
            output_versions=[1] * len(toks),
            stop_reason="stop",
            tokenizer=self.tokenizer,
        )


class _FakeVLLMEngine(_FakeSGLangEngine):
    config = SimpleNamespace(
        backend="vllm:d1",
        agent=SimpleNamespace(chat_template_kwargs={}),
    )


def _reset_proxy_globals(
    monkeypatch, *, engine, openai_client, preprocessors=(), capacity: int = 2
):
    monkeypatch.setattr(srv, "_session_cache", {})
    monkeypatch.setattr(srv, "_pending_backend_closes", {})
    monkeypatch.setattr(srv, "_retired_groups", {})
    monkeypatch.setattr(srv, "_api_key_to_session", {})
    monkeypatch.setattr(srv, "_session_to_api_key", {})
    monkeypatch.setattr(srv, "_session_invalid_tool_errors", {})
    monkeypatch.setattr(srv, "_admin_api_key", DEFAULT_ADMIN_API_KEY)
    monkeypatch.setattr(srv, "_engine", engine)
    monkeypatch.setattr(srv, "_openai_client", openai_client)
    monkeypatch.setattr(srv, "_message_preprocessors", list(preprocessors))
    monkeypatch.setattr(srv, "_capacity", capacity)
    monkeypatch.setattr(srv, "_deterministic_sampling", False)


# ---------------------------------------------------------------------------
# Translation & preprocessor unit tests
# ---------------------------------------------------------------------------


def test_translate_anthropic_request_preserves_inline_base64_and_drops_pdf_and_url():
    png_b64 = _png_base64()
    png_uri = f"data:image/png;base64,{png_b64}"
    request = {
        "model": "qwen2.5-vl",
        "max_tokens": 64,
        "system": [{"type": "text", "text": "Be concise"}],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": png_b64,
                        },
                    },
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/a.png"},
                    },
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": "JVBERi0xLjQ=",
                        },
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "only url and pdf"},
                    {
                        "type": "image",
                        "source": {"type": "url", "url": "https://example.com/b.png"},
                    },
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": "JVBERi0xLjQ=",
                        },
                    },
                ],
            },
        ],
    }
    original = deepcopy(request)

    translated = translate_anthropic_request(request, preserve_images=True)
    assert request == original  # Input dict is never mutated.
    assert messages_contain_images(translated["messages"]) is True

    # System prompt always flattens to str.
    assert translated["messages"][0] == {"role": "system", "content": "Be concise"}
    # Inline base64 PNG survives while URL image and PDF document are dropped.
    assert translated["messages"][1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": png_uri}},
        ],
    }
    # Message with only dropped URL/PDF flattens back to a plain string.
    assert translated["messages"][2] == {
        "role": "user",
        "content": "only url and pdf",
    }

    dropped = translate_anthropic_request(request, preserve_images=False)
    assert messages_contain_images(dropped["messages"]) is False
    assert dropped["messages"][1] == {"role": "user", "content": "describe"}


def test_translate_anthropic_request_strips_cache_control_from_kept_multimodal_chunks():
    png_b64 = _png_base64()
    png_uri = f"data:image/png;base64,{png_b64}"
    turn1 = translate_anthropic_request(
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hello",
                            "cache_control": {"type": "ephemeral"},
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": png_b64,
                            },
                            "cache_control": {"type": "ephemeral"},
                        },
                    ],
                }
            ],
        },
        preserve_images=True,
    )
    turn2 = translate_anthropic_request(
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": png_b64,
                            },
                        },
                    ],
                }
            ],
        },
        preserve_images=True,
    )
    expected = {
        "role": "user",
        "content": [
            {"type": "text", "text": "hello"},
            {"type": "image_url", "image_url": {"url": png_uri}},
        ],
    }
    assert turn1["messages"][0] == expected
    assert turn2["messages"][0] == expected


def test_translate_anthropic_request_handles_tool_result_single_image_list_and_bare_uri(
    monkeypatch,
):
    png_b64 = _png_base64()
    png_uri = f"data:image/png;base64,{png_b64}"
    req = {
        "model": "qwen2.5-vl",
        "max_tokens": 64,
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "shot", "input": {}},
                    {"type": "tool_use", "id": "t2", "name": "echo", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": png_b64,
                                },
                            }
                        ],
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "t2",
                        "content": png_uri,  # Plain-text tool output, NOT an image block.
                    },
                ],
            },
        ],
    }

    # Native LiteLLM 1.83+ output (list shape).
    translated = translate_anthropic_request(req, preserve_images=True)
    tool1 = next(m for m in translated["messages"] if m.get("tool_call_id") == "t1")
    tool2 = next(m for m in translated["messages"] if m.get("tool_call_id") == "t2")
    assert tool1["content"] == [{"type": "image_url", "image_url": {"url": png_uri}}]
    assert tool2["content"] == png_uri

    # Simulate older LiteLLM output where single-image tool_result is a bare data URI string.
    def fake_translate(_req):
        return {
            "model": "qwen2.5-vl",
            "messages": [
                {
                    "role": "tool",
                    "tool_call_id": "t1",
                    "content": png_uri,
                },
                {
                    "role": "tool",
                    "tool_call_id": "t2",
                    "content": png_uri,
                },
            ],
        }

    monkeypatch.setattr(
        anthropic_mod._adapter, "translate_completion_input_params", fake_translate
    )
    kept = translate_anthropic_request(req, preserve_images=True)
    assert kept["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": png_uri}}
    ]
    assert kept["messages"][1]["content"] == png_uri

    dropped = translate_anthropic_request(req, preserve_images=False)
    assert dropped["messages"][0]["content"] == ""
    assert dropped["messages"][1]["content"] == png_uri


def test_swe_preprocessors_rewrite_multimodal_list_content():
    png_uri = _png_data_uri()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "hello\n# currentDate\nToday's date is 2026-12-10.\n"
                        "<system-reminder>turn 1</system-reminder>"
                    ),
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "image_url",
                    "image_url": {"url": png_uri},
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": "<system-reminder>standalone</system-reminder>",
                },
            ],
        }
    ]
    for pp in (
        NormalizeSystemReminder(),
        StripAllSystemReminders(),
        StripAnthropicCacheFields(),
    ):
        messages = pp(messages)

    assert messages[0]["content"] == [
        {"type": "text", "text": "hello\n"},
        {"type": "image_url", "image_url": {"url": png_uri}},
    ]


@pytest.mark.asyncio
async def test_client_accepts_images_checks_processor_and_backend():
    tokenizer = _make_tokenizer()
    processor = _FakeVLMProcessor(tokenizer)
    sglang_engine = _FakeSGLangEngine(tokenizer)
    vllm_engine = _FakeVLLMEngine(tokenizer)

    vlm_sglang = ArealOpenAI(
        engine=sglang_engine,
        tokenizer=tokenizer,
        processor=processor,
        require_multimodal_processor=True,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    text_only = ArealOpenAI(
        engine=sglang_engine,
        tokenizer=tokenizer,
        processor=None,
        require_multimodal_processor=True,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    vlm_vllm = ArealOpenAI(
        engine=vllm_engine,
        tokenizer=tokenizer,
        processor=processor,
        require_multimodal_processor=True,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    try:
        assert client_accepts_images(vlm_sglang) is True
        assert client_accepts_images(text_only) is False
        assert client_accepts_images(vlm_vllm) is False
        assert client_accepts_images(None) is False
    finally:
        await vlm_sglang.close()
        await text_only.close()
        await vlm_vllm.close()


# ---------------------------------------------------------------------------
# Experimental proxy_rollout_server /v1/messages end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proxy_anthropic_messages_delivers_user_and_tool_images_and_links_parent(
    monkeypatch,
):
    tokenizer = _make_tokenizer()
    processor = _FakeVLMProcessor(tokenizer)
    engine = _FakeSGLangEngine(tokenizer)
    openai_client = ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        processor=processor,
        require_multimodal_processor=True,
        chat_template_type="concat",
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    _reset_proxy_globals(
        monkeypatch,
        engine=engine,
        openai_client=openai_client,
        preprocessors=[StripAllSystemReminders(), StripAnthropicCacheFields()],
    )
    png_b64 = _png_base64()
    headers_admin = {"Authorization": f"Bearer {DEFAULT_ADMIN_API_KEY}"}
    try:
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            start = await c.post(
                "/rl/start_session",
                headers=headers_admin,
                json={"task_id": "mm-anthropic"},
            )
            api_key = start.json()["api_key"]
            sid = start.json()["session_id"]
            headers = {"x-api-key": api_key}

            # Turn 1: user image + volatile cache_control + system-reminder.
            r1 = await c.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "describe<system-reminder>t1</system-reminder>",
                                    "cache_control": {"type": "ephemeral"},
                                },
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": png_b64,
                                    },
                                    "cache_control": {"type": "ephemeral"},
                                },
                            ],
                        }
                    ],
                },
            )
            assert r1.status_code == 200
            assert len(processor.calls) == 1
            assert len(processor.calls[0]["images"]) == 1
            assert isinstance(processor.calls[0]["images"][0], Image.Image)

            # Turn 2: history repeats turn 1 with a different system-reminder and
            # dropped cache_control, plus a new tool_result screenshot.
            r2 = await c.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "describe<system-reminder>t2</system-reminder>",
                                },
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": png_b64,
                                    },
                                },
                            ],
                        },
                        {"role": "assistant", "content": "reply"},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "next"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": png_b64,
                                    },
                                },
                            ],
                        },
                    ],
                },
            )
            assert r2.status_code == 200
            assert len(processor.calls) == 2
            assert len(processor.calls[1]["images"]) == 2

            session = srv._session_cache[sid]
            interactions = list(session.completions.values())
            assert len(interactions) == 2
            assert interactions[1].parent is interactions[0]
            assert "pixel_values" in (interactions[0].multi_modal_input or {})
            assert "pixel_values" in (interactions[1].multi_modal_input or {})
            assert session.system_error is False
            await c.post("/rl/end_session", headers=headers, json={})
    finally:
        await openai_client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_case", ["text_only", "vllm"])
async def test_proxy_anthropic_messages_drops_images_for_unsupported_clients(
    monkeypatch, backend_case
):
    tokenizer = _make_tokenizer()
    if backend_case == "text_only":
        engine = _FakeSGLangEngine(tokenizer)
        processor = None
    else:
        engine = _FakeVLLMEngine(tokenizer)
        processor = _FakeVLMProcessor(tokenizer)

    openai_client = ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        processor=processor,
        require_multimodal_processor=True,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    _reset_proxy_globals(monkeypatch, engine=engine, openai_client=openai_client)
    headers_admin = {"Authorization": f"Bearer {DEFAULT_ADMIN_API_KEY}"}
    try:
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            start = await c.post(
                "/rl/start_session",
                headers=headers_admin,
                json={"task_id": f"unsupported-{backend_case}"},
            )
            headers = {"x-api-key": start.json()["api_key"]}
            sid = start.json()["session_id"]

            resp = await c.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "qwen2.5-vl",
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "hello"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": _png_base64(),
                                    },
                                },
                            ],
                        }
                    ],
                },
            )
            assert resp.status_code == 200
            session = srv._session_cache[sid]
            assert session.system_error is False
            assert len(session.completions) == 1
            stored = next(iter(session.completions.values()))
            assert stored.messages == [{"role": "user", "content": "hello"}]
            assert engine.requests[0].image_data is None
            await c.post("/rl/end_session", headers=headers, json={})
    finally:
        await openai_client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "failure_case",
    [
        "bad_base64",
        "svg_image",
        "line_wrapped_base64",
        "processor_value_error",
        "processor_type_error",
    ],
)
async def test_proxy_anthropic_messages_falls_back_without_images_and_cleans_cache(
    monkeypatch, stream, failure_case
):
    tokenizer = _make_tokenizer()
    proc_error = None
    media_type = "image/png"
    b64_data = _png_base64()
    if failure_case == "bad_base64":
        b64_data = "not-valid-base64!!!"
    elif failure_case == "svg_image":
        media_type = "image/svg+xml"
        b64_data = base64.b64encode(b"<svg></svg>").decode("ascii")
    elif failure_case == "line_wrapped_base64":
        b64_data = b64_data[:16] + "\n" + b64_data[16:]
    elif failure_case == "processor_value_error":
        proc_error = ValueError("aspect ratio too wide / placeholder mismatch")
    elif failure_case == "processor_type_error":
        proc_error = TypeError("unexpected processor argument")

    processor = _FakeVLMProcessor(tokenizer, error=proc_error)
    engine = _FakeSGLangEngine(tokenizer)
    openai_client = ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        processor=processor,
        require_multimodal_processor=True,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    _reset_proxy_globals(monkeypatch, engine=engine, openai_client=openai_client)
    headers_admin = {"Authorization": f"Bearer {DEFAULT_ADMIN_API_KEY}"}
    try:
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            start = await c.post(
                "/rl/start_session",
                headers=headers_admin,
                json={"task_id": f"fallback-{failure_case}-{stream}"},
            )
            headers = {"x-api-key": start.json()["api_key"]}
            sid = start.json()["session_id"]

            resp = await c.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "qwen2.5-vl",
                    "max_tokens": 16,
                    "stream": stream,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "hello"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type,
                                        "data": b64_data,
                                    },
                                },
                            ],
                        }
                    ],
                },
            )
            assert resp.status_code == 200
            session = srv._session_cache[sid]
            assert session.system_error is False
            assert session.context_overflow is False
            # Failed multimodal attempt must leave zero dangling entries in cache.
            assert len(session.completions) == 1
            stored = next(iter(session.completions.values()))
            assert stored.messages == [{"role": "user", "content": "hello"}]
            assert stored.model_response is not None
            assert len(engine.requests) == 1
            assert engine.requests[0].image_data is None
            await c.post("/rl/end_session", headers=headers, json={})
    finally:
        await openai_client.close()


@pytest.mark.asyncio
async def test_proxy_anthropic_messages_context_overflow_still_returns_400(monkeypatch):
    tokenizer = _make_tokenizer()
    # Add enough image tokens to push prompt past engine_max_tokens=8.
    processor = _FakeVLMProcessor(tokenizer, image_token_count=10)
    engine = _FakeSGLangEngine(tokenizer)
    openai_client = ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        processor=processor,
        engine_max_tokens=8,
        require_multimodal_processor=True,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    _reset_proxy_globals(monkeypatch, engine=engine, openai_client=openai_client)
    headers_admin = {"Authorization": f"Bearer {DEFAULT_ADMIN_API_KEY}"}
    try:
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            start = await c.post(
                "/rl/start_session",
                headers=headers_admin,
                json={"task_id": "mm-overflow"},
            )
            headers = {"x-api-key": start.json()["api_key"]}
            sid = start.json()["session_id"]

            resp = await c.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "qwen2.5-vl",
                    "max_tokens": 4,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "hello"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": _png_base64(),
                                    },
                                },
                            ],
                        }
                    ],
                },
            )
            assert resp.status_code == 400
            assert resp.json()["detail"]["type"] == "context_length_exceeded"
            session = srv._session_cache[sid]
            assert session.context_overflow is True
            assert session.system_error is False
            assert len(session.completions) == 0
            await c.post("/rl/end_session", headers=headers, json={})
    finally:
        await openai_client.close()


# ---------------------------------------------------------------------------
# v2 data_proxy /v1/messages end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v2_data_proxy_anthropic_messages_preserves_images_and_falls_back():
    tokenizer = _make_tokenizer()
    processor = _FakeVLMProcessor(tokenizer)
    engine = _FakeSGLangEngine(tokenizer)
    areal_client = ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        processor=processor,
        require_multimodal_processor=True,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    cfg = DataProxyConfig(
        admin_api_key="test-admin",
        message_preprocessors=(
            "examples.swe.preprocessors.StripAllSystemReminders",
            "examples.swe.preprocessors.StripAnthropicCacheFields",
        ),
    )
    app = create_app(cfg)
    store = SessionStore()
    store.set_admin_key(cfg.admin_api_key)
    store.set_capacity(2)
    app.state.session_store = store
    app.state.areal_client = areal_client

    png_b64 = _png_base64()
    admin_headers = {"Authorization": f"Bearer {cfg.admin_api_key}"}
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            start = await c.post(
                "/rl/start_session",
                json={"task_id": "v2-mm"},
                headers=admin_headers,
            )
            session_key = start.json()["sessions"][0]["session_api_key"]
            headers = {"x-api-key": session_key}

            # 1. Valid user image + tool_result screenshot reach the processor.
            r1 = await c.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "t1",
                                    "name": "shot",
                                    "input": {},
                                }
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "t1",
                                    "content": [
                                        {"type": "text", "text": "screenshot"},
                                        {
                                            "type": "image",
                                            "source": {
                                                "type": "base64",
                                                "media_type": "image/png",
                                                "data": png_b64,
                                            },
                                        },
                                    ],
                                }
                            ],
                        },
                    ],
                },
            )
            assert r1.status_code == 200
            assert len(processor.calls) == 1
            assert len(processor.calls[0]["images"]) == 1

            # 2. Invalid SVG image triggers fallback without leaving a stale cache entry.
            r2 = await c.post(
                "/v1/messages",
                headers=headers,
                json={
                    "model": "qwen2.5-vl",
                    "max_tokens": 16,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "hello"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/svg+xml",
                                        "data": base64.b64encode(b"<svg></svg>").decode(
                                            "ascii"
                                        ),
                                    },
                                },
                            ],
                        }
                    ],
                },
            )
            assert r2.status_code == 200
            session = store.get_session_by_api_key(session_key)
            assert session is not None
            assert len(session.active_completions) == 2
            interactions = list(session.active_completions.values())
            assert "pixel_values" in (interactions[0].multi_modal_input or {})
            assert interactions[1].messages == [{"role": "user", "content": "hello"}]
            assert interactions[1].model_response is not None
    finally:
        await areal_client.close()
