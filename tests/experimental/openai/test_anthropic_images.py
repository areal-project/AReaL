# SPDX-License-Identifier: Apache-2.0

import base64
from contextlib import asynccontextmanager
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
from areal.experimental.openai.client import ArealOpenAI, client_accepts_images
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.proxy.server import DEFAULT_ADMIN_API_KEY
from areal.v2.inference_service.data_proxy.app import create_app
from areal.v2.inference_service.data_proxy.config import DataProxyConfig
from areal.v2.inference_service.data_proxy.session import SessionStore

_VOCAB = (
    "[UNK] [EOS] system user assistant tool hello describe screenshot reply next <image>"
).split()
_ADMIN = {"Authorization": f"Bearer {DEFAULT_ADMIN_API_KEY}"}


def _png_base64() -> str:
    buf = BytesIO()
    Image.new("RGB", (4, 4), (255, 0, 0)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


_PNG_B64 = _png_base64()
_PNG_URI = f"data:image/png;base64,{_PNG_B64}"
_SVG_B64 = base64.b64encode(b"<svg></svg>").decode("ascii")
_IMG_URL_PART = {"type": "image_url", "image_url": {"url": _PNG_URI}}


def _text(s: str, **extra) -> dict:
    return {"type": "text", "text": s, **extra}


def _img(data: str = _PNG_B64, media_type: str = "image/png", **extra) -> dict:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": data},
        **extra,
    }


def _url_img(url: str) -> dict:
    return {"type": "image", "source": {"type": "url", "url": url}}


def _pdf() -> dict:
    return {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": "JVBERi0xLjQ=",
        },
    }


def _user(*parts: dict) -> dict:
    return {"role": "user", "content": list(parts)}


def _req(
    messages: list[dict], *, model: str = "qwen2.5-vl", max_tokens: int = 16, **extra
) -> dict:
    return {"model": model, "max_tokens": max_tokens, "messages": messages, **extra}


def _make_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(
        WordLevel({w: i for i, w in enumerate(_VOCAB)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tok.chat_template = (
        "{% for m in messages %}{{ m.role }} "
        "{% if m.content is string %}{{ m.content }}"
        "{% elif m.content is iterable %}"
        "{% for p in m.content %}"
        "{% if p.type == 'text' %}{{ p.text }} "
        "{% elif p.type == 'image' %}<image> {% endif %}"
        "{% endfor %}{% endif %}[EOS] {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tok


class _FakeVLMProcessor:
    def __init__(
        self,
        tok: PreTrainedTokenizerFast,
        *,
        image_token_count: int = 2,
        error: Exception | None = None,
    ):
        self.tokenizer = tok
        self.image_processor = object()
        self.image_token_count = image_token_count
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, *, text, images=None, padding=False, return_tensors="pt", **kw):
        del padding, return_tensors, kw
        imgs = list(images or [])
        self.calls.append({"text": list(text), "images": imgs})
        if self.error is not None:
            raise self.error
        base = self.tokenizer.encode(text[0], add_special_tokens=False)
        img_toks = [11] * (self.image_token_count * len(imgs))
        return {
            "input_ids": torch.tensor([base + img_toks], dtype=torch.long),
            "mm_token_type_ids": torch.tensor(
                [[0] * len(base) + [1] * len(img_toks)], dtype=torch.long
            ),
            "pixel_values": torch.ones((max(1, len(imgs)), 3, 4, 4)),
        }


class _FakeEngine:
    def __init__(self, tok: PreTrainedTokenizerFast, *, backend: str = "sglang:d1"):
        self.tok = tok
        self.config = SimpleNamespace(
            backend=backend, agent=SimpleNamespace(chat_template_kwargs={})
        )
        self.requests: list = []

    async def agenerate(self, request):
        self.requests.append(request)
        toks = [self.tok.convert_tokens_to_ids("reply"), 1]
        return ModelResponse(
            input_tokens=list(request.input_ids),
            output_tokens=toks,
            output_logprobs=[-0.1] * len(toks),
            output_versions=[1] * len(toks),
            stop_reason="stop",
            tokenizer=self.tok,
        )


def _make_client(
    engine: _FakeEngine,
    tok: PreTrainedTokenizerFast,
    *,
    processor=None,
    template: str = "hf",
    max_tokens: int | None = None,
) -> ArealOpenAI:
    return ArealOpenAI(
        engine=engine,
        tokenizer=tok,
        processor=processor,
        chat_template_type=template,
        engine_max_tokens=max_tokens,
        require_multimodal_processor=True,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )


@asynccontextmanager
async def _proxy_session(
    monkeypatch,
    *,
    engine: _FakeEngine,
    tok: PreTrainedTokenizerFast,
    processor=None,
    preprocessors=(),
    template: str = "hf",
    max_tokens: int | None = None,
    task_id: str = "mm",
):
    client = _make_client(
        engine, tok, processor=processor, template=template, max_tokens=max_tokens
    )
    for attr, val in (
        ("_session_cache", {}),
        ("_pending_backend_closes", {}),
        ("_retired_groups", {}),
        ("_api_key_to_session", {}),
        ("_session_to_api_key", {}),
        ("_session_invalid_tool_errors", {}),
        ("_admin_api_key", DEFAULT_ADMIN_API_KEY),
        ("_engine", engine),
        ("_openai_client", client),
        ("_message_preprocessors", list(preprocessors)),
        ("_capacity", 2),
        ("_deterministic_sampling", False),
    ):
        monkeypatch.setattr(srv, attr, val)
    try:
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:
            start = (
                await http.post(
                    "/rl/start_session", headers=_ADMIN, json={"task_id": task_id}
                )
            ).json()
            headers = {"x-api-key": start["api_key"]}

            async def post(messages, **kw):
                return await http.post(
                    "/v1/messages", headers=headers, json=_req(messages, **kw)
                )

            try:
                yield post, start["session_id"]
            finally:
                await http.post("/rl/end_session", headers=headers, json={})
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Translation, preprocessor, and capability gating unit tests
# ---------------------------------------------------------------------------


def test_translate_anthropic_request_preserves_inline_base64_and_drops_pdf_and_url():
    request = _req(
        [
            _user(
                _text("describe"), _img(), _url_img("https://example.com/a.png"), _pdf()
            ),
            _user(
                _text("only url and pdf"), _url_img("https://example.com/b.png"), _pdf()
            ),
        ],
        max_tokens=64,
        system=[_text("Be concise")],
    )
    original = deepcopy(request)

    translated = translate_anthropic_request(request, preserve_images=True)
    assert request == original  # Input dict is never mutated.
    assert messages_contain_images(translated["messages"]) is True
    assert translated["messages"] == [
        {"role": "system", "content": "Be concise"},
        _user(_text("describe"), _IMG_URL_PART),
        {"role": "user", "content": "only url and pdf"},
    ]

    dropped = translate_anthropic_request(request, preserve_images=False)
    assert messages_contain_images(dropped["messages"]) is False
    assert dropped["messages"][1] == {"role": "user", "content": "describe"}


def test_translate_anthropic_request_strips_cache_control_from_kept_multimodal_chunks():
    cc = {"type": "ephemeral"}
    with_cc = _req(
        [_user(_text("hello", cache_control=cc), _img(cache_control=cc))],
        model="claude-sonnet-4-5",
        max_tokens=64,
    )
    without_cc = _req(
        [_user(_text("hello"), _img())], model="claude-sonnet-4-5", max_tokens=64
    )
    expected = _user(_text("hello"), _IMG_URL_PART)
    assert (
        translate_anthropic_request(with_cc, preserve_images=True)["messages"][0]
        == expected
    )
    assert (
        translate_anthropic_request(without_cc, preserve_images=True)["messages"][0]
        == expected
    )


def test_translate_anthropic_request_handles_tool_result_single_image_list_and_bare_uri(
    monkeypatch,
):
    req = _req(
        [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "shot", "input": {}},
                    {"type": "tool_use", "id": "t2", "name": "echo", "input": {}},
                ],
            },
            _user(
                {"type": "tool_result", "tool_use_id": "t1", "content": [_img()]},
                # Plain-text tool output, NOT an image block.
                {"type": "tool_result", "tool_use_id": "t2", "content": _PNG_URI},
            ),
        ],
        max_tokens=64,
    )

    # Native LiteLLM 1.83+ list shape.
    translated = translate_anthropic_request(req, preserve_images=True)
    by_id = {
        m["tool_call_id"]: m["content"]
        for m in translated["messages"]
        if "tool_call_id" in m
    }
    assert by_id == {"t1": [_IMG_URL_PART], "t2": _PNG_URI}

    # Older LiteLLM output where single-image tool_result is a bare data URI string.
    monkeypatch.setattr(
        anthropic_mod._adapter,
        "translate_completion_input_params",
        lambda _r: {
            "model": "qwen2.5-vl",
            "messages": [
                {"role": "tool", "tool_call_id": "t1", "content": _PNG_URI},
                {"role": "tool", "tool_call_id": "t2", "content": _PNG_URI},
            ],
        },
    )
    kept = translate_anthropic_request(req, preserve_images=True)
    assert [m["content"] for m in kept["messages"]] == [[_IMG_URL_PART], _PNG_URI]

    dropped = translate_anthropic_request(req, preserve_images=False)
    assert [m["content"] for m in dropped["messages"]] == ["", _PNG_URI]


def test_swe_preprocessors_rewrite_multimodal_list_content():
    cc = {"type": "ephemeral"}
    messages = [
        _user(
            _text(
                "hello\n# currentDate\nToday's date is 2026-12-10.\n"
                "<system-reminder>turn 1</system-reminder>",
                cache_control=cc,
            ),
            {**_IMG_URL_PART, "cache_control": cc},
            _text("<system-reminder>standalone</system-reminder>"),
        )
    ]
    for pp in (
        NormalizeSystemReminder(),
        StripAllSystemReminders(),
        StripAnthropicCacheFields(),
    ):
        messages = pp(messages)
    assert messages[0]["content"] == [_text("hello\n"), _IMG_URL_PART]


@pytest.mark.asyncio
async def test_client_accepts_images_checks_processor_and_backend():
    tok = _make_tokenizer()
    proc = _FakeVLMProcessor(tok)
    sglang, vllm = (
        _FakeEngine(tok, backend="sglang:d1"),
        _FakeEngine(tok, backend="vllm:d1"),
    )
    clients = [
        _make_client(sglang, tok, processor=proc),
        _make_client(sglang, tok, processor=None),
        _make_client(vllm, tok, processor=proc),
    ]
    try:
        assert [client_accepts_images(c) for c in (*clients, None)] == [
            True,
            False,
            False,
            False,
        ]
    finally:
        for c in clients:
            await c.close()


# ---------------------------------------------------------------------------
# Experimental proxy_rollout_server /v1/messages end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proxy_anthropic_messages_delivers_user_and_tool_images_and_links_parent(
    monkeypatch,
):
    tok = _make_tokenizer()
    proc, engine = _FakeVLMProcessor(tok), _FakeEngine(tok)
    cc = {"type": "ephemeral"}
    async with _proxy_session(
        monkeypatch,
        engine=engine,
        tok=tok,
        processor=proc,
        preprocessors=[StripAllSystemReminders(), StripAnthropicCacheFields()],
        template="concat",
        task_id="mm-anthropic",
    ) as (post, sid):
        # Turn 1: user image + volatile cache_control + system-reminder.
        r1 = await post(
            [
                _user(
                    _text(
                        "describe<system-reminder>t1</system-reminder>",
                        cache_control=cc,
                    ),
                    _img(cache_control=cc),
                )
            ],
            model="claude-sonnet-4-5",
        )
        assert (
            r1.status_code == 200
            and len(proc.calls) == 1
            and len(proc.calls[0]["images"]) == 1
        )
        assert isinstance(proc.calls[0]["images"][0], Image.Image)

        # Turn 2: history repeats turn 1 with different reminder & dropped cache_control + new image.
        r2 = await post(
            [
                _user(_text("describe<system-reminder>t2</system-reminder>"), _img()),
                {"role": "assistant", "content": "reply"},
                _user(_text("next"), _img()),
            ],
            model="claude-sonnet-4-5",
        )
        assert (
            r2.status_code == 200
            and len(proc.calls) == 2
            and len(proc.calls[1]["images"]) == 2
        )

        session = srv._session_cache[sid]
        its = list(session.completions.values())
        assert len(its) == 2 and its[1].parent is its[0]
        assert all("pixel_values" in (it.multi_modal_input or {}) for it in its)
        assert session.system_error is False


@pytest.mark.asyncio
@pytest.mark.parametrize("backend_case", ["text_only", "vllm"])
async def test_proxy_anthropic_messages_drops_images_for_unsupported_clients(
    monkeypatch, backend_case
):
    tok = _make_tokenizer()
    engine = _FakeEngine(
        tok, backend="sglang:d1" if backend_case == "text_only" else "vllm:d1"
    )
    proc = None if backend_case == "text_only" else _FakeVLMProcessor(tok)
    async with _proxy_session(
        monkeypatch, engine=engine, tok=tok, processor=proc, task_id=backend_case
    ) as (post, sid):
        resp = await post([_user(_text("hello"), _img())])
        assert resp.status_code == 200
        session = srv._session_cache[sid]
        stored = next(iter(session.completions.values()))
        assert session.system_error is False and len(session.completions) == 1
        assert stored.messages == [{"role": "user", "content": "hello"}]
        assert engine.requests[0].image_data is None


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
    tok = _make_tokenizer()
    cases = {
        "bad_base64": ("not-valid-base64!!!", "image/png", None),
        "svg_image": (_SVG_B64, "image/svg+xml", None),
        "line_wrapped_base64": (
            _PNG_B64[:16] + "\n" + _PNG_B64[16:],
            "image/png",
            None,
        ),
        "processor_value_error": (
            _PNG_B64,
            "image/png",
            ValueError("placeholder mismatch"),
        ),
        "processor_type_error": (
            _PNG_B64,
            "image/png",
            TypeError("unexpected processor arg"),
        ),
    }
    b64_data, media_type, proc_err = cases[failure_case]
    engine = _FakeEngine(tok)
    async with _proxy_session(
        monkeypatch,
        engine=engine,
        tok=tok,
        processor=_FakeVLMProcessor(tok, error=proc_err),
        task_id=f"fb-{failure_case}-{stream}",
    ) as (post, sid):
        resp = await post(
            [_user(_text("hello"), _img(b64_data, media_type))], stream=stream
        )
        assert resp.status_code == 200
        session = srv._session_cache[sid]
        assert session.system_error is False and session.context_overflow is False
        # Failed multimodal attempt must leave zero dangling entries in cache.
        assert len(session.completions) == 1
        stored = next(iter(session.completions.values()))
        assert stored.messages == [{"role": "user", "content": "hello"}]
        assert stored.model_response is not None
        assert len(engine.requests) == 1 and engine.requests[0].image_data is None


@pytest.mark.asyncio
async def test_proxy_anthropic_messages_context_overflow_still_returns_400(monkeypatch):
    tok = _make_tokenizer()
    engine = _FakeEngine(tok)
    # 10 image tokens push prompt past engine_max_tokens=8.
    async with _proxy_session(
        monkeypatch,
        engine=engine,
        tok=tok,
        processor=_FakeVLMProcessor(tok, image_token_count=10),
        max_tokens=8,
        task_id="mm-overflow",
    ) as (post, sid):
        resp = await post([_user(_text("hello"), _img())], max_tokens=4)
        assert resp.status_code == 400
        assert resp.json()["detail"]["type"] == "context_length_exceeded"
        session = srv._session_cache[sid]
        assert session.context_overflow is True and session.system_error is False
        assert len(session.completions) == 0


# ---------------------------------------------------------------------------
# v2 data_proxy /v1/messages end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_v2_data_proxy_anthropic_messages_preserves_images_and_falls_back():
    tok = _make_tokenizer()
    proc, engine = _FakeVLMProcessor(tok), _FakeEngine(tok)
    areal_client = _make_client(engine, tok, processor=proc)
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

    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:
            start = (
                await http.post(
                    "/rl/start_session",
                    json={"task_id": "v2-mm"},
                    headers={"Authorization": f"Bearer {cfg.admin_api_key}"},
                )
            ).json()
            session_key = start["sessions"][0]["session_api_key"]
            headers = {"x-api-key": session_key}

            # 1. Valid tool_result screenshot reaches the processor.
            r1 = await http.post(
                "/v1/messages",
                headers=headers,
                json=_req(
                    [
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
                        _user(
                            {
                                "type": "tool_result",
                                "tool_use_id": "t1",
                                "content": [_text("screenshot"), _img()],
                            }
                        ),
                    ],
                    model="claude-sonnet-4-5",
                ),
            )
            assert (
                r1.status_code == 200
                and len(proc.calls) == 1
                and len(proc.calls[0]["images"]) == 1
            )

            # 2. Invalid SVG triggers fallback without leaving a stale cache entry.
            r2 = await http.post(
                "/v1/messages",
                headers=headers,
                json=_req([_user(_text("hello"), _img(_SVG_B64, "image/svg+xml"))]),
            )
            assert r2.status_code == 200
            session = store.get_session_by_api_key(session_key)
            assert session is not None and len(session.active_completions) == 2
            its = list(session.active_completions.values())
            assert "pixel_values" in (its[0].multi_modal_input or {})
            assert its[1].messages == [{"role": "user", "content": "hello"}]
            assert its[1].model_response is not None
    finally:
        await areal_client.close()
