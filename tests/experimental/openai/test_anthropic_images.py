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

from examples.swe.prefix_matchers import swe_prefix_matcher
from examples.swe.preprocessors import (
    NormalizeSystemReminder,
    StripAllSystemReminders,
    StripAnthropicCacheFields,
)

from areal.api import ModelResponse
from areal.experimental.openai import anthropic as anthropic_mod
from areal.experimental.openai.anthropic import translate_anthropic_request
from areal.experimental.openai.client import ArealOpenAI
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.proxy.server import DEFAULT_ADMIN_API_KEY
from areal.v2.inference_service.data_proxy.app import create_app
from areal.v2.inference_service.data_proxy.config import DataProxyConfig
from areal.v2.inference_service.data_proxy.session import SessionStore

_VOCAB = (
    "[UNK] [EOS] system user assistant tool hello describe screenshot reply next <image>"
).split()
_ADMIN = {"Authorization": f"Bearer {DEFAULT_ADMIN_API_KEY}"}


def _png_base64(color: tuple[int, int, int] = (255, 0, 0)) -> str:
    buf = BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


_PNG_B64 = _png_base64((255, 0, 0))
_PNG_B64_GREEN = _png_base64((0, 255, 0))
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
        image_tok_id = self.tokenizer.convert_tokens_to_ids("<image>")
        expanded_ids: list[int] = []
        mm_types: list[int] = []
        placeholder_count = 0
        for tok_id in base:
            if tok_id == image_tok_id:
                placeholder_count += 1
                expanded_ids.extend([image_tok_id] * self.image_token_count)
                mm_types.extend([1] * self.image_token_count)
            else:
                expanded_ids.append(tok_id)
                mm_types.append(0)
        assert placeholder_count == len(imgs)
        return {
            "input_ids": torch.tensor([expanded_ids], dtype=torch.long),
            "mm_token_type_ids": torch.tensor([mm_types], dtype=torch.long),
            "pixel_values": torch.ones((max(1, len(imgs)), 3, 4, 4)),
        }


def _visual_runs(mm_token_type_ids: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for idx, val in enumerate(mm_token_type_ids):
        if val == 1 and start is None:
            start = idx
        elif val != 1 and start is not None:
            runs.append((start, idx - start))
            start = None
    if start is not None:
        runs.append((start, len(mm_token_type_ids) - start))
    return runs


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
    prefix_matcher=None,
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
        ("_prefix_matcher", prefix_matcher),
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
# Translation and SWE preprocessor unit tests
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

    translated = translate_anthropic_request(request)
    assert request == original  # Input dict is never mutated.
    assert translated["messages"] == [
        {"role": "system", "content": "Be concise"},
        _user(_text("describe"), _IMG_URL_PART),
        {"role": "user", "content": "only url and pdf"},
    ]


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
    assert translate_anthropic_request(with_cc)["messages"][0] == expected
    assert translate_anthropic_request(without_cc)["messages"][0] == expected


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
                    {"type": "tool_use", "id": "t3", "name": "doc", "input": {}},
                ],
            },
            _user(
                {"type": "tool_result", "tool_use_id": "t1", "content": [_img()]},
                # Plain-text tool output, NOT an image block.
                {"type": "tool_result", "tool_use_id": "t2", "content": _PNG_URI},
                {"type": "tool_result", "tool_use_id": "t3", "content": [_pdf()]},
            ),
        ],
        max_tokens=64,
    )

    # Native LiteLLM 1.83+ list shape.
    translated = translate_anthropic_request(req)
    by_id = {
        m["tool_call_id"]: m["content"]
        for m in translated["messages"]
        if "tool_call_id" in m
    }
    assert by_id["t1"] == [_IMG_URL_PART]
    assert by_id["t2"] == _PNG_URI
    assert by_id.get("t3", "") == ""
    assert set(by_id) <= {"t1", "t2", "t3"}

    # Older LiteLLM output where single-image/document tool_result is a bare data URI string.
    monkeypatch.setattr(
        anthropic_mod._adapter,
        "translate_completion_input_params",
        lambda _r: {
            "model": "qwen2.5-vl",
            "messages": [
                {"role": "tool", "tool_call_id": "t1", "content": _PNG_URI},
                {"role": "tool", "tool_call_id": "t2", "content": _PNG_URI},
                {
                    "role": "tool",
                    "tool_call_id": "t3",
                    "content": "data:application/pdf;base64,JVBERi0xLjQ=",
                },
            ],
        },
    )
    kept = translate_anthropic_request(req)
    assert [m["content"] for m in kept["messages"]] == [[_IMG_URL_PART], _PNG_URI, ""]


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


# ---------------------------------------------------------------------------
# Experimental proxy_rollout_server /v1/messages end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_proxy_anthropic_messages_delivers_user_images_and_links_parent(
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

        r2 = await post(
            [
                _user(_text("describe<system-reminder>t2</system-reminder>"), _img()),
                {"role": "assistant", "content": "reply"},
                _user(_text("next"), _img(_PNG_B64_GREEN)),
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
async def test_proxy_anthropic_swe_prefix_matcher_concat_multiturn_and_invalid_image(
    monkeypatch,
):
    tok = _make_tokenizer()
    proc, engine = _FakeVLMProcessor(tok), _FakeEngine(tok)
    cc = {"type": "ephemeral"}
    turn1_msgs = [
        _user(_text("describe<system-reminder>t1</system-reminder>", cache_control=cc)),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}],
        },
        _user(
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [
                    _text("screenshot", cache_control=cc),
                    _img(cache_control=cc),
                ],
            }
        ),
    ]
    turn2_msgs = [
        _user(_text("describe<system-reminder>t2</system-reminder>")),
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "shot", "input": {}}],
        },
        _user(
            {
                "type": "tool_result",
                "tool_use_id": "t1",
                "content": [_text("screenshot"), _img()],
            }
        ),
        {"role": "assistant", "content": "reply"},
        {
            "role": "user",
            "content": [_text("next"), _img(_PNG_B64_GREEN)],
        },
    ]
    turn3_invalid_msgs = [
        *turn2_msgs,
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t2", "name": "shot", "input": {}}],
        },
        _user(
            {
                "type": "tool_result",
                "tool_use_id": "t2",
                "content": [_text("bad"), _img(_SVG_B64, "image/svg+xml")],
            }
        ),
    ]

    async with _proxy_session(
        monkeypatch,
        engine=engine,
        tok=tok,
        processor=proc,
        preprocessors=[
            NormalizeSystemReminder(),
            StripAllSystemReminders(),
            StripAnthropicCacheFields(),
        ],
        prefix_matcher=swe_prefix_matcher,
        template="concat",
        task_id="mm-swe-concat",
    ) as (post, sid):
        r1 = await post(turn1_msgs, model="claude-sonnet-4-5")
        assert r1.status_code == 200 and len(proc.calls[-1]["images"]) == 1

        r2 = await post(turn2_msgs, model="claude-sonnet-4-5")
        assert r2.status_code == 200 and len(proc.calls[-1]["images"]) == 2

        session = srv._session_cache[sid]
        its_before = list(session.completions.values())
        assert len(its_before) == 2 and its_before[1].parent is its_before[0]
        assert its_before[0].multi_modal_input["pixel_values"].shape[0] == 1
        assert its_before[1].multi_modal_input["pixel_values"].shape[0] == 2
        image_tok_id = tok.convert_tokens_to_ids("<image>")
        turn1_runs = _visual_runs(its_before[0].mm_token_type_ids)
        turn2_runs = _visual_runs(its_before[1].mm_token_type_ids)
        assert len(turn1_runs) == 1 and turn1_runs[0][1] == 2
        assert sum(its_before[1].mm_token_type_ids) == 4
        assert len(turn2_runs) == 2
        assert [length for _, length in turn2_runs] == [2, 2]
        assert turn2_runs[0] == turn1_runs[0]
        assert turn2_runs[1][0] >= len(its_before[0].prompt_token_ids)
        for start, length in turn2_runs:
            assert (
                its_before[1].prompt_token_ids[start : start + length]
                == [image_tok_id] * length
            )
        assert len(engine.requests) == 2
        assert len(engine.requests[1].image_data) == 2

        # Turn 3 introduces an invalid image after a valid multimodal parent:
        # must fail via ArealOpenAI's standard error path (no silent image-drop
        # fallback that could inherit multimodal parent tokens without images)
        # and leave no incomplete/misaligned child entry in the session cache.
        r3 = await post(turn3_invalid_msgs, model="claude-sonnet-4-5")
        assert r3.status_code == 500
        assert session.system_error is True
        assert len(engine.requests) == 2
        its_after = list(session.completions.values())
        assert len(its_after) == 2
        assert its_after == its_before
        assert all("pixel_values" in (it.multi_modal_input or {}) for it in its_after)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure_case",
    ["text_only", "vllm", "bad_base64", "svg_image", "processor_value_error"],
)
async def test_proxy_anthropic_messages_propagates_multimodal_errors_consistently(
    monkeypatch, failure_case
):
    tok = _make_tokenizer()
    engine = _FakeEngine(
        tok, backend="vllm:d1" if failure_case == "vllm" else "sglang:d1"
    )
    if failure_case == "text_only":
        proc = None
        msg = _user(_text("hello"), _img())
    elif failure_case == "vllm":
        proc = _FakeVLMProcessor(tok)
        msg = _user(_text("hello"), _img())
    elif failure_case == "bad_base64":
        proc = _FakeVLMProcessor(tok)
        msg = _user(_text("hello"), _img("not-valid-base64!!!", "image/png"))
    elif failure_case == "svg_image":
        proc = _FakeVLMProcessor(tok)
        msg = _user(_text("hello"), _img(_SVG_B64, "image/svg+xml"))
    else:
        proc = _FakeVLMProcessor(tok, error=ValueError("placeholder mismatch"))
        msg = _user(_text("hello"), _img())

    async with _proxy_session(
        monkeypatch,
        engine=engine,
        tok=tok,
        processor=proc,
        task_id=f"err-{failure_case}",
    ) as (post, sid):
        resp = await post([msg])
        assert resp.status_code == 500
        session = srv._session_cache[sid]
        assert session.system_error is True and session.context_overflow is False
        assert len(engine.requests) == 0
        assert len(session.completions) == 0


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
async def test_v2_data_proxy_anthropic_messages_preserves_images_and_cleans_cache():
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

            # 2. Invalid SVG fails cleanly via ArealOpenAI without silent fallback or stale cache entry.
            r2 = await http.post(
                "/v1/messages",
                headers=headers,
                json=_req([_user(_text("hello"), _img(_SVG_B64, "image/svg+xml"))]),
            )
            assert r2.status_code == 500
            session = store.get_session_by_api_key(session_key)
            assert session is not None and len(session.active_completions) == 1
            only_it = next(iter(session.active_completions.values()))
            assert "pixel_values" in (only_it.multi_modal_input or {})
            assert len(engine.requests) == 1
    finally:
        await areal_client.close()


@pytest.mark.asyncio
async def test_swe_preprocessors_normalize_reminder_spanning_adjacent_text_blocks(
    monkeypatch,
):
    # Opening tag, date line, and closing tag split across adjacent text blocks before an image.
    turn1_parts = [
        _text("<system-reminder>"),
        _text("# currentDate"),
        _text("Today's date is 2026-12-10."),
        _text("</system-reminder>"),
        _img(),
    ]
    turn2_same_with_new_date = [
        _text("<system-reminder>"),
        _text("# currentDate"),
        _text("Today's date is 2026-12-11."),
        _text("</system-reminder>"),
        _img(),
    ]

    # StripAllSystemReminders removes the whole cross-block reminder while keeping the image.
    stripped = StripAllSystemReminders()(
        [
            _user(
                _text("<system-reminder>"),
                _text("# currentDate"),
                _text("Today's date is 2026-12-10."),
                _text("</system-reminder>"),
                _IMG_URL_PART,
            )
        ]
    )
    assert stripped[0]["content"] == [_IMG_URL_PART]

    # Two-turn /v1/messages concat run with NormalizeSystemReminder: only the date changes.
    tok = _make_tokenizer()
    proc, engine = _FakeVLMProcessor(tok), _FakeEngine(tok)
    async with _proxy_session(
        monkeypatch,
        engine=engine,
        tok=tok,
        processor=proc,
        preprocessors=[NormalizeSystemReminder()],
        template="concat",
        task_id="mm-split-date",
    ) as (post, sid):
        r1 = await post([_user(*turn1_parts)], model="claude-sonnet-4-5")
        assert r1.status_code == 200

        r2 = await post(
            [
                _user(*turn2_same_with_new_date),
                {"role": "assistant", "content": "reply"},
                _user(_text("next"), _img(_PNG_B64_GREEN)),
            ],
            model="claude-sonnet-4-5",
        )
        assert r2.status_code == 200

        session = srv._session_cache[sid]
        its = list(session.completions.values())
        assert len(its) == 2 and its[1].parent is its[0]
        turn2_runs = _visual_runs(its[1].mm_token_type_ids)
        assert sum(its[1].mm_token_type_ids) == 4
        assert [length for _, length in turn2_runs] == [2, 2]
