# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
from contextlib import asynccontextmanager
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
)
from areal.experimental.openai.proxy import proxy_rollout_server as srv
from areal.experimental.openai.proxy.server import DEFAULT_ADMIN_API_KEY
from areal.infra.utils.http import context_length_error_message

_VOCAB = (
    "[UNK] [EOS] system user assistant tool first next third "
    "reply1 reply2 reply3 inst_a inst_b sys_in result long call"
).split()
_VLLM_CTX_MSG = (
    "This model's maximum context length is 4096 tokens. "
    "However, you requested 5000 tokens."
)
_VLLM_ERR = {
    "object": "error",
    "message": _VLLM_CTX_MSG,
    "type": "BadRequestError",
    "code": 400,
}
_ADMIN = {"Authorization": f"Bearer {DEFAULT_ADMIN_API_KEY}"}


def _make_tokenizer() -> PreTrainedTokenizerFast:
    backend = Tokenizer(
        WordLevel({w: i for i, w in enumerate(_VOCAB)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tok.chat_template = (
        "{% for m in messages %}"
        "{{ m.role if m.role is defined else m.type }} "
        "{{ m.content if m.content is defined else m.name }} [EOS] "
        "{% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tok


class _FakeEngine:
    config = SimpleNamespace(agent=SimpleNamespace(chat_template_kwargs={}))

    def __init__(self, tok: PreTrainedTokenizerFast, *, outputs=None, on_call=None):
        self.tok = tok
        self.outputs = list(outputs) if outputs is not None else None
        self.on_call = on_call
        self.requests: list = []

    async def agenerate(self, request):
        idx = len(self.requests)
        self.requests.append(request)
        if self.on_call is not None:
            await self.on_call(idx, request)
        toks = (
            self.outputs[idx]
            if self.outputs is not None
            else [self.tok.convert_tokens_to_ids("reply1"), 1]
        )
        return ModelResponse(
            input_tokens=list(request.input_ids),
            output_tokens=list(toks),
            output_logprobs=[-0.25 * (idx + 1)] * len(toks),
            output_versions=[idx + 1] * len(toks),
            stop_reason="stop",
            tokenizer=self.tok,
        )


@asynccontextmanager
async def _open_client(
    engine: _FakeEngine,
    tok: PreTrainedTokenizerFast,
    *,
    template: str = "hf",
    max_tokens: int | None = None,
):
    client = ArealOpenAI(
        engine=engine,
        tokenizer=tok,
        chat_template_type=template,
        engine_max_tokens=max_tokens,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    try:
        yield client
    finally:
        await client.close()


async def _create(client: ArealOpenAI, **kw):
    kw.setdefault("max_output_tokens", 8)
    return await client.responses.create(**kw)


@asynccontextmanager
async def _open_proxy(
    monkeypatch,
    engine: _FakeEngine,
    tok: PreTrainedTokenizerFast,
    *,
    template: str = "hf",
    capacity: int = 2,
):
    async with _open_client(engine, tok, template=template) as client:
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
            ("_capacity", capacity),
        ):
            monkeypatch.setattr(srv, attr, val)
        transport = httpx.ASGITransport(app=srv.app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as http:

            async def start(task_id: str):
                data = (
                    await http.post(
                        "/rl/start_session", headers=_ADMIN, json={"task_id": task_id}
                    )
                ).json()
                return data["session_id"], {
                    "Authorization": f"Bearer {data['api_key']}"
                }

            async def post(headers, **body):
                body.setdefault("model", "areal")
                body.setdefault("max_output_tokens", 8)
                return await http.post("/responses", headers=headers, json=body)

            yield SimpleNamespace(http=http, start=start, post=post)


def _http_error(body: dict | str, status: int = 400) -> RuntimeError:
    raw = body if isinstance(body, str) else json.dumps(body)
    err = RuntimeError("Backend generation failed")
    err.__cause__ = aiohttp.ClientResponseError(
        request_info=SimpleNamespace(real_url="http://backend.invalid/v1/completions"),
        history=(),
        status=status,
        message=f"Bad Request. Response body: {raw}",
    )
    return err


def _backend_context_error(kind: str) -> Exception:
    if kind == "openai_bad_request":
        resp = httpx.Response(
            400, request=httpx.Request("POST", "http://backend.invalid/v1/responses")
        )
        return BadRequestError(
            "context_length_exceeded",
            response=resp,
            body={"code": "context_length_exceeded", "message": "Input too long."},
        )
    payloads = {
        "sglang_requested": {
            "error": {
                "message": "Requested token count exceeds the model's maximum context length of 4096 tokens."
            }
        },
        "sglang_input_longer": {
            "error": {
                "message": "The input (5000 tokens) is longer than the model's context length (4096 tokens)."
            }
        },
        "sglang_multimodal": {
            "error": {
                "message": (
                    "Multimodal prompt is too long after expanding multimodal tokens. "
                    "After expanding len(req.origin_input_ids_unpadded)=5000 >= 4096."
                )
            }
        },
        "openai_code_http": {
            "error": {"code": "context_length_exceeded", "message": "Input too long."}
        },
        "vllm_nested": {"error": _VLLM_ERR},
        "vllm_flat": _VLLM_ERR,
    }
    return _http_error(payloads[kind])


@pytest.mark.asyncio
@pytest.mark.parametrize("template", ["hf", "concat"])
async def test_previous_response_id_replays_history_and_links_parent(template):
    tok = _make_tokenizer()
    # Repeated EOS tokens on turn 1 verify concat preserves sampled actions.
    outputs = [
        [tok.convert_tokens_to_ids("reply1"), 1, 1],
        [tok.convert_tokens_to_ids("reply2"), 1],
        [tok.convert_tokens_to_ids("reply3"), 1],
    ]
    engine = _FakeEngine(tok, outputs=outputs)
    async with _open_client(engine, tok, template=template) as client:
        r1 = await _create(client, instructions="inst_a", input="first")
        r2 = await _create(
            client, instructions="inst_a", previous_response_id=r1.id, input="next"
        )
        r3 = await _create(
            client, instructions="inst_a", previous_response_id=r2.id, input="third"
        )

        assert (
            r1.previous_response_id,
            r2.previous_response_id,
            r3.previous_response_id,
        ) == (
            None,
            r1.id,
            r2.id,
        )
        i1, i2, i3 = (client.get_interaction(r.id) for r in (r1, r2, r3))
        assert i1.parent is None and i2.parent is i1 and i3.parent is i2
        assert i2.messages == [
            {"role": "system", "content": "inst_a"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
        ]
        assert i3.messages == i2.messages + [
            {"role": "assistant", "content": "reply2"},
            {"role": "user", "content": "third"},
        ]
        decoded = tok.decode(engine.requests[1].input_ids)
        assert all(w in decoded for w in ("first", "reply1", "next"))

        client.set_reward(r3.id, 1.0)
        if template == "concat":
            for prev_i, out in ((0, outputs[0]), (1, outputs[1])):
                prefix = engine.requests[prev_i].input_ids + out
                assert engine.requests[prev_i + 1].input_ids[: len(prefix)] == prefix
            exported = client.export_interactions(style="concat")
            assert list(exported.keys()) == [r3.id]
            s1 = len(engine.requests[0].input_ids)
            lp = exported[r3.id].to_tensor_dict()["logprobs"][
                0, s1 : s1 + len(outputs[0])
            ]
            assert lp.tolist() == pytest.approx([-0.25] * len(outputs[0]))
        else:
            exported = client.export_interactions(
                style="individual", reward_discount=0.5
            )
            assert [exported[r.id].reward for r in (r1, r2, r3)] == pytest.approx(
                [0.25, 0.5, 1.0]
            )


@pytest.mark.asyncio
async def test_previous_response_id_handoffs_and_input_system_messages():
    tok = _make_tokenizer()
    outputs = [
        [tok.convert_tokens_to_ids(w), 1]
        for w in ("reply1", "reply2", "reply3", "reply1", "reply1", "reply1", "reply1")
    ]
    async with _open_client(
        _FakeEngine(tok, outputs=outputs), tok, template="concat"
    ) as client:
        sys_in = [
            {"role": "system", "content": "sys_in"},
            {"role": "user", "content": "first"},
        ]
        r1 = await _create(client, instructions="inst_a", input=sys_in)
        # Handoff inst_a -> inst_b: drops inst_a only, keeps sys_in, parent is None.
        r2 = await _create(
            client, instructions="inst_b", previous_response_id=r1.id, input="next"
        )
        r3 = await _create(
            client, instructions="inst_b", previous_response_id=r2.id, input="third"
        )
        # Handoff back to inst_a from Turn 2 must NOT falsely link back to Turn 1.
        r4 = await _create(
            client, instructions="inst_a", previous_response_id=r2.id, input="third"
        )
        # Omitting instructions drops prior instructions only, keeping sys_in.
        r5 = await _create(client, previous_response_id=r1.id, input="next")

        i2, i3, i4, i5 = (client.get_interaction(r.id) for r in (r2, r3, r4, r5))
        assert r2.previous_response_id == r1.id and r2.instructions == "inst_b"
        assert i2.parent is None and i2.messages == [
            {"role": "system", "content": "inst_b"},
            {"role": "system", "content": "sys_in"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
        ]
        assert r3.previous_response_id == r2.id and i3.parent is i2
        assert r4.previous_response_id == r2.id and i4.parent is None
        assert i4.messages == [
            {"role": "system", "content": "inst_a"},
            *i2.messages[1:],
            {"role": "assistant", "content": "reply2"},
            {"role": "user", "content": "third"},
        ]
        assert r5.previous_response_id == r1.id and r5.instructions is None
        assert i5.parent is None and i5.messages == i2.messages[1:]

        # Without instructions on either turn, input system stays and parent links.
        r6 = await _create(client, input=sys_in)
        r7 = await _create(client, previous_response_id=r6.id, input="next")
        i6, i7 = client.get_interaction(r6.id), client.get_interaction(r7.id)
        assert r7.previous_response_id == r6.id and i7.parent is i6
        assert i7.messages == i2.messages[1:]


@pytest.mark.asyncio
async def test_previous_response_id_replays_tool_call_and_links_parent(monkeypatch):
    tok = _make_tokenizer()
    tool_call = ResponseFunctionToolCall(
        id="fc_1",
        call_id="call_1",
        name="call",
        arguments="{}",
        type="function_call",
        status="completed",
    )
    calls = 0

    def fake_parse(text, *args, **kwargs):
        nonlocal calls
        calls += 1
        return ([tool_call], "", "tool_calls") if calls == 1 else (None, text, "stop")

    monkeypatch.setattr(
        "areal.experimental.openai.client.process_tool_calls", fake_parse
    )
    tools = [{"type": "function", "name": "call", "parameters": {"type": "object"}}]
    async with _open_client(_FakeEngine(tok), tok, template="concat") as client:
        r1 = await _create(client, instructions="inst_a", input="first", tools=tools)
        assert r1.output[0].type == "function_call"
        r2 = await _create(
            client,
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
        )
        i2 = client.get_interaction(r2.id)
        assert r2.previous_response_id == r1.id and i2.parent is client.get_interaction(
            r1.id
        )
        assert i2.messages[-2:] == [
            tool_call.model_dump(exclude_none=True),
            {"role": "tool", "content": "result", "tool_call_id": "call_1"},
        ]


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
    tok = _make_tokenizer()
    sampled = [tok.convert_tokens_to_ids("reply1"), 1, 1]
    engine = _FakeEngine(tok, outputs=[sampled] * 4)
    async with _open_client(engine, tok, template="concat") as client:
        r1 = await _create(
            client,
            input=[{"role": "user", "content": "first"}],
            store=(case != "store_false"),
        )
        extra = {}
        if case == "unknown_id":
            prev_id = "resp-does-not-exist"
        elif case == "store_false":
            prev_id = r1.id
        elif case == "conversation_str":
            prev_id, extra["conversation"] = r1.id, "conv_123"
        elif case == "conversation_dict":
            prev_id, extra["conversation"] = r1.id, {"id": "conv_123"}
        else:
            comp = await client.chat.completions.create(
                messages=[{"role": "user", "content": "first"}], max_tokens=8
            )
            prev_id = comp.id

        # Full-history fallback preserves longest-prefix lookup and sampled token reuse.
        r2 = await _create(
            client,
            previous_response_id=prev_id,
            input=[
                {"role": "user", "content": "first"},
                *r1.output,
                {"role": "user", "content": "next"},
            ],
            **extra,
        )
        i2 = client.get_interaction(r2.id)
        assert r2.previous_response_id is None and i2.parent is not None
        if case != "chat_completion_id":
            assert i2.parent is client.get_interaction(r1.id)
            prefix = engine.requests[0].input_ids + sampled
            assert engine.requests[1].input_ids[: len(prefix)] == prefix

        # Incremental-only input with unusable ID still succeeds cleanly.
        r3 = await _create(client, previous_response_id=prev_id, input="third", **extra)
        i3 = client.get_interaction(r3.id)
        assert r3.previous_response_id is None and i3.parent is None
        assert i3.messages == [{"role": "user", "content": "third"}]


@pytest.mark.asyncio
async def test_previous_response_id_explicit_none_conversation_and_in_flight_fallback():
    tok = _make_tokenizer()
    started, release = asyncio.Event(), asyncio.Event()

    async def pause_first(idx, _req):
        if idx == 0:
            started.set()
            await release.wait()

    async with _open_client(_FakeEngine(tok, on_call=pause_first), tok) as client:
        task1 = asyncio.create_task(_create(client, input="first"))
        await started.wait()
        in_flight_id = next(iter(client._cache.keys()))

        # Referencing a still-generating response falls back cleanly.
        r_inflight = await _create(
            client, previous_response_id=in_flight_id, input="next"
        )
        release.set()
        r1 = await task1
        i_inf = client.get_interaction(r_inflight.id)
        assert r1.id == in_flight_id and r_inflight.previous_response_id is None
        assert i_inf.parent is None and i_inf.messages == [
            {"role": "user", "content": "next"}
        ]

        # Once completed, explicit conversation=None still replays normally.
        r2 = await _create(
            client, previous_response_id=r1.id, conversation=None, input="next"
        )
        assert r2.previous_response_id == r1.id
        assert client.get_interaction(r2.id).parent is client.get_interaction(r1.id)


@pytest.mark.asyncio
async def test_previous_response_id_engine_max_tokens_overflow_falls_back():
    tok = _make_tokenizer()
    engine = _FakeEngine(tok)
    async with _open_client(engine, tok, max_tokens=10) as client:
        r1 = await _create(client, input="first first first", max_output_tokens=2)
        r2 = await _create(
            client, previous_response_id=r1.id, input="next", max_output_tokens=2
        )
        i2 = client.get_interaction(r2.id)
        assert (
            len(engine.requests) == 2
            and r2.previous_response_id is None
            and i2.parent is None
        )
        assert i2.messages == [{"role": "user", "content": "next"}]

        # If even current input overflows, raise and leave no dangling cache entry.
        cache_before = len(client._cache)
        with pytest.raises(ContextLengthExceededError):
            await _create(
                client,
                previous_response_id=r1.id,
                input=" ".join(["long"] * 12),
                max_output_tokens=2,
            )
        assert len(client._cache) == cache_before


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
    tok = _make_tokenizer()

    async def fail_replay(idx, _req):
        if idx == 1:
            raise _backend_context_error(error_kind)

    engine = _FakeEngine(tok, on_call=fail_replay)
    async with _open_client(engine, tok) as client:
        r1 = await _create(client, input="first")
        r2 = await _create(client, previous_response_id=r1.id, input="next")
        assert len(engine.requests) == 3
        assert len(engine.requests[1].input_ids) > len(engine.requests[2].input_ids)
        i2 = client.get_interaction(r2.id)
        assert (
            r2.previous_response_id is None
            and i2.parent is None
            and len(client._cache) == 2
        )
        assert i2.messages == [{"role": "user", "content": "next"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        _http_error({"error": {"message": "Invalid sampling parameter"}}),
        _http_error({"error": {"message": _VLLM_CTX_MSG}}, status=500),
    ],
)
async def test_previous_response_id_non_context_error_does_not_fallback(error):
    tok = _make_tokenizer()

    async def fail_second(idx, _req):
        if idx == 1:
            raise error

    engine = _FakeEngine(tok, on_call=fail_second)
    async with _open_client(engine, tok) as client:
        r1 = await _create(client, input="first")
        with pytest.raises(RuntimeError):
            await _create(client, previous_response_id=r1.id, input="next")
        assert len(engine.requests) == 2


def test_backend_context_length_message_classification():
    for kind in ("vllm_nested", "vllm_flat"):
        assert (
            context_length_error_message(_backend_context_error(kind)) == _VLLM_CTX_MSG
        )
    assert (
        context_length_error_message(_http_error({"error": {"message": "Unknown"}}))
        is None
    )
    assert (
        context_length_error_message(
            _http_error({"error": {"message": _VLLM_CTX_MSG}}, 500)
        )
        is None
    )


@pytest.mark.asyncio
async def test_proxy_responses_previous_response_id_and_session_isolation(monkeypatch):
    tok = _make_tokenizer()
    async with _open_proxy(monkeypatch, _FakeEngine(tok), tok, template="concat") as px:
        sid1, h1 = await px.start("a")
        sid2, h2 = await px.start("b")

        r1 = await px.post(h1, input="first")
        id1 = r1.json()["id"]
        assert r1.status_code == 200 and r1.json()["previous_response_id"] is None

        r2 = await px.post(h1, input="next", previous_response_id=id1)
        id2 = r2.json()["id"]
        assert r2.status_code == 200 and r2.json()["previous_response_id"] == id1

        # Cross-session lookup must NOT replay session A's history.
        r_cross = await px.post(h2, input="third", previous_response_id=id1)
        assert (
            r_cross.status_code == 200
            and r_cross.json()["previous_response_id"] is None
        )

        sa, sb = srv._session_cache[sid1], srv._session_cache[sid2]
        assert sa.completions[id2].parent is sa.completions[id1]
        assert sa.completions[id2].messages == [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply1"},
            {"role": "user", "content": "next"},
        ]
        cross_id = r_cross.json()["id"]
        assert sb.completions[cross_id].parent is None
        assert sb.completions[cross_id].messages == [
            {"role": "user", "content": "third"}
        ]
        await px.http.post("/rl/end_session", headers=h1, json={})
        await px.http.post("/rl/end_session", headers=h2, json={})


@pytest.mark.asyncio
async def test_proxy_responses_vllm_context_overflow_fallback_and_classification(
    monkeypatch,
):
    tok = _make_tokenizer()

    async def fail_overflows(idx, _req):
        # idx 1: replay overflow -> fallback succeeds (idx 2); idx 3: direct overflow -> 400.
        if idx in (1, 3):
            raise _backend_context_error("vllm_nested")

    async with _open_proxy(
        monkeypatch, _FakeEngine(tok, on_call=fail_overflows), tok, capacity=1
    ) as px:
        sid, headers = await px.start("vllm")
        r1 = await px.post(headers, input="first")
        r2 = await px.post(headers, input="next", previous_response_id=r1.json()["id"])
        assert r1.status_code == 200 and r2.status_code == 200
        assert r2.json()["previous_response_id"] is None

        session = srv._session_cache[sid]
        assert session.context_overflow is False and session.system_error is False

        r3 = await px.post(headers, input="long")
        assert (
            r3.status_code == 400
            and r3.json()["detail"]["type"] == "context_length_exceeded"
        )
        ended = (await px.http.post("/rl/end_session", headers=headers, json={})).json()
        assert ended["context_overflow"] is True and ended["system_error"] is False
