import base64

from areal.experimental.openai.anthropic import translate_anthropic_request


def test_anthropic_stream_queues_are_isolated(monkeypatch):
    from areal.experimental.openai import anthropic

    wrappers = []
    real_wrapper = anthropic.AnthropicStreamWrapper

    def capture_wrapper(**kwargs):
        wrapper = real_wrapper(**kwargs)
        wrappers.append(wrapper)
        return wrapper

    monkeypatch.setattr(anthropic, "AnthropicStreamWrapper", capture_wrapper)

    async def stream():
        if False:
            yield None

    first = anthropic.translate_anthropic_stream(stream(), "test-model")
    second = anthropic.translate_anthropic_stream(stream(), "test-model")
    wrappers[0].chunk_queue.append("pending-first-stream-event")
    assert list(wrappers[1].chunk_queue) == []
    assert first is not second


def test_translate_anthropic_request_preserves_tool_round_trip():
    translated = translate_anthropic_request(
        {
            "model": "claude-compatible",
            "max_tokens": 64,
            "tools": [
                {
                    "name": "Read",
                    "description": "Read a file",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tool-1",
                            "name": "Read",
                            "input": {"path": "/tmp/example"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tool-1",
                            "content": "example contents",
                        }
                    ],
                },
            ],
        }
    )

    tool_call = translated["messages"][0]["tool_calls"][0]
    assert tool_call["id"] == "tool-1"
    assert tool_call["function"]["name"] == "Read"
    assert translated["messages"][1]["tool_call_id"] == "tool-1"


_PNG_DATA = base64.b64encode(b"\x89PNG\r\n\x1a\nfake-image-bytes").decode()
_DATA_URI = f"data:image/png;base64,{_PNG_DATA}"


def _image_block(data: str = _PNG_DATA) -> dict:
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": data},
    }


def test_translate_anthropic_request_preserves_inline_image_in_user_content():
    translated = translate_anthropic_request(
        {
            "model": "qwen2.5-vl",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe this"},
                        _image_block(),
                    ],
                }
            ],
        }
    )

    content = translated["messages"][0]["content"]
    assert content == [
        {"type": "text", "text": "describe this"},
        {"type": "image_url", "image_url": {"url": _DATA_URI}},
    ]


def test_translate_anthropic_request_preserves_image_in_tool_result():
    translated = translate_anthropic_request(
        {
            "model": "qwen2.5-vl",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "tool-1",
                            "name": "screenshot",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "tool-1",
                            "content": [
                                {"type": "text", "text": "screen"},
                                _image_block(),
                            ],
                        }
                    ],
                },
            ],
        }
    )

    tool_message = translated["messages"][1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "tool-1"
    assert {"type": "image_url", "image_url": {"url": _DATA_URI}} in tool_message[
        "content"
    ]
    assert {"type": "text", "text": "screen"} in tool_message["content"]


def test_translate_anthropic_request_text_only_still_flattens_to_string():
    translated = translate_anthropic_request(
        {
            "model": "qwen2.5-vl",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first"},
                        {"type": "text", "text": "second"},
                    ],
                }
            ],
        }
    )

    assert translated["messages"][0]["content"] == "first\nsecond"


def test_translate_anthropic_request_drops_url_images_and_pdf_documents():
    translated = translate_anthropic_request(
        {
            "model": "qwen2.5-vl",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "remote"},
                        {
                            "type": "image",
                            "source": {
                                "type": "url",
                                "url": "https://example.com/a.png",
                            },
                        },
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": base64.b64encode(b"%PDF-1.4fake").decode(),
                            },
                        },
                    ],
                }
            ],
        }
    )

    # Non-inline-base64 sources stay dropped: pure text flattens to a string.
    assert translated["messages"][0]["content"] == "remote"


def test_translate_anthropic_request_strips_cache_control_from_kept_lists():
    translated = translate_anthropic_request(
        {
            "model": "claude-3-5-sonnet",
            "max_tokens": 64,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "describe this",
                            "cache_control": {"type": "ephemeral"},
                        },
                        _image_block(),
                    ],
                }
            ],
        }
    )

    content = translated["messages"][0]["content"]
    assert content == [
        {"type": "text", "text": "describe this"},
        {"type": "image_url", "image_url": {"url": _DATA_URI}},
    ]
