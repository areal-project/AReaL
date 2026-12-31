# SPDX-License-Identifier: Apache-2.0

"""Anthropic Messages API translation helpers shared by proxy generations."""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterable
from typing import Any

from anthropic.types.message import Message
from litellm.types.utils import ModelResponse as LitellmModelResponse

try:
    # litellm >= 1.10x (pulled in by vLLM >= 0.32 via mcp>=2) moved the
    # Anthropic adapters out of experimental_pass_through.
    from litellm.llms.anthropic.messages.adapters.streaming_iterator import (
        AnthropicStreamWrapper,
    )
    from litellm.llms.anthropic.messages.adapters.transformation import (
        AnthropicAdapter,
    )
except ImportError:
    from litellm.llms.anthropic.experimental_pass_through.adapters.streaming_iterator import (
        AnthropicStreamWrapper,
    )
    from litellm.llms.anthropic.experimental_pass_through.adapters.transformation import (
        AnthropicAdapter,
    )

MessagePreprocessor = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]

_adapter = AnthropicAdapter()


def _inline_base64_image_part(block: Any) -> dict[str, Any] | None:
    """Return a cleaned image_url part when *block* carries inline base64 image data.

    LiteLLM's Anthropic adapter also emits ``image_url`` parts for PDF
    ``document`` blocks (``data:application/pdf;...``) and URL-source images
    (``https://...``). Local multimodal processing only accepts inline base64
    images, so those parts must keep being dropped. ``cache_control`` markers
    (kept by LiteLLM for ``claude-*`` model names) are stripped so a moving
    cache breakpoint cannot change the stored message between turns.
    """
    if not isinstance(block, dict) or block.get("type") != "image_url":
        return None
    image_url = block.get("image_url")
    url = image_url.get("url") if isinstance(image_url, dict) else None
    if not isinstance(url, str):
        return None
    media_type, semicolon, encoding = url.partition(";")
    if (
        not semicolon
        or not media_type.startswith("data:image/")
        or not encoding.startswith("base64,")
    ):
        return None
    return {"type": "image_url", "image_url": {"url": url}}


def _flatten_content_lists(messages: list[dict[str, Any]]) -> None:
    """Flatten Anthropic text content blocks to strings in place.

    Messages whose content contains inline base64 ``image_url`` parts keep the
    OpenAI multimodal list form so the images reach the processor; pure-text
    content is still joined into a single string.
    """
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        text_parts: list[str] = []
        flattened_parts: list[dict[str, Any]] = []
        has_image = False
        for block in content:
            image_part = _inline_base64_image_part(block)
            if image_part is not None:
                has_image = True
                flattened_parts.append(image_part)
            elif isinstance(block, dict) and block.get("type") == "text":
                text = str(block.get("text", ""))
                text_parts.append(text)
                flattened_parts.append({"type": "text", "text": text})
            elif isinstance(block, str):
                text_parts.append(block)
                flattened_parts.append({"type": "text", "text": block})
        if has_image:
            message["content"] = flattened_parts
        else:
            message["content"] = "\n".join(text_parts)


def translate_anthropic_request(
    anthropic_request: dict[str, Any],
    message_preprocessors: Iterable[MessagePreprocessor] = (),
) -> dict[str, Any]:
    """Translate an Anthropic request to OpenAI chat-completion parameters."""
    translated = _adapter.translate_completion_input_params(anthropic_request.copy())
    if translated is None:
        raise ValueError("Failed to translate request")
    openai_request = dict(translated)
    messages = openai_request.get("messages")
    if isinstance(messages, list):
        _flatten_content_lists(messages)
        for preprocessor in message_preprocessors:
            messages = preprocessor(messages)
        openai_request["messages"] = messages
    return openai_request


def translate_anthropic_response(openai_response: Any) -> Message:
    """Translate a non-streaming OpenAI chat completion to Anthropic format."""
    model_response = LitellmModelResponse(**openai_response.model_dump())
    translated = _adapter.translate_completion_output_params(model_response)
    if translated is None:
        raise ValueError("Failed to translate response")

    content = translated.get("content")
    if content:
        translated["content"] = [
            block.model_dump() if hasattr(block, "model_dump") else block
            for block in content
        ]
    return Message(**translated)


def translate_anthropic_stream(
    openai_stream: AsyncGenerator[Any, None],
    model: str,
) -> AsyncGenerator[Any, None]:
    """Translate an OpenAI chat-completion stream to Anthropic SSE events."""
    wrapper = AnthropicStreamWrapper(
        completion_stream=openai_stream,
        model=model,
    )
    # LiteLLM 1.83.7 stores this mutable queue on the class by default.
    wrapper.chunk_queue = deque()
    return wrapper.async_anthropic_sse_wrapper()
