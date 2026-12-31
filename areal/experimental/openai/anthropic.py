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


def _flatten_content_lists(messages: list[dict[str, Any]]) -> None:
    """Flatten Anthropic text content blocks to strings in place."""
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        text_parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text_parts.append(str(block.get("text", "")))
            elif isinstance(block, str):
                text_parts.append(block)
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
    # Some LiteLLM versions pass the Anthropic name through unchanged.
    if "stop_sequences" in openai_request:
        openai_request["stop"] = openai_request.pop("stop_sequences")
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
