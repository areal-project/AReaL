# SPDX-License-Identifier: Apache-2.0

"""Anthropic Messages API translation helpers shared by proxy generations."""

from __future__ import annotations

import re
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterable
from copy import deepcopy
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

# Local multimodal processing accepts inline base64 image data URIs only.
# Non-image data URIs (e.g. PDF document blocks) and remote HTTP(S) URLs stay dropped.
_INLINE_IMAGE_DATA_URI_RE = re.compile(
    r"^data:image/[a-zA-Z0-9.+-]+;base64,.+$", re.DOTALL
)


def _is_inline_base64_image_url(url: Any) -> bool:
    return isinstance(url, str) and bool(_INLINE_IMAGE_DATA_URI_RE.match(url))


def messages_contain_images(messages: Any) -> bool:
    """Return whether translated OpenAI messages contain any ``image_url`` block."""
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image_url":
                return True
    return False


def _anthropic_media_only_tool_result_ids(
    anthropic_request: dict[str, Any],
) -> set[str]:
    """Return ``tool_use_id``s whose Anthropic ``tool_result`` contains only media blocks.

    Older LiteLLM releases flatten a single-image ``tool_result`` into a bare
    data URI string on the translated ``tool`` message. Tracking which tool
    results originally held only media blocks lets us wrap inline base64 images
    back into ``image_url`` parts without altering plain-text tool outputs.
    """
    media_only_ids: set[str] = set()
    for message in anthropic_request.get("messages") or []:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            tool_use_id = block.get("tool_use_id")
            if not tool_use_id:
                continue
            raw_content = block.get("content")
            if not isinstance(raw_content, list) or not raw_content:
                continue
            has_media = False
            has_text = False
            for item in raw_content:
                if isinstance(item, str):
                    has_text = True
                elif isinstance(item, dict):
                    item_type = item.get("type")
                    if item_type == "text":
                        has_text = True
                    elif item_type in {"image", "document"}:
                        has_media = True
            if has_media and not has_text:
                media_only_ids.add(str(tool_use_id))
    return media_only_ids


def _flatten_content_lists(
    messages: list[dict[str, Any]],
    *,
    preserve_images: bool = False,
    media_only_tool_ids: set[str] | None = None,
) -> None:
    """Normalize Anthropic content blocks in place.

    Text-only and system messages are flattened to strings. When
    ``preserve_images`` is enabled, non-system messages with inline base64
    ``image_url`` parts stay as clean content lists with volatile fields such
    as ``cache_control`` stripped. Remote URLs and non-image documents (such as
    PDFs) are always dropped.
    """
    media_tool_ids = media_only_tool_ids or set()
    for message in messages:
        content = message.get("content")
        role = message.get("role")
        if isinstance(content, str):
            if (
                role == "tool"
                and str(message.get("tool_call_id") or "") in media_tool_ids
            ):
                if preserve_images and _is_inline_base64_image_url(content):
                    message["content"] = [
                        {"type": "image_url", "image_url": {"url": content}}
                    ]
                else:
                    message["content"] = ""
            continue
        if not isinstance(content, list):
            continue

        keep_images = preserve_images and role != "system"
        text_parts: list[str] = []
        normalized_parts: list[dict[str, Any]] = []
        has_kept_image = False

        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = str(block.get("text", ""))
                text_parts.append(text)
                normalized_parts.append({"type": "text", "text": text})
            elif isinstance(block, str):
                text_parts.append(block)
                normalized_parts.append({"type": "text", "text": block})
            elif (
                keep_images
                and isinstance(block, dict)
                and block.get("type") == "image_url"
            ):
                image_url = block.get("image_url")
                url = image_url.get("url") if isinstance(image_url, dict) else None
                if _is_inline_base64_image_url(url):
                    image_obj: dict[str, Any] = {"url": url}
                    detail = image_url.get("detail")
                    if detail is not None:
                        image_obj["detail"] = detail
                    normalized_parts.append(
                        {"type": "image_url", "image_url": image_obj}
                    )
                    has_kept_image = True

        if has_kept_image:
            message["content"] = normalized_parts
        else:
            message["content"] = "\n".join(text_parts)


def translate_anthropic_request(
    anthropic_request: dict[str, Any],
    message_preprocessors: Iterable[MessagePreprocessor] = (),
    *,
    preserve_images: bool = True,
) -> dict[str, Any]:
    """Translate an Anthropic request to OpenAI chat-completion parameters."""
    media_only_tool_ids = _anthropic_media_only_tool_result_ids(anthropic_request)
    translated = _adapter.translate_completion_input_params(deepcopy(anthropic_request))
    if translated is None:
        raise ValueError("Failed to translate request")
    openai_request = dict(translated)
    messages = openai_request.get("messages")
    if isinstance(messages, list):
        _flatten_content_lists(
            messages,
            preserve_images=preserve_images,
            media_only_tool_ids=media_only_tool_ids,
        )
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
