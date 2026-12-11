# SPDX-License-Identifier: Apache-2.0

import asyncio
import datetime
import json
import os
import re
import uuid
from collections.abc import AsyncGenerator, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, cast, overload

import aiohttp
import torch
from openai import AsyncOpenAI, BadRequestError
from openai._types import NOT_GIVEN, Body, NotGiven
from openai.resources.chat.completions.completions import (
    AsyncCompletions as BaseAsyncCompletions,
)
from openai.resources.responses.responses import AsyncResponses as BaseAsyncResponses
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionToolMessageParam,
    ChatCompletionToolParam,
)
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import (
    ChoiceDelta,
    ChoiceDeltaToolCall,
    ChoiceDeltaToolCallFunction,
)
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
)
from openai.types.chat.chat_completion_message_param import ChatCompletionMessageParam
from openai.types.chat.chat_completion_tool_choice_option_param import (
    ChatCompletionToolChoiceOptionParam,
)
from openai.types.completion_usage import CompletionUsage
from openai.types.responses import response_create_params
from openai.types.responses.response import Response
from openai.types.responses.response_input_param import ResponseInputParam
from openai.types.responses.response_output_message import ResponseOutputMessage
from openai.types.responses.response_output_text import ResponseOutputText
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)
from openai.types.responses.tool_param import ToolParam
from openai.types.shared_params.metadata import Metadata
from pydantic import BaseModel

from areal.api import ModelRequest, ModelResponse
from areal.api.cli_args import GenerationHyperparameters
from areal.experimental.openai.cache import InteractionCache
from areal.experimental.openai.finalization import (
    ResponseValidator,
    final_response_error,
    finalize_interactions,
)
from areal.experimental.openai.tool_call_parser import (
    InvalidToolCallError,
    process_tool_calls,
    split_reasoning,
)
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra.processor_cache import ProcessorCallCache
from areal.utils import logging
from areal.utils.hf_utils import apply_chat_template
from areal.utils.qwen_vl_image import (
    prepare_sglang_qwen_images,
    sglang_image_alignment_enabled,
    sglang_qwen_image_kwargs,
)

if TYPE_CHECKING:
    from transformers.processing_utils import ProcessorMixin
    from transformers.tokenization_utils_fast import PreTrainedTokenizerFast


class _AsyncGenerateEngine(Protocol):
    async def agenerate(self, req: ModelRequest) -> ModelResponse:
        raise NotImplementedError()


TRolloutEngine = TypeVar("TRolloutEngine", bound=_AsyncGenerateEngine)


def _force_reasoning_from_chat_template_kwargs(
    chat_template_kwargs: dict[str, Any] | None,
) -> bool:
    """Detect templates that pre-fill an open ``<think>`` tag."""
    if not chat_template_kwargs:
        return False
    if chat_template_kwargs.get("enable_thinking") is not None:
        return bool(chat_template_kwargs["enable_thinking"])
    return str(chat_template_kwargs.get("thinking_option", "")).lower() == "on"


def _prompt_prefills_reasoning(
    tokenizer: "PreTrainedTokenizerFast", prompt_token_ids: list[int]
) -> bool:
    """Read the actual generation prefix, including default-enabled thinking."""
    if not prompt_token_ids:
        return False
    marker = "<think>"
    suffix_len = len(marker)
    while True:
        suffix = tokenizer.decode(prompt_token_ids[-suffix_len:]).rstrip()
        if len(suffix) >= len(marker) or suffix_len >= len(prompt_token_ids):
            return suffix.endswith(marker)
        # Usually only a few tokens are decoded. Expand only when trailing
        # whitespace or a split marker prevents identifying the prefix yet.
        suffix_len *= 2


# reset OpenAI keys when using the wrapped client.
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "none")
os.environ["OPENAI_BASE_URL"] = os.environ.get("OPENAI_BASE_URL", "none")

logger = logging.getLogger("OpenAIClient")


class ContextLengthExceededError(ValueError):
    """Raised before generation when the prompt exhausts the context window."""


def _extract_context_length_message_from_payload(payload: Any) -> str | None:
    """Extract a recognized context-length error message from a 400 JSON payload."""
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, dict):
        detail = error
    elif payload.get("object") == "error":
        detail = payload
    else:
        return None
    message = detail.get("message")
    if (
        detail.get("code") == "context_length_exceeded"
        or detail.get("type") == "context_length_exceeded"
    ):
        if isinstance(message, str) and message:
            return message
        return "context_length_exceeded"
    if not isinstance(message, str):
        return None
    if (
        message.startswith(
            "Requested token count exceeds the model's maximum context length"
        )
        or message.startswith(
            "Multimodal prompt is too long after expanding multimodal tokens. "
            "After expanding len(req.origin_input_ids_unpadded)="
        )
        or (
            message.startswith("The input (")
            and "is longer than the model's context length (" in message
        )
        or message.startswith("This model's maximum context length is")
    ):
        return message
    return None


def backend_context_length_message(error: BaseException) -> str | None:
    """Recognize a bounded backend length rejection without model attribution."""
    seen: set[int] = set()
    cause: BaseException | None = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if isinstance(cause, aiohttp.ClientResponseError):
            if cause.status != 400:
                return None
            # arequest_with_retry retains the bounded response body on the
            # chained HTTP error. Do not classify arbitrary outer error text.
            _, separator, body = cause.message.partition("Response body: ")
            if not separator:
                return None
            try:
                payload = json.loads(body)
            except json.JSONDecodeError:
                return None
            return _extract_context_length_message_from_payload(payload)
        if isinstance(cause, BadRequestError):
            if (
                cause.code == "context_length_exceeded"
                or cause.type == "context_length_exceeded"
            ):
                return str(cause)
            body = cause.body
            if isinstance(body, dict):
                msg = _extract_context_length_message_from_payload(body)
                if msg is not None:
                    return msg
                if "error" not in body and isinstance(body.get("message"), str):
                    return _extract_context_length_message_from_payload({"error": body})
            return None
        cause = cause.__cause__
    return None


def _context_length_error_message(error: BaseException) -> str | None:
    if isinstance(error, ContextLengthExceededError):
        return str(error)
    return backend_context_length_message(error)


@dataclass
class _PreparedPrompt:
    input_ids: list[int]
    mm_token_type_ids: list[int] | None = None
    multi_modal_input: dict[str, torch.Tensor] | None = None
    image_data: list[str] | None = None

    def copy_for_consumer(self) -> "_PreparedPrompt":
        """Copy mutable containers while sharing immutable processor tensors."""
        return _PreparedPrompt(
            input_ids=list(self.input_ids),
            mm_token_type_ids=(
                list(self.mm_token_type_ids)
                if self.mm_token_type_ids is not None
                else None
            ),
            multi_modal_input=(
                dict(self.multi_modal_input)
                if self.multi_modal_input is not None
                else None
            ),
            image_data=list(self.image_data) if self.image_data is not None else None,
        )


def _share_multimodal_tensors(
    prompt: _PreparedPrompt,
    cache: ProcessorCallCache,
    processor: Any,
    image_data: list[str],
) -> _PreparedPrompt:
    """Share identical CPU vision tensors across turns without caching text output.

    Called in the processor thread. Compare bytes before sharing: some processors
    can produce different tensors for the same images in different contexts.
    """
    tensors = prompt.multi_modal_input
    if not tensors or any(t.device.type != "cpu" for t in tensors.values()):
        return prompt
    key = cache.make_key("openai_vision_tensors", id(processor), image_data)
    canonical = cache.get_or_compute(key, lambda: dict(tensors))
    if tensors.keys() != canonical.keys():
        return prompt
    for name, tensor in tensors.items():
        other = canonical[name]
        if tensor.shape != other.shape or tensor.dtype != other.dtype:
            return prompt
        if tensor is not other and not torch.equal(
            tensor.contiguous().reshape(-1).view(torch.uint8),
            other.contiguous().reshape(-1).view(torch.uint8),
        ):
            return prompt
    prompt.multi_modal_input = dict(canonical)
    return prompt


def _process_multimodal_prompt(
    processor: "ProcessorMixin",
    tokenizer: "PreTrainedTokenizerFast",
    messages: list[dict[str, Any]],
    image_data: list[str],
    tools: Iterable[ChatCompletionToolParam] | None,
    chat_template_kwargs: dict[str, Any],
    *,
    align_sglang_images: bool = False,
    processor_cache: ProcessorCallCache | None = None,
) -> _PreparedPrompt:
    """Build prompt tokens and vision tensors from inline base64 images only.

    Accept image data URIs or bare base64 payloads. URLs and filesystem paths
    are not supported locally; URL forwarding requires a tokenizer-only client.
    """
    import base64
    import binascii
    from io import BytesIO

    from PIL import Image
    from transformers.image_utils import load_image

    image_kwargs = sglang_qwen_image_kwargs(processor) if align_sglang_images else None

    def decode_image(encoded_image: str):
        match = _DATA_URI_RE.match(encoded_image)
        payload = match.group(1) if match else encoded_image
        if not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", payload):
            raise ValueError(
                "Local multimodal processing only supports inline base64 image data "
                "(data:image/<subtype>;base64,... or a bare base64 payload). "
                "URLs and filesystem paths are not supported. "
                "URL forwarding is only available for tokenizer-only clients."
            )
        try:
            image_bytes = base64.b64decode(payload, validate=True)
            with Image.open(BytesIO(image_bytes)) as image:
                # Match SGLang's PIL branch, including retaining raw EXIF
                # orientation. HF load_image would transpose EXIF here.
                return (
                    image.convert("RGB")
                    if image_kwargs is not None
                    else load_image(image)
                )
        except (binascii.Error, OSError, ValueError) as exc:
            raise ValueError(
                "Local multimodal processing requires valid base64-encoded image data."
            ) from exc

    wire_image_data = None
    if image_kwargs is not None:
        # Decode full-resolution history only on misses in the per-image cache.
        aligned_images = prepare_sglang_qwen_images(
            processor,
            [lambda encoded=encoded: decode_image(encoded) for encoded in image_data],
            cache=processor_cache,
            image_keys=image_data,
        )
        if aligned_images is None:
            images = [decode_image(encoded) for encoded in image_data]
        else:
            images, wire_image_data = aligned_images
    else:
        images = [decode_image(encoded) for encoded in image_data]

    prompt_text = apply_chat_template(
        tokenizer,
        messages,
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
        **chat_template_kwargs,
    )
    if not isinstance(prompt_text, str):
        raise TypeError(
            "The tokenizer chat template must return text before VLM processing."
        )

    from areal.experimental.openai.vision_tokens import protect_vision_tokens

    text_processor, prompt_text, restore_ids = protect_vision_tokens(
        processor, tokenizer, messages, tools, chat_template_kwargs, prompt_text
    )
    processed = text_processor(
        text=[prompt_text],
        images=images,
        padding=False,
        return_tensors="pt",
        **({"images_kwargs": image_kwargs} if image_kwargs is not None else {}),
    )
    input_ids_tensor = processed.get("input_ids")
    if not torch.is_tensor(input_ids_tensor) or input_ids_tensor.ndim != 2:
        raise ValueError("The VLM processor must return 2D input_ids.")
    if input_ids_tensor.shape[0] != 1:
        raise ValueError(
            "AReaL agent rollout expects one processed prompt per interaction, "
            f"got batch size {input_ids_tensor.shape[0]}."
        )
    input_ids = input_ids_tensor[0].tolist()

    token_type_ids = processed.get("mm_token_type_ids")
    if token_type_ids is None:
        token_type_ids = processed.get("token_type_ids")
    if token_type_ids is None:
        image_id = getattr(processor, "image_token_id", None)
        mm_token_type_ids = [int(token == image_id) for token in input_ids]
    else:
        if not torch.is_tensor(token_type_ids) or token_type_ids.ndim != 2:
            raise ValueError("The VLM processor token type IDs must be 2D.")
        mm_token_type_ids = token_type_ids[0].tolist()
        if len(mm_token_type_ids) != len(input_ids):
            raise ValueError(
                "The VLM processor returned token type IDs that do not align "
                f"with input_ids: {len(mm_token_type_ids)} != {len(input_ids)}."
            )

    # Temporary escape IDs exist only inside HF preprocessing. They never enter
    # the model context, sampled trajectory, or training tensors.
    for marker_id in restore_ids:
        marker = str(text_processor.tokenizer.added_tokens_decoder[marker_id])
        if input_ids.count(marker_id) != prompt_text.count(marker):
            raise ValueError("VLM processor did not preserve visual text escapes")
    for index, token in enumerate(input_ids):
        if token in restore_ids:
            input_ids[index] = restore_ids[token]
            mm_token_type_ids[index] = 0

    multi_modal_input = {
        key: processed[key].detach().cpu()
        for key in ("pixel_values", "image_grid_thw", "video_grid_thw")
        if torch.is_tensor(processed.get(key))
    }
    if "pixel_values" not in multi_modal_input:
        raise ValueError(
            "The VLM processor did not return pixel_values for an image prompt."
        )
    return _PreparedPrompt(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        multi_modal_input=multi_modal_input,
        image_data=wire_image_data,
    )


def _record_response_parse(
    interaction: InteractionWithTokenLogpReward,
    *,
    output_text: str,
    tool_calls: list | None,
    tool_call_parse_failed: bool,
) -> None:
    """Record parser facts independently of the rollout's reward policy."""
    interaction.metadata = {
        **(interaction.metadata or {}),
        "response_parse": {
            "tool_call_parse_failed": tool_call_parse_failed,
            "has_content": bool(output_text.strip()),
            "has_tool_calls": bool(tool_calls),
        },
    }


def _align_tools_with_sglang(tools_list: list) -> list[dict]:
    """Round-trip tools through sglang's pydantic Tool model so the dicts
    fed to ``apply_chat_template`` byte-match what sglang's serving_chat
    produces on its own ``/v1/chat/completions`` path.

    The goal is behavioral parity with sglang's native route, so a
    trajectory served here stays reproducible on sglang's own endpoint.
    Without it the two paths render the ``tools`` block differently (field
    order and default-field presence, e.g. sglang's ``Function`` dumps
    ``strict: false`` while LiteLLM omits it). The prompt-token delta this
    causes is a symptom of the mismatch, not the thing being optimized.

    Assumptions this function cannot verify (see FIXME at the call sites):
    - Backend is sglang. Call sites only invoke this when the engine class
      name identifies sglang, so other backends are left unaligned.
    - The worker venv's sglang version matches the serving version; a skew in
      disaggregated deployments silently aligns to a stale tool format.

    Behaviour:
    - sglang not importable → log once, then still normalize shapes (dict
      conversion and flat→nested) and skip only the pydantic round-trip, so
      ``apply_chat_template`` always receives nested dicts.
    - Responses ``FunctionToolParam`` is flat (top-level ``name``/``parameters``
      and no ``function`` key); it is normalized to the nested Chat shape that
      both sglang's ``Tool`` model and ``apply_chat_template`` expect before
      validation.
    - per-tool validation failure → log + keep that single tool unchanged
      (partial alignment is still better than no alignment for the rest).
    - BaseModel inputs are handled via ``model_dump()`` first.
    """

    def _to_chat_format(t_dict: dict) -> dict:
        # Flat Responses FunctionToolParam → nested Chat shape. sglang's
        # Function model drops fields it doesn't declare (e.g. defer_loading),
        # so the dump still matches the chat-completions path. Chat tools
        # already nest under ``function`` and pass through unchanged.
        if (
            t_dict.get("type") == "function"
            and "function" not in t_dict
            and "name" in t_dict
        ):
            function = {k: v for k, v in t_dict.items() if k != "type"}
            return {"type": "function", "function": function}
        return t_dict

    _SglTool = None
    try:
        from sglang.srt.entrypoints.openai.protocol import Tool as _SglTool
    except Exception as e:
        if not getattr(_align_tools_with_sglang, "_warned_no_sglang", False):
            logger.warning(
                "_align_tools_with_sglang: sglang not importable (%s); tools "
                "block will diverge from sglang chat-completions path. "
                "Install sglang in the worker venv to fix this.",
                e,
            )
            _align_tools_with_sglang._warned_no_sglang = True  # type: ignore[attr-defined]
    aligned: list[dict] = []
    for t in tools_list:
        # Accept dict (TypedDict at runtime) and BaseModel.
        if isinstance(t, BaseModel):
            t_dict = t.model_dump()
        elif isinstance(t, Mapping):
            t_dict = dict(t)
        else:
            logger.warning(
                "_align_tools_with_sglang: tool of type %s is neither dict "
                "nor BaseModel; passing through unchanged.",
                type(t).__name__,
            )
            aligned.append(t)
            continue
        t_dict = _to_chat_format(t_dict)
        if _SglTool is None:
            aligned.append(t_dict)
            continue
        try:
            aligned.append(_SglTool(**t_dict).model_dump())
        except Exception as e:
            logger.warning(
                "_align_tools_with_sglang: pydantic Tool validation failed "
                "for tool %s (%s); passing through unchanged. This will "
                "cause partial drift from sglang chat-completions path.",
                t_dict.get("function", {}).get("name", "<unknown>"),
                e,
            )
            aligned.append(t_dict)
    return aligned


_DEFAULT_MAX_TOTAL_TOKENS = 32768


def _ensure_message_dict_list(
    name: str,
    value: list[Any],
) -> list[dict[str, Any]]:
    """Validate that ``value`` is a list of dictionaries or BaseModel objects.

    Args:
        name: Name of the argument being validated (for error messages).
        value: The list provided by the caller.

    Returns:
        A list containing only dictionaries. BaseModel objects are
        converted into their dictionary representation with
        `model_dump(exclude_none=True)`; dictionaries are preserved.

    Raises:
        TypeError: If ``value`` is not a list or an element cannot be converted to a dict.
    """

    if not isinstance(value, list):
        raise TypeError(
            f"{name} must be provided as a list, got {type(value).__name__}"
        )

    def _normalize(item: Any):
        # we should convert BaseModel first, because BaseModel is also Iterable
        if isinstance(item, BaseModel):
            return item.model_dump(exclude_none=True)
        elif isinstance(item, Mapping):
            return {k: _normalize(v) for k, v in item.items() if v is not None}
        elif (
            isinstance(item, Iterable)
            and not isinstance(item, str)
            and not isinstance(item, bytes)
            and not isinstance(item, bytearray)
        ):
            return [_normalize(sub_item) for sub_item in item]
        else:
            return item

    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if isinstance(item, dict) or isinstance(item, BaseModel):
            normalized.append(_normalize(item))
        else:
            raise TypeError(
                f"{name}[{index}] must be a dict or a BaseModel; got {type(item).__name__}"
            )
    return normalized


def _find_kth(lst: list, target, k: int) -> int:
    def target_indices():
        for i, char in enumerate(lst):
            if char == target:
                yield i

    gen = target_indices()
    try:
        result = -1
        for _ in range(k):
            result = next(gen)
        return result
    except StopIteration:
        return -1


# Regex for data URI: data:image/<subtype>;base64,<data>
_DATA_URI_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,(.+)$", re.DOTALL)


def _extract_images_from_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract image data from OpenAI-format messages.

    Scans message ``content`` lists for ``image_url`` content parts,
    preserves image data URIs (or raw URLs), and converts messages to a
    HuggingFace-compatible format for ``apply_chat_template``.

    Extraction preserves sources for backend forwarding by tokenizer-only clients.
    Local preprocessing with an HF processor accepts only inline base64 images;
    preserving a URL here does not make it supported by local preprocessing.

    Args:
        messages: Normalized list of message dicts (OpenAI format).

    Returns:
        A 3-tuple of:

        - **image_data** – list of image data URIs or raw URL strings for each image found.
        - **messages_for_tokenizer** – deep copy of *messages* where every
          ``{"type": "image_url", ...}`` part is replaced by
          ``{"type": "image"}`` so that HuggingFace VLM tokenizers insert
          the correct image-placeholder tokens.
        - **vision_messages_for_vllm** – deep copy of *messages* where
          ``image_url`` parts retain the ``image_url`` key but the ``url``
          value is replaced with a placeholder (the actual base64 data URI
          is injected later by the vLLM backend from *image_data*).
    """
    image_data: list[str] = []
    messages_for_tokenizer: list[dict[str, Any]] = []
    vision_messages_for_vllm: list[dict[str, Any]] = []

    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            messages_for_tokenizer.append(deepcopy(msg))
            vision_messages_for_vllm.append(deepcopy(msg))
            continue

        tok_parts: list[dict[str, Any]] = []
        vllm_parts: list[dict[str, Any]] = []

        for part in content:
            if not isinstance(part, dict):
                tok_parts.append(part)
                vllm_parts.append(deepcopy(part))
                continue

            if part.get("type") == "image_url":
                image_url_obj = part.get("image_url", {})
                url = (
                    image_url_obj.get("url", "")
                    if isinstance(image_url_obj, dict)
                    else ""
                )

                if not isinstance(url, str) or not url:
                    raise ValueError(
                        "image_url content part has an empty or missing URL. "
                        "Provide inline base64 image data in image_url.url. "
                        "HTTP(S) URLs are only supported for backend forwarding "
                        "by tokenizer-only clients."
                    )

                # Preserve the URI: bare JPEG base64 starts with "/" and can
                # otherwise be mistaken for an absolute path by the backend.
                image_data.append(url)

                tok_parts.append({"type": "image"})

                # vLLM backend injects actual data URI from req.image_data.
                vllm_parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": "placeholder"},
                    }
                )
            else:
                tok_parts.append(deepcopy(part))
                vllm_parts.append(deepcopy(part))

        tok_msg = {**msg, "content": tok_parts}
        vllm_msg = {**msg, "content": vllm_parts}
        messages_for_tokenizer.append(tok_msg)
        vision_messages_for_vllm.append(vllm_msg)

    return image_data, messages_for_tokenizer, vision_messages_for_vllm


def _is_sglang_backend(engine: TRolloutEngine) -> bool:
    """Recognize configured engines, legacy SGLang engines, and v2 bridges."""
    backend = getattr(getattr(engine, "config", None), "backend", "")
    if isinstance(backend, str) and backend:
        return backend.split(":", maxsplit=1)[0].lower() == "sglang"
    return any(
        "sglang" in type(impl).__name__.lower()
        for impl in (engine, getattr(engine, "backend", None))
    )


def _validate_multimodal_agent_backend(
    engine: TRolloutEngine,
    image_data: list[str],
    require_multimodal_processor: bool,
) -> None:
    """Reject unsupported trainable multimodal agent backends."""
    if not image_data or not require_multimodal_processor:
        return

    backend = getattr(getattr(engine, "config", None), "backend", "")
    backend_name = (
        backend.split(":", maxsplit=1)[0].lower()
        if isinstance(backend, str) and backend
        else type(engine).__name__.lower()
    )
    # v2 InfBridge keeps the concrete backend on .backend, without engine.config.
    backend_impl = getattr(engine, "backend", None)
    if "vllm" in backend_name or "vllm" in type(backend_impl).__name__.lower():
        raise ValueError(
            "Multimodal agent trajectories are currently supported only with "
            "the SGLang rollout backend; vLLM support is deferred."
        )


def _convert_tool_output_format(
    item: dict,
) -> ChatCompletionToolMessageParam | dict:
    """Convert custom tool output format to standard chat template format.

    Converts openai.types.responses.response_input_item_param.FunctionCallOutput
    to openai.types.chat.ChatCompletionToolMessageParam.

    Args:
        item: Input dict, could be FunctionCallOutput from openai-agents SDK
            with format: {'call_id': str, 'output': str, 'type': 'function_call_output'}

    Returns:
        ChatCompletionToolMessageParam (TypedDict) with format:
        {'role': 'tool', 'content': str, 'tool_call_id': str}
        or the original dict if conversion is not needed.
    """
    if (
        isinstance(item, dict)
        and "output" in item
        and item.get("type") == "function_call_output"
    ):
        converted = {
            "role": "tool",
            "content": item["output"],
        }
        # Add tool_call_id if present
        if "call_id" in item:
            converted["tool_call_id"] = item["call_id"]
        return converted
    return item


def _build_messages_list(item: dict) -> list[dict]:
    """Convert a Responses API input item into Chat Completions message dicts.

    Handles ``output_text``, ``input_text``, ``input_image``, and
    ``function_call_output`` content types.  When the item contains at
    least one ``input_image`` part the returned message keeps a ``list``
    content value (multimodal); otherwise each text part produces its own
    flat ``{"role": …, "content": "…"}`` message.

    Args:
        item: A single normalised Responses-API input item (dict form of
            :class:`ResponseInputItemParam`).

    Returns:
        One or more Chat-Completions-style message dicts.

    Raises:
        ValueError: On unsupported content types, non-dict content parts,
            or ``input_image`` items that lack an ``image_url`` value.
    """
    messages_list: list[dict] = []
    if "content" in item:
        if isinstance(item["content"], str):
            messages_list.append(
                {"role": item["role"], "content": item["content"]},
            )
        elif isinstance(item["content"], Iterable):
            content_parts: list[dict] = []
            has_multimodal = False
            for content in item["content"]:
                if not isinstance(content, dict):
                    raise ValueError("Unsupported content format")
                ctype = content.get("type", "")
                if ctype == "output_text" and "text" in content:
                    content_parts.append({"type": "text", "text": content["text"]})
                elif ctype == "input_text" and "text" in content:
                    content_parts.append({"type": "text", "text": content["text"]})
                elif ctype == "input_image":
                    has_multimodal = True
                    image_url = content.get("image_url", "")
                    if not image_url:
                        raise ValueError(
                            "input_image content part requires a non-empty "
                            "'image_url' field; file_id-only images are not "
                            "supported."
                        )
                    image_url_dict: dict[str, Any] = {"url": image_url}
                    if "detail" in content:
                        image_url_dict["detail"] = content["detail"]
                    content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": image_url_dict,
                        }
                    )
                else:
                    raise ValueError(f"Unsupported content format: {ctype}")
            if has_multimodal:
                messages_list.append({"role": item["role"], "content": content_parts})
            else:
                for cp in content_parts:
                    messages_list.append(
                        {"role": item["role"], "content": cp["text"]},
                    )
        else:
            raise ValueError("Unsupported input item format")
    else:
        # Convert tool output format if needed
        converted = _convert_tool_output_format(item)
        messages_list.append(deepcopy(converted))
    return messages_list


def _resolve_max_total_tokens(
    prompt_len: int,
    max_new_tokens: int,
    engine_max_tokens: int | None,
) -> int:
    # Fall back to a fixed context-length ceiling when the deployment does not
    # configure engine_max_tokens, so a large client max_tokens cannot push
    # prompt + generation past the backend model's context window.
    cap = engine_max_tokens or _DEFAULT_MAX_TOTAL_TOKENS
    return min(prompt_len + max_new_tokens, cap)


def _parse_tool_call_arguments(messages: list[dict]) -> list[dict]:
    """Return a new message list with tool_call arguments parsed from JSON strings
    to dicts. Some chat templates (e.g. GLM-5.1) iterate over arguments with
    .items(), which fails when arguments is a JSON string per OpenAI API convention.

    Only creates new dicts where modifications are needed; unaffected messages
    are shared with the input list to avoid expensive deep copies.
    """
    result = []
    for msg in messages:
        tool_calls = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not tool_calls:
            result.append(msg)
            continue
        new_tool_calls = []
        modified = False
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if fn is None:
                new_tool_calls.append(tc)
                continue
            args = fn.get("arguments")
            if isinstance(args, str):
                try:
                    parsed = json.loads(args)
                    tc = {**tc, "function": {**fn, "arguments": parsed}}
                    modified = True
                except (json.JSONDecodeError, TypeError):
                    pass
            new_tool_calls.append(tc)
        if modified:
            result.append({**msg, "tool_calls": new_tool_calls})
        else:
            result.append(msg)
    return result


def concat_prompt_token_ids_with_parent(
    message_list: list[dict],
    parent: InteractionWithTokenLogpReward | None,
    tokenizer: "PreTrainedTokenizerFast",
    tools: Iterable[ChatCompletionToolParam] | None = None,
    extra_body: Body = {},
) -> list[int]:
    """
    Concatenate prompt token IDs with parent interaction's tokens.
    """
    prompt_token_ids, _, _ = _concat_prompt_token_ids_with_parent(
        message_list=message_list,
        parent=parent,
        tokenizer=tokenizer,
        tools=tools,
        extra_body=extra_body,
    )
    return prompt_token_ids


def _concat_prompt_token_ids_with_parent(
    message_list: list[dict],
    parent: InteractionWithTokenLogpReward | None,
    tokenizer: "PreTrainedTokenizerFast",
    tools: Iterable[ChatCompletionToolParam] | None = None,
    extra_body: Body = {},
    full_prompt_token_ids: list[int] | None = None,
) -> tuple[list[int], int, int]:
    """Return concat prompt IDs, full-prompt cutoff, and parent-prefix length.

    ``full_prompt_token_ids`` lets multimodal callers provide processor-expanded
    prompt IDs while preserving the existing parent-token concatenation rules.
    """
    parent_tokens: list[int] = []
    all_message_list: list[dict] = []
    eos_token_id = tokenizer.eos_token_id
    # Parent and child templates must see the same tools, including iterators.
    tools = list(tools) if tools is not None else None

    parent_eos_num = 0
    if parent is not None:
        if parent.model_response is None:
            raise ValueError("Parent interaction has no model_response.")
        # Preserve every sampled action, including PAD and repeated stop tokens:
        # the parent's logprobs and loss mask will be inherited at these indices.
        parent_tokens = (
            parent.model_response.input_tokens + parent.model_response.output_tokens
        )
        all_message_list += parent.messages if parent.messages is not None else []
        all_message_list += (
            parent.output_message_list if parent.output_message_list is not None else []
        )

        # Close a PAD-ended, truncated, aborted, or empty assistant turn. This
        # synthetic token belongs to the child's prompt and receives loss_mask=0.
        if (
            not parent.model_response.output_tokens
            or parent.model_response.output_tokens[-1] != eos_token_id
        ):
            parent_tokens.append(eos_token_id)

        # Locate the new messages using canonical template boundaries, rather
        # than raw sampled EOS counts. Multiple sampled stop tokens must not
        # consume a later message's boundary, including in subsequent turns.
        parent_template_tokens = apply_chat_template(
            tokenizer,
            _parse_tool_call_arguments(all_message_list),
            tools=tools,
            add_generation_prompt=False,
            tokenize=True,
            **extra_body.get("chat_template_kwargs", {}),
        )
        parent_eos_num = parent_template_tokens.count(eos_token_id)
        if parent_eos_num == 0:
            raise RuntimeError(
                "Failed to align child tokens with parent tokens in concat prompt: "
                "the parent chat template contains no EOS boundaries."
            )

    all_message_list += message_list
    all_message_list = _parse_tool_call_arguments(all_message_list)

    if full_prompt_token_ids is None:
        all_tokens = apply_chat_template(
            tokenizer,
            all_message_list,
            tools=tools,
            add_generation_prompt=True,
            tokenize=True,
            **extra_body.get("chat_template_kwargs", {}),
        )
    else:
        all_tokens = full_prompt_token_ids
    if parent_eos_num > 0:
        child_tokens_truncate_idx = _find_kth(all_tokens, eos_token_id, parent_eos_num)
        if child_tokens_truncate_idx == -1 or child_tokens_truncate_idx + 1 >= len(
            all_tokens
        ):
            raise RuntimeError(
                f"Failed to align child tokens with parent tokens in concat prompt."
                f"Find child_truncate_idx at {child_tokens_truncate_idx}, "
                f"parent_eos_num: {parent_eos_num}, "
                f"all_tokens eos count: {all_tokens.count(eos_token_id)}"
            )
    else:
        child_tokens_truncate_idx = -1

    prompt_token_ids = parent_tokens + all_tokens[child_tokens_truncate_idx + 1 :]
    return prompt_token_ids, child_tokens_truncate_idx, len(parent_tokens)


async def _prepare_prompt(
    *,
    tokenizer: "PreTrainedTokenizerFast",
    processor: "ProcessorMixin | None",
    tokenizer_messages: list[dict[str, Any]],
    concat_messages: list[dict[str, Any]],
    image_data: list[str],
    parent: InteractionWithTokenLogpReward | None,
    chat_template_type: str,
    tools: Iterable[ChatCompletionToolParam] | None,
    extra_body: Body,
    require_multimodal_processor: bool = False,
    processor_cache: ProcessorCallCache | None = None,
    align_sglang_images: bool = False,
) -> _PreparedPrompt:
    """Prepare text or multimodal prompt data for one agent interaction."""
    chat_template_kwargs = extra_body.get("chat_template_kwargs", {})
    processed_prompt: _PreparedPrompt | None = None
    if image_data and processor is None and require_multimodal_processor:
        raise ValueError(
            "Image inputs require a multimodal processor, but no processor is "
            "available for this rollout model."
        )
    if image_data and processor is not None:
        # Resolve the switch before looking up cached prompts so disabling
        # alignment cannot reuse tensors produced by the SGLang policy.
        align_sglang_images = align_sglang_images and sglang_image_alignment_enabled()

        def process_prompt() -> _PreparedPrompt:
            prompt = _process_multimodal_prompt(
                processor,
                tokenizer,
                tokenizer_messages,
                image_data,
                tools,
                chat_template_kwargs,
                align_sglang_images=align_sglang_images,
                processor_cache=processor_cache,
            )
            if processor_cache is not None:
                prompt = _share_multimodal_tensors(
                    prompt, processor_cache, processor, image_data
                )
            return prompt

        if processor_cache is None:
            processed_prompt = await asyncio.to_thread(process_prompt)
        else:
            cache_key = processor_cache.make_key(
                "openai_multimodal",
                align_sglang_images,
                (
                    os.environ.get("SGLANG_VLM_QWEN_LIMIT_PIXEL", "false"),
                    os.environ.get("SGLANG_RESIZE_RESAMPLE", ""),
                )
                if align_sglang_images
                else None,
                id(processor),
                id(tokenizer),
                tokenizer_messages,
                image_data,
                tools,
                chat_template_kwargs,
            )
            cached_prompt = await processor_cache.aget_or_compute(
                cache_key,
                process_prompt,
            )
            processed_prompt = cached_prompt.copy_for_consumer()

    if chat_template_type == "hf":
        input_ids = (
            processed_prompt.input_ids
            if processed_prompt is not None
            else apply_chat_template(
                tokenizer,
                tokenizer_messages,
                tools=tools,
                add_generation_prompt=True,
                tokenize=True,
                **chat_template_kwargs,
            )
        )
        if processor is None:
            return _PreparedPrompt(input_ids=input_ids)
        return _PreparedPrompt(
            input_ids=input_ids,
            mm_token_type_ids=(
                processed_prompt.mm_token_type_ids
                if processed_prompt is not None
                else [0] * len(input_ids)
            ),
            multi_modal_input=(
                processed_prompt.multi_modal_input
                if processed_prompt is not None
                else {}
            ),
            image_data=(
                processed_prompt.image_data if processed_prompt is not None else None
            ),
        )

    if chat_template_type != "concat":
        raise RuntimeError(f"Unsupported chat_template_type {chat_template_type}")

    input_ids, cutoff, parent_prefix_len = _concat_prompt_token_ids_with_parent(
        concat_messages,
        parent,
        tokenizer,
        tools=tools,
        extra_body=extra_body,
        full_prompt_token_ids=(
            processed_prompt.input_ids if processed_prompt is not None else None
        ),
    )
    if processor is None:
        return _PreparedPrompt(input_ids=input_ids)

    if processed_prompt is None:
        return _PreparedPrompt(
            input_ids=input_ids,
            mm_token_type_ids=[0] * len(input_ids),
            multi_modal_input={},
        )

    parent_mm_token_type_ids: list[int] = []
    if parent is not None:
        if parent.model_response is None or parent.mm_token_type_ids is None:
            raise ValueError(
                "A multimodal concat parent must contain model response and token "
                "type IDs."
            )
        parent_mm_token_type_ids = list(parent.mm_token_type_ids)
        parent_suffix_len = parent_prefix_len - len(parent_mm_token_type_ids)
        if parent_suffix_len < 0:
            raise ValueError(
                "The multimodal concat parent token type IDs exceed its token prefix."
            )
        parent_mm_token_type_ids.extend([0] * parent_suffix_len)

    mm_token_type_ids = (
        parent_mm_token_type_ids + processed_prompt.mm_token_type_ids[cutoff + 1 :]
    )
    if len(mm_token_type_ids) != len(input_ids):
        raise ValueError(
            "Multimodal concat token type IDs do not align with prompt input IDs: "
            f"{len(mm_token_type_ids)} != {len(input_ids)}."
        )
    return _PreparedPrompt(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        multi_modal_input=processed_prompt.multi_modal_input,
        image_data=processed_prompt.image_data,
    )


class AsyncCompletionsWithReward(BaseAsyncCompletions):
    """Extended AsyncCompletions that adds caching and reward functionality."""

    # Class-level set to track which parameters have been warned about
    # (shared across all instances)
    _warned_parameters: set[str] = set()

    def __init__(
        self,
        client,
        engine: TRolloutEngine,
        tokenizer: "PreTrainedTokenizerFast",
        processor: "ProcessorMixin | None",
        cache: InteractionCache,
        tool_call_parser: str,
        reasoning_parser: str,
        engine_max_tokens: int | None = None,
        chat_template_type: str = "hf",
        lora_name: str = "",
        require_multimodal_processor: bool = False,
        tool_call_parser_allow_recovery: bool = True,
    ):
        super().__init__(client)
        self.engine = engine
        self.tokenizer = tokenizer
        self.processor = processor
        self.tool_call_parser = tool_call_parser
        self.tool_call_parser_allow_recovery = tool_call_parser_allow_recovery
        self.reasoning_parser = reasoning_parser
        self._cache = cache
        self.engine_max_tokens = engine_max_tokens
        self.chat_template_type = chat_template_type
        self.lora_name = lora_name
        self.require_multimodal_processor = require_multimodal_processor

    def _build_chat_completion(
        self,
        completion_id: str,
        current_time: int,
        model: str,
        output_text: str,
        tool_calls: list | None,
        response: ModelResponse,
        reasoning_text: str = "",
    ) -> tuple[ChatCompletion, ChatCompletionMessage]:
        """Build ChatCompletion and ChatCompletionMessage objects.

        Args:
            completion_id: Unique identifier for the completion.
            current_time: Unix timestamp for the completion creation time.
            output_text: The generated text output.
            tool_calls: List of tool calls, or None if no tool calls.
            response: The ModelResponse from the inference engine.
            reasoning_text: Reasoning returned separately from the answer.

        Returns:
            A tuple of (ChatCompletion, ChatCompletionMessage).
        """
        output_message = ChatCompletionMessage(
            content=output_text,
            role="assistant",
            # For all empty tool calls, set tool_calls=None
            tool_calls=tool_calls or None,
            **({"reasoning_content": reasoning_text} if reasoning_text else {}),
        )
        chat_completion = ChatCompletion(
            id=completion_id,
            choices=[
                Choice(
                    finish_reason=response.stop_reason,
                    index=0,
                    logprobs=None,  # For simplicity
                    message=output_message,
                )
            ],
            created=current_time,
            model=model,
            object="chat.completion",
            service_tier=None,
            system_fingerprint=None,
            usage=CompletionUsage(
                completion_tokens=len(response.output_tokens),
                prompt_tokens=len(response.input_tokens),
                total_tokens=len(response.input_tokens) + len(response.output_tokens),
            ),
        )
        return chat_completion, output_message

    @overload
    async def create(
        self,
        *,
        messages: Iterable[ChatCompletionMessageParam],
        stream: Literal[True],
        model: str | NotGiven = NOT_GIVEN,
        frequency_penalty: float | None | NotGiven = NOT_GIVEN,
        max_completion_tokens: int | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = NOT_GIVEN,
        max_total_tokens: int | None | NotGiven = NOT_GIVEN,
        metadata: Metadata | None | NotGiven = NOT_GIVEN,
        n: int | None | NotGiven = NOT_GIVEN,
        seed: int | None | NotGiven = NOT_GIVEN,
        stop: str | None | list[str] | None | NotGiven = NOT_GIVEN,
        store: bool | None | NotGiven = NOT_GIVEN,
        temperature: float | None | NotGiven = NOT_GIVEN,
        tool_choice: ChatCompletionToolChoiceOptionParam | NotGiven = NOT_GIVEN,
        tools: Iterable[ChatCompletionToolParam] | NotGiven = NOT_GIVEN,
        top_k: int | None | NotGiven = NOT_GIVEN,
        top_p: float | None | NotGiven = NOT_GIVEN,
        extra_body: Body | None = None,
        areal_cache: InteractionCache | None = None,
        processor_cache: ProcessorCallCache | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[ChatCompletionChunk, None]: ...

    @overload
    async def create(
        self,
        *,
        messages: Iterable[ChatCompletionMessageParam],
        model: str | NotGiven = NOT_GIVEN,
        stream: Literal[False] | NotGiven = NOT_GIVEN,
        frequency_penalty: float | None | NotGiven = NOT_GIVEN,
        max_completion_tokens: int | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = NOT_GIVEN,
        max_total_tokens: int | None | NotGiven = NOT_GIVEN,
        metadata: Metadata | None | NotGiven = NOT_GIVEN,
        n: int | None | NotGiven = NOT_GIVEN,
        seed: int | None | NotGiven = NOT_GIVEN,
        stop: str | None | list[str] | None | NotGiven = NOT_GIVEN,
        store: bool | None | NotGiven = NOT_GIVEN,
        temperature: float | None | NotGiven = NOT_GIVEN,
        tool_choice: ChatCompletionToolChoiceOptionParam | NotGiven = NOT_GIVEN,
        tools: Iterable[ChatCompletionToolParam] | NotGiven = NOT_GIVEN,
        top_k: int | None | NotGiven = NOT_GIVEN,
        top_p: float | None | NotGiven = NOT_GIVEN,
        extra_body: Body | None = None,
        areal_cache: InteractionCache | None = None,
        processor_cache: ProcessorCallCache | None = None,
        **kwargs: Any,
    ) -> ChatCompletion: ...

    async def create(
        self,
        *,
        messages: Iterable[ChatCompletionMessageParam],
        model: str | NotGiven = NOT_GIVEN,
        stream: bool | NotGiven = NOT_GIVEN,
        frequency_penalty: float | None | NotGiven = NOT_GIVEN,
        max_completion_tokens: int | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = NOT_GIVEN,
        max_total_tokens: int | None | NotGiven = NOT_GIVEN,
        metadata: Metadata | None | NotGiven = NOT_GIVEN,
        n: int | None | NotGiven = NOT_GIVEN,
        seed: int | None | NotGiven = NOT_GIVEN,
        stop: str | None | list[str] | None | NotGiven = NOT_GIVEN,
        store: bool | None | NotGiven = NOT_GIVEN,
        temperature: float | None | NotGiven = NOT_GIVEN,
        tool_choice: ChatCompletionToolChoiceOptionParam | NotGiven = NOT_GIVEN,
        tools: Iterable[ChatCompletionToolParam] | NotGiven = NOT_GIVEN,
        top_k: int | None | NotGiven = NOT_GIVEN,
        top_p: float | None | NotGiven = NOT_GIVEN,
        extra_body: Body | None = None,
        areal_cache: InteractionCache | None = None,
        processor_cache: ProcessorCallCache | None = None,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncGenerator[ChatCompletionChunk, None]:
        """Override create method to use AReaL engine and cache responses."""

        is_streaming = not is_omitted(stream) and stream is True
        response_model = "default" if is_omitted(model) else str(model)

        # Extract and validate supported parameters
        cache, interaction = None, None
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:29]}"
        if not isinstance(messages, Iterable):
            raise TypeError(
                "messages must be provided as an iterable of dictionaries or BaseModel instances."
            )
        if not is_omitted(n) and n != 1:
            raise NotImplementedError("n != 1 is not supported yet")
        n = 1

        messages_list_raw = list(messages)
        if not messages_list_raw:
            raise ValueError("messages cannot be empty")
        messages_list = _ensure_message_dict_list(
            "messages",
            messages_list_raw,
        )
        if extra_body is None:
            extra_body = {}

        image_data, messages_for_tokenizer, vision_messages_for_vllm = (
            _extract_images_from_messages(messages_list)
        )
        _validate_multimodal_agent_backend(
            self.engine,
            image_data,
            self.require_multimodal_processor,
        )
        has_images = len(image_data) > 0

        # Convert response to OpenAI format
        current_time = int(datetime.datetime.now().timestamp())
        # Add interaction to cache, resolve parent relationship according to input messages
        if is_omitted(store) or store:
            # Cache the completion with its input messages
            cache = areal_cache if areal_cache is not None else self._cache
            if completion_id in cache:
                raise ValueError(f"Completion {completion_id} already exists in cache")
            interaction = InteractionWithTokenLogpReward(
                messages=deepcopy(messages_list),  # Store a copy of the input messages
                chat_template_type=self.chat_template_type,
            )
            cache[completion_id] = interaction

        # Convert messages to prompt format
        tools_list = None
        if not is_omitted(tools):
            if not isinstance(tools, Iterable):
                raise TypeError("tools must be an iterable of ChatCompletionToolParam")
            tools_list = list(tools)
            # FIXME: alignment targets sglang's rendering, so it is only
            # correct for an sglang backend. Apply it only when the engine is
            # positively identified as sglang (by class name); any other
            # backend is left unaligned to avoid aligning to the wrong format
            # or a misleading "install sglang" hint. A proper fix gates on a
            # backend identifier exposed by the engine.
            # See docs/en/tutorial/online_proxy.md.
            if "sglang" in type(self.engine).__name__.lower():
                tools_list = _align_tools_with_sglang(tools_list)

        tokenizer_messages = messages_for_tokenizer if has_images else messages_list
        tokenizer_messages = _parse_tool_call_arguments(tokenizer_messages)
        concat_messages = (
            interaction.remaining_messages if interaction is not None else messages_list
        )
        if has_images:
            _, concat_messages, _ = _extract_images_from_messages(concat_messages)
        concat_messages = _parse_tool_call_arguments(concat_messages)
        prepared_prompt = await _prepare_prompt(
            tokenizer=self.tokenizer,
            processor=self.processor,
            tokenizer_messages=tokenizer_messages,
            concat_messages=concat_messages,
            image_data=image_data,
            parent=interaction.parent if interaction is not None else None,
            chat_template_type=self.chat_template_type,
            tools=tools_list,
            extra_body=extra_body,
            require_multimodal_processor=self.require_multimodal_processor,
            processor_cache=processor_cache,
            align_sglang_images=_is_sglang_backend(self.engine),
        )
        prompt_token_ids = prepared_prompt.input_ids
        if interaction is not None and self.processor is not None:
            interaction.prompt_token_ids = list(prompt_token_ids)
            interaction.mm_token_type_ids = prepared_prompt.mm_token_type_ids
            interaction.multi_modal_input = prepared_prompt.multi_modal_input

        temp = 1.0 if is_omitted(temperature) else (temperature or 0.0)
        if not is_omitted(max_tokens):
            # NOTE: support deprecated `max_tokens` usage.
            if not is_omitted(max_completion_tokens):
                if (
                    interaction is not None
                    and cache is not None
                    and completion_id in cache
                ):
                    # Remove the interaction from cache on failure
                    del cache[completion_id]
                raise ValueError(
                    "max_tokens and max_completion_tokens cannot be set at the same time. "
                    "max_tokens has been deprecated. Please use max_completion_tokens instead. "
                    "To set the total max tokens, please use max_total_tokens instead."
                )
            # NOTE (2025-12-09): the usage of max_tokens has been changed.
            max_completion_tokens = max_tokens

        max_total_tokens_final = None
        if not is_omitted(max_total_tokens):
            max_total_tokens_final = max_total_tokens
        if self.engine_max_tokens is not None:
            if max_total_tokens_final is None:
                max_total_tokens_final = self.engine_max_tokens
            else:
                max_total_tokens_final = min(
                    max_total_tokens_final, self.engine_max_tokens
                )

        max_new_tokens = None
        if max_total_tokens_final is not None:
            max_new_tokens = max_total_tokens_final - len(prompt_token_ids)
            if max_new_tokens <= 0:
                if (
                    interaction is not None
                    and cache is not None
                    and completion_id in cache
                ):
                    # Remove the interaction from cache on failure
                    del cache[completion_id]
                raise ContextLengthExceededError(
                    f"len of prompt tokens {len(prompt_token_ids)} exceeds max_total_tokens {max_total_tokens_final}"
                )
        if not is_omitted(max_completion_tokens):
            if max_new_tokens is None:
                max_new_tokens = max_completion_tokens
            else:
                max_new_tokens = min(max_new_tokens, max_completion_tokens)
        if max_new_tokens is None:
            max_new_tokens = 512  # Default value
            logger.warning(
                "Neither max_tokens nor max_completion_tokens is set; "
                "defaulting max_new_tokens to 512."
            )

        top_p_val = 1.0 if is_omitted(top_p) else (top_p or 1.0)
        top_k_val = int(1e8) if is_omitted(top_k) or top_k is None else int(top_k)
        stop_tokens = None if is_omitted(stop) else stop

        # Since the concat logic cannot properly handle stop tokens yet, so we remove stop here.
        if stop_tokens is not None and self.chat_template_type == "concat":
            logger.warning(
                "stop tokens are not supported in concat mode yet; ignoring stop tokens."
            )
            stop_tokens = None

        if stop_tokens is not None and not isinstance(stop_tokens, list):
            stop_tokens = [stop_tokens]

        if is_omitted(frequency_penalty):
            frequency_penalty = 0.0

        # Create generation config
        gconfig = GenerationHyperparameters(
            n_samples=n,
            temperature=temp,
            max_new_tokens=max_new_tokens,
            max_tokens=_resolve_max_total_tokens(
                prompt_len=len(prompt_token_ids),
                max_new_tokens=max_new_tokens,
                engine_max_tokens=self.engine_max_tokens,
            ),
            top_p=top_p_val,
            top_k=top_k_val,
            stop=stop_tokens,
            greedy=temp == 0,
            frequency_penalty=frequency_penalty,
            lora_name=self.lora_name,
            seed=None if is_omitted(seed) else seed,
            stop_token_ids=list(
                set([self.tokenizer.eos_token_id, self.tokenizer.pad_token_id])
            ),
        )

        from areal.utils.sglang_image import image_prompt_metadata

        request_metadata = image_prompt_metadata(
            metadata if not is_omitted(metadata) else {},
            prompt_token_ids,
            prepared_prompt.mm_token_type_ids if has_images else None,
            image_data
            if has_images and sglang_qwen_image_kwargs(self.processor) is not None
            else None,
            self.processor,
        )
        model_request = ModelRequest(
            input_ids=prompt_token_ids,
            gconfig=gconfig,
            rid=str(uuid.uuid4()),
            metadata=request_metadata,
            tokenizer=self.tokenizer,
            processor=self.processor,
            image_data=(prepared_prompt.image_data or image_data)
            if has_images
            else None,
            vision_msg_vllm=([vision_messages_for_vllm] if has_images else None),
        )

        # Call inference engine
        response = await self.engine.agenerate(model_request)
        output_text = self.tokenizer.decode(response.output_tokens_without_stop)
        reasoning_prefilled = (
            not self.tool_call_parser_allow_recovery
            and self.tool_call_parser == "qwen3_coder"
            and bool(self.reasoning_parser)
            and _prompt_prefills_reasoning(self.tokenizer, prompt_token_ids)
        )
        # Parse raw output first: prefilled Qwen thinking may enter a tool call
        # without emitting </think>. Splitting first would swallow that call.
        tool_calls = None
        invalid_tool_call_error: InvalidToolCallError | None = None
        tool_call_parse_failed = False
        try:
            if (is_omitted(tool_choice) or tool_choice != "none") and tools_list:
                tool_calls, output_text, response.stop_reason = process_tool_calls(
                    output_text,
                    tools_list,
                    self.tool_call_parser,
                    self.reasoning_parser,
                    response.stop_reason,
                    tokenizer=self.tokenizer,
                    tool_call_parser_allow_recovery=self.tool_call_parser_allow_recovery,
                    reasoning_prefilled=reasoning_prefilled,
                )
        except InvalidToolCallError as e:
            invalid_tool_call_error = e
            tool_call_parse_failed = True
        except json.JSONDecodeError as e:
            tool_call_parse_failed = True
            logger.warning(
                f"Failed to parse tool calls from output text: {e}, output_text:\n"
                f"{output_text}"
            )

        reasoning_text, output_text = split_reasoning(
            output_text,
            self.reasoning_parser,
            force_reasoning=reasoning_prefilled
            or _force_reasoning_from_chat_template_kwargs(
                extra_body.get("chat_template_kwargs")
            ),
        )
        if interaction is not None:
            _record_response_parse(
                interaction,
                output_text=output_text,
                tool_calls=tool_calls,
                tool_call_parse_failed=tool_call_parse_failed,
            )

        # If streaming is requested, return an async generator
        if is_streaming:
            # Update cache BEFORE returning the generator to ensure the interaction
            # is recorded even if the generator is never iterated. This is critical
            # because LiteLLM's streaming adapter generates initial chunks (e.g.,
            # message_start, content_block_start) before iterating the original
            # generator, so if the client disconnects early, the cache update
            # code inside the generator would never execute.
            if interaction is not None:
                chat_completion, output_message = self._build_chat_completion(
                    completion_id=completion_id,
                    current_time=current_time,
                    model=response_model,
                    output_text=output_text,
                    tool_calls=tool_calls,
                    response=response,
                    reasoning_text=reasoning_text,
                )
                # Retry cleanup may have removed this interaction while the
                # generation was in flight. Finish its response without
                # looking it up again or restoring an orphan to the cache.
                interaction.completion = chat_completion
                interaction.model_response = response
                interaction.output_message_list = [
                    output_message.model_dump(exclude_none=True)
                ]
            if invalid_tool_call_error is not None:
                raise invalid_tool_call_error
            return self._create_stream(
                completion_id=completion_id,
                current_time=current_time,
                model=response_model,
                reasoning_text=reasoning_text,
                output_text=output_text,
                tool_calls=tool_calls,
                response=response,
            )

        # Create proper ChatCompletion object with all required fields
        chat_completion, output_message = self._build_chat_completion(
            completion_id=completion_id,
            current_time=current_time,
            model=response_model,
            output_text=output_text,
            tool_calls=tool_calls,
            response=response,
            reasoning_text=reasoning_text,
        )

        if interaction is not None:
            interaction.completion = chat_completion
            interaction.model_response = response
            interaction.output_message_list = [
                output_message.model_dump(exclude_none=True)
            ]
        if invalid_tool_call_error is not None:
            raise invalid_tool_call_error
        return chat_completion

    async def _create_stream(
        self,
        completion_id: str,
        current_time: int,
        model: str,
        output_text: str,
        tool_calls: list | None,
        response: ModelResponse,
        reasoning_text: str = "",
    ) -> AsyncGenerator[ChatCompletionChunk, None]:
        """Generate streaming ChatCompletionChunk objects.

        Since Inference engine doesn't support true streaming, we simulate it by
        yielding the complete response as chunks.

        Note: Cache is updated by the caller (AsyncCompletionsWithReward.create)
        before this generator is created, to ensure the interaction is recorded
        even if the generator is never iterated.
        """
        try:
            # First chunk: role
            yield ChatCompletionChunk(
                id=completion_id,
                choices=[
                    ChunkChoice(
                        delta=ChoiceDelta(role="assistant", content=""),
                        index=0,
                        finish_reason=None,
                    )
                ],
                created=current_time,
                model=model,
                object="chat.completion.chunk",
            )

            # Content chunks - yield the full text as one chunk
            # (In a true streaming implementation, this would be broken into smaller pieces)
            if reasoning_text:
                yield ChatCompletionChunk(
                    id=completion_id,
                    choices=[
                        ChunkChoice(
                            delta=ChoiceDelta(**{"reasoning_content": reasoning_text}),
                            index=0,
                            finish_reason=None,
                        )
                    ],
                    created=current_time,
                    model=model,
                    object="chat.completion.chunk",
                )

            if output_text:
                yield ChatCompletionChunk(
                    id=completion_id,
                    choices=[
                        ChunkChoice(
                            delta=ChoiceDelta(content=output_text),
                            index=0,
                            finish_reason=None,
                        )
                    ],
                    created=current_time,
                    model=model,
                    object="chat.completion.chunk",
                )

            # Tool calls chunks (if any)
            # Split each tool call into two chunks (name then arguments) to
            # match standard OpenAI streaming behavior. LiteLLM's Anthropic
            # streaming adapter treats the first chunk with a function name as
            # a content_block_start trigger and discards the processed delta
            # from that same chunk. If name and arguments are combined in a
            # single chunk, the arguments are lost and Anthropic clients see
            # input={}.
            if tool_calls:
                for idx, tool_call in enumerate(tool_calls):
                    tool_call = cast(ChatCompletionMessageFunctionToolCall, tool_call)
                    # Chunk 1: name + id, with empty arguments.
                    yield ChatCompletionChunk(
                        id=completion_id,
                        choices=[
                            ChunkChoice(
                                delta=ChoiceDelta(
                                    tool_calls=[
                                        ChoiceDeltaToolCall(
                                            index=idx,
                                            id=tool_call.id,
                                            type="function",
                                            function=ChoiceDeltaToolCallFunction(
                                                name=tool_call.function.name,
                                                arguments="",
                                            ),
                                        )
                                    ]
                                ),
                                index=0,
                                finish_reason=None,
                            )
                        ],
                        created=current_time,
                        model=model,
                        object="chat.completion.chunk",
                    )
                    # Chunk 2: arguments only, emitted as input_json_delta by
                    # Anthropic adapters after the tool_use block has started.
                    yield ChatCompletionChunk(
                        id=completion_id,
                        choices=[
                            ChunkChoice(
                                delta=ChoiceDelta(
                                    tool_calls=[
                                        ChoiceDeltaToolCall(
                                            index=idx,
                                            function=ChoiceDeltaToolCallFunction(
                                                arguments=tool_call.function.arguments,
                                            ),
                                        )
                                    ]
                                ),
                                index=0,
                                finish_reason=None,
                            )
                        ],
                        created=current_time,
                        model=model,
                        object="chat.completion.chunk",
                    )

            # Final chunk with finish_reason and usage
            yield ChatCompletionChunk(
                id=completion_id,
                choices=[
                    ChunkChoice(
                        delta=ChoiceDelta(),
                        index=0,
                        finish_reason=response.stop_reason,
                    )
                ],
                created=current_time,
                model=model,
                object="chat.completion.chunk",
                usage=CompletionUsage(
                    completion_tokens=len(response.output_tokens),
                    prompt_tokens=len(response.input_tokens),
                    total_tokens=len(response.input_tokens)
                    + len(response.output_tokens),
                ),
            )
        finally:
            # Cleanup is handled by the caller via _safe_stream_wrapper
            pass


def _resolve_previous_response(
    cache: Mapping[str, InteractionWithTokenLogpReward],
    previous_response_id: str | None | NotGiven,
    conversation: Any,
) -> tuple[str, InteractionWithTokenLogpReward] | None:
    """Return a replayable previous Responses interaction from the session cache."""
    if (
        is_omitted(previous_response_id)
        or not isinstance(previous_response_id, str)
        or not previous_response_id
    ):
        return None
    if not is_omitted(conversation):
        logger.warning(
            "Ignoring previous_response_id=%s because conversation was also provided.",
            previous_response_id,
        )
        return None
    prev = cache.get(previous_response_id)
    if (
        prev is None
        or not prev.is_response
        or not prev.response_stored
        or prev.model_response is None
        or prev.output_message_list is None
    ):
        return None
    return previous_response_id, prev


def _history_without_instructions(
    prev: InteractionWithTokenLogpReward,
) -> list[dict]:
    """Return a previous Responses turn's messages without its leading instructions."""
    messages = list(prev.messages)
    if (
        prev.response is not None
        and prev.response.instructions is not None
        and messages
        and messages[0] == {"role": "system", "content": prev.response.instructions}
    ):
        return messages[1:]
    return messages


class AsyncResponsesWithReward(BaseAsyncResponses):
    """Extended AsyncResponses that adds caching and reward functionality."""

    def __init__(
        self,
        client,
        engine: TRolloutEngine,
        tokenizer: "PreTrainedTokenizerFast",
        processor: "ProcessorMixin | None",
        cache: InteractionCache,
        tool_call_parser: str,
        reasoning_parser: str,
        engine_max_tokens: int | None = None,
        chat_template_type: str = "hf",
        lora_name: str = "",
        require_multimodal_processor: bool = False,
        tool_call_parser_allow_recovery: bool = True,
    ):
        super().__init__(client)
        self.engine = engine
        self.tokenizer = tokenizer
        self.processor = processor
        self.tool_call_parser = tool_call_parser
        self.tool_call_parser_allow_recovery = tool_call_parser_allow_recovery
        self.reasoning_parser = reasoning_parser
        self._cache = cache
        self.engine_max_tokens = engine_max_tokens
        self.chat_template_type = chat_template_type
        self.lora_name = lora_name
        self.require_multimodal_processor = require_multimodal_processor

    async def create(
        self,
        *,
        model: str | NotGiven = NOT_GIVEN,
        conversation: response_create_params.Conversation | None | NotGiven = NOT_GIVEN,
        include: list[str] | None | NotGiven = NOT_GIVEN,
        input: str | ResponseInputParam | NotGiven = NOT_GIVEN,
        instructions: str | None | NotGiven = NOT_GIVEN,
        max_output_tokens: int | None | NotGiven = NOT_GIVEN,
        metadata: Metadata | None | NotGiven = NOT_GIVEN,
        previous_response_id: str | None | NotGiven = NOT_GIVEN,
        seed: int | None | NotGiven = NOT_GIVEN,
        store: bool | None | NotGiven = NOT_GIVEN,
        tool_choice: response_create_params.ToolChoice | NotGiven = NOT_GIVEN,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        temperature: float | None | NotGiven = NOT_GIVEN,
        top_p: float | None | NotGiven = NOT_GIVEN,
        frequency_penalty: float | None | NotGiven = NOT_GIVEN,
        extra_body: Body | None = None,
        areal_cache: dict[str, InteractionWithTokenLogpReward] | None = None,
        processor_cache: ProcessorCallCache | None = None,
        **kwargs: Any,
    ) -> Response:
        """Override create method to use AReaL engine"""
        response_model = "default" if is_omitted(model) else str(model)
        # Initialize IDs and timestamps
        resp_id = f"resp-{uuid.uuid4().hex[:29]}"
        msg_id = f"msg-{uuid.uuid4().hex[:29]}"
        current_time = float(int(datetime.datetime.now().timestamp()))
        interaction, cache = None, None
        # Add interaction to cache, resolve parent relationship according to input messages

        # Cache the completion with its input messages
        cache = areal_cache if areal_cache is not None else self._cache
        if resp_id in cache:
            raise ValueError(f"Response {resp_id} already exists in cache")
        if extra_body is None:
            extra_body = {}

        # Build a simple messages list compatible with tokenizer chat template
        instruction_messages: list[dict] = (
            [{"role": "system", "content": instructions}]
            if not is_omitted(instructions)
            else []
        )
        if not is_omitted(include) and len(include) > 0:
            raise NotImplementedError("include is not supported yet")

        if is_omitted(input):
            raise ValueError("input is required for Responses.create")

        if isinstance(input, str):
            input = [{"role": "user", "content": input}]
        if isinstance(input, list):
            normalized_input = _ensure_message_dict_list(
                "input",
                input,
            )
            current_input_messages: list[dict] = []
            for item in normalized_input:
                current_input_messages += _build_messages_list(item)
        else:
            raise ValueError(
                "Unsupported Responses input format: "
                "expected str or list of message items with input_text."
            )

        current_messages_list = instruction_messages + current_input_messages
        is_stored = True if is_omitted(store) else bool(store)

        if not is_omitted(conversation) and is_omitted(previous_response_id):
            logger.warning(
                "conversation is not supported in Responses.create yet; ignoring."
            )

        # Apply chat template tool alignment once before attempts so iterators
        # are not exhausted if replay falls back to current input.
        tools_list = None
        if not is_omitted(tools):
            if not isinstance(tools, Iterable):
                raise TypeError("tools must be an iterable of ChatCompletionToolParam")
            tools_list = list(tools)
            # FIXME: alignment targets sglang's rendering, so it is only
            # correct for an sglang backend. Apply it only when the engine is
            # positively identified as sglang (by class name); any other
            # backend is left unaligned to avoid aligning to the wrong format
            # or a misleading "install sglang" hint. A proper fix gates on a
            # backend identifier exposed by the engine.
            # See docs/en/tutorial/online_proxy.md.
            if "sglang" in type(self.engine).__name__.lower():
                tools_list = _align_tools_with_sglang(tools_list)

        # Map sampling params
        temp = 1.0 if is_omitted(temperature) else (temperature or 0.0)
        top_p_val = 1.0 if is_omitted(top_p) else (top_p or 1.0)
        stop = kwargs.get("stop", None)
        if stop is not None and self.chat_template_type == "concat":
            logger.warning(
                "stop tokens are not supported in concat mode yet; ignoring stop tokens."
            )
            stop = None
        if is_omitted(frequency_penalty):
            frequency_penalty = 0.0

        resolved_prev = _resolve_previous_response(
            cache, previous_response_id, conversation
        )
        attempts: list[
            tuple[list[dict], InteractionWithTokenLogpReward | None, str | None]
        ] = []
        if resolved_prev is not None:
            prev_id, prev_interaction = resolved_prev
            prev_history = _history_without_instructions(prev_interaction)
            assert prev_interaction.output_message_list is not None
            replayed_prefix = (
                deepcopy(instruction_messages)
                + deepcopy(prev_history)
                + deepcopy(prev_interaction.output_message_list)
            )
            prev_prefix = (
                prev_interaction.messages + prev_interaction.output_message_list
            )
            explicit_parent = (
                prev_interaction if replayed_prefix == prev_prefix else None
            )
            attempts.append(
                (
                    replayed_prefix + deepcopy(current_input_messages),
                    explicit_parent,
                    prev_id,
                )
            )
        attempts.append((deepcopy(current_messages_list), None, None))

        from areal.utils.sglang_image import image_prompt_metadata

        effective_previous_response_id: str | None = None
        prompt_token_ids: list[int] = []
        max_new_tokens: int = 512
        engine_resp: ModelResponse | None = None

        for attempt_idx, (
            attempt_messages,
            explicit_parent,
            attempt_prev_id,
        ) in enumerate(attempts):
            using_replay = attempt_prev_id is not None
            has_fallback = attempt_idx + 1 < len(attempts)
            interaction = None
            try:
                image_data, messages_for_tokenizer, vision_messages_for_vllm = (
                    _extract_images_from_messages(attempt_messages)
                )
                _validate_multimodal_agent_backend(
                    self.engine,
                    image_data,
                    self.require_multimodal_processor,
                )
                has_images = len(image_data) > 0

                interaction = InteractionWithTokenLogpReward(
                    messages=deepcopy(attempt_messages),
                    chat_template_type=self.chat_template_type,
                    input_data=(deepcopy(input) if not is_omitted(input) else ""),
                    response_stored=is_stored,
                )
                if using_replay:
                    if isinstance(cache, InteractionCache):
                        cache.put_with_parent(resp_id, interaction, explicit_parent)
                    else:
                        interaction.parent = explicit_parent
                        cache[resp_id] = interaction
                else:
                    cache[resp_id] = interaction

                tokenizer_messages = (
                    messages_for_tokenizer if has_images else attempt_messages
                )
                tokenizer_messages = _parse_tool_call_arguments(tokenizer_messages)
                concat_messages = interaction.remaining_messages
                if has_images:
                    _, concat_messages, _ = _extract_images_from_messages(
                        concat_messages
                    )
                concat_messages = _parse_tool_call_arguments(concat_messages)
                prepared_prompt = await _prepare_prompt(
                    tokenizer=self.tokenizer,
                    processor=self.processor,
                    tokenizer_messages=tokenizer_messages,
                    concat_messages=concat_messages,
                    image_data=image_data,
                    parent=interaction.parent,
                    chat_template_type=self.chat_template_type,
                    tools=tools_list,
                    extra_body=extra_body,
                    require_multimodal_processor=self.require_multimodal_processor,
                    processor_cache=processor_cache,
                    align_sglang_images=_is_sglang_backend(self.engine),
                )
                prompt_token_ids = prepared_prompt.input_ids
                if self.processor is not None:
                    interaction.prompt_token_ids = list(prompt_token_ids)
                    interaction.mm_token_type_ids = prepared_prompt.mm_token_type_ids
                    interaction.multi_modal_input = prepared_prompt.multi_modal_input

                attempt_max_new_tokens: int | None = None
                if self.engine_max_tokens is not None:
                    attempt_max_new_tokens = self.engine_max_tokens - len(
                        prompt_token_ids
                    )
                    if attempt_max_new_tokens <= 0:
                        raise ContextLengthExceededError(
                            f"len of prompt tokens {len(prompt_token_ids)} exceeds engine_max_tokens {self.engine_max_tokens}"
                        )
                if not is_omitted(max_output_tokens):
                    if attempt_max_new_tokens is None:
                        attempt_max_new_tokens = max_output_tokens
                    else:
                        attempt_max_new_tokens = min(
                            attempt_max_new_tokens, max_output_tokens
                        )
                if attempt_max_new_tokens is None:
                    attempt_max_new_tokens = 512  # Default value
                    logger.warning(
                        "max_output_tokens not specified, defaulting to 512."
                    )

                # Create generation config and request
                gconfig = GenerationHyperparameters(
                    n_samples=1,
                    temperature=temp,
                    max_new_tokens=attempt_max_new_tokens,
                    max_tokens=_resolve_max_total_tokens(
                        prompt_len=len(prompt_token_ids),
                        max_new_tokens=attempt_max_new_tokens,
                        engine_max_tokens=self.engine_max_tokens,
                    ),
                    top_p=top_p_val,
                    stop=stop,
                    greedy=temp == 0,
                    frequency_penalty=frequency_penalty,
                    lora_name=self.lora_name,
                    seed=None if is_omitted(seed) else seed,
                    stop_token_ids=list(
                        set([self.tokenizer.eos_token_id, self.tokenizer.pad_token_id])
                    ),
                )

                request_metadata = image_prompt_metadata(
                    metadata if not is_omitted(metadata) else {},
                    prompt_token_ids,
                    prepared_prompt.mm_token_type_ids if has_images else None,
                    image_data
                    if has_images
                    and sglang_qwen_image_kwargs(self.processor) is not None
                    else None,
                    self.processor,
                )
                model_request = ModelRequest(
                    input_ids=prompt_token_ids,
                    gconfig=gconfig,
                    rid=str(uuid.uuid4()),
                    metadata=request_metadata,
                    tokenizer=self.tokenizer,
                    processor=self.processor,
                    image_data=(prepared_prompt.image_data or image_data)
                    if has_images
                    else None,
                    vision_msg_vllm=(
                        [vision_messages_for_vllm] if has_images else None
                    ),
                )

                # Call inference engine
                engine_resp = await self.engine.agenerate(model_request)
                max_new_tokens = attempt_max_new_tokens
                effective_previous_response_id = attempt_prev_id
                break
            except Exception as exc:
                context_msg = _context_length_error_message(exc)
                if has_fallback and context_msg is not None:
                    if resp_id in cache:
                        del cache[resp_id]
                    logger.warning(
                        "Replaying previous_response_id=%s exceeded context length (%s); "
                        "falling back to current request input.",
                        attempt_prev_id,
                        context_msg,
                    )
                    continue
                if isinstance(exc, ContextLengthExceededError) and resp_id in cache:
                    del cache[resp_id]
                raise

        assert interaction is not None and engine_resp is not None
        output_text = self.tokenizer.decode(engine_resp.output_tokens_without_stop)
        reasoning_prefilled = (
            not self.tool_call_parser_allow_recovery
            and self.tool_call_parser == "qwen3_coder"
            and bool(self.reasoning_parser)
            and _prompt_prefills_reasoning(self.tokenizer, prompt_token_ids)
        )

        # Parse tool calls.
        tool_calls = None
        invalid_tool_call_error: InvalidToolCallError | None = None
        tool_call_parse_failed = False
        try:
            if (is_omitted(tool_choice) or tool_choice != "none") and tools_list:
                tool_calls, output_text, engine_resp.stop_reason = process_tool_calls(
                    output_text,
                    tools_list,
                    self.tool_call_parser,
                    self.reasoning_parser,
                    engine_resp.stop_reason,
                    use_responses=True,
                    tokenizer=self.tokenizer,
                    tool_call_parser_allow_recovery=self.tool_call_parser_allow_recovery,
                    reasoning_prefilled=reasoning_prefilled,
                )
        except InvalidToolCallError as e:
            invalid_tool_call_error = e
            tool_call_parse_failed = True
        except json.JSONDecodeError as e:
            tool_call_parse_failed = True
            logger.warning(
                f"Failed to parse tool calls from output text: {e}, output_text:\n"
                f"{output_text}"
            )

        # Validate visible content while preserving Responses API serialization.
        _, visible_output_text = split_reasoning(
            output_text,
            self.reasoning_parser,
            force_reasoning=reasoning_prefilled
            or _force_reasoning_from_chat_template_kwargs(
                extra_body.get("chat_template_kwargs")
            ),
        )
        _record_response_parse(
            interaction,
            output_text=visible_output_text,
            tool_calls=tool_calls,
            tool_call_parse_failed=tool_call_parse_failed,
        )

        # Extract reasoning tokens from output
        reasoning_token_count = self._count_reasoning_tokens(output_text)

        # Build Responses API objects
        output_message = ResponseOutputMessage(
            id=msg_id,
            role="assistant",
            status="completed",
            type="message",
            content=[
                ResponseOutputText(
                    annotations=[],
                    text=output_text,
                    type="output_text",
                )
            ],
        )

        if tool_calls:
            resp_output = tool_calls
        else:
            resp_output = [output_message]

        usage = ResponseUsage(
            input_tokens=len(engine_resp.input_tokens),
            input_tokens_details=InputTokensDetails(cached_tokens=0),
            output_tokens=len(engine_resp.output_tokens),
            output_tokens_details=OutputTokensDetails(
                reasoning_tokens=reasoning_token_count
            ),
            total_tokens=len(engine_resp.input_tokens) + len(engine_resp.output_tokens),
        )

        response = Response(
            id=resp_id,
            created_at=current_time,
            error=None,
            incomplete_details=None,
            instructions=None if is_omitted(instructions) else instructions,
            metadata=None if is_omitted(metadata) else metadata,
            model=response_model,
            object="response",
            output=resp_output,
            parallel_tool_calls=False,
            temperature=temp,
            tool_choice=tool_choice if not is_omitted(tool_choice) else "none",
            tools=tools_list or [],
            top_p=top_p_val,
            background=None,
            conversation=None,
            max_output_tokens=max_new_tokens,
            max_tool_calls=None,
            previous_response_id=effective_previous_response_id,
            prompt=None,
            prompt_cache_key=None,
            reasoning=None,
            safety_identifier=None,
            service_tier=None,
            status="completed",
            text=None,
            top_logprobs=None,
            truncation=None,
            usage=usage,
            user=None,
        )

        interaction.response = deepcopy(response)
        interaction.model_response = engine_resp
        # Cache the same representation used for incoming Responses items so a
        # caller can return response.output and retain the sampled parent prefix.
        interaction.output_message_list = [
            message
            for item in resp_output
            for message in _build_messages_list(item.model_dump(exclude_none=True))
        ]
        if invalid_tool_call_error is not None:
            raise invalid_tool_call_error
        return response

    def _count_reasoning_tokens(
        self,
        output_text: str,
        thinking_start_token: str = "<think>",
        thinking_end_token: str = "</think>",
    ) -> int:
        """
        Count reasoning tokens from output text by extracting content within thinking start and end tokens.
        """

        if thinking_start_token not in output_text:
            return 0
        processed_text = output_text.split(thinking_start_token, maxsplit=1)[1]
        if thinking_end_token in processed_text:
            processed_text = processed_text.split(thinking_end_token, maxsplit=1)[0]
        return len(self.tokenizer.encode(processed_text, add_special_tokens=False))


class ArealOpenAI(AsyncOpenAI):
    """
    Extended AsyncOpenAI client that uses AReaL's inference engine
    and supports reward setting.

    ``response_validator`` controls the task-reward policy applied at rollout
    finalization. It returns an error reason or None to accept a response;
    passing None disables validation without changing response parsing.
    """

    def __init__(
        self,
        engine: TRolloutEngine,
        tokenizer: "PreTrainedTokenizerFast",
        tool_call_parser: str = "qwen",
        reasoning_parser: str = "qwen3",
        engine_max_tokens: int | None = None,
        chat_template_type: str = "hf",
        lora_name: str = "",
        processor: "ProcessorMixin | None" = None,
        require_multimodal_processor: bool = False,
        tool_call_parser_allow_recovery: bool = True,
        response_validator: ResponseValidator | None = final_response_error,
        **kwargs,
    ):
        if not tool_call_parser_allow_recovery and tool_call_parser != "qwen3_coder":
            raise ValueError(
                "tool_call_parser_allow_recovery=False requires "
                "tool_call_parser='qwen3_coder'"
            )
        super().__init__(**kwargs)
        self.engine = engine
        self.tokenizer = tokenizer
        self.processor = processor
        self.tool_call_parser = tool_call_parser
        self.tool_call_parser_allow_recovery = tool_call_parser_allow_recovery
        self.reasoning_parser = reasoning_parser
        self.lora_name = lora_name

        # Use an ordered dict to maintain insertion order of completions/responses
        self._cache: InteractionCache = InteractionCache()
        self.response_validator = response_validator

        # Override responses with our extended implementation
        self.responses = AsyncResponsesWithReward(
            self,
            engine,
            tokenizer,
            processor,
            self._cache,
            tool_call_parser=self.tool_call_parser,
            tool_call_parser_allow_recovery=self.tool_call_parser_allow_recovery,
            reasoning_parser=self.reasoning_parser,
            engine_max_tokens=engine_max_tokens,
            chat_template_type=chat_template_type,
            lora_name=lora_name,
            require_multimodal_processor=require_multimodal_processor,
        )

        # Override chat.completions with our extended implementation
        self.chat.completions = AsyncCompletionsWithReward(
            self,
            engine,
            tokenizer,
            processor,
            self._cache,
            tool_call_parser=self.tool_call_parser,
            tool_call_parser_allow_recovery=self.tool_call_parser_allow_recovery,
            reasoning_parser=self.reasoning_parser,
            engine_max_tokens=engine_max_tokens,
            chat_template_type=chat_template_type,
            lora_name=lora_name,
            require_multimodal_processor=require_multimodal_processor,
        )

    def get_interaction(self, id: str) -> InteractionWithTokenLogpReward | None:
        """Get completion/response with its reward from cache."""
        return self._cache.get(id)

    def set_reward(self, id: str, reward: float) -> None:
        """Set reward for a specific completion/response by its ID."""
        if id not in self._cache:
            raise KeyError(f"Interaction with ID {id} not found in cache")
        return self._cache.set_reward(id, reward)

    def set_last_reward(self, reward: float) -> None:
        """Set reward for the most recent completion/response."""
        if not self._cache:
            raise RuntimeError("No interaction in cache to set reward for")
        return self._cache.set_last_reward(reward)

    def apply_reward_discount(
        self, turn_discount: float = 1.0, *, drop_retry_orphans: bool = False
    ) -> None:
        """Apply backward discounted rewards across cached completions/responses.

        This method iterates over the cached completions/responses in reverse creation
        (insertion) order and applies a geometric discount to propagate reward
        signal backward in time. The most recent completion/response is treated as the
        starting point. If it does not have an explicit reward, a warning is
        logged and a default reward of ``0.0`` is used. For each earlier
        completion/response, its reward is initialized to ``0.0`` if unset, then the
        discounted reward from the next later completion/response is added:

        ``reward[i] += reward[i+1] * turn_discount``.

        Typically called before exporting completions/responses in 'individual' style
        to each completion/response is assigned with a valid reward value.

        Parameters
        ----------
        turn_discount : float, optional
            The per-turn discount factor applied when propagating reward
            backward from a later completion/response to an earlier one, by default 1.0.
        drop_retry_orphans : bool, optional
            Remove unused retries before applying response policy and discounting.

        Returns
        -------
        Dict[str, InteractionWithTokenLogpReward]
            A shallow copy of the completion/response cache after rewards have been
            updated in-place.
        """
        if self._cache.reward_discount_applied:
            raise RuntimeError("apply_reward_discount should only be called once.")
        return finalize_interactions(
            self._cache,
            style="individual",
            reward_discount=turn_discount,
            drop_retry_orphans=drop_retry_orphans,
            response_validator=self.response_validator,
        )

    def export_interactions(
        self,
        style: str,
        *,
        reward_discount: float | None = None,
        drop_retry_orphans: bool = False,
    ) -> dict[str, InteractionWithTokenLogpReward]:
        """Export cached completions/responses in different formats.

        When ``style='concat'``, this method constructs a conversation tree by
        linking completions/responses whose input message lists form a strict-prefix
        relationship. The longest-prefix rule is used to determine each node's
        parent. It then returns only leaf-node completions/responses (those without
        children). No reward propagation is performed here.

        Response policy is applied to retained concat leaves, or to each retained
        individual response before optional backward reward discounting. Already
        discounted returns are preserved on subsequent exports.

        Parameters
        ----------
        style : str, optional
            The export style, either ``'concat'`` (build tree and return leaves)
            or ``'individual'`` (return all), by default 'concat'.
        reward_discount : float, optional
            Apply backward discounting for individual export after validation.
        drop_retry_orphans : bool, optional
            Remove unused retries before validation. Cleanup must precede the
            first discount call and should not be requested again afterward.

        Returns
        -------
        Dict[str, InteractionWithTokenLogpReward]
            A mapping from completion/response ID to completion/response objects. For
            ``'concat'``, this contains only leaf nodes. For ``'individual'``,
            this contains all cached completions/responses.

        Raises
        ------
        ValueError
            If an unsupported ``style`` is provided.
        """
        return finalize_interactions(
            self._cache,
            style=style,
            reward_discount=reward_discount,
            drop_retry_orphans=drop_retry_orphans,
            response_validator=self.response_validator,
        )


def is_omitted(value) -> bool:
    """Check if a value is NOT_GIVEN or Omit type or None."""
    if value is NOT_GIVEN or value is None:
        return True
    # Use isinstance for type safety and robustness
    # Check for common omitted types from OpenAI SDK
    try:
        from openai import Omit

        if isinstance(value, Omit):
            return True
    except ImportError:
        pass

    # Fallback for other omit types
    if hasattr(value, "__class__"):
        return value.__class__.__name__ in ("NotGiven", "Omit")
    return False
