# SPDX-License-Identifier: Apache-2.0

import asyncio
import datetime
import json
import os
import re
import uuid
from collections.abc import AsyncGenerator, Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar, cast, overload

import torch
from openai import AsyncOpenAI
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
from areal.experimental.openai.tool_call_parser import process_tool_calls
from areal.experimental.openai.types import InteractionWithTokenLogpReward
from areal.infra.processor_cache import ProcessorCallCache
from areal.utils import logging
from areal.utils.hf_utils import (
    apply_chat_template,
    collapsed_prompt_token_ids,
    media_marker_token_ids,
    vision_pad_token_ids,
)

if TYPE_CHECKING:
    from transformers.tokenization_utils_fast import PreTrainedTokenizerFast


class _AsyncGenerateEngine(Protocol):
    async def agenerate(self, req: ModelRequest) -> ModelResponse:
        raise NotImplementedError()


TRolloutEngine = TypeVar("TRolloutEngine", bound=_AsyncGenerateEngine)

# reset OpenAI keys when using the wrapped client.
os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY", "none")
os.environ["OPENAI_BASE_URL"] = os.environ.get("OPENAI_BASE_URL", "none")

logger = logging.getLogger("OpenAIClient")


class ContextLengthExceededError(ValueError):
    """The prompt leaves no room for generation within the context limit."""

    def __init__(self, prompt_tokens: int, max_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.max_tokens = max_tokens
        super().__init__(
            f"Prompt has {prompt_tokens} tokens, reaching or exceeding the context "
            f"length limit of {max_tokens} tokens; no room remains for generation."
        )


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

# Anything that still carries a scheme after _extract_images_from_messages is a
# remote reference the inference server would fetch on our behalf.
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")


@dataclass
class _VisionPrompt:
    """Processor output for a single request.

    ``input_ids`` are vision-expanded (one entry per image-pad token), which is
    what the training side must see. ``mm_token_type_ids`` is prompt-scoped and
    ``multi_modal_input`` holds one dict for the whole sequence, matching the
    convention used by the non-agent vision workflows.

    ``collapsed_input_ids`` is the same prompt with one unexpanded placeholder
    per media item. vLLM expands placeholders server side, so that is the form
    the wire carries while ``input_ids`` stays authoritative for training.
    """

    input_ids: list[int]
    mm_token_type_ids: list[int] | None
    multi_modal_input: list[dict[str, Any]]
    collapsed_input_ids: list[int]

    def copy_for_consumer(self) -> "_VisionPrompt":
        """Copy mutable containers while sharing processor-produced tensors."""
        return _VisionPrompt(
            input_ids=list(self.input_ids),
            mm_token_type_ids=(
                list(self.mm_token_type_ids)
                if self.mm_token_type_ids is not None
                else None
            ),
            multi_modal_input=[dict(item) for item in self.multi_modal_input],
            collapsed_input_ids=list(self.collapsed_input_ids),
        )


async def _acached_vision_prompt(
    processor_cache: ProcessorCallCache | None,
    process: Callable[..., _VisionPrompt],
    *args: Any,
    **kwargs: Any,
) -> _VisionPrompt:
    """Reuse identical prompts, including the actual parent tokens in concat mode."""
    if processor_cache is None:
        return await asyncio.to_thread(process, *args, **kwargs)

    def cache_argument(value: Any) -> Any:
        if isinstance(value, InteractionWithTokenLogpReward):
            response = value.model_response
            return (
                value.messages,
                value.output_message_list,
                value.collapsed_input_ids,
                value.mm_token_type_ids,
                response.input_tokens if response is not None else None,
                response.output_tokens_without_stop if response is not None else None,
            )
        return value

    cache_key = processor_cache.make_key(
        "openai_vision",
        process,
        [cache_argument(value) for value in args],
        {key: cache_argument(value) for key, value in kwargs.items()},
    )
    cached_prompt = await processor_cache.aget_or_compute(
        cache_key, lambda: process(*args, **kwargs)
    )
    return cached_prompt.copy_for_consumer()


def _require_processor(processor: Any) -> None:
    """Fail loudly when images arrive without a processor to expand them."""
    if processor is None:
        raise ValueError(
            "Received image content but no processor is configured on this "
            "client. Without a processor the recorded prompt tokens would not "
            "match what the inference engine ran, and the exported trajectory "
            "would carry no pixel_values, silently corrupting VLM training. "
            "Pass processor=... to ArealOpenAI; the proxy server loads it from "
            "the configured tokenizer_path automatically for VLMs."
        )


def drop_vision_pad_tokens(response: Any, pad_ids: frozenset[int]) -> None:
    """Strip sampled vision-pad tokens from a response, in place.

    Tokens, logprobs and versions are filtered together so they stay index
    aligned; callers decode the text from the filtered tokens afterwards.
    """
    if not pad_ids or not response.output_tokens:
        return
    keep = [i for i, tok in enumerate(response.output_tokens) if tok not in pad_ids]
    n_dropped = len(response.output_tokens) - len(keep)
    if not n_dropped:
        return
    response.output_tokens = [response.output_tokens[i] for i in keep]
    for attr in (
        "output_logprobs",
        "output_versions",
        # Heads are row-parallel with tokens; drop the rows with the tokens.
        "sampler_head_ids",
        "sampler_head_logprobs",
    ):
        seq = getattr(response, attr, None)
        if seq is not None and len(seq) == n_dropped + len(keep):
            setattr(response, attr, [seq[i] for i in keep])
    logger.warning(
        f"Dropped {n_dropped} generated vision-pad token(s) from the response. "
        "The model is sampling reserved image/video placeholders, which would "
        "desync the placeholder count from the supplied images."
    )


def _decode_images_for_processor(image_data: list[str]) -> list[Any]:
    """Decode base64 image payloads, rejecting remote URLs.

    A processor needs the actual bytes. Fetching remote URLs here would add an
    SSRF surface to the proxy for no benefit, so URLs are refused explicitly.
    """
    from areal.utils.image import base642image

    for item in image_data:
        if _URL_SCHEME_RE.match(item):
            raise ValueError(
                "Remote image URLs are not supported for VLM training because "
                "the processor needs the image bytes to build pixel_values. "
                "Inline the image as a data URI "
                "(data:image/png;base64,...) instead. Got: "
                f"{item[:64]}..."
            )
    return base642image(image_data)


def _process_vision_prompt(
    processor: Any,
    text: str,
    image_data: list[str],
) -> _VisionPrompt:
    """Run the processor over a rendered prompt to get expanded ids and pixels."""
    images = _decode_images_for_processor(image_data)
    processor_callable = cast(Callable[..., dict[str, Any]], processor)
    processed = processor_callable(
        images=images,
        text=[text],
        padding=False,
        return_tensors="pt",
    )

    input_ids_tensor = processed.get("input_ids")
    if not torch.is_tensor(input_ids_tensor) or input_ids_tensor.ndim != 2:
        raise ValueError("The VLM processor must return 2D input_ids.")
    if input_ids_tensor.shape[0] != 1:
        raise ValueError(
            "AReaL agent rollout expects one processed prompt per interaction, "
            f"got batch size {input_ids_tensor.shape[0]}."
        )
    input_ids: list[int] = input_ids_tensor[0].tolist()

    token_type_ids = processed.get("mm_token_type_ids")
    if token_type_ids is None:
        token_type_ids = processed.get("token_type_ids")
    if token_type_ids is None:
        mm_token_type_ids = [0] * len(input_ids)
    else:
        if not torch.is_tensor(token_type_ids) or token_type_ids.ndim != 2:
            raise ValueError("The VLM processor token type IDs must be 2D.")
        if token_type_ids.shape[0] != 1:
            raise ValueError(
                "AReaL agent rollout expects one token-type row per interaction, "
                f"got batch size {token_type_ids.shape[0]}."
            )
        mm_token_type_ids = token_type_ids[0].tolist()
        if len(mm_token_type_ids) != len(input_ids):
            raise ValueError(
                "The VLM processor returned token type IDs that do not align "
                f"with input_ids: {len(mm_token_type_ids)} != {len(input_ids)}."
            )

    pixel_values = processed.get("pixel_values")
    if not torch.is_tensor(pixel_values):
        raise ValueError(
            "The VLM processor did not return pixel_values for an image prompt."
        )
    multi_modal_input: dict[str, Any] = {"pixel_values": pixel_values.detach().cpu()}
    for key in ("image_grid_thw", "video_grid_thw"):
        value = processed.get(key)
        if torch.is_tensor(value):
            multi_modal_input[key] = value.detach().cpu()

    collapsed_input_ids = collapsed_prompt_token_ids(processor, text)
    _check_collapsed_matches_expanded(
        collapsed_input_ids,
        input_ids,
        mm_token_type_ids,
        processor,
        n_media=len(images),
    )

    return _VisionPrompt(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        multi_modal_input=[multi_modal_input],
        collapsed_input_ids=collapsed_input_ids,
    )


def _check_collapsed_matches_expanded(
    collapsed_ids: list[int],
    expanded_ids: list[int],
    mm_token_type_ids: list[int] | None,
    processor: Any,
    n_media: int,
) -> None:
    """Fail in the client rather than have the server reject the request.

    Media spans are identified from the processor's own ``mm_token_type_ids``
    mask, never by scanning for repeated placeholder runs -- that assumes dense
    contiguous placeholders and does not hold for every model.
    """
    # Collapsed markers, not expanded pads: Gemma3 collapses to boi_token and
    # expands into a run of image_token, so counting pads here would find none.
    marker_ids = media_marker_token_ids(processor.tokenizer, processor=processor)
    n_placeholders = sum(1 for token in collapsed_ids if token in marker_ids)
    if marker_ids and n_placeholders != n_media:
        raise ValueError(
            f"Collapsed prompt carries {n_placeholders} media placeholders for "
            f"{n_media} media item(s). vLLM expands exactly one placeholder per "
            f"item, so the server would reject this prompt."
        )

    if mm_token_type_ids is None:
        return
    expanded_text_only = [
        token for token, is_mm in zip(expanded_ids, mm_token_type_ids) if not is_mm
    ]
    collapsed_text_only = [token for token in collapsed_ids if token not in marker_ids]
    if expanded_text_only != collapsed_text_only:
        raise ValueError(
            "Collapsed and expanded prompts disagree outside the media spans "
            f"({len(collapsed_text_only)} vs {len(expanded_text_only)} tokens). "
            "The collapsed prompt is not the same prompt as the one that will "
            "be exported for training."
        )


def _postprocess_tool_call_arguments_for_template(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    messages = deepcopy(messages)
    for message in messages:
        if message.get("role") == "assistant" and message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                function = tool_call.get("function") or {}
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    function["arguments"] = json.loads(arguments) if arguments else {}
                elif arguments is None:
                    function["arguments"] = {}
    return messages


def _resolve_request_max_tokens(
    prompt_len: int,
    max_new_tokens: int,
    max_total_tokens: int | None,
) -> int:
    """Resolve the total token budget stored in ``GenerationHyperparameters``.

    Downstream inference code enforces ``gconfig.max_tokens`` again even after the
    OpenAI-facing client has already converted total-token constraints into
    ``max_new_tokens``. If we leave ``max_tokens`` at its dataclass default
    (32768), long prompts on the proxy path get rejected incorrectly. When the
    caller supplied a total-token cap, preserve it; otherwise derive a total
    budget that exactly matches the prompt plus the allowed completion length.
    """

    if max_total_tokens is not None:
        return max_total_tokens
    return prompt_len + max_new_tokens


def _merge_chat_template_kwargs(
    default_kwargs: Mapping[str, Any],
    extra_body: Body,
) -> dict[str, Any]:
    request_kwargs = extra_body.get("chat_template_kwargs", {})
    if request_kwargs is None:
        request_kwargs = {}
    if not isinstance(request_kwargs, Mapping):
        raise TypeError("extra_body.chat_template_kwargs must be a mapping")
    return {**default_kwargs, **request_kwargs}


def _extract_images_from_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract image data from OpenAI-format messages.

    Scans message ``content`` lists for ``image_url`` content parts,
    extracts base64 data (or raw URLs), and converts messages to a
    HuggingFace-compatible format for ``apply_chat_template``.

    Args:
        messages: Normalized list of message dicts (OpenAI format).

    Returns:
        A 3-tuple of:

        - **image_data** – list of base64 image strings (no data-URI prefix)
          or raw URL strings for each image found.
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

                if not url:
                    raise ValueError(
                        "image_url content part has an empty or missing URL. "
                        "Provide a valid data URI or HTTP(S) URL in "
                        "image_url.url."
                    )

                # Extract base64 payload from data URIs; keep raw URLs as-is.
                m = _DATA_URI_RE.match(url)
                if m:
                    image_data.append(m.group(1))
                else:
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


def concat_prompt_token_ids_with_parent(
    message_list: list[dict],
    parent: InteractionWithTokenLogpReward | None,
    tokenizer: "PreTrainedTokenizerFast",
    tools: Iterable[ChatCompletionToolParam] | None = None,
    extra_body: Body = {},
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> list[int]:
    """
    Concatenate prompt token IDs with parent interaction's tokens.
    """
    parent_tokens: list[int] = []
    all_message_list: list[dict] = []
    eos_token_id = tokenizer.eos_token_id

    # To ensure compatibility across different models, we adopted the following padding scheme:
    # Apply the chat template to the full-text message_list of the new input, then count the number of eos tokens
    # in the parent tokens. Locate the final index where the same number of eos tokens appears in the child_all_tokens,
    # all tokens after this index correspond to the newly input tokens for the current round.

    if parent is not None:
        if parent.model_response is None:
            raise ValueError("Parent interaction has no model_response.")
        # TODO: (yulangz) how to handle here when stop is set?
        parent_tokens = (
            parent.model_response.input_tokens
            + parent.model_response.output_tokens_without_stop  # without stop tokens
        )
        all_message_list += parent.messages if parent.messages is not None else []
        all_message_list += (
            parent.output_message_list if parent.output_message_list is not None else []
        )

        # If the parent terminates due to output exceeding length limits or being aborted, it will not have an EOS token.
        # We will add an extra EOS token to align with the chat template. During training, this added EOS will be treated
        # as part of the child message's prompt rather than the parent message's output, and therefore will be masked out
        # by the loss_mask.
        # If the parent terminated with an EOS token, it will be removed by parent.model_response.output_tokens_without_stop, and
        # we add it here.
        # TODO: should we mask this extra eos token in loss_mask during training?
        parent_tokens += [eos_token_id]

    all_message_list += message_list

    all_message_list = _postprocess_tool_call_arguments_for_template(all_message_list)

    all_tokens = apply_chat_template(
        tokenizer,
        all_message_list,
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
        **(
            dict(chat_template_kwargs)
            if chat_template_kwargs is not None
            else extra_body.get("chat_template_kwargs", {})
        ),
    )
    prompt_token_ids, _ = _splice_with_parent_tokens(
        all_tokens, parent_tokens, eos_token_id
    )
    return prompt_token_ids


def _splice_with_parent_tokens(
    all_tokens: list[int],
    parent_tokens: list[int],
    eos_token_id: int,
) -> tuple[list[int], int]:
    """Graft the newly rendered tail onto the parent's actual tokens.

    Returns the spliced prompt and the index in ``all_tokens`` where the child's
    own tokens begin.
    """
    parent_eos_num = parent_tokens.count(eos_token_id)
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

    child_start = child_tokens_truncate_idx + 1
    return parent_tokens + all_tokens[child_start:], child_start


def concat_vision_prompt_with_parent(
    message_list: list[dict],
    parent: InteractionWithTokenLogpReward | None,
    tokenizer: "PreTrainedTokenizerFast",
    processor: Any,
    tools: Iterable[ChatCompletionToolParam] | None = None,
    extra_body: Body = {},
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> _VisionPrompt:
    """Vision-aware counterpart of :func:`concat_prompt_token_ids_with_parent`.

    The whole conversation (parent context plus the new turn) is rendered and
    processed together so that ``pixel_values`` cover every image the spliced
    prompt references, then the parent's real tokens are grafted back on. Image
    expansion inserts image-pad tokens rather than EOS tokens, so the EOS-based
    alignment used by the text path stays valid.
    """
    parent_tokens: list[int] = []
    parent_mm_token_type_ids: list[int] = []
    all_message_list: list[dict] = []
    eos_token_id = tokenizer.eos_token_id
    collapsed_parent_tokens: list[int] = []

    if parent is not None:
        if parent.model_response is None:
            raise ValueError("Parent interaction has no model_response.")
        if parent.collapsed_input_ids is None:
            raise ValueError(
                "Parent interaction has no collapsed_input_ids. Concat needs "
                "the parent's unexpanded prompt to build the child's; falling "
                "back to the expanded prompt would make the server expand the "
                "media placeholders a second time."
            )
        parent_tokens = (
            parent.model_response.input_tokens
            + parent.model_response.output_tokens_without_stop
        )
        # Generated output contains no media placeholders, so both parent forms
        # take the identical suffix.
        collapsed_parent_tokens = (
            list(parent.collapsed_input_ids)
            + parent.model_response.output_tokens_without_stop
        )
        all_message_list += parent.messages if parent.messages is not None else []
        all_message_list += (
            parent.output_message_list if parent.output_message_list is not None else []
        )
        # Mirrors the text path: realign with the chat template by appending the
        # EOS the parent may not have emitted. Both forms must gain it, or their
        # EOS counts diverge and the two splices would find different seams.
        parent_tokens += [eos_token_id]
        collapsed_parent_tokens += [eos_token_id]
        # Generated tokens and the alignment EOS are never multimodal, so the
        # parent's prompt-scoped ids only need zero-extending.
        parent_mm_token_type_ids = list(parent.mm_token_type_ids or [])
        parent_mm_token_type_ids += [0] * (
            len(parent_tokens) - len(parent_mm_token_type_ids)
        )
        parent_mm_token_type_ids = parent_mm_token_type_ids[: len(parent_tokens)]

    all_message_list += message_list

    # Parent messages are stored raw (image_url parts intact), so normalise the
    # assembled list here rather than relying on the caller. Extracting from the
    # exact list being rendered also guarantees the image order matches the
    # placeholders the template emits.
    all_image_data, all_message_list, _ = _extract_images_from_messages(
        all_message_list
    )
    all_message_list = _postprocess_tool_call_arguments_for_template(all_message_list)

    text = apply_chat_template(
        tokenizer,
        all_message_list,
        tools=tools,
        add_generation_prompt=True,
        tokenize=False,
        **(
            dict(chat_template_kwargs)
            if chat_template_kwargs is not None
            else extra_body.get("chat_template_kwargs", {})
        ),
    )
    processed = _process_vision_prompt(processor, text, all_image_data)

    prompt_token_ids, child_start = _splice_with_parent_tokens(
        processed.input_ids, parent_tokens, eos_token_id
    )

    # The collapsed form is spliced independently against the parent's collapsed
    # prompt. Media placeholders carry no EOS, so both splices locate the same
    # conversational seam by EOS count, just at different token indices; the two
    # child_start values are unrelated and must not be shared.
    collapsed_prompt_token_ids, _ = _splice_with_parent_tokens(
        processed.collapsed_input_ids, collapsed_parent_tokens, eos_token_id
    )

    mm_token_type_ids = None
    if processed.mm_token_type_ids is not None:
        mm_token_type_ids = (
            parent_mm_token_type_ids + processed.mm_token_type_ids[child_start:]
        )

    return _VisionPrompt(
        input_ids=prompt_token_ids,
        mm_token_type_ids=mm_token_type_ids,
        multi_modal_input=processed.multi_modal_input,
        collapsed_input_ids=collapsed_prompt_token_ids,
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
        cache: InteractionCache,
        tool_call_parser: str,
        reasoning_parser: str,
        engine_max_tokens: int | None = None,
        chat_template_type: str = "hf",
        chat_template_kwargs: Mapping[str, Any] | None = None,
        lora_name: str = "",
        processor: Any | None = None,
        score_centering_top_k: int = 0,
    ):
        super().__init__(client)
        self.engine = engine
        self.tokenizer = tokenizer
        self.tool_call_parser = tool_call_parser
        self.reasoning_parser = reasoning_parser
        self._cache = cache
        self.engine_max_tokens = engine_max_tokens
        self.chat_template_type = chat_template_type
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.lora_name = lora_name
        self.processor = processor
        self.vision_pad_ids = vision_pad_token_ids(tokenizer, processor=processor)
        self.score_centering_top_k = score_centering_top_k

    def _retains_collapsed_prompts(self) -> bool:
        """Whether a future concat child could read the collapsed prompt."""
        return self.processor is not None and self.chat_template_type == "concat"

    def _build_chat_completion(
        self,
        completion_id: str,
        current_time: int,
        output_text: str,
        tool_calls: list | None,
        response: ModelResponse,
    ) -> tuple[ChatCompletion, ChatCompletionMessage]:
        """Build ChatCompletion and ChatCompletionMessage objects.

        Args:
            completion_id: Unique identifier for the completion.
            current_time: Unix timestamp for the completion creation time.
            output_text: The generated text output.
            tool_calls: List of tool calls, or None if no tool calls.
            response: The ModelResponse from the inference engine.

        Returns:
            A tuple of (ChatCompletion, ChatCompletionMessage).
        """
        output_message = ChatCompletionMessage(
            content=output_text,
            role="assistant",
            # For all empty tool calls, set tool_calls=None
            tool_calls=tool_calls or None,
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
            model="None",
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
        frequency_penalty: float | None | NotGiven = NOT_GIVEN,
        max_completion_tokens: int | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = NOT_GIVEN,
        max_total_tokens: int | None | NotGiven = NOT_GIVEN,
        metadata: Metadata | None | NotGiven = NOT_GIVEN,
        n: int | None | NotGiven = NOT_GIVEN,
        stop: str | None | list[str] | None | NotGiven = NOT_GIVEN,
        store: bool | None | NotGiven = NOT_GIVEN,
        temperature: float | None | NotGiven = NOT_GIVEN,
        tool_choice: ChatCompletionToolChoiceOptionParam | NotGiven = NOT_GIVEN,
        tools: Iterable[ChatCompletionToolParam] | NotGiven = NOT_GIVEN,
        top_k: int | None | NotGiven = NOT_GIVEN,
        top_p: float | None | NotGiven = NOT_GIVEN,
        extra_body: Body | None = None,
        areal_cache: InteractionCache | None = None,
        _completion_id: str | None = None,
        processor_cache: ProcessorCallCache | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[ChatCompletionChunk, None]: ...

    @overload
    async def create(
        self,
        *,
        messages: Iterable[ChatCompletionMessageParam],
        stream: Literal[False] | NotGiven = NOT_GIVEN,
        frequency_penalty: float | None | NotGiven = NOT_GIVEN,
        max_completion_tokens: int | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = NOT_GIVEN,
        max_total_tokens: int | None | NotGiven = NOT_GIVEN,
        metadata: Metadata | None | NotGiven = NOT_GIVEN,
        n: int | None | NotGiven = NOT_GIVEN,
        stop: str | None | list[str] | None | NotGiven = NOT_GIVEN,
        store: bool | None | NotGiven = NOT_GIVEN,
        temperature: float | None | NotGiven = NOT_GIVEN,
        tool_choice: ChatCompletionToolChoiceOptionParam | NotGiven = NOT_GIVEN,
        tools: Iterable[ChatCompletionToolParam] | NotGiven = NOT_GIVEN,
        top_k: int | None | NotGiven = NOT_GIVEN,
        top_p: float | None | NotGiven = NOT_GIVEN,
        extra_body: Body | None = None,
        areal_cache: InteractionCache | None = None,
        _completion_id: str | None = None,
        processor_cache: ProcessorCallCache | None = None,
        **kwargs: Any,
    ) -> ChatCompletion: ...

    async def create(
        self,
        *,
        messages: Iterable[ChatCompletionMessageParam],
        stream: bool | NotGiven = NOT_GIVEN,
        frequency_penalty: float | None | NotGiven = NOT_GIVEN,
        max_completion_tokens: int | None | NotGiven = NOT_GIVEN,
        max_tokens: int | None | NotGiven = NOT_GIVEN,
        max_total_tokens: int | None | NotGiven = NOT_GIVEN,
        metadata: Metadata | None | NotGiven = NOT_GIVEN,
        n: int | None | NotGiven = NOT_GIVEN,
        stop: str | None | list[str] | None | NotGiven = NOT_GIVEN,
        store: bool | None | NotGiven = NOT_GIVEN,
        temperature: float | None | NotGiven = NOT_GIVEN,
        tool_choice: ChatCompletionToolChoiceOptionParam | NotGiven = NOT_GIVEN,
        tools: Iterable[ChatCompletionToolParam] | NotGiven = NOT_GIVEN,
        top_k: int | None | NotGiven = NOT_GIVEN,
        top_p: float | None | NotGiven = NOT_GIVEN,
        extra_body: Body | None = None,
        areal_cache: InteractionCache | None = None,
        _completion_id: str | None = None,
        processor_cache: ProcessorCallCache | None = None,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncGenerator[ChatCompletionChunk, None]:
        """Override create method to use AReaL engine and cache responses."""

        is_streaming = not is_omitted(stream) and stream is True

        # Extract and validate supported parameters
        cache, interaction = None, None
        completion_id = _completion_id or f"chatcmpl-{uuid.uuid4().hex[:29]}"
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
        chat_template_kwargs = _merge_chat_template_kwargs(
            self.chat_template_kwargs, extra_body
        )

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
                score_centering_top_k=self.score_centering_top_k,
            )
            cache[completion_id] = interaction

        # Convert messages to prompt format
        tools_list = None
        if not is_omitted(tools):
            if not isinstance(tools, Iterable):
                raise TypeError("tools must be an iterable of ChatCompletionToolParam")
            tools_list = list(tools)

        image_data, messages_for_tokenizer, _ = _extract_images_from_messages(
            messages_list
        )
        has_images = len(image_data) > 0

        tokenizer_messages = messages_for_tokenizer if has_images else messages_list
        tokenizer_messages = _postprocess_tool_call_arguments_for_template(
            tokenizer_messages
        )
        vision_prompt: _VisionPrompt | None = None
        if has_images:
            _require_processor(self.processor)
        if self.chat_template_type == "hf":
            if has_images:
                vision_prompt = await _acached_vision_prompt(
                    processor_cache,
                    _process_vision_prompt,
                    self.processor,
                    apply_chat_template(
                        self.tokenizer,
                        tokenizer_messages,
                        tools=tools_list,
                        add_generation_prompt=True,
                        tokenize=False,
                        **chat_template_kwargs,
                    ),
                    image_data,
                )
                prompt_token_ids = vision_prompt.input_ids
            else:
                prompt_token_ids = await asyncio.to_thread(
                    apply_chat_template,
                    self.tokenizer,
                    tokenizer_messages,
                    tools=tools_list,
                    add_generation_prompt=True,
                    tokenize=True,
                    **chat_template_kwargs,
                )
        elif self.chat_template_type == "concat":
            concat_messages = (
                interaction.remaining_messages
                if interaction is not None
                else messages_list
            )
            if has_images:
                vision_prompt = await _acached_vision_prompt(
                    processor_cache,
                    concat_vision_prompt_with_parent,
                    concat_messages,
                    interaction.parent if interaction is not None else None,
                    self.tokenizer,
                    self.processor,
                    tools=tools_list,
                    extra_body=extra_body,
                    chat_template_kwargs=chat_template_kwargs,
                )
                prompt_token_ids = vision_prompt.input_ids
            else:
                concat_tok_messages = _postprocess_tool_call_arguments_for_template(
                    concat_messages
                )
                prompt_token_ids = await asyncio.to_thread(
                    concat_prompt_token_ids_with_parent,
                    concat_tok_messages,
                    interaction.parent if interaction is not None else None,
                    self.tokenizer,
                    tools=tools_list,
                    extra_body=extra_body,
                    chat_template_kwargs=chat_template_kwargs,
                )
        else:
            raise RuntimeError(
                f"Unsupported chat_template_type {self.chat_template_type}"
            )

        if interaction is not None and vision_prompt is not None:
            interaction.mm_token_type_ids = vision_prompt.mm_token_type_ids
            interaction.multi_modal_input = vision_prompt.multi_modal_input

        # A text-only turn can parent a later image turn. Keep a snapshot because
        # generation resume mutates the request's copy.
        collapsed_prompt_token_ids = (
            vision_prompt.collapsed_input_ids
            if vision_prompt is not None
            else prompt_token_ids
        )
        if interaction is not None and self._retains_collapsed_prompts():
            interaction.collapsed_input_ids = list(collapsed_prompt_token_ids)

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
                    prompt_tokens=len(prompt_token_ids),
                    max_tokens=max_total_tokens_final,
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

        resolved_max_tokens = _resolve_request_max_tokens(
            prompt_len=len(prompt_token_ids),
            max_new_tokens=max_new_tokens,
            max_total_tokens=max_total_tokens_final,
        )

        # Create generation config
        gconfig = GenerationHyperparameters(
            n_samples=n,
            temperature=temp,
            max_new_tokens=max_new_tokens,
            max_tokens=resolved_max_tokens,
            top_p=top_p_val,
            top_k=top_k_val,
            stop=stop_tokens,
            greedy=temp == 0,
            frequency_penalty=frequency_penalty,
            lora_name=self.lora_name,
            score_centering_top_k=self.score_centering_top_k,
            stop_token_ids=list(
                set([self.tokenizer.eos_token_id, self.tokenizer.pad_token_id])
            ),
        )

        model_request = ModelRequest(
            input_ids=prompt_token_ids,
            gconfig=gconfig,
            rid=str(uuid.uuid4()),
            metadata=metadata if not is_omitted(metadata) else {},
            tokenizer=self.tokenizer,
            processor=self.processor,
            image_data=image_data if has_images else None,
            # Its own list: the engine extends this in place as generation
            # resumes, and the interaction's snapshot must not follow.
            collapsed_input_ids=(
                list(collapsed_prompt_token_ids) if has_images else None
            ),
        )

        # Call inference engine
        response = await self.engine.agenerate(model_request)
        drop_vision_pad_tokens(response, self.vision_pad_ids)
        output_text = self.tokenizer.decode(response.output_tokens_without_stop)

        # Parse tool calls.
        tool_calls = None
        try:
            if (is_omitted(tool_choice) or tool_choice != "none") and tools_list:
                tool_calls, output_text, response.stop_reason = await asyncio.to_thread(
                    process_tool_calls,
                    output_text,
                    tools_list,
                    self.tool_call_parser,
                    self.reasoning_parser,
                    response.stop_reason,
                    tokenizer=self.tokenizer,
                )
        except json.JSONDecodeError as e:
            logger.warning(
                f"Failed to parse tool calls from output text: {e}, output_text:\n"
                f"{output_text}"
            )

        # If streaming is requested, return an async generator
        if is_streaming:
            # Update cache BEFORE returning the generator to ensure the interaction
            # is recorded even if the generator is never iterated. This is critical
            # because LiteLLM's streaming adapter generates initial chunks (e.g.,
            # message_start, content_block_start) before iterating the original
            # generator, so if the client disconnects early, the cache update
            # code inside the generator would never execute.
            if cache is not None:
                chat_completion, output_message = self._build_chat_completion(
                    completion_id=completion_id,
                    current_time=current_time,
                    output_text=output_text,
                    tool_calls=tool_calls,
                    response=response,
                )
                cache[completion_id].completion = chat_completion
                cache[completion_id].model_response = response
                cache[completion_id].output_message_list = [
                    output_message.model_dump(exclude_none=True)
                ]
            return self._create_stream(
                completion_id=completion_id,
                current_time=current_time,
                output_text=output_text,
                tool_calls=tool_calls,
                response=response,
            )

        # Create proper ChatCompletion object with all required fields
        chat_completion, output_message = self._build_chat_completion(
            completion_id=completion_id,
            current_time=current_time,
            output_text=output_text,
            tool_calls=tool_calls,
            response=response,
        )

        if cache is not None:
            cache[completion_id].completion = chat_completion
            cache[completion_id].model_response = response
            cache[completion_id].output_message_list = [
                output_message.model_dump(exclude_none=True)
            ]
        return chat_completion

    async def _create_stream(
        self,
        completion_id: str,
        current_time: int,
        output_text: str,
        tool_calls: list | None,
        response: ModelResponse,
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
                model="None",
                object="chat.completion.chunk",
            )

            # Content chunks - yield the full text as one chunk
            # (In a true streaming implementation, this would be broken into smaller pieces)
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
                    model="None",
                    object="chat.completion.chunk",
                )

            # Tool calls chunks (if any)
            if tool_calls:
                for idx, tool_call in enumerate(tool_calls):
                    tool_call = cast(ChatCompletionMessageFunctionToolCall, tool_call)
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
                        model="None",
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
                model="None",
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


class AsyncResponsesWithReward(BaseAsyncResponses):
    """Extended AsyncResponses that adds caching and reward functionality."""

    def __init__(
        self,
        client,
        engine: TRolloutEngine,
        tokenizer: "PreTrainedTokenizerFast",
        cache: InteractionCache,
        tool_call_parser: str,
        reasoning_parser: str,
        engine_max_tokens: int | None = None,
        chat_template_type: str = "hf",
        chat_template_kwargs: Mapping[str, Any] | None = None,
        lora_name: str = "",
        processor: Any | None = None,
        score_centering_top_k: int = 0,
    ):
        super().__init__(client)
        self.engine = engine
        self.tokenizer = tokenizer
        self.tool_call_parser = tool_call_parser
        self.reasoning_parser = reasoning_parser
        self._cache = cache
        self.engine_max_tokens = engine_max_tokens
        self.chat_template_type = chat_template_type
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.lora_name = lora_name
        self.processor = processor
        self.vision_pad_ids = vision_pad_token_ids(tokenizer, processor=processor)
        self.score_centering_top_k = score_centering_top_k

    def _retains_collapsed_prompts(self) -> bool:
        """Whether a future concat child could read the collapsed prompt."""
        return self.processor is not None and self.chat_template_type == "concat"

    async def create(
        self,
        *,
        include: list[str] | None | NotGiven = NOT_GIVEN,
        input: str | ResponseInputParam | NotGiven = NOT_GIVEN,
        instructions: str | None | NotGiven = NOT_GIVEN,
        max_output_tokens: int | None | NotGiven = NOT_GIVEN,
        metadata: Metadata | None | NotGiven = NOT_GIVEN,
        tool_choice: response_create_params.ToolChoice | NotGiven = NOT_GIVEN,
        tools: Iterable[ToolParam] | NotGiven = NOT_GIVEN,
        temperature: float | None | NotGiven = NOT_GIVEN,
        top_k: int | None | NotGiven = NOT_GIVEN,
        top_p: float | None | NotGiven = NOT_GIVEN,
        frequency_penalty: float | None | NotGiven = NOT_GIVEN,
        extra_body: Body | None = None,
        areal_cache: dict[str, InteractionWithTokenLogpReward] | None = None,
        processor_cache: ProcessorCallCache | None = None,
        **kwargs: Any,
    ) -> Response:
        """Override create method to use AReaL engine"""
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
        chat_template_kwargs = _merge_chat_template_kwargs(
            self.chat_template_kwargs, extra_body
        )

        # Build a simple messages list compatible with tokenizer chat template
        messages_list: list[dict] = []
        if not is_omitted(instructions):
            messages_list = [
                {"role": "system", "content": instructions},
            ]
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
            for item in normalized_input:
                messages_list += _build_messages_list(item)
        else:
            raise ValueError(
                "Unsupported Responses input format: "
                "expected str or list of message items with input_text."
            )
        interaction = InteractionWithTokenLogpReward(
            messages=deepcopy(messages_list),  # Store a copy of the input messages
            chat_template_type=self.chat_template_type,
            score_centering_top_k=self.score_centering_top_k,
            input_data=(
                deepcopy(input) if not is_omitted(input) else ""
            ),  # Store a copy of the input data
        )
        cache[resp_id] = interaction

        # Apply chat template
        tools_list = None
        if not is_omitted(tools):
            if not isinstance(tools, Iterable):
                raise TypeError("tools must be an iterable of ChatCompletionToolParam")
            tools_list = list(tools)

        image_data, messages_for_tokenizer, _ = _extract_images_from_messages(
            messages_list
        )
        has_images = len(image_data) > 0

        tokenizer_messages = messages_for_tokenizer if has_images else messages_list
        tokenizer_messages = _postprocess_tool_call_arguments_for_template(
            tokenizer_messages
        )
        vision_prompt: _VisionPrompt | None = None
        if has_images:
            _require_processor(self.processor)
        if self.chat_template_type == "hf":
            if has_images:
                vision_prompt = await _acached_vision_prompt(
                    processor_cache,
                    _process_vision_prompt,
                    self.processor,
                    apply_chat_template(
                        self.tokenizer,
                        tokenizer_messages,
                        tools=tools_list,
                        add_generation_prompt=True,
                        tokenize=False,
                        **chat_template_kwargs,
                    ),
                    image_data,
                )
                prompt_token_ids = vision_prompt.input_ids
            else:
                prompt_token_ids = apply_chat_template(
                    self.tokenizer,
                    tokenizer_messages,
                    tools=tools_list,
                    add_generation_prompt=True,
                    tokenize=True,
                    **chat_template_kwargs,
                )
        elif self.chat_template_type == "concat":
            remaining = interaction.remaining_messages
            if has_images:
                vision_prompt = await _acached_vision_prompt(
                    processor_cache,
                    concat_vision_prompt_with_parent,
                    remaining,
                    interaction.parent if interaction is not None else None,
                    self.tokenizer,
                    self.processor,
                    tools=tools_list,
                    extra_body=extra_body,
                    chat_template_kwargs=chat_template_kwargs,
                )
                prompt_token_ids = vision_prompt.input_ids
            else:
                prompt_token_ids = concat_prompt_token_ids_with_parent(
                    remaining,
                    interaction.parent if interaction is not None else None,
                    self.tokenizer,
                    tools=tools_list,
                    extra_body=extra_body,
                    chat_template_kwargs=chat_template_kwargs,
                )
        else:
            raise RuntimeError(
                f"Unsupported chat_template_type {self.chat_template_type}"
            )

        if interaction is not None and vision_prompt is not None:
            interaction.mm_token_type_ids = vision_prompt.mm_token_type_ids
            interaction.multi_modal_input = vision_prompt.multi_modal_input

        # A text-only turn can parent a later image turn. Keep a snapshot because
        # generation resume mutates the request's copy.
        collapsed_prompt_token_ids = (
            vision_prompt.collapsed_input_ids
            if vision_prompt is not None
            else prompt_token_ids
        )
        if interaction is not None and self._retains_collapsed_prompts():
            interaction.collapsed_input_ids = list(collapsed_prompt_token_ids)

        # Map sampling params
        temp = 1.0 if is_omitted(temperature) else (temperature or 0.0)
        top_p_val = 1.0 if is_omitted(top_p) else (top_p or 1.0)
        top_k_val = int(1e8) if is_omitted(top_k) or top_k is None else int(top_k)
        max_new_tokens = None
        if self.engine_max_tokens is not None:
            max_new_tokens = self.engine_max_tokens - len(prompt_token_ids)
            if max_new_tokens <= 0:
                if interaction is not None and cache is not None and resp_id in cache:
                    # Remove the interaction from cache on failure
                    del cache[resp_id]
                raise ValueError(
                    f"len of prompt tokens {len(prompt_token_ids)} exceeds engine_max_tokens {self.engine_max_tokens}"
                )
        if not is_omitted(max_output_tokens):
            if max_new_tokens is None:
                max_new_tokens = max_output_tokens
            else:
                max_new_tokens = min(max_new_tokens, max_output_tokens)
        if max_new_tokens is None:
            max_new_tokens = 512  # Default value
            logger.warning("max_output_tokens not specified, defaulting to 512.")

        stop = kwargs.get("stop", None)
        if stop is not None and self.chat_template_type == "concat":
            logger.warning(
                "stop tokens are not supported in concat mode yet; ignoring stop tokens."
            )
            stop = None
        if is_omitted(frequency_penalty):
            frequency_penalty = 0.0

        resolved_max_tokens = _resolve_request_max_tokens(
            prompt_len=len(prompt_token_ids),
            max_new_tokens=max_new_tokens,
            max_total_tokens=self.engine_max_tokens,
        )

        # Create generation config and request
        gconfig = GenerationHyperparameters(
            n_samples=1,
            temperature=temp,
            max_new_tokens=max_new_tokens,
            max_tokens=resolved_max_tokens,
            top_p=top_p_val,
            top_k=top_k_val,
            stop=stop,
            greedy=temp == 0,
            frequency_penalty=frequency_penalty,
            lora_name=self.lora_name,
            score_centering_top_k=self.score_centering_top_k,
            stop_token_ids=list(
                set([self.tokenizer.eos_token_id, self.tokenizer.pad_token_id])
            ),
        )

        model_request = ModelRequest(
            input_ids=prompt_token_ids,
            gconfig=gconfig,
            rid=str(uuid.uuid4()),
            metadata=metadata if not is_omitted(metadata) else {},
            tokenizer=self.tokenizer,
            processor=self.processor,
            image_data=image_data if has_images else None,
            # Its own list: the engine extends this in place as generation
            # resumes, and the interaction's snapshot must not follow.
            collapsed_input_ids=(
                list(collapsed_prompt_token_ids) if has_images else None
            ),
        )

        # Call inference engine
        engine_resp = await self.engine.agenerate(model_request)
        drop_vision_pad_tokens(engine_resp, self.vision_pad_ids)
        output_text = self.tokenizer.decode(engine_resp.output_tokens_without_stop)

        # Parse tool calls.
        tool_calls = None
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
                )
        except json.JSONDecodeError as e:
            logger.warning(
                f"Failed to parse tool calls from output text: {e}, output_text:\n"
                f"{output_text}"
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
            input_tokens_details=InputTokensDetails(
                cached_tokens=0, cache_write_tokens=0
            ),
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
            model="None",
            object="response",
            output=resp_output,
            parallel_tool_calls=False,
            temperature=temp,
            tool_choice=tool_choice if not is_omitted(tool_choice) else "none",
            tools=tools_list,
            top_p=top_p_val,
            background=None,
            conversation=None,
            max_output_tokens=max_new_tokens,
            max_tool_calls=None,
            previous_response_id=None,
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

        cache[resp_id].response = deepcopy(response)
        cache[resp_id].model_response = engine_resp
        cache[resp_id].output_message_list = [
            o.model_dump(exclude_none=True) for o in resp_output
        ]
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
    """

    def __init__(
        self,
        engine: TRolloutEngine,
        tokenizer: "PreTrainedTokenizerFast",
        tool_call_parser: str = "qwen",
        reasoning_parser: str = "qwen3",
        engine_max_tokens: int | None = None,
        chat_template_type: str = "hf",
        chat_template_kwargs: Mapping[str, Any] | None = None,
        lora_name: str = "",
        processor: Any | None = None,
        score_centering_top_k: int = 0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.engine = engine
        self.tokenizer = tokenizer
        self.tool_call_parser = tool_call_parser
        self.reasoning_parser = reasoning_parser
        self.lora_name = lora_name
        self.processor = processor
        self.score_centering_top_k = score_centering_top_k

        # Use an ordered dict to maintain insertion order of completions/responses
        self._cache: InteractionCache = InteractionCache()

        # Override responses with our extended implementation
        self.responses = AsyncResponsesWithReward(
            self,
            engine,
            tokenizer,
            self._cache,
            tool_call_parser=self.tool_call_parser,
            reasoning_parser=self.reasoning_parser,
            engine_max_tokens=engine_max_tokens,
            chat_template_type=chat_template_type,
            chat_template_kwargs=chat_template_kwargs,
            lora_name=lora_name,
            processor=processor,
            score_centering_top_k=self.score_centering_top_k,
        )

        # Override chat.completions with our extended implementation
        self.chat.completions = AsyncCompletionsWithReward(
            self,
            engine,
            tokenizer,
            self._cache,
            tool_call_parser=self.tool_call_parser,
            reasoning_parser=self.reasoning_parser,
            engine_max_tokens=engine_max_tokens,
            chat_template_type=chat_template_type,
            chat_template_kwargs=chat_template_kwargs,
            lora_name=lora_name,
            processor=processor,
            score_centering_top_k=self.score_centering_top_k,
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

    def apply_reward_discount(self, turn_discount: float = 1.0) -> None:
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

        Returns
        -------
        Dict[str, InteractionWithTokenLogpReward]
            A shallow copy of the completion/response cache after rewards have been
            updated in-place.
        """
        return self._cache.apply_reward_discount(turn_discount)

    def export_interactions(
        self, style: str
    ) -> dict[str, InteractionWithTokenLogpReward]:
        """Export cached completions/responses in different formats.

        When ``style='concat'``, this method constructs a conversation tree by
        linking completions/responses whose input message lists form a strict-prefix
        relationship. The longest-prefix rule is used to determine each node's
        parent. It then returns only leaf-node completions/responses (those without
        children). No reward propagation is performed here.

        When ``style='individual'``, all cached completions/responses are returned as-is
        without constructing the tree.

        Parameters
        ----------
        style : str, optional
            The export style, either ``'concat'`` (build tree and return leaves)
            or ``'individual'`` (return all), by default 'concat'.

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
        return self._cache.export_interactions(style)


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
