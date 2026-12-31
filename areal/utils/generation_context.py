# SPDX-License-Identifier: Apache-2.0

"""Shared prompt and total token limits for rollout clients and engines."""

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


@dataclass
class GenerationLimits:
    """Total token budget and an exclusive bound on prompt length."""

    context_length: int | None = None
    prompt_limit: int | None = None

    def prompt_error(self, length: int) -> str | None:
        if self.context_length is not None and length >= self.context_length:
            return (
                f"Prompt length {length} exhausts the usable context "
                f"of {self.context_length} tokens."
            )
        if self.prompt_limit is not None and length >= self.prompt_limit:
            return f"Prompt length {length} must be below {self.prompt_limit} tokens."
        return None


def resolve_generation_limits(
    backend: str | None, server_args: Mapping[str, Any] | None
) -> GenerationLimits:
    """Resolve known server limits without guessing runtime KV cache capacity."""
    if not server_args:
        return GenerationLimits()
    if backend == "sglang":
        context = server_args.get("context_length")
        if isinstance(context, int) and context > 0:
            # SGLang 0.5.20 TPWorker.get_worker_info bounds max_req_len by
            # context_len - 1, then sets max_req_input_len = max_req_len - 5.
            # validate_input_length rejects equality. A smaller KV pool may
            # lower this threshold further. Keep the draft budget independent.
            prompt_limit = (
                None if server_args.get("allow_auto_truncate") else context - 1 - 5
            )
            return GenerationLimits(
                context - _sglang_reserved_tokens(server_args), prompt_limit
            )
    elif backend == "vllm":
        # vLLM handles speculative lookahead internally. -1 requests auto-sizing.
        context = server_args.get("max_model_len")
        if isinstance(context, int) and context > 0:
            return GenerationLimits(context)
    return GenerationLimits()


def backend_context_length_message(status: int, body: str) -> str | None:
    """Classify only a complete HTTP 400 error from an inference backend."""
    if status != 400 or len(body) > 4096:
        return None
    try:
        response = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(response, dict):
        return None
    error = response.get("error")
    if isinstance(error, dict):
        detail = error
    elif response.get("object") == "error":
        detail = response
    else:
        return None
    message = detail.get("message")
    if not isinstance(message, str):
        return None
    if (
        detail.get("code") == "context_length_exceeded"
        or detail.get("type") == "context_length_exceeded"
        or is_sglang_context_rejection(message)
        or is_vllm_context_rejection(message)
    ):
        return message
    return None


def is_vllm_context_rejection(message: str) -> bool:
    """Recognize vLLM 0.19.1 context-length validation failures."""
    return message.startswith("This model's maximum context length is")


def is_sglang_context_rejection(message: str) -> bool:
    """Recognize SGLang tokenizer and scheduler input validation failures."""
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
    ):
        return True
    # Only a confirmed pre-generation rejection can safely release a route lease.
    match = re.fullmatch(
        r"Input length \(([0-9]{1,10}) tokens\) exceeds the maximum allowed "
        r"length \(([0-9]{1,10}) tokens\)\. Use a shorter input or enable --allow-auto-truncate\.",
        message,
    )
    return match is not None and int(match[1]) >= int(match[2])


def _sglang_reserved_tokens(server_args: Mapping[str, Any]) -> int:
    """Mirror SGLang 0.5.20 compute_num_reserved_tokens for explicit settings."""
    algorithm = (server_args.get("speculative_algorithm") or "").upper()
    if algorithm not in {"NEXTN", "EAGLE", "EAGLE3", "FROZEN_KV_MTP"}:
        return 0

    steps = server_args.get("speculative_num_steps")
    topk = server_args.get("speculative_eagle_topk")
    if steps is None or topk is None:
        # Model-dependent draft defaults are unknown outside the server.
        return 0

    # SGLang normalizes a linear draft chain to include one bonus token.
    draft = steps + 1 if topk == 1 else server_args.get("speculative_num_draft_tokens")
    if draft is None:
        return 0
    return max(
        topk * steps, draft, server_args.get("max_speculative_num_draft_tokens") or 0
    )
