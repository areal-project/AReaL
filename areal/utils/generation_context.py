# SPDX-License-Identifier: Apache-2.0

"""Translate inference server settings to a prompt-plus-completion limit."""

from collections.abc import Mapping
from typing import Any


def resolve_generation_context_limit(
    backend: str | None, server_args: Mapping[str, Any] | None
) -> int | None:
    """Return the usable context window when the backend declares one.

    Only deduct slots the server charges to the request during validation.
    vLLM 0.33 handles speculative lookahead internally and its OpenAI
    get_max_tokens uses the full max_model_len.
    """
    if not server_args:
        return None
    if backend == "sglang":
        context = server_args.get("context_length")
        reserved = _sglang_reserved_tokens(server_args)
    elif backend == "vllm":
        context = server_args.get("max_model_len")
        reserved = 0
    else:
        return None

    # An omitted or auto-sized window (e.g. vLLM's -1) is resolved at runtime.
    if not isinstance(context, int) or context <= 0:
        return None
    return context - reserved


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
