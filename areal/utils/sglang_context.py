# SPDX-License-Identifier: Apache-2.0

"""SGLang generation limits for clients running outside the server process."""

from collections.abc import Mapping
from typing import Any


def sglang_generation_context_limit(server_args: Mapping[str, Any]) -> int | None:
    """Return the usable context for explicitly configured EAGLE decoding.

    SGLang's TokenizerManager counts draft slots as part of the input when
    validating a request. Mirror compute_num_reserved_tokens without importing
    the server runtime or requiring its process-local configuration.
    """
    algorithm = (server_args.get("speculative_algorithm") or "").upper()
    if algorithm not in {"NEXTN", "EAGLE", "EAGLE3", "FROZEN_KV_MTP"}:
        return None

    context = server_args.get("context_length")
    steps = server_args.get("speculative_num_steps")
    topk = server_args.get("speculative_eagle_topk")
    if context is None or steps is None or topk is None:
        # SGLang can infer these from the model. Don't guess its defaults.
        return None

    # SGLang normalizes a linear draft chain to include one bonus token.
    draft = steps + 1 if topk == 1 else server_args.get("speculative_num_draft_tokens")
    if draft is None:
        return None
    reserved = max(
        topk * steps, draft, server_args.get("max_speculative_num_draft_tokens") or 0
    )
    return context - reserved
