# SPDX-License-Identifier: Apache-2.0

"""Generation options for the built-in OpenAI agents."""

from typing import Any


def chat_completion_kwargs(**kwargs: Any) -> dict[str, Any]:
    """Translate AReaL sampling overrides to Chat Completions arguments."""
    # max_tokens in the shared generation config includes the prompt.
    kwargs.pop("max_tokens", None)
    kwargs.pop("max_turns", None)
    limit = kwargs.pop("max_new_tokens", None)
    if limit is not None:
        kwargs["max_completion_tokens"] = limit
    if "top_k" in kwargs:
        kwargs["extra_body"] = {
            **(kwargs.get("extra_body") or {}),
            "top_k": kwargs.pop("top_k"),
        }
    return kwargs
