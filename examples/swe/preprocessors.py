"""Message preprocessors for SWE-bench agent rollouts.

Preprocessors transform messages after Anthropic-to-OpenAI translation and
before they reach AReaL's OpenAI client. They remove volatile Claude Code
metadata that otherwise breaks prefix-based parent matching in concat export.
"""

import json
import re
from typing import Protocol, runtime_checkable


@runtime_checkable
class MessagePreprocessor(Protocol):
    """Protocol for message preprocessors."""

    def __call__(self, messages: list[dict]) -> list[dict]: ...


class StripAnthropicBillingHeader:
    """Remove per-request Anthropic billing header lines from system prompts."""

    _PATTERN = re.compile(r"^x-anthropic-billing-header:[^\n]*\n?", re.MULTILINE)

    def __call__(self, messages: list[dict]) -> list[dict]:
        if not messages:
            return messages
        first = messages[0]
        if first.get("role") == "system" and isinstance(first.get("content"), str):
            first["content"] = self._PATTERN.sub("", first["content"])
        return messages


def _is_text_part(part: object) -> bool:
    return (
        isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


def _rewrite_list_text_runs(
    content: list,
    pattern: re.Pattern[str],
    needle: str,
    *,
    drop_empty: bool = True,
) -> list | None:
    """Apply ``pattern`` across each contiguous run of text blocks in ``content``.

    Non-text blocks (such as ``image_url``) stay in place, while adjacent text
    blocks are joined with newlines so reminders split across blocks still match.
    """
    new_parts: list = []
    changed = False
    i = 0
    n = len(content)
    while i < n:
        if not _is_text_part(content[i]):
            new_parts.append(content[i])
            i += 1
            continue
        j = i
        while j < n and _is_text_part(content[j]):
            j += 1
        run = content[i:j]
        joined = "\n".join(part["text"] for part in run)
        if needle in joined:
            cleaned = pattern.sub("", joined)
            if cleaned != joined:
                changed = True
                if cleaned or not drop_empty:
                    if len(run) == 1:
                        new_parts.append({**run[0], "text": cleaned})
                    else:
                        new_parts.append({"type": "text", "text": cleaned})
                i = j
                continue
        new_parts.extend(run)
        i = j
    return new_parts if changed else None


class NormalizeSystemReminder:
    """Remove volatile ``currentDate`` lines from system reminders."""

    _PATTERN = re.compile(
        r"# currentDate\nToday's date is \d{4}-\d{2}-\d{2}\.\n?",
    )

    def __call__(self, messages: list[dict]) -> list[dict]:
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str) and "currentDate" in content:
                msg["content"] = self._PATTERN.sub("", content)
            elif isinstance(content, list):
                rewritten = _rewrite_list_text_runs(
                    content, self._PATTERN, "currentDate"
                )
                if rewritten is not None:
                    msg["content"] = rewritten
        return messages


class StripAllSystemReminders:
    """Remove all ``<system-reminder>...</system-reminder>`` blocks."""

    _PATTERN = re.compile(r"<system-reminder>[\s\S]*?</system-reminder>")

    def __call__(self, messages: list[dict]) -> list[dict]:
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str) and "<system-reminder>" in content:
                msg["content"] = self._PATTERN.sub("", content)
            elif isinstance(content, list):
                rewritten = _rewrite_list_text_runs(
                    content, self._PATTERN, "<system-reminder>"
                )
                if rewritten is not None:
                    msg["content"] = rewritten
        return messages


class MergeSystemMessages:
    """Merge all system messages into one leading message.

    Anthropic requests may contain multiple system content blocks.  Some
    adapters translate those blocks into separate OpenAI system messages,
    while Qwen chat templates accept exactly one system message at index zero.
    Coalescing the translated blocks preserves their order and keeps the
    remaining conversation unchanged.
    """

    def __call__(self, messages: list[dict]) -> list[dict]:
        system_messages = [msg for msg in messages if msg.get("role") == "system"]
        if not system_messages:
            return messages

        merged = dict(system_messages[0])
        contents = [
            content
            for msg in system_messages
            if isinstance((content := msg.get("content")), str) and content
        ]
        merged["content"] = "\n\n".join(contents)
        return [merged, *(msg for msg in messages if msg.get("role") != "system")]


class StripAnthropicCacheFields:
    """Strip Anthropic-specific fields that are not preserved in stored output."""

    def __call__(self, messages: list[dict]) -> list[dict]:
        for msg in messages:
            msg.pop("cache_control", None)
            msg.pop("thinking_blocks", None)
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict):
                        part.pop("cache_control", None)
            if "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    if isinstance(tc, dict):
                        tc.pop("cache_control", None)
                        tc.pop("provider_specific_fields", None)
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            fn.pop("cache_control", None)
        return messages


class NormalizeToolCallArguments:
    """Normalize tool_call arguments for deterministic comparison."""

    _TOOL_ARG_DEFAULTS: dict[tuple[str, str], object] = {
        ("Edit", "replace_all"): False,
    }

    @classmethod
    def _normalize_tool_arguments(
        cls,
        tool_name: str | None,
        args_dict: dict,
    ) -> dict:
        if tool_name is not None:
            for (tn, field), default in cls._TOOL_ARG_DEFAULTS.items():
                if tn == tool_name and args_dict.get(field) == default:
                    args_dict.pop(field, None)
        return args_dict

    def __call__(self, messages: list[dict]) -> list[dict]:
        for msg in messages:
            if "tool_calls" in msg:
                for tc in msg["tool_calls"]:
                    if isinstance(tc, dict):
                        fn = tc.get("function")
                        if isinstance(fn, dict):
                            tool_name = fn.get("name")
                            args = fn.get("arguments")
                            if isinstance(args, str):
                                try:
                                    parsed = json.loads(args)
                                    parsed = self._normalize_tool_arguments(
                                        tool_name,
                                        parsed,
                                    )
                                    fn["arguments"] = json.dumps(
                                        parsed,
                                        sort_keys=True,
                                        ensure_ascii=False,
                                    )
                                except (json.JSONDecodeError, TypeError):
                                    pass
                if msg.get("role") == "assistant" and "content" not in msg:
                    msg["content"] = ""
        return messages
