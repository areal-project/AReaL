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
        return messages


class StripAllSystemReminders:
    """Remove all ``<system-reminder>...</system-reminder>`` blocks."""

    _PATTERN = re.compile(r"<system-reminder>[\s\S]*?</system-reminder>")

    def __call__(self, messages: list[dict]) -> list[dict]:
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str) and "<system-reminder>" in content:
                msg["content"] = self._PATTERN.sub("", content)
        return messages


class MergeSystemMessages:
    """Merge leading system messages and demote mid-conversation ones in place.

    Anthropic requests may contain multiple leading system content blocks.
    Some adapters translate those blocks into separate OpenAI system messages,
    while Qwen chat templates accept at most one system message at index zero.

    Only consecutive leading ``role == "system"`` messages are coalesced into
    ``messages[0]``. Mid-conversation ``role == "system"`` messages (appearing
    after the first non-system message, such as agent reminders or background
    task notifications) are kept in their original chronological position and
    converted to ``role == "user"`` (or dropped when empty). This satisfies
    chat templates that reject mid-conversation system roles without mutating
    ``messages[0]`` and breaking prefix matching or KV-cache reuse.
    """

    @staticmethod
    def _is_empty_content(content: object) -> bool:
        return content is None or content == "" or content == []

    @classmethod
    def _merge_leading_system(cls, leading: list[dict]) -> dict:
        merged = dict(leading[0])
        if len(leading) == 1:
            content = leading[0].get("content")
            if isinstance(content, list):
                merged["content"] = list(content)
            elif content is None:
                merged["content"] = ""
            return merged

        has_list_content = any(isinstance(msg.get("content"), list) for msg in leading)
        if not has_list_content:
            contents = [
                content
                for msg in leading
                if isinstance((content := msg.get("content")), str) and content
            ]
            merged["content"] = "\n\n".join(contents)
            return merged

        blocks: list[object] = []
        for msg in leading:
            content = msg.get("content")
            if isinstance(content, list):
                blocks.extend(content)
            elif isinstance(content, str) and content:
                blocks.append({"type": "text", "text": content})
        merged["content"] = blocks if blocks else ""
        return merged

    def __call__(self, messages: list[dict]) -> list[dict]:
        if not messages or not any(msg.get("role") == "system" for msg in messages):
            return messages

        lead_end = 0
        while lead_end < len(messages) and messages[lead_end].get("role") == "system":
            lead_end += 1

        result: list[dict] = []
        if lead_end > 0:
            result.append(self._merge_leading_system(messages[:lead_end]))

        for msg in messages[lead_end:]:
            if msg.get("role") == "system":
                content = msg.get("content")
                if self._is_empty_content(content):
                    continue
                demoted = dict(msg)
                demoted["role"] = "user"
                if isinstance(content, list):
                    demoted["content"] = list(content)
                result.append(demoted)
            else:
                result.append(msg)

        return result


class StripAnthropicCacheFields:
    """Strip Anthropic-specific fields that are not preserved in stored output."""

    def __call__(self, messages: list[dict]) -> list[dict]:
        for msg in messages:
            msg.pop("cache_control", None)
            msg.pop("thinking_blocks", None)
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
