# SPDX-License-Identifier: Apache-2.0

"""Native Qwen4 reasoning and XML tool-call parsers for AReaL OpenAI proxies.

Aligned with the official ``Qwen/Qwen4-35B-A3B`` format (``qwen4_detector.py``
and SGLang ``Qwen4ReasoningDetector`` / ``Qwen4Detector``) so both v1 and v2
proxies support ``reasoning_parser='qwen4'`` and ``tool_call_parser='qwen4'``
even on SGLang releases that have not yet shipped native Qwen4 detectors.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
)
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall

ToolCallObject = ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall
ToolCallBuilder = Callable[[str, str, bool], ToolCallObject]


class Qwen4ReasoningParser:
    """Reasoning parser for Qwen4's prompt-opened ``<think>...</think>`` format.

    Qwen4's chat template ends the generation prompt with ``<think>`` when
    thinking is enabled and ``<think></think>`` when thinking is disabled.
    Consequently:

    - With ``force_reasoning=True``, any echoed opening ``<think>`` at the
      very start of output is stripped and the first ``</think>`` closes the
      reasoning block.
    - With ``force_reasoning=False``, the entire output is normal content;
      literal ``<think>`` or ``</think>`` tokens inside the answer are text.
    - With ``force_reasoning=None``, only an explicit leading ``<think>``
      opens a reasoning block.
    """

    THINK_START = "<think>"
    THINK_END = "</think>"

    def parse_non_stream(
        self,
        text: str,
        *,
        force_reasoning: bool | None = None,
    ) -> tuple[str, str]:
        """Split ``text`` into ``(reasoning_text, normal_text)``."""
        if not text:
            return "", ""

        lead = len(text) - len(text.lstrip("\n"))
        if force_reasoning is False:
            return "", text

        if force_reasoning is True:
            body = text
            if body[lead:].startswith(self.THINK_START):
                body = body[lead + len(self.THINK_START) :]
            reasoning_text, _, normal_text = body.partition(self.THINK_END)
            return reasoning_text, normal_text

        if text[lead:].startswith(self.THINK_START):
            body = text[lead + len(self.THINK_START) :]
            reasoning_text, _, normal_text = body.partition(self.THINK_END)
            return reasoning_text, normal_text

        return "", text

    def split_raw_prefix(
        self,
        text: str,
        *,
        reasoning_prefilled: bool = False,
    ) -> tuple[str, str]:
        """Separate a raw leading reasoning prefix without rewriting its tags.

        Returns ``(raw_reasoning_prefix, remaining_content)`` so callers can
        parse tool calls strictly outside reasoning and re-attach the original
        prefix before downstream ``split_reasoning``.
        """
        if not text:
            return "", ""
        explicit_think = text.lstrip("\n").startswith(self.THINK_START)
        if explicit_think or reasoning_prefilled:
            end = text.find(self.THINK_END)
            if end >= 0:
                end += len(self.THINK_END)
                return text[:end], text[end:]
            return text, ""
        return "", text


class Qwen4ToolCallParser:
    """Parser for Qwen4 XML tool calls (``<tool_call><function=...><parameter=...>``)."""

    TOOL_OPEN = "<tool_call>"
    TOOL_CLOSE = "</tool_call>"

    _CALL_RE = re.compile(
        r"<tool_call>\s*<function=(?P<name>[^>\s]+)>\s*"
        r"(?P<body>.*?)\s*</function>\s*</tool_call>",
        re.DOTALL,
    )
    _STRICT_CALL_RE = re.compile(
        r"<tool_call>\r?\n<function=(?P<name>[^>\s]+)>\r?\n"
        r"(?P<body>.*?)</function>\r?\n</tool_call>",
        re.DOTALL,
    )
    _ARG_RE = re.compile(
        r"<parameter=(?P<key>[^>\s]+)>(?P<value>.*?)</parameter>",
        re.DOTALL,
    )
    _PROTOCOL_MARKER_RE = re.compile(
        r"</?(?:tool_call|function|parameter)(?=[\s=/>]|$)"
    )

    def __init__(self, reasoning_parser: Qwen4ReasoningParser | None = None) -> None:
        self._reasoning = reasoning_parser or Qwen4ReasoningParser()

    @staticmethod
    def _get(value: Any, key: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(key, default)
        return getattr(value, key, default)

    @classmethod
    def _schema_type(cls, schema: Any) -> str | None:
        if not isinstance(schema, dict):
            return None
        direct = schema.get("type")
        if isinstance(direct, str):
            return direct.lower()
        if isinstance(direct, list):
            return next(
                (str(item).lower() for item in direct if item != "null"),
                "null",
            )
        for union_key in ("anyOf", "oneOf"):
            choices = schema.get(union_key)
            if isinstance(choices, list):
                types = [cls._schema_type(choice) for choice in choices]
                return next((item for item in types if item and item != "null"), None)
        if "properties" in schema:
            return "object"
        if "items" in schema:
            return "array"
        if isinstance(schema.get("enum"), list):
            values = [item for item in schema["enum"] if item is not None]
            if not values:
                return "null"
            if all(isinstance(item, str) for item in values):
                return "string"
            if all(isinstance(item, bool) for item in values):
                return "boolean"
            if all(
                isinstance(item, int) and not isinstance(item, bool) for item in values
            ):
                return "integer"
            if all(
                isinstance(item, (int, float)) and not isinstance(item, bool)
                for item in values
            ):
                return "number"
        return None

    @classmethod
    def _decode_value(cls, raw: str, schema: Any = None) -> Any:
        kind = cls._schema_type(schema)
        if kind == "string":
            return raw
        try:
            value = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return raw
        if kind == "integer":
            if isinstance(value, int) and not isinstance(value, bool):
                return value
            if isinstance(value, float) and value.is_integer():
                return int(value)
            return raw
        if kind == "number":
            return (
                value
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else raw
            )
        if kind == "boolean":
            return value if isinstance(value, bool) else raw
        if kind == "object":
            return value if isinstance(value, dict) else raw
        if kind == "array":
            return value if isinstance(value, list) else raw
        if kind == "null":
            return None if value is None else raw
        return value

    @staticmethod
    def _clean_parameter_value(raw: str) -> str:
        raw = raw.replace("\r\n", "\n")
        if raw.startswith("\n"):
            raw = raw[1:]
        if raw.endswith("\n"):
            raw = raw[:-1]
        return raw

    @classmethod
    def _tool_schemas(cls, tools: list[Any] | None) -> dict[str, dict[str, Any]]:
        schemas: dict[str, dict[str, Any]] = {}
        for tool in tools or []:
            if cls._get(tool, "type") != "function":
                continue
            function = cls._get(tool, "function")
            target = function if function is not None else tool
            name = cls._get(target, "name")
            if not isinstance(name, str) or not name:
                continue
            parameters = cls._get(target, "parameters", {}) or {}
            properties = cls._get(parameters, "properties", {}) or {}
            schemas[name] = properties if isinstance(properties, dict) else {}
        return schemas

    def has_tool_protocol(
        self,
        text: str,
        *,
        reasoning_prefilled: bool = False,
    ) -> bool:
        """Whether visible content (outside reasoning) contains tool markers."""
        _, content = self._reasoning.split_raw_prefix(
            text, reasoning_prefilled=reasoning_prefilled
        )
        return self._PROTOCOL_MARKER_RE.search(content) is not None

    def parse(
        self,
        text: str,
        tools: list[Any],
        finish_reason: str,
        *,
        use_responses: bool = False,
        allow_recovery: bool = True,
        reasoning_prefilled: bool = False,
        build_tool_call: ToolCallBuilder,
    ) -> tuple[list[ToolCallObject] | None, str, str]:
        """Parse Qwen4 XML tool calls from model output."""
        if not allow_recovery:
            return self._parse_strict(
                text,
                tools,
                finish_reason,
                use_responses=use_responses,
                reasoning_prefilled=reasoning_prefilled,
                build_tool_call=build_tool_call,
            )
        return self._parse_permissive(
            text,
            tools,
            finish_reason,
            use_responses=use_responses,
            reasoning_prefilled=reasoning_prefilled,
            build_tool_call=build_tool_call,
        )

    def _parse_permissive(
        self,
        text: str,
        tools: list[Any],
        finish_reason: str,
        *,
        use_responses: bool,
        reasoning_prefilled: bool,
        build_tool_call: ToolCallBuilder,
    ) -> tuple[list[ToolCallObject] | None, str, str]:
        reasoning_prefix, content = self._reasoning.split_raw_prefix(
            text, reasoning_prefilled=reasoning_prefilled
        )
        if self.TOOL_OPEN not in content:
            return None, text, finish_reason

        schemas = self._tool_schemas(tools)
        calls: list[ToolCallObject] = []
        remove_spans: list[tuple[int, int]] = []

        for match in self._CALL_RE.finditer(content):
            name = match.group("name").strip()
            if not name:
                continue
            body = match.group("body")
            param_schemas = schemas.get(name, {})
            args: dict[str, Any] = {}
            for arg_match in self._ARG_RE.finditer(body):
                key = arg_match.group("key")
                cleaned = self._clean_parameter_value(arg_match.group("value"))
                args[key] = self._decode_value(cleaned, param_schemas.get(key))
            arguments = json.dumps(args, ensure_ascii=False)
            calls.append(build_tool_call(name, arguments, use_responses))
            remove_spans.append(match.span())

        if not calls:
            return None, text, finish_reason

        chunks: list[str] = []
        last = 0
        for start, end in remove_spans:
            chunks.append(content[last:start])
            last = end
        chunks.append(content[last:])
        cleaned_content = "".join(chunks).replace("<|im_end|>", "")

        if finish_reason == "stop":
            finish_reason = "tool_calls"
        return calls, reasoning_prefix + cleaned_content, finish_reason

    def _parse_strict(
        self,
        text: str,
        tools: list[Any],
        finish_reason: str,
        *,
        use_responses: bool,
        reasoning_prefilled: bool,
        build_tool_call: ToolCallBuilder,
    ) -> tuple[list[ToolCallObject] | None, str, str]:
        unchanged: tuple[list[ToolCallObject] | None, str, str] = (
            None,
            text,
            finish_reason,
        )
        reasoning_prefix, content = self._reasoning.split_raw_prefix(
            text, reasoning_prefilled=reasoning_prefilled
        )
        content = content.rstrip().removesuffix("<|im_end|>")
        first_call = content.find(self.TOOL_OPEN)
        if first_call < 0:
            return unchanged
        prefix = content[:first_call]
        if self._PROTOCOL_MARKER_RE.search(prefix):
            return unchanged

        schemas = self._tool_schemas(tools)
        tool_names = set(schemas)
        parsed: list[tuple[str, dict[str, Any]]] = []
        whitespace: list[str] = []
        cursor = first_call

        while cursor < len(content):
            match = self._STRICT_CALL_RE.match(content, cursor)
            if match is None:
                return unchanged
            name = match.group("name")
            if name not in tool_names:
                return unchanged
            body = match.group("body")
            param_schemas = schemas.get(name, {})
            args: dict[str, Any] = {}
            param_cursor = 0
            for arg_match in self._ARG_RE.finditer(body):
                if body[param_cursor : arg_match.start()].strip():
                    return unchanged
                key = arg_match.group("key")
                raw_value = arg_match.group("value")
                if (
                    "<" in key
                    or key in args
                    or self._PROTOCOL_MARKER_RE.search(raw_value)
                ):
                    return unchanged
                cleaned = self._clean_parameter_value(raw_value)
                args[key] = self._decode_value(cleaned, param_schemas.get(key))
                param_cursor = arg_match.end()
            if body[param_cursor:].strip():
                return unchanged
            parsed.append((name, args))

            cursor = match.end()
            ws_start = cursor
            while cursor < len(content) and content[cursor].isspace():
                cursor += 1
            whitespace.append(content[ws_start:cursor])

        calls = [
            build_tool_call(name, json.dumps(args, ensure_ascii=False), use_responses)
            for name, args in parsed
        ]
        return (
            calls,
            reasoning_prefix + prefix + "".join(whitespace),
            "tool_calls" if finish_reason == "stop" else finish_reason,
        )
