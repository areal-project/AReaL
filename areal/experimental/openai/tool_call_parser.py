# SPDX-License-Identifier: Apache-2.0

import json
import re
import traceback
import uuid
from types import SimpleNamespace
from typing import Any

from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall,
    Function,
)
from openai.types.responses.response_function_tool_call import ResponseFunctionToolCall

from areal.experimental.openai.qwen4_parser import (
    Qwen4ReasoningParser,
    Qwen4ToolCallParser,
)
from areal.utils import logging

logger = logging.getLogger("ToolCallParser")

_QWEN4_REASONING_PARSER = Qwen4ReasoningParser()
_QWEN4_TOOL_CALL_PARSER = Qwen4ToolCallParser(_QWEN4_REASONING_PARSER)
_STRICT_TOOL_CALL_PARSERS = ("qwen3_coder", "qwen4")


def split_reasoning(
    text: str,
    reasoning_parser: str | None,
    force_reasoning: bool | None = None,
) -> tuple[str, str]:
    """Split model reasoning while preserving the generic fallback contract."""
    if not reasoning_parser or not text:
        return "", text
    if reasoning_parser == "qwen4":
        try:
            from sglang.srt.parser.reasoning_parser import ReasoningParser

            if force_reasoning is not None:
                parser = ReasoningParser(
                    model_type=reasoning_parser,
                    stream_reasoning=False,
                    force_reasoning=force_reasoning,
                )
                reasoning_text, normal_text = parser.parse_non_stream(text)
                return reasoning_text or "", normal_text or ""
        except (ImportError, KeyError, ValueError):
            pass
        return _QWEN4_REASONING_PARSER.parse_non_stream(
            text, force_reasoning=force_reasoning
        )
    try:
        from sglang.srt.parser.reasoning_parser import ReasoningParser
    except ImportError:
        start, end = "<think>", "</think>"
        if force_reasoning:
            if end in text:
                return text.split(end, 1)
            return "", text
        lead = len(text) - len(text.lstrip("\n"))
        if text[lead:].startswith(start):
            body = text[lead + len(start) :]
            if end in body:
                return body.split(end, 1)
            return body, ""
        return "", text
    parser = ReasoningParser(
        model_type=reasoning_parser,
        stream_reasoning=False,
        force_reasoning=force_reasoning,
    )
    start = getattr(parser.detector, "think_start_token", "<think>")
    lead = len(text) - len(text.lstrip("\n"))
    if lead and text[lead:].startswith(start):
        text = text[lead:]
    reasoning_text, normal_text = parser.parse_non_stream(text)
    return reasoning_text or "", normal_text or ""


class InvalidToolCallError(ValueError):
    """The model emitted tool-call protocol syntax that cannot be parsed."""

    code = "invalid_tool_json"
    message = "invalid_tool_json: model emitted a malformed tool call"


_QWEN3_CODER_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(?P<body>.*?)\s*</tool_call>",
    re.DOTALL,
)
_QWEN3_CODER_FUNCTION_RE = re.compile(
    r"<function=(?P<name>[^>\s]+)>\s*(?P<body>.*?)\s*</function>",
    re.DOTALL,
)
_QWEN3_CODER_PARAMETER_RE = re.compile(
    r"<parameter=(?P<name>[^>\s]+)>(?P<value>.*?)</parameter>",
    re.DOTALL,
)
_QWEN3_CODER_MISLABELED_FUNCTION_OPEN_RE = re.compile(
    r"\A(?P<leading>\s*)<parameter=(?P<name>[^>\s]+)>",
    re.DOTALL,
)
_QWEN3_CODER_PROTOCOL_MARKER_RE = re.compile(
    r"</?(?:tool_call|function|parameter)(?=[\s=/>]|$)"
)

_SGLANG_TO_VLLM_TOOL_PARSER: dict[str, str] = {
    "qwen": "qwen3_xml",
    "qwen25": "qwen3_xml",
    "qwen3": "qwen3_xml",
    "qwen3_xml": "qwen3_xml",
    "qwen3_coder": "qwen3_coder",
    "hermes": "hermes",
    "llama3": "llama3_json",
    "llama3_json": "llama3_json",
    "llama4_json": "llama4_json",
    "mistral": "mistral",
    "openai": "openai",
    "deepseek_v3": "deepseek_v3",
}


def _split_qwen3_coder_reasoning(
    text: str, *, reasoning_prefilled: bool = False
) -> tuple[str, str]:
    """Separate explicit or prompt-prefilled thinking without rewriting it."""
    explicit_think = text.lstrip().startswith("<think>")
    if explicit_think or reasoning_prefilled:
        end = text.find("</think>")
        if end >= 0:
            end += len("</think>")
            return text[:end], text[end:]
        if explicit_think:
            return text, ""
        # Preserve support for calls emitted from prefilled thinking without
        # a closing tag. Only an observed close establishes this boundary.
    return "", text


def _qwen3_coder_has_tool_protocol(
    text: str, *, reasoning_prefilled: bool = False
) -> bool:
    """Ignore protocol examples inside explicit or prefilled thinking."""
    _, content = _split_qwen3_coder_reasoning(
        text, reasoning_prefilled=reasoning_prefilled
    )
    return _QWEN3_CODER_PROTOCOL_MARKER_RE.search(content) is not None


def _detect_think_and_return_ori_think(
    text: str, think_start_token: str, think_end_token: str
) -> tuple[str, str]:
    """
    return think text(with <think> and </think>) and normal text
    """
    # This code is copies from sglang https://github.com/sgl-project/sglang/blob/cb30d056e3bc1b2f70fa7c00e0844cfe15716d65/python/sglang/srt/parser/reasoning_parser.py#L18
    in_reasoning = think_start_token in text

    if not in_reasoning:
        return "", text

    # The text is considered to be in a reasoning block.
    processed_text = text.replace(think_start_token, "")

    if think_end_token not in processed_text:
        # Assume reasoning was truncated before `</think>` token
        return think_start_token + processed_text, ""

    # Extract reasoning content
    splits = processed_text.split(think_end_token, maxsplit=1)
    reasoning_text = splits[0]
    normal_text = splits[1]

    return think_start_token + reasoning_text + think_end_token, normal_text


def _iter_tool_definitions(tools: list[Any]) -> list[dict[str, Any]]:
    """Return OpenAI chat/responses tool definitions in a common shape."""
    tool_defs: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if isinstance(tool.get("function"), dict):
            tool_defs.append(tool["function"])
        elif tool.get("type") == "function":
            tool_defs.append(tool)
    return tool_defs


def _tool_argument_schemas(tools: list[Any]) -> dict[str, dict[str, dict[str, Any]]]:
    schemas: dict[str, dict[str, dict[str, Any]]] = {}
    for tool_def in _iter_tool_definitions(tools):
        name = tool_def.get("name")
        parameters = tool_def.get("parameters")
        if not isinstance(name, str) or not isinstance(parameters, dict):
            continue
        properties = parameters.get("properties")
        if isinstance(properties, dict):
            schemas[name] = {
                key: value
                for key, value in properties.items()
                if isinstance(value, dict)
            }
    return schemas


def _repair_qwen3_coder_mislabeled_function_open(
    body: str,
    tool_names: set[str],
) -> str:
    """Repair an attested Qwen3.8 outer function tag typo.

    Some Qwen3.8 rollouts emit ``<parameter=ToolName>`` as the first tag in a
    tool-call block while still closing it with ``</function>``. Only repair
    this exact shape when the name is one of the request's declared tools;
    other malformed output remains delegated to the backend parser.
    """
    if "<function=" in body or body.count("</function>") != 1:
        return body

    match = _QWEN3_CODER_MISLABELED_FUNCTION_OPEN_RE.match(body)
    if match is None or match.group("name") not in tool_names:
        return body

    return (
        match.group("leading")
        + f"<function={match.group('name')}>"
        + body[match.end() :]
    )


def _clean_qwen3_coder_parameter(raw_value: str) -> str:
    if raw_value.startswith("\n"):
        raw_value = raw_value[1:]
    if raw_value.endswith("\n"):
        raw_value = raw_value[:-1]
    return raw_value


def _coerce_qwen3_coder_parameter(
    value: str,
    schema: dict[str, Any] | None,
) -> Any:
    if not schema:
        return value

    typ = schema.get("type")
    if isinstance(typ, list):
        typ = next((t for t in typ if t != "null"), None)
    stripped = value.strip()

    try:
        if typ == "boolean":
            lowered = stripped.lower()
            if lowered == "true":
                return True
            if lowered == "false":
                return False
        if typ == "integer":
            return int(stripped)
        if typ == "number":
            return float(stripped)
        if typ in {"array", "object"}:
            return json.loads(stripped)
    except (TypeError, ValueError, json.JSONDecodeError):
        return value

    return value


def _build_tool_call(
    name: str,
    arguments: str,
    use_responses: bool,
) -> ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall:
    # json.loads accepts unpaired surrogate escapes in structured parameters.
    # Treat them as malformed model actions before the response reaches the
    # UTF-8 serializer, which would otherwise turn them into retryable 500s.
    try:
        arguments.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise InvalidToolCallError(InvalidToolCallError.message) from exc
    if use_responses:
        return ResponseFunctionToolCall(
            type="function_call",
            id=f"fc-{uuid.uuid4().hex[:24]}",
            call_id=f"call_{uuid.uuid4().hex[:24]}",
            name=name,
            arguments=arguments,
            status="completed",
        )
    return ChatCompletionMessageFunctionToolCall(
        type="function",
        id=f"call_{uuid.uuid4().hex[:24]}",
        function=Function(name=name, arguments=arguments),
    )


def _process_tool_calls_qwen3_coder_xml(
    text: str,
    tools: list[Any],
    finish_reason: str,
    use_responses: bool = False,
) -> tuple[
    list[ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall] | None,
    str,
    str,
]:
    """Parse Qwen3-Coder XML tool calls with ``<parameter=...>`` tags.

    Well-formed calls are parsed here to preserve their parameter values and
    apply schema-aware primitive conversion before backend-specific parsing.

    Malformed or argument-less XML is delegated to SGLang so this compatibility
    layer preserves the backend parser's permissive behavior.
    """

    reasoning_text, content_text = _detect_think_and_return_ori_think(
        text, "<think>", "</think>"
    )
    arg_schemas = _tool_argument_schemas(tools)
    tool_names = {
        tool_def["name"]
        for tool_def in _iter_tool_definitions(tools)
        if isinstance(tool_def.get("name"), str)
    }

    tool_calls: list[ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall]
    tool_calls = []
    remove_spans: list[tuple[int, int]] = []

    for tool_match in _QWEN3_CODER_TOOL_CALL_RE.finditer(content_text):
        block_calls: list[
            ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall
        ] = []
        body = _repair_qwen3_coder_mislabeled_function_open(
            tool_match.group("body"), tool_names
        )
        for fn_match in _QWEN3_CODER_FUNCTION_RE.finditer(body):
            tool_name = fn_match.group("name")
            fn_body = fn_match.group("body")
            # A parameter value that itself contains a literal "</parameter>"
            # makes the non-greedy regex truncate at the wrong tag, silently
            # producing wrong arguments. When opening/closing tags are unbalanced
            # the block is ambiguous, so delegate the complete response to the
            # backend parser rather than returning a partial result.
            if fn_body.count("<parameter=") != fn_body.count("</parameter>"):
                return None, text, finish_reason
            args: dict[str, Any] = {}
            for param_match in _QWEN3_CODER_PARAMETER_RE.finditer(fn_body):
                param_name = param_match.group("name")
                raw_param_value = param_match.group("value")
                # A balanced count of tags still hides nested pairs, e.g. a
                # value that contains its own "<parameter=...>...</parameter>".
                # The non-greedy regex truncates the outer value at the inner
                # closing tag, so treat any parameter marker inside the value as
                # ambiguous and delegate the complete response to the backend.
                if (
                    "<parameter=" in raw_param_value
                    or "</parameter>" in raw_param_value
                ):
                    return None, text, finish_reason
                param_value = _clean_qwen3_coder_parameter(raw_param_value)
                args[param_name] = _coerce_qwen3_coder_parameter(
                    param_value,
                    arg_schemas.get(tool_name, {}).get(param_name),
                )

            # SGLang accepts argument-less functions as ``{}``, regardless of
            # the tool schema. Delegate the whole response so mixed calls retain
            # the same behavior instead of silently dropping the empty call.
            if not args:
                return None, text, finish_reason

            arguments = json.dumps(args, ensure_ascii=False)
            block_calls.append(_build_tool_call(tool_name, arguments, use_responses))

        if block_calls:
            tool_calls.extend(block_calls)
            remove_spans.append(tool_match.span())

    if not tool_calls:
        return None, text, finish_reason

    if finish_reason == "stop":
        finish_reason = "tool_calls"

    chunks: list[str] = []
    last = 0
    for start, end in remove_spans:
        chunks.append(content_text[last:start])
        last = end
    chunks.append(content_text[last:])
    cleaned_text = "".join(chunks).replace("<|im_end|>", "")

    return tool_calls, reasoning_text + cleaned_text, finish_reason


def _process_tool_calls_qwen3_coder_no_recovery(
    text: str,
    tools: list[Any],
    finish_reason: str,
    use_responses: bool = False,
    reasoning_prefilled: bool = False,
) -> tuple[
    list[ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall] | None,
    str,
    str,
]:
    """Parse the entire Qwen3-Coder call suffix, or return the original text.

    Accept natural language before calls, whitespace between calls, and one
    terminal im_end token. Each tool_call must contain exactly one function,
    whose body contains only complete, uniquely named parameters. Never repair
    tags or delegate to another parser. Ordinary XML/code inside values is
    allowed, but literal tool-protocol delimiters are ambiguous and rejected.

    This validates the wire structure, not the tool's full JSON schema. Empty
    argument lists are valid syntax; required/type checks remain with the tool.
    Primitive conversion is the same as in the compatibility parser.
    """
    unchanged = (None, text, finish_reason)
    if reasoning_prefilled and not text.lstrip().startswith("<think>"):
        # A complete call may omit the think close and contain a literal
        # </think> in its arguments. Preserve that already-valid structure
        # before using a closing marker to separate prefilled reasoning.
        parsed = _process_tool_calls_qwen3_coder_no_recovery(
            text, tools, finish_reason, use_responses
        )
        if parsed[0] is not None:
            return parsed
    # Only a leading reasoning block is structural. A literal <think> inside
    # a string argument must not cause the call to be rewritten or removed.
    # The caller also knows when that leading block was opened by the prompt.
    reasoning_text, content_text = _split_qwen3_coder_reasoning(
        text, reasoning_prefilled=reasoning_prefilled
    )

    content_text = content_text.rstrip().removesuffix("<|im_end|>")
    first_call = content_text.find("<tool_call>")
    if first_call < 0:
        return unchanged
    prefix = content_text[:first_call]
    if _QWEN3_CODER_PROTOCOL_MARKER_RE.search(prefix):
        return unchanged

    arg_schemas = _tool_argument_schemas(tools)
    tool_names = {tool_def.get("name") for tool_def in _iter_tool_definitions(tools)}
    parsed: list[tuple[str, dict[str, Any]]] = []
    whitespace: list[str] = []
    cursor = first_call
    while cursor < len(content_text):
        tool_match = _QWEN3_CODER_TOOL_CALL_RE.match(content_text, cursor)
        if tool_match is None:
            return unchanged
        fn_match = _QWEN3_CODER_FUNCTION_RE.fullmatch(tool_match.group("body"))
        if fn_match is None or fn_match.group("name") not in tool_names:
            return unchanged

        tool_name = fn_match.group("name")
        fn_body = fn_match.group("body")
        args: dict[str, Any] = {}
        param_cursor = 0
        for param_match in _QWEN3_CODER_PARAMETER_RE.finditer(fn_body):
            if fn_body[param_cursor : param_match.start()].strip():
                return unchanged
            param_name = param_match.group("name")
            raw_value = param_match.group("value")
            if (
                "<" in param_name
                or param_name in args
                or _QWEN3_CODER_PROTOCOL_MARKER_RE.search(raw_value)
            ):
                return unchanged
            args[param_name] = _coerce_qwen3_coder_parameter(
                _clean_qwen3_coder_parameter(raw_value),
                arg_schemas.get(tool_name, {}).get(param_name),
            )
            param_cursor = param_match.end()
        if fn_body[param_cursor:].strip():
            return unchanged
        parsed.append((tool_name, args))

        cursor = tool_match.end()
        whitespace_start = cursor
        while cursor < len(content_text) and content_text[cursor].isspace():
            cursor += 1
        whitespace.append(content_text[whitespace_start:cursor])

    # Build calls only after validating every block: malformed later blocks
    # must never allow the valid prefix to execute.
    calls = [
        _build_tool_call(name, json.dumps(args, ensure_ascii=False), use_responses)
        for name, args in parsed
    ]
    return (
        calls,
        reasoning_text + prefix + "".join(whitespace),
        "tool_calls" if finish_reason == "stop" else finish_reason,
    )


def _process_tool_calls_sglang(
    text: str,
    tools: list[Any],
    tool_call_parser: str,
    reasoning_parser: str | None,
    finish_reason: str,
    use_responses: bool = False,
    reasoning_prefilled: bool = False,
) -> tuple[
    list[ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall] | None,
    str,
    str,
]:
    try:
        from sglang.srt.entrypoints.openai.protocol import Function as SglFunction
        from sglang.srt.entrypoints.openai.protocol import Tool as SglTool
        from sglang.srt.function_call.function_call_parser import (
            FunctionCallParser,
        )
        from sglang.srt.parser.reasoning_parser import ReasoningParser
    except ImportError:
        # Let the backend dispatcher try vLLM before giving up. Returning raw
        # text here would make an installed vLLM parser unreachable whenever
        # SGLang is absent.
        raise ModuleNotFoundError("SGLang tool-call parser is unavailable") from None

    if use_responses:
        tools = [
            SglTool(
                type=tool["type"],
                function=SglFunction(
                    name=tool.get("name"),
                    description=tool.get("description"),
                    parameters=tool.get("parameters"),
                ),
            )
            for tool in tools
        ]
    else:
        tools = [
            SglTool(type=tool["type"], function=SglFunction(**tool["function"]))
            for tool in tools
        ]

    try:
        parser_p = FunctionCallParser(tools, tool_call_parser)
    except (KeyError, ValueError) as e:
        raise ValueError(
            "Invalid rollout.openai.tool_call_parser="
            f"{tool_call_parser!r} for the SGLang backend: {e}. Use a parser "
            "supported by SGLang (for Qwen3-Coder use 'qwen3_coder')."
        ) from e

    # An empty reasoning parser is a supported way to disable reasoning
    # extraction. Tool-call parsing is independent of reasoning parsing and
    # must still work on the complete model output in that mode.
    if reasoning_parser:
        if reasoning_parser == "qwen4":
            reasoning_text, content_text = _QWEN4_REASONING_PARSER.split_raw_prefix(
                text, reasoning_prefilled=reasoning_prefilled
            )
        else:
            try:
                reasoning_parser_p = ReasoningParser(reasoning_parser)
            except (KeyError, ValueError) as e:
                raise ValueError(
                    "Invalid rollout.openai.reasoning_parser="
                    f"{reasoning_parser!r} while using tool_call_parser="
                    f"{tool_call_parser!r}: {e}. Use a supported SGLang model type "
                    "such as 'qwen3' or 'qwen4', or leave reasoning_parser empty to "
                    "disable reasoning extraction."
                ) from e

            reasoning_text, content_text = _detect_think_and_return_ori_think(
                text,
                reasoning_parser_p.detector.think_start_token,
                reasoning_parser_p.detector.think_end_token,
            )
    else:
        reasoning_text, content_text = "", text

    if parser_p.has_tool_call(content_text):
        try:
            content_text, call_info_list = parser_p.parse_non_stream(content_text)
            if not call_info_list:
                return None, text, finish_reason

            if use_responses:
                tool_calls = [
                    ResponseFunctionToolCall(
                        type="function_call",
                        id=f"fc-{uuid.uuid4().hex[:24]}",
                        call_id=f"call_{uuid.uuid4().hex[:24]}",
                        name=call_info.name,
                        arguments=call_info.parameters,
                        status="completed",
                    )
                    for call_info in call_info_list
                ]
            else:
                tool_calls = [
                    ChatCompletionMessageFunctionToolCall(
                        type="function",
                        id=f"call_{uuid.uuid4().hex[:24]}",
                        function=Function(
                            name=call_info.name, arguments=call_info.parameters
                        ),
                    )
                    for call_info in call_info_list
                ]

            if finish_reason == "stop":
                finish_reason = "tool_calls"
            return tool_calls, reasoning_text + content_text, finish_reason
        except Exception as e:
            logger.error(f"Tool call parsing error: {e}")
            traceback.print_exc()
            return None, text, finish_reason

    return None, text, finish_reason


def _process_tool_calls_vllm(
    text: str,
    tools: list[Any],
    tool_call_parser: str,
    reasoning_parser: str | None,
    finish_reason: str,
    use_responses: bool = False,
    tokenizer: Any = None,
) -> tuple[
    list[ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall] | None,
    str,
    str,
]:
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    # Use vllm's reasoning parser to get the think start/end tokens,
    # mirroring the sglang path which uses ReasoningParser.detector tokens.
    if tokenizer is not None and reasoning_parser:
        try:
            reasoning_parser_cls = ReasoningParserManager.get_reasoning_parser(
                reasoning_parser
            )
            reasoning_parser_inst = reasoning_parser_cls(tokenizer)
            if hasattr(reasoning_parser_inst, "start_token") and hasattr(
                reasoning_parser_inst, "end_token"
            ):
                reasoning_text, content_text = _detect_think_and_return_ori_think(
                    text,
                    reasoning_parser_inst.start_token,
                    reasoning_parser_inst.end_token,
                )
            else:
                reasoning_text, content_text = "", text
        except Exception as e:
            logger.warning(
                "Failed to initialize vLLM reasoning parser '%s': %s. "
                "Skipping reasoning extraction.",
                reasoning_parser,
                e,
            )
            reasoning_text, content_text = "", text
    else:
        reasoning_text, content_text = "", text

    vllm_name = _SGLANG_TO_VLLM_TOOL_PARSER.get(tool_call_parser, tool_call_parser)
    try:
        tool_parser_cls = ToolParserManager.get_tool_parser(vllm_name)
    except KeyError:
        logger.warning(
            "vLLM tool parser '%s' (mapped from '%s') not found; skipping tool call parsing.",
            vllm_name,
            tool_call_parser,
        )
        return None, text, finish_reason

    if tokenizer is None:
        logger.warning(
            "vLLM tool parser requires a tokenizer but none was provided; skipping tool call parsing."
        )
        return None, text, finish_reason

    tool_parser = tool_parser_cls(tokenizer)
    request = SimpleNamespace(
        tools=tools,
        tool_choice=None,
        skip_special_tokens=True,
    )

    try:
        tool_call_info = tool_parser.extract_tool_calls(content_text, request)
    except Exception as e:
        logger.error("vLLM tool call parsing error: %s", e)
        traceback.print_exc()
        return None, text, finish_reason

    if not tool_call_info.tools_called:
        return None, text, finish_reason

    if finish_reason == "stop":
        finish_reason = "tool_calls"

    remaining_content = tool_call_info.content or ""

    if use_responses:
        result_tool_calls = [
            ResponseFunctionToolCall(
                type="function_call",
                id=f"fc-{uuid.uuid4().hex[:24]}",
                call_id=f"call_{uuid.uuid4().hex[:24]}",
                name=tc.function.name,
                arguments=tc.function.arguments,
                status="completed",
            )
            for tc in tool_call_info.tool_calls
        ]
    else:
        result_tool_calls = [
            ChatCompletionMessageFunctionToolCall(
                type="function",
                id=f"call_{uuid.uuid4().hex[:24]}",
                function=Function(
                    name=tc.function.name,
                    arguments=tc.function.arguments,
                ),
            )
            for tc in tool_call_info.tool_calls
        ]

    return result_tool_calls, reasoning_text + remaining_content, finish_reason


def process_tool_calls(
    text: str,
    tools: list[Any],
    tool_call_parser: str,
    reasoning_parser: str | None,
    finish_reason: str,
    use_responses: bool = False,
    tokenizer: Any = None,
    tool_call_parser_allow_recovery: bool = True,
    reasoning_prefilled: bool = False,
) -> tuple[
    list[ChatCompletionMessageFunctionToolCall | ResponseFunctionToolCall] | None,
    str,
    str,
]:
    """Process tool calls; optionally disable Qwen3-Coder XML recovery.

    ``reasoning_prefilled`` identifies an open think block in the rendered
    prompt, so strict Qwen parsing can ignore protocol examples in thinking.
    """
    if not tool_call_parser_allow_recovery:
        if tool_call_parser not in _STRICT_TOOL_CALL_PARSERS:
            raise ValueError(
                "tool_call_parser_allow_recovery=False requires "
                "tool_call_parser in ('qwen3_coder', 'qwen4')"
            )
        if tool_call_parser == "qwen4":
            parsed = _QWEN4_TOOL_CALL_PARSER.parse(
                text,
                tools,
                finish_reason,
                use_responses=use_responses,
                allow_recovery=False,
                reasoning_prefilled=reasoning_prefilled,
                build_tool_call=_build_tool_call,
            )
            tool_calls, _, _ = parsed
            if tool_calls is None and (
                _QWEN4_TOOL_CALL_PARSER.has_tool_protocol(
                    text, reasoning_prefilled=reasoning_prefilled
                )
                or finish_reason in {"tool_call", "tool_calls", "tool_use"}
            ):
                raise InvalidToolCallError(InvalidToolCallError.message)
            return parsed
        parsed = _process_tool_calls_qwen3_coder_no_recovery(
            text,
            tools,
            finish_reason,
            use_responses,
            reasoning_prefilled=reasoning_prefilled,
        )
        tool_calls, _, _ = parsed
        if tool_calls is None and (
            _qwen3_coder_has_tool_protocol(
                text, reasoning_prefilled=reasoning_prefilled
            )
            or finish_reason in {"tool_call", "tool_calls", "tool_use"}
        ):
            raise InvalidToolCallError(InvalidToolCallError.message)
        return parsed
    if tool_call_parser == "qwen4":
        tool_calls, output_text, parsed_finish_reason = _QWEN4_TOOL_CALL_PARSER.parse(
            text,
            tools,
            finish_reason,
            use_responses=use_responses,
            allow_recovery=True,
            reasoning_prefilled=reasoning_prefilled,
            build_tool_call=_build_tool_call,
        )
        if tool_calls is not None:
            return tool_calls, output_text, parsed_finish_reason
        try:
            return _process_tool_calls_sglang(
                text,
                tools,
                tool_call_parser,
                reasoning_parser,
                finish_reason,
                use_responses,
                reasoning_prefilled=reasoning_prefilled,
            )
        except (ModuleNotFoundError, ValueError):
            return None, text, finish_reason
    if tool_call_parser == "qwen3_coder":
        tool_calls, output_text, finish_reason = _process_tool_calls_qwen3_coder_xml(
            text,
            tools,
            finish_reason,
            use_responses,
        )
        if tool_calls is not None:
            return tool_calls, output_text, finish_reason

    try:
        return _process_tool_calls_sglang(
            text,
            tools,
            tool_call_parser,
            reasoning_parser,
            finish_reason,
            use_responses,
        )
    except ModuleNotFoundError:
        pass

    try:
        return _process_tool_calls_vllm(
            text,
            tools,
            tool_call_parser,
            reasoning_parser,
            finish_reason,
            use_responses,
            tokenizer=tokenizer,
        )
    except ModuleNotFoundError:
        pass

    logger.warning(
        "Neither sglang nor vllm is installed; skipping tool call parsing. Install one of them for tool call support."
    )
    return None, text, finish_reason
