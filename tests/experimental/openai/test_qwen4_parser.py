# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from areal.api.cli_args import AgentConfig
from areal.experimental.openai.client import _force_reasoning_from_chat_template_kwargs
from areal.experimental.openai.tool_call_parser import (
    InvalidToolCallError,
    process_tool_calls,
    split_reasoning,
)
from areal.v2.inference_service.data_proxy.config import DataProxyConfig

_SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "Search documentation",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "zip_code": {"type": "string"},
                    "limit": {"type": "integer"},
                    "score": {"type": "number"},
                    "exact": {"type": "boolean"},
                    "filters": {"type": "object"},
                    "tags": {"type": "array"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "Get current time",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def test_qwen4_reasoning_parser_splits_prefilled_and_disabled_thinking():
    # Prompt prefills <think>: first </think> separates reasoning and answer.
    reasoning, content = split_reasoning(
        "step 1\nstep 2</think>\nFinal answer.",
        reasoning_parser="qwen4",
        force_reasoning=True,
    )
    assert reasoning == "step 1\nstep 2"
    assert content == "\nFinal answer."

    # Echoed opening <think> at output start is stripped once.
    reasoning, content = split_reasoning(
        "<think>plan</think>done",
        reasoning_parser="qwen4",
        force_reasoning=True,
    )
    assert reasoning == "plan"
    assert content == "done"

    # Truncated reasoning (no </think>) stays in reasoning_content.
    reasoning, content = split_reasoning(
        "still thinking...",
        reasoning_parser="qwen4",
        force_reasoning=True,
    )
    assert reasoning == "still thinking..."
    assert content == ""

    # Thinking off: prompt ended with <think></think>; literal tags stay text.
    reasoning, content = split_reasoning(
        "Literal <think>example</think> in answer.",
        reasoning_parser="qwen4",
        force_reasoning=False,
    )
    assert reasoning == ""
    assert content == "Literal <think>example</think> in answer."


def test_qwen4_tool_call_parser_decodes_typed_and_empty_arguments():
    text = (
        "Let me check <tool_call><function=fake></function></tool_call> first.</think>\n"
        "Calling tools now.\n"
        "<tool_call>\n"
        "<function=search_docs>\n"
        "<parameter=query>\n"
        "  keep spaces\n"
        "</parameter>\n"
        "<parameter=zip_code>\n"
        "75001\n"
        "</parameter>\n"
        "<parameter=limit>\n"
        "5\n"
        "</parameter>\n"
        "<parameter=score>\n"
        "0.75\n"
        "</parameter>\n"
        "<parameter=exact>\n"
        "true\n"
        "</parameter>\n"
        "<parameter=filters>\n"
        '{"lang": "zh"}\n'
        "</parameter>\n"
        "<parameter=tags>\n"
        '["rl", "vlm"]\n'
        "</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=get_time>\n"
        "</function>\n"
        "</tool_call><|im_end|>"
    )

    calls, remaining, finish_reason = process_tool_calls(
        text,
        _SAMPLE_TOOLS,
        tool_call_parser="qwen4",
        reasoning_parser="qwen4",
        finish_reason="stop",
        reasoning_prefilled=True,
    )

    assert finish_reason == "tool_calls"
    assert calls is not None and len(calls) == 2
    assert calls[0].function.name == "search_docs"
    assert json.loads(calls[0].function.arguments) == {
        "query": "  keep spaces",
        "zip_code": "75001",
        "limit": 5,
        "score": 0.75,
        "exact": True,
        "filters": {"lang": "zh"},
        "tags": ["rl", "vlm"],
    }
    assert calls[1].function.name == "get_time"
    assert json.loads(calls[1].function.arguments) == {}

    # Reasoning prefix is preserved intact for downstream split_reasoning.
    reasoning, visible = split_reasoning(
        remaining, reasoning_parser="qwen4", force_reasoning=True
    )
    assert "<function=fake>" in reasoning
    assert visible.strip() == "Calling tools now."


def test_qwen4_tool_call_parser_strict_mode_validates_and_rejects_malformed():
    valid = (
        "thinking</think>\n<tool_call>\n<function=get_time>\n</function>\n</tool_call>"
    )
    calls, _, finish_reason = process_tool_calls(
        valid,
        _SAMPLE_TOOLS,
        tool_call_parser="qwen4",
        reasoning_parser="qwen4",
        finish_reason="stop",
        tool_call_parser_allow_recovery=False,
        reasoning_prefilled=True,
    )
    assert calls is not None and len(calls) == 1
    assert calls[0].function.name == "get_time"
    assert finish_reason == "tool_calls"

    malformed = (
        "thinking</think>\n"
        "<tool_call>\n"
        "<function=unknown_tool>\n"
        "</function>\n"
        "</tool_call>"
    )
    with pytest.raises(InvalidToolCallError):
        process_tool_calls(
            malformed,
            _SAMPLE_TOOLS,
            tool_call_parser="qwen4",
            reasoning_parser="qwen4",
            finish_reason="stop",
            tool_call_parser_allow_recovery=False,
            reasoning_prefilled=True,
        )


def test_qwen4_config_and_reasoning_effort_kwargs():
    cfg = AgentConfig(
        agent_cls_path="tests.dummy.Agent",
        tool_call_parser="qwen4",
        tool_call_parser_allow_recovery=False,
        reasoning_parser="qwen4",
        chat_template_kwargs={"reasoning_effort": "high"},
    )
    assert cfg.tool_call_parser == "qwen4"
    assert cfg.reasoning_parser == "qwen4"

    dp_cfg = DataProxyConfig(
        tool_call_parser="qwen4",
        tool_call_parser_allow_recovery=False,
        reasoning_parser="qwen4",
        chat_template_kwargs={"reasoning_effort": "high"},
    )
    assert dp_cfg.chat_template_kwargs == {"reasoning_effort": "high"}

    assert _force_reasoning_from_chat_template_kwargs({"reasoning_effort": "high"})
    assert _force_reasoning_from_chat_template_kwargs({"reasoning_effort": "low"})
    assert not _force_reasoning_from_chat_template_kwargs({"reasoning_effort": "off"})
    assert not _force_reasoning_from_chat_template_kwargs({})
