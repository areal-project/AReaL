# SPDX-License-Identifier: Apache-2.0

import asyncio
import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

from areal.api import ModelResponse
from areal.experimental.openai import ArealOpenAI


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_template_type", ["hf", "concat"])
@pytest.mark.parametrize("stage", ["tokenization", "tool_parsing"])
async def test_chat_cpu_work_keeps_event_loop_responsive(
    chat_template_type, stage, monkeypatch
):
    """Tokenization and tool parsing must not block session management."""
    started = threading.Event()
    release = threading.Event()
    responsive = []
    tokenizer = MagicMock()
    tokenizer.eos_token_id = 2
    tokenizer.pad_token_id = 0
    tokenizer.decode.return_value = "done"

    def block():
        started.set()
        responsive.append(release.wait(timeout=2))

    def tokenize(*args, **kwargs):
        if stage == "tokenization":
            block()
        return {"input_ids": [1, 2]}

    tokenizer.apply_chat_template.side_effect = tokenize

    def parse(text, tools, tool_parser, reasoning_parser, finish_reason, **kwargs):
        if stage == "tool_parsing":
            block()
        return None, text, finish_reason

    monkeypatch.setattr("areal.experimental.openai.client.process_tool_calls", parse)

    async def generate(request):
        assert request.input_ids == [1, 2]
        return ModelResponse(
            input_tokens=request.input_ids,
            output_tokens=[3],
            output_logprobs=[-0.1],
            output_versions=[0],
            stop_reason="length",
            tokenizer=tokenizer,
        )

    engine = MagicMock()
    engine.agenerate = AsyncMock(side_effect=generate)
    client = ArealOpenAI(
        engine=engine,
        tokenizer=tokenizer,
        api_key="test-key",
        chat_template_type=chat_template_type,
    )
    completion = asyncio.create_task(
        client.chat.completions.create(
            messages=[{"role": "user", "content": "hi"}],
            max_completion_tokens=8,
            tools=[{"type": "function", "function": {"name": "bash"}}],
        )
    )
    try:
        assert await asyncio.to_thread(started.wait, 3)
    finally:
        release.set()
    await completion
    assert responsive == [True]
