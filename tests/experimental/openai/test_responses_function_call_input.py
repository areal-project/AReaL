# SPDX-License-Identifier: Apache-2.0

import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from areal.api import ModelResponse
from areal.experimental.openai.client import ArealOpenAI, _build_messages_list

_TOOLS = [
    {
        "type": "function",
        "name": "add",
        "parameters": {
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        },
    }
]


def _function_call_item() -> dict:
    # What the openai-agents SDK echoes back on the next turn.
    return {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_1",
        "name": "add",
        "arguments": json.dumps({"a": 2, "b": 2}),
        "status": "completed",
    }


def test_build_messages_list_converts_function_call_item():
    messages = _build_messages_list(_function_call_item())
    assert messages == [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "add",
                        "arguments": json.dumps({"a": 2, "b": 2}),
                    },
                }
            ],
        }
    ]


def _tokenizer() -> PreTrainedTokenizerFast:
    vocab = {
        "[UNK]": 0,
        "[EOS]": 1,
        "user": 2,
        "assistant": 3,
        "tool": 4,
        "task": 5,
        "answer": 6,
        "call": 7,
        "add": 8,
        "4": 9,
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}"
        "{% if m.role is not defined %}{{ raise_exception('no role') }}{% endif %}"
        "{{ m.role }} "
        "{% if m.tool_calls %}{% for tc in m.tool_calls %}"
        "call {{ tc.function.name }} {% endfor %}"
        "{% else %}{{ m.content }} {% endif %}"
        "[EOS] {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tokenizer


@pytest.mark.asyncio
async def test_responses_tool_call_round_trip_renders_assistant_turn():
    tokenizer = _tokenizer()
    requests = []

    class Engine:
        async def agenerate(self, request):
            requests.append(request)
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=[6, 1],
                output_logprobs=[-0.1, -0.1],
                output_versions=[0, 0],
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = ArealOpenAI(
        engine=Engine(),
        tokenizer=tokenizer,
        chat_template_type="hf",
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    try:
        resp = await client.responses.create(
            input=[
                {"role": "user", "content": "task"},
                _function_call_item(),
                {"type": "function_call_output", "call_id": "call_1", "output": "4"},
            ],
            tools=_TOOLS,
            max_output_tokens=8,
        )
    finally:
        await client.close()

    assert resp.status == "completed"
    prompt = tokenizer.decode(requests[0].input_ids)
    assert prompt == "user task [EOS] assistant call add [EOS] tool 4 [EOS] assistant"
    interaction = client.get_interaction(resp.id)
    assert interaction.messages[1]["role"] == "assistant"
    assert interaction.messages[1]["tool_calls"][0]["function"]["name"] == "add"
