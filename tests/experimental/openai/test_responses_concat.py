# SPDX-License-Identifier: Apache-2.0

import asyncio

import pytest
from openai.types.responses.response_create_params import ResponseCreateParams
from pydantic import TypeAdapter
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from areal.api import ModelResponse
from areal.experimental.openai.client import ArealOpenAI


@pytest.fixture
def tokenizer():
    backend = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "[EOS]": 1, "user": 2, "assistant": 3, "task": 4, "answer": 5},
            unk_token="[UNK]",
        )
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", eos_token="[EOS]"
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role }} {{ m.content }} [EOS] {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tokenizer


@pytest.mark.asyncio
@pytest.mark.parametrize("template", ["hf", "concat"])
@pytest.mark.parametrize("structured_input", [False, True])
@pytest.mark.parametrize("echo_id", ["original", "missing", "unknown"])
async def test_responses_output_roundtrip_links_parent_and_preserves_actions(
    tokenizer, template, structured_input, echo_id
):
    """A single matching parent is selected regardless of the echoed item ID."""
    requests = []
    # Two sampled EOS tokens cannot be reconstructed from the visible output.
    sampled = [5, 1, 1]

    class Engine:
        async def agenerate(self, request):
            requests.append(request)
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=sampled.copy(),
                output_logprobs=[-0.2] * len(sampled),
                output_versions=[7] * len(sampled),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    content = [{"type": "input_text", "text": "task"}] if structured_input else "task"
    message = {"role": "user", "content": content}
    client = ArealOpenAI(
        engine=Engine(),
        tokenizer=tokenizer,
        chat_template_type=template,
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )
    try:
        first = await client.responses.create(input=[message], max_output_tokens=8)
        echoed = first.output[0].model_dump()
        if echo_id == "missing":
            echoed.pop("id")
        elif echo_id == "unknown":
            echoed["id"] = "msg-unknown"
        second = await client.responses.create(
            input=[message, echoed, message], max_output_tokens=8
        )
        parent = client.get_interaction(first.id)
        child = client.get_interaction(second.id)
        assert child.parent is parent
        assert first.output[0].type == "message"
        assert parent.output_message_list == [
            {"role": "assistant", "content": "answer"}
        ]
        assert parent.model_response.output_tokens == sampled
        if template == "concat":
            prefix = requests[0].input_ids + sampled
            assert requests[1].input_ids[: len(prefix)] == prefix
            tensors = child.to_tensor_dict()
            start = len(requests[0].input_ids)
            assert tensors["logprobs"][
                0, start : start + len(sampled)
            ].tolist() == pytest.approx([-0.2] * len(sampled))
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("echo_id", "parent_index"),
    [
        ("second", 1),
        ("first", 0),
        ("missing", 0),
        ("unknown", 0),
        ("pending", 1),
        ("wire", 1),
    ],
)
async def test_responses_echoed_retry_exports_consumed_sibling_evidence(
    tokenizer, echo_id, parent_index
):
    """Concat uses the sampled actions from the specific echoed response item."""
    message = {
        "role": "user",
        "content": [{"type": "input_text", "text": "task"}] * 2,
    }
    sampled = [[5, 1], [5, 1, 1], [5, 1]]
    logprobs = [[-0.8, -0.4], [-0.2, -0.3, -0.5], [-0.6, -0.7]]
    requests = []
    first_started = asyncio.Event()
    finish_first = asyncio.Event()

    class Engine:
        async def agenerate(self, request):
            turn = len(requests)
            requests.append(request)
            if turn == 0 and echo_id == "pending":
                first_started.set()
                await finish_first.wait()
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=sampled[turn],
                output_logprobs=logprobs[turn],
                output_versions=[7] * len(sampled[turn]),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    client = ArealOpenAI(
        engine=Engine(),
        tokenizer=tokenizer,
        chat_template_type="concat",
        reasoning_parser="",
        api_key="test",
        base_url="http://test.invalid/v1",
    )

    async def create(input_items):
        return await client.responses.create(input=input_items, max_output_tokens=8)

    try:
        async with asyncio.TaskGroup() as tasks:
            first_task = tasks.create_task(create([message]))
            if echo_id == "pending":
                await first_started.wait()
            else:
                await first_task
            second = await create([message])
            sibling = first_task.result() if echo_id == "first" else second
            echoed = sibling.output[0].model_dump(exclude_none=True)
            if echo_id == "missing":
                echoed.pop("id")
            elif echo_id == "unknown":
                echoed["id"] = "msg-unknown"
            items = [message, echoed, message]
            if echo_id == "wire":
                # The HTTP request schema can leave nested content as an iterator.
                items = TypeAdapter(ResponseCreateParams).validate_python(
                    {"model": "test", "input": items}
                )["input"]
            child = await create(items)
            finish_first.set()

        first = first_task.result()
        assert first.id != second.id
        assert first.output[0].id != second.output[0].id
        assert (
            first.output[0].content[0].text
            == second.output[0].content[0].text
            == "answer"
        )

        client.set_reward(child.id, 1.0)
        leaves = client.export_interactions(style="concat")
        interaction = leaves[child.id]
        tensors = interaction.to_tensor_dict()
        siblings = (first, second)
        start = len(requests[parent_index].input_ids)
        end = start + len(sampled[parent_index])
        assert {
            "parent": interaction.parent.interaction_id,
            "leaf_ids": set(leaves),
            "prefix_tokens": tensors["input_ids"][0, start:end].tolist(),
            "prefix_logprobs": tensors["logprobs"][0, start:end].tolist(),
            "reward": tensors["rewards"].item(),
        } == {
            "parent": siblings[parent_index].id,
            "leaf_ids": {siblings[1 - parent_index].id, child.id},
            "prefix_tokens": sampled[parent_index],
            "prefix_logprobs": pytest.approx(logprobs[parent_index]),
            "reward": 1.0,
        }
    finally:
        await client.close()
