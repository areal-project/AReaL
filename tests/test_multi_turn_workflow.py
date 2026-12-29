# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, MagicMock

import pytest
from transformers import AutoTokenizer

from areal.api import ModelResponse
from areal.api.cli_args import GenerationHyperparameters
from areal.utils.hf_utils import apply_chat_template
from areal.workflow.multi_turn import MultiTurnWorkflow

FEEDBACK = (
    "Your answer is either wrong or not parsable to the reward function. You may "
    "misunderstand the original question. Please carefully read the original question, "
    "check the previous errors, and try to answer it again."
)

# ChatML without a system prompt or <think> handling, where the assistant turn
# renders the same whether or not a user turn follows it.
PLAIN_CHATML = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n"
    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


@pytest.fixture(scope="module")
def qwen35_tokenizer():
    return AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")


def _make_workflow(tokenizer):
    workflow = MultiTurnWorkflow(
        reward_fn=MagicMock(),
        gconfig=GenerationHyperparameters(max_new_tokens=16),
        tokenizer=tokenizer,
        max_turns=2,
        turn_discount=1.0,
    )
    workflow.async_reward_fn = AsyncMock(side_effect=[0.0, 1.0])
    return workflow


async def _retry_prompt(workflow, tokenizer):
    messages = [{"role": "user", "content": "What is 2+2?"}]
    prompt_ids = apply_chat_template(
        tokenizer, messages, tokenize=True, add_generation_prompt=True
    )
    answer_ids = tokenizer.encode("5", add_special_tokens=False) + [
        tokenizer.eos_token_id
    ]
    prompts = []

    async def agenerate(req):
        prompts.append(list(req.input_ids))
        return ModelResponse(
            input_tokens=list(req.input_ids),
            output_tokens=answer_ids,
            output_logprobs=[0.0] * len(answer_ids),
            output_versions=[0] * len(answer_ids),
            stop_reason="stop",
        )

    engine = MagicMock()
    engine.agenerate = agenerate
    await workflow.arun_episode(engine, {"messages": messages})
    assert len(prompts) == 2
    assert prompts[1][: len(prompt_ids) + len(answer_ids)] == prompt_ids + answer_ids
    return tokenizer.decode(prompts[1][len(prompt_ids) + len(answer_ids) :])


@pytest.mark.asyncio
async def test_retry_prompt_with_qwen35_template(qwen35_tokenizer):
    # Qwen3.5 raises "No user query found in messages." for an assistant-only
    # conversation and renders the assistant turn with an empty <think></think>
    # block only after the last user query.
    workflow = _make_workflow(qwen35_tokenizer)
    assert await _retry_prompt(workflow, qwen35_tokenizer) == (
        f"<|im_start|>user\n{FEEDBACK}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


@pytest.mark.asyncio
async def test_retry_prompt_with_plain_chatml():
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B")
    tokenizer.chat_template = PLAIN_CHATML
    workflow = _make_workflow(tokenizer)
    assert await _retry_prompt(workflow, tokenizer) == (
        f"<|im_start|>user\n{FEEDBACK}<|im_end|>\n<|im_start|>assistant\n"
    )
