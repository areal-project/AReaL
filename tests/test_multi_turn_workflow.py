# SPDX-License-Identifier: Apache-2.0

from unittest.mock import AsyncMock, MagicMock, patch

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


# EOS is rendered in each message's prefix and the turn ends with a different token,
# so the last EOS in a rendered assistant message is not the end of that turn.
EOS_PREFIX_TEMPLATE = (
    "{% for message in messages %}{{ eos_token }}<|im_start|>{{ message['role'] }}\n"
    "{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}{{ eos_token }}<|im_start|>assistant\n{% endif %}"
)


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


async def _run_failed_then_retried_episode(workflow, tokenizer, messages, answer_ids):
    retry_prompts = []

    async def agenerate(req):
        retry_prompts.append(list(req.input_ids))
        return ModelResponse(
            input_tokens=list(req.input_ids),
            output_tokens=answer_ids,
            output_logprobs=[0.0] * len(answer_ids),
            output_versions=[0] * len(answer_ids),
            stop_reason="stop",
        )

    engine = MagicMock()
    engine.agenerate = AsyncMock(side_effect=agenerate)

    with (
        patch("areal.workflow.multi_turn.stats_tracker"),
        patch("areal.workflow.multi_turn.workflow_context"),
    ):
        await workflow.arun_episode(engine, {"messages": messages})
    return retry_prompts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model_name",
    [
        "Qwen/Qwen2.5-0.5B-Instruct",
        "Qwen/Qwen3-0.6B",
        "unsloth/Llama-3.2-1B-Instruct",
    ],
)
async def test_retry_turn_matches_chat_template(model_name):
    """The retried prompt must equal the chat template of the same conversation.

    The model ends its turn with EOS, so template tokens after EOS (Qwen's "\\n")
    must come from the feedback prompt.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    workflow = _make_workflow(tokenizer)

    messages = [{"role": "user", "content": "What is 2+2?"}]
    prompt_ids = apply_chat_template(
        tokenizer, messages, tokenize=True, add_generation_prompt=True
    )
    answer_ids = tokenizer.encode("It is 5.", add_special_tokens=False)
    answer_ids.append(tokenizer.eos_token_id)

    retry_prompts = await _run_failed_then_retried_episode(
        workflow, tokenizer, messages, answer_ids
    )

    expected = apply_chat_template(
        tokenizer,
        messages
        + [
            {"role": "assistant", "content": "It is 5."},
            {"role": "user", "content": FEEDBACK},
        ],
        tokenize=True,
        add_generation_prompt=True,
    )
    assert retry_prompts[0] == prompt_ids
    assert tokenizer.decode(retry_prompts[1]) == tokenizer.decode(expected)
    assert retry_prompts[1] == expected


@pytest.mark.asyncio
async def test_retry_prompt_with_eos_in_message_prefix():
    """EOS before the end of the turn must not move the feedback prompt boundary.

    Otherwise the dummy assistant message used to build the feedback prompt leaks
    into every retry prompt.
    """
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    tokenizer.eos_token = "<|endoftext|>"
    tokenizer.chat_template = EOS_PREFIX_TEMPLATE
    workflow = _make_workflow(tokenizer)

    dummy = [{"role": "assistant", "content": "some random message."}]
    s1 = apply_chat_template(tokenizer, dummy, tokenize=True)
    s2 = apply_chat_template(
        tokenizer,
        dummy + [{"role": "user", "content": FEEDBACK}],
        tokenize=True,
        add_generation_prompt=True,
    )
    assert workflow.multi_turn_prompt_ids == s2[len(s1) :]

    messages = [{"role": "user", "content": "What is 2+2?"}]
    answer_ids = tokenizer.encode("It is 5.<|im_end|>", add_special_tokens=False)
    retry_prompts = await _run_failed_then_retried_episode(
        workflow, tokenizer, messages, answer_ids
    )
    assert "some random message." not in tokenizer.decode(retry_prompts[1])
