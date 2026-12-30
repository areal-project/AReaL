# SPDX-License-Identifier: Apache-2.0

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from areal.api import ModelResponse
from areal.api.cli_args import GenerationHyperparameters
from areal.experimental.workflow.multi_turn_v2 import MultiTurnWorkflow

VOCAB = ["[UNK]", "[EOS]", "[PAD]", "user", "assistant", "task", "wrong", "right"]


def _tokenizer():
    backend = Tokenizer(
        WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token="[UNK]")
    )
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        eos_token="[EOS]",
        pad_token="[PAD]",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.role }} {{ m.content }} [EOS] {% endfor %}"
        "{% if add_generation_prompt %}assistant {% endif %}"
    )
    return tokenizer


def reward_fn(prompt, completions, prompt_ids, completion_ids, **kwargs):
    return float(completions.strip() == "right")


@pytest.mark.asyncio
async def test_multi_turn_v2_exports_one_concatenated_trajectory():
    tokenizer = _tokenizer()
    answers = iter(["wrong", "right"])
    requests = []

    class Engine:
        async def agenerate(self, request):
            requests.append(request)
            output = [tokenizer.convert_tokens_to_ids(next(answers)), 1]
            return ModelResponse(
                input_tokens=list(request.input_ids),
                output_tokens=output,
                output_logprobs=[-0.5] * len(output),
                output_versions=[3] * len(output),
                stop_reason="stop",
                tokenizer=tokenizer,
            )

    workflow = MultiTurnWorkflow(
        reward_fn=reward_fn,
        gconfig=GenerationHyperparameters(max_new_tokens=8),
        tokenizer=tokenizer,
        max_turns=3,
        turn_discount=0.5,
    )
    data = {"messages": [{"role": "user", "content": "task"}]}
    interactions = await workflow.arun_episode(Engine(), data)

    assert len(requests) == 2
    # The retry turn continues the first sampled turn token by token.
    first_turn = requests[0].input_ids + [6, 1]
    assert requests[1].input_ids[: len(first_turn)] == first_turn
    # Only the final, concatenated trajectory is exported, with the discount.
    assert len(interactions) == 1
    (leaf,) = interactions.values()
    assert leaf.reward == pytest.approx(0.5)
    tensors = leaf.to_tensor_dict()
    assert tensors["input_ids"][0].tolist() == requests[1].input_ids + [7, 1]
    # Both sampled turns are trained on, the retry prompt is not.
    start = len(requests[0].input_ids)
    assert tensors["loss_mask"][0, start : start + 2].tolist() == [1, 1]
    assert tensors["loss_mask"][0, -2:].tolist() == [1, 1]
