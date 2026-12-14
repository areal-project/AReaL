# SPDX-License-Identifier: Apache-2.0

import pytest

from areal.api import ModelResponse
from areal.experimental.openai.client import concat_prompt_token_ids_with_parent
from areal.experimental.openai.types import InteractionWithTokenLogpReward


@pytest.mark.parametrize("return_mapping", [False, True])
def test_concat_accepts_token_ids_or_mapping_from_chat_template(return_mapping):
    class Tokenizer:
        eos_token_id = 2

        def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
            token_ids = [10, 2, 11, 2]
            if add_generation_prompt:
                token_ids += [12, 2, 13]
            return {"input_ids": token_ids} if return_mapping else token_ids

    tokenizer = Tokenizer()
    parent = InteractionWithTokenLogpReward(
        model_response=ModelResponse(input_tokens=[10, 2, 11], output_tokens=[42, 2]),
        messages=[{"role": "user", "content": "First"}],
        output_message_list=[{"role": "assistant", "content": "Answer"}],
    )

    assert concat_prompt_token_ids_with_parent(
        [{"role": "user", "content": "Second"}], parent=parent, tokenizer=tokenizer
    ) == [10, 2, 11, 42, 2, 12, 2, 13]
