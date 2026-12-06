# SPDX-License-Identifier: Apache-2.0

import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from areal.dataset import torl_data


@pytest.mark.parametrize(("max_length", "kept"), [(5, 1), (4, 0), (None, 1)])
def test_torl_data_rl_filters_by_rendered_prompt_length(monkeypatch, max_length, kept):
    """The content takes three tokens, plus user and assistant."""
    dataset = Dataset.from_list(
        [
            {
                "data_source": "x",
                "prompt": [{"role": "user", "content": "one two three"}],
                "ability": "math",
                "reward_model": {"ground_truth": "1"},
                "extra_info": {"i": 0},
            }
        ]
    )
    monkeypatch.setattr(torl_data, "prepare_torl_data", lambda rank: None)
    monkeypatch.setattr(torl_data, "load_dataset", lambda *args, **kwargs: dataset)

    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "user {{ messages[0].content }} "
        "{% if add_generation_prompt %}assistant{% endif %}"
    )

    rows = torl_data.get_torl_data_rl_dataset(
        "unused", "train", tokenizer if max_length is not None else None, max_length
    )

    assert len(rows) == kept
