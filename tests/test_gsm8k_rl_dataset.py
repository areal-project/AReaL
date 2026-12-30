# SPDX-License-Identifier: Apache-2.0

import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from areal.dataset import gsm8k


@pytest.mark.parametrize(("max_length", "kept"), [(10, 1), (9, 0), (None, 1)])
def test_gsm8k_rl_filters_by_rendered_prompt_length(monkeypatch, max_length, kept):
    """The question and instruction take eight tokens, plus user and assistant."""
    dataset = Dataset.from_list([{"question": "Sum?", "answer": "#### 4"}])
    monkeypatch.setattr(gsm8k, "load_dataset", lambda **kwargs: dataset)

    backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    backend.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.chat_template = (
        "user {{ messages[0].content }} "
        "{% if add_generation_prompt %}assistant{% endif %}"
    )

    rows = gsm8k.get_gsm8k_rl_dataset(
        "unused", "train", tokenizer if max_length is not None else None, max_length
    )

    assert len(rows) == kept
