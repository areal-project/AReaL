# SPDX-License-Identifier: Apache-2.0

"""Tree training must keep sibling branches apart for every FSDP ``attn_impl``."""

import logging
from types import SimpleNamespace

import pytest
import torch
from torch.testing import assert_close
from transformers import AutoModelForCausalLM, Qwen3Config

import areal.engine.fsdp_engine as engine_module
import areal.models.tree_attn.module_fsdp as tree_fsdp
import areal.models.tree_attn.tree as tree_module
from areal.api.cli_args import MicroBatchSpec
from areal.engine.fsdp_engine import FSDPEngine
from areal.models.tree_attn.functional import _gather_packed_tree_logprobs


@pytest.fixture
def tree_patch(monkeypatch):
    # Skip torch.compile; the uncompiled call gives the same result on CPU.
    monkeypatch.setattr(tree_fsdp, "_flex_attention", tree_fsdp.flex_attention)
    monkeypatch.setattr(tree_fsdp, "USE_TRITON_TREE_ATTN", False)
    monkeypatch.setattr(tree_module, "USE_TRITON_TREE_ATTN", False)
    tree_fsdp.patch_fsdp_for_tree_training()
    try:
        yield
    finally:
        tree_fsdp.restore_patch_fsdp_for_tree_training()


def _model_config():
    return Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
    )


def _make_engine(monkeypatch, attn_impl):
    """Run the real constructor and model creation without a process group."""
    monkeypatch.setattr(
        engine_module.AutoConfig, "from_pretrained", lambda *a, **k: _model_config()
    )
    engine = FSDPEngine(
        SimpleNamespace(
            path="unused-local-test-model",
            optimizer=None,
            enable_tree_training=True,
            pad_to_maximum=True,
            mb_spec=MicroBatchSpec(max_tokens_per_mb=256),
            attn_impl=attn_impl,
            dtype="float32",
            optimizer_dtype="float32",
            is_critic=False,
            init_from_scratch=True,
            fsdp=SimpleNamespace(memory_efficient_load=False),
        )
    )
    engine.device = torch.device("cpu")
    engine.parallel_helper = SimpleNamespace(sp_size=1, tp_size=1)
    engine.dp_group = None
    engine.logger = logging.getLogger("test-tree-attn-impl")
    engine.model = engine._create_llm_actor_or_critic()
    return engine


def _branching_sequences():
    """Two turns that share a prefix and then split into sibling branches."""
    generator = torch.Generator().manual_seed(0)

    def tokens(length):
        return torch.randint(1, 256, (length,), generator=generator)

    prompt = tokens(30)
    turn = torch.cat([prompt, tokens(20)])
    return [
        torch.cat([turn, tokens(25)]),
        torch.cat([turn, tokens(35)]),
        torch.cat([prompt, tokens(40)]),
    ]


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager", "flex_attention"])
def test_tree_logprobs_match_separate_sequences(monkeypatch, tree_patch, attn_impl):
    engine = _make_engine(monkeypatch, attn_impl)
    reference = AutoModelForCausalLM.from_config(
        _model_config(), attn_implementation="sdpa", dtype=torch.float32
    )
    reference.load_state_dict(engine.model.state_dict())

    sequences = _branching_sequences()
    input_ids = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
    mb_list = engine._prepare_mb_list(
        {"input_ids": input_ids, "attention_mask": input_ids > 0}
    )
    actual = {}

    def process_output(logits, ctx):
        actual.update(
            _gather_packed_tree_logprobs(
                logits, ctx["trie_node"], ctx["mb_input"]["input_ids"]
            )
        )

    # FlexAttention has no CPU backward, so only the forward pass is compared.
    with torch.no_grad():
        engine.forward_backward_batch(mb_list, process_output, forward_only=True)

    assert len(mb_list) == 1
    for index, sequence in enumerate(sequences):
        with torch.no_grad():
            logits = reference(input_ids=sequence[None]).logits[0, :-1]
        labels = sequence[1:, None]
        expected = logits.log_softmax(-1).gather(-1, labels).squeeze(-1)
        assert_close(actual[index][: len(expected)], expected, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "attn_impl",
    ["flash_attention_2", "flash_attention_3", "kernels-community/flash-attn"],
)
def test_flash_backends_are_not_overridden(attn_impl):
    assert tree_fsdp.resolve_tree_attn_impl(attn_impl) == attn_impl
