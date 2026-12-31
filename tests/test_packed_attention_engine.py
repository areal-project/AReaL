# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.testing import assert_close
from transformers import (
    AttentionInterface,
    AutoModelForCausalLM,
    Gemma3Config,
    Lfm2Config,
    LlamaConfig,
    MistralConfig,
    Qwen3Config,
    Qwen3MoeConfig,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import areal.engine.fsdp_engine as engine_module
from areal.api.cli_args import MicroBatchSpec
from areal.engine.fsdp_engine import FSDPEngine
from areal.engine.fsdp_utils.attn_impl import PACKED_SEQ_BOUNDS_KWARG


@pytest.fixture(autouse=True)
def preserve_sdpa_registration():
    """Do not leak the engine's global SDPA override into other tests."""
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    try:
        yield
    finally:
        AttentionInterface.register("sdpa", original)


class _PreparedMicroBatches(list):
    """Minimal adapter for the protocol used by forward_backward_batch."""

    def __init__(self, inputs):
        item = SimpleNamespace(
            padded_mb=inputs,
            orig_mb=inputs,
            padding_length=2,
        )
        super().__init__([item])
        self.mbs = [inputs]
        self.group_lens = [inputs["input_ids"].shape[-1] - 2]


def _make_engine(monkeypatch, model_config, attn_impl, model=None):
    # Exercise the real constructor, including SDPA registration, without
    # downloading config or initializing a distributed process group.
    monkeypatch.setattr(
        engine_module.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: model_config,
    )
    monkeypatch.setattr(
        engine_module.dist,
        "all_reduce",
        lambda *args, **kwargs: None,
    )
    config = SimpleNamespace(
        path="unused-local-test-model",
        optimizer=None,
        enable_tree_training=False,
        attn_impl=attn_impl,
        dtype="float32",
    )
    engine = FSDPEngine(config)
    engine.device = torch.device("cpu")
    engine.parallel_helper = SimpleNamespace(sp_size=1)
    engine._initialized = True
    engine._cpu_group = None
    if model is not None:
        engine.model = model
    return engine


def _sequence_loss(logits, sequences):
    """Next-token CE, excluding cross-sequence transitions and padding."""
    total = logits.new_zeros(())
    offset = 0
    token_count = 0
    for sequence in sequences:
        length = sequence.numel()
        total = total + F.cross_entropy(
            logits[offset : offset + length - 1],
            sequence[1:],
            reduction="sum",
        )
        offset += length
        token_count += length - 1
    return total / token_count


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("sliding", [False, True])
def test_engine_packed_training_matches_separate(
    monkeypatch, attn_impl, checkpointing, sliding
):
    _assert_packed_training_matches_separate(
        monkeypatch, "qwen3", attn_impl, checkpointing, sliding
    )


def test_engine_packed_llama_sdpa_matches_separate(monkeypatch):
    _assert_packed_training_matches_separate(monkeypatch, "llama", "sdpa", False, False)


def test_engine_packed_llama_sdpa_checkpointing_matches_separate(monkeypatch):
    _assert_packed_training_matches_separate(monkeypatch, "llama", "sdpa", True, False)


@pytest.mark.parametrize(
    "model_type, attn_impl, checkpointing, sliding",
    [
        ("llama", "eager", False, False),
        ("mistral", "sdpa", False, False),
        ("mistral", "sdpa", True, True),
        ("mistral", "eager", False, True),
        ("qwen3_moe", "sdpa", False, False),
        ("qwen3_moe", "eager", False, False),
    ],
)
def test_engine_packed_non_dict_models_match_separate(
    monkeypatch, model_type, attn_impl, checkpointing, sliding
):
    _assert_packed_training_matches_separate(
        monkeypatch, model_type, attn_impl, checkpointing, sliding
    )


def _make_model_config(model_type, model_kwargs, sliding):
    if model_type == "llama":
        return LlamaConfig(**model_kwargs)
    if model_type == "mistral":
        return MistralConfig(**model_kwargs, sliding_window=3 if sliding else None)
    if model_type == "qwen3_moe":
        return Qwen3MoeConfig(
            **model_kwargs,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
        )
    layer_types = (
        ["full_attention", "sliding_attention"]
        if sliding
        else ["full_attention", "full_attention"]
    )
    return Qwen3Config(
        **model_kwargs,
        use_sliding_window=sliding,
        sliding_window=3 if sliding else None,
        layer_types=layer_types,
    )


def _assert_packed_training_matches_separate(
    monkeypatch, model_type, attn_impl, checkpointing, sliding
):
    torch.manual_seed(17)
    model_kwargs = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_dropout=0.0,
        use_cache=False,
    )
    config = _make_model_config(model_type, model_kwargs, sliding)
    model = AutoModelForCausalLM.from_config(config, attn_implementation=attn_impl)
    reference = deepcopy(model)

    model.train()
    reference.train()
    if checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    engine = _make_engine(monkeypatch, config, attn_impl, model)

    generator = torch.Generator().manual_seed(23)
    sequences = [
        torch.randint(1, config.vocab_size, (length,), generator=generator)
        for length in (5, 7, 4)
    ]
    bounds = [0]
    for sequence in sequences:
        bounds.append(bounds[-1] + sequence.numel())

    pad = torch.zeros(2, dtype=torch.long)
    inputs = {
        "input_ids": torch.cat([*sequences, pad]).unsqueeze(0),
        "position_ids": torch.cat(
            [*(torch.arange(s.numel()) for s in sequences), torch.arange(2)]
        ).unsqueeze(0),
        "cu_seqlens": torch.tensor(bounds, dtype=torch.int32),
        "attention_mask": {
            "full_attention": None,
            "sliding_attention": None,
        },
        "use_cache": False,
    }

    # Independent baseline: normal model forwards, no packed mask or bounds.
    reference_logits = torch.cat(
        [
            reference(sequence.unsqueeze(0), use_cache=False).logits[0]
            for sequence in sequences
        ],
        dim=0,
    )
    reference_loss = _sequence_loss(reference_logits, sequences)
    reference_loss.backward()

    captured = {}

    def process_output(logits, context):
        loss = _sequence_loss(logits, sequences)
        captured["logits"] = logits[: bounds[-1]].detach()
        captured["loss"] = loss.detach()
        return loss

    # The engine must supply the protection and execute backward itself.
    engine.forward_backward_batch(
        _PreparedMicroBatches(inputs),
        process_output,
        forward_only=False,
    )

    assert_close(
        captured["logits"],
        reference_logits.detach(),
        rtol=1e-4,
        atol=1e-5,
    )
    assert_close(
        captured["loss"],
        reference_loss.detach(),
        rtol=1e-4,
        atol=1e-5,
    )

    reference_parameters = dict(reference.named_parameters())
    for name, parameter in model.named_parameters():
        expected = reference_parameters[name]
        assert parameter.grad is not None, name
        assert expected.grad is not None, name
        assert_close(
            parameter.grad,
            expected.grad,
            rtol=1e-4,
            atol=1e-5,
            msg=lambda message, name=name: f"{name}: {message}",
        )

    # The prepared batch must remain reusable after forward/backward.
    assert "packed_seq_bounds" not in inputs
    assert inputs["attention_mask"] == {
        "full_attention": None,
        "sliding_attention": None,
    }


def test_eager_masks_read_gemma3_nested_text_config(monkeypatch):
    # Config-only test: no vision model or image tensors are created.
    config = Gemma3Config(
        text_config={
            "num_hidden_layers": 2,
            "layer_types": ["full_attention", "sliding_attention"],
            "sliding_window": 3,
        }
    )
    engine = _make_engine(monkeypatch, config, "eager")

    masks = engine._packed_attention_masks(
        {
            "input_ids": torch.ones((1, 8), dtype=torch.long),
            "cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32),
        }
    )
    full = masks["full_attention"][0, 0]
    sliding = masks["sliding_attention"][0, 0]
    blocked = torch.finfo(torch.float32).min

    # Same sequence: full attention allows distance 3; window=3 excludes it.
    assert full[3, 0].item() == 0.0
    assert sliding[3, 0].item() == blocked
    assert sliding[3, 1].item() == 0.0

    # Neither layer type may cross the packed-sequence boundary.
    assert full[4, 3].item() == blocked
    assert sliding[4, 3].item() == blocked

    # Both remain causal.
    assert full[0, 1].item() == blocked
    assert sliding[0, 1].item() == blocked


@pytest.mark.parametrize("model_type", ["llama", "mistral", "qwen3_moe"])
def test_non_dict_models_use_sliced_packed_sdpa_without_4d_mask(
    monkeypatch, model_type
):
    """Non-dict models must skip O(S^2) 4D mask creation and hit sliced SDPA."""
    torch.manual_seed(7)
    model_kwargs = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_dropout=0.0,
        use_cache=False,
    )
    config = _make_model_config(model_type, model_kwargs, sliding=False)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa")
    engine = _make_engine(monkeypatch, config, "sdpa", model)

    observed: list[tuple[object, object]] = []
    orig_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def spy_sdpa(module, query, key, value, attention_mask, **kwargs):
        observed.append((attention_mask, kwargs.get(PACKED_SEQ_BOUNDS_KWARG)))
        return orig_sdpa(module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register("sdpa", spy_sdpa)

    seqs = [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([6, 7, 8, 9, 10, 11])]
    inputs = {
        "input_ids": torch.cat([*seqs, torch.zeros(2, dtype=torch.long)]).unsqueeze(0),
        "position_ids": torch.cat(
            [torch.arange(5), torch.arange(6), torch.zeros(2, dtype=torch.long)]
        ).unsqueeze(0),
        "cu_seqlens": torch.tensor([0, 5, 11], dtype=torch.int32),
        "attention_mask": None,
        "use_cache": False,
    }
    engine.forward_backward_batch(
        _PreparedMicroBatches(inputs),
        lambda logits, ctx: logits[:11].sum(),
        forward_only=True,
    )

    assert len(observed) == 2
    assert all(mask is None and bounds == (0, 5, 11) for mask, bounds in observed)
    assert inputs["attention_mask"] is None
    assert PACKED_SEQ_BOUNDS_KWARG not in inputs


@pytest.mark.parametrize(
    "config, expect_dict",
    [
        (Qwen3Config(vocab_size=64, hidden_size=32, num_hidden_layers=2), True),
        (LlamaConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2), False),
        (MistralConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2), False),
        (
            Qwen3MoeConfig(
                vocab_size=64,
                hidden_size=32,
                num_hidden_layers=2,
                num_experts=4,
                num_experts_per_tok=2,
                moe_intermediate_size=32,
            ),
            False,
        ),
    ],
)
@pytest.mark.parametrize("attn_impl", ["flash_attention_2", "sdpa", "eager"])
def test_prepare_mb_list_sets_model_native_attention_mask_and_bounds(
    monkeypatch, config, expect_dict, attn_impl
):
    monkeypatch.setattr(engine_module.dist, "get_rank", lambda group=None: 0)
    engine = _make_engine(monkeypatch, config, attn_impl)
    engine.config.mb_spec = MicroBatchSpec(n_mbs=1, max_tokens_per_mb=32)
    engine.config.pad_to_maximum = False
    engine.logger = SimpleNamespace(info=lambda *args, **kwargs: None)

    batch = {
        "input_ids": torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long),
        "attention_mask": torch.ones((2, 4), dtype=torch.bool),
    }
    mb_list = engine._prepare_mb_list(batch, allow_transport_padding=False)
    padded_mb = mb_list.padded_mbs[0]

    if expect_dict:
        assert padded_mb["attention_mask"] == {
            "full_attention": None,
            "sliding_attention": None,
        }
    else:
        assert padded_mb["attention_mask"] is None

    if attn_impl == "sdpa":
        assert padded_mb[PACKED_SEQ_BOUNDS_KWARG] == tuple(
            padded_mb["cu_seqlens"].tolist()
        )
        assert padded_mb[PACKED_SEQ_BOUNDS_KWARG][:3] == (0, 4, 8)
    else:
        assert PACKED_SEQ_BOUNDS_KWARG not in padded_mb


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_engine_packed_qwen3_vl_3d_position_ids_isolates_sequences(
    monkeypatch, attn_impl
):
    """3D mRoPE position_ids set text_position_ids=None in Qwen3-VL; engine must still isolate."""
    torch.manual_seed(11)
    config = Qwen3VLConfig(
        text_config=dict(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            attention_dropout=0.0,
            rope_parameters=dict(
                rope_type="default", rope_theta=10000.0, mrope_section=[1, 1, 2]
            ),
        ),
        vision_config=dict(
            depth=1,
            hidden_size=16,
            intermediate_size=32,
            num_heads=2,
            out_hidden_size=32,
            patch_size=2,
            spatial_merge_size=2,
            temporal_patch_size=2,
            in_channels=3,
        ),
    )
    model = Qwen3VLForConditionalGeneration._from_config(
        config, attn_implementation=attn_impl
    ).eval()
    engine = _make_engine(monkeypatch, config, attn_impl, model)

    seq_a1 = torch.tensor([1, 2, 3, 4])
    seq_a2 = torch.tensor([9, 10, 11, 12])
    seq_b = torch.tensor([20, 21, 22, 23])
    pos_3d = (
        torch.cat([torch.arange(4), torch.arange(4), torch.arange(2)])
        .view(1, 1, 10)
        .expand(3, 1, 10)
        .contiguous()
    )

    def run_packed(seq_a):
        captured = {}
        inputs = {
            "input_ids": torch.cat([seq_a, seq_b, torch.zeros(2, dtype=torch.long)])[
                None
            ],
            "position_ids": pos_3d,
            "cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32),
            "attention_mask": None,
            "use_cache": False,
        }
        engine.forward_backward_batch(
            _PreparedMicroBatches(inputs),
            lambda logits, ctx: captured.__setitem__("b", logits[4:8].detach()),
            forward_only=True,
        )
        return captured["b"]

    assert_close(run_packed(seq_a1), run_packed(seq_a2), rtol=1e-5, atol=1e-5)


def test_engine_packed_lfm2_does_not_crash_on_dict_mask(monkeypatch):
    """Lfm2 has full_attention layer_types without dict-mask support."""
    torch.manual_seed(13)
    config = Lfm2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        layer_types=["full_attention", "full_attention"],
        use_cache=False,
    )
    model = AutoModelForCausalLM.from_config(config, attn_implementation="sdpa").eval()
    engine = _make_engine(monkeypatch, config, "sdpa", model)
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 0, 0]]),
        "position_ids": torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3, 0, 1]]),
        "cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32),
        "attention_mask": None,
        "use_cache": False,
    }
    captured = {}
    engine.forward_backward_batch(
        _PreparedMicroBatches(inputs),
        lambda logits, ctx: captured.__setitem__("logits", logits[:8].detach()),
        forward_only=True,
    )
    assert captured["logits"].shape == (8, 64)
    assert torch.isfinite(captured["logits"]).all()
