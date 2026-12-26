"""CPU-only unit tests for Megatron engine VLM (Vision-Language Model) support.

Distributed integration tests live in
``tests/test_megatron_engine_vlm_distributed.py`` — they launch torchrun
subprocesses and require GPUs.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch


@pytest.mark.parametrize(
    ("model_type", "with_vision", "supported"),
    [
        ("qwen3_5", False, True),
        ("qwen3_5_moe", False, True),
        ("qwen3_5", True, True),
        ("qwen3_5_moe", True, True),
        ("qwen3_vl", False, False),
        ("qwen3_vl", True, False),
    ],
)
def test_chunked_model_thd_forward_accepts_qwen35_multimodal(
    monkeypatch, model_type, with_vision, supported
):
    """Qwen3.5 model-owned THD preserves the visual forward before chunking."""
    from areal.engine import megatron_engine as module
    from areal.engine.core.model import SequencePackingMode
    from areal.utils.data import MicroBatchList, MicroBatchSpec

    row = {
        "input_ids": torch.tensor([1, 2]),
        "max_seqlen": 2,
        "cu_seqlens": torch.tensor([0, 2], dtype=torch.int32),
    }
    if with_vision:
        row["pixel_values"] = torch.ones(2, 4)
    batch = MicroBatchList(
        data={},
        mb_spec=MicroBatchSpec(),
        mbs=[row],
        padded_mbs=[dict(row)],
        group_lens=[2],
        padding_lengths=[0],
        padded_to_lengths=[2],
    )
    engine = module.MegatronEngine.__new__(module.MegatronEngine)
    engine._ensure_ready = lambda: None
    engine._r3_enabled = False
    engine._r3_pending_routed_experts = None
    engine._r3_pending_valid = None
    engine.tf_config = SimpleNamespace(num_moe_experts=None)
    engine.mcore_config = SimpleNamespace(
        enable_mtp_training=False, enable_chunked_logits=True, lm_head_loss_chunk_size=2
    )
    engine.config = SimpleNamespace(is_critic=False)
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.is_vision_model = True
    engine.enable_tree_training = False
    engine.device = "cpu"
    engine.dtype = torch.bfloat16
    engine.model = [object()]
    engine.bridge_cls = "megatron-bridge"
    engine.hf_config = SimpleNamespace(model_type=model_type)
    engine.sequence_packing_mode = SequencePackingMode.MODEL_THD
    engine.use_padded_seq = False
    engine.use_model_packed_seq = True

    class ForwardReached(Exception):
        pass

    def schedule(**kwargs):
        kwargs["forward_step_func"](kwargs["data_iterator"], kwargs["model"])

    forward = MagicMock(side_effect=ForwardReached)
    monkeypatch.setattr(module, "get_forward_backward_func", lambda: schedule)
    monkeypatch.setattr(
        module, "validate_transport_padding", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(module, "packed_context_parallel_forward", forward)
    monkeypatch.setattr(module.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda **kwargs: True)

    error = ForwardReached if supported else NotImplementedError
    with pytest.raises(error):
        engine.forward_backward_batch(batch, lambda *args: None, forward_only=True)
    assert forward.call_count == int(supported)


@pytest.mark.parametrize(
    ("mtp_enabled", "forward_only"),
    [(False, False), (True, True), (True, False)],
)
def test_version_mask_reaches_packed_forward_only_for_mtp_training(
    monkeypatch, mtp_enabled, forward_only
):
    """Stale-token filtering must also work in non-MTP Megatron updates."""
    from areal.engine import megatron_engine as module
    from areal.utils.data import MicroBatchList, MicroBatchSpec

    row = {
        "input_ids": torch.tensor([10, 11, 12, 13]),
        "loss_mask": torch.tensor([False, True, True, False]),
        "policy_version_mask": torch.tensor([False, False, True, False]),
        "mtp_version_mask": torch.tensor([False, False, True, True]),
        "cu_seqlens": torch.tensor([0, 4], dtype=torch.int32),
        "max_seqlen": 4,
    }
    batch = MicroBatchList(
        data={},
        mb_spec=MicroBatchSpec(),
        mbs=[row],
        padded_mbs=[dict(row)],
        group_lens=[4],
        padding_lengths=[0],
        padded_to_lengths=[4],
    )
    engine = module.MegatronEngine.__new__(module.MegatronEngine)
    engine._ensure_ready = lambda: None
    engine._r3_enabled = False
    engine._r3_pending_routed_experts = None
    engine._r3_pending_valid = None
    engine.tf_config = SimpleNamespace(num_moe_experts=None)
    engine.mcore_config = SimpleNamespace(
        enable_mtp_training=mtp_enabled,
        enable_chunked_logits=False,
        lm_head_loss_chunk_size=0,
    )
    engine.config = SimpleNamespace(is_critic=False)
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.is_vision_model = False
    engine.enable_tree_training = False
    engine.device = "cpu"
    engine.dtype = torch.bfloat16
    engine.model = [object()]
    engine.bridge_cls = "megatron-bridge"
    engine.use_padded_seq = False
    engine.use_model_packed_seq = False

    class ForwardReached(Exception):
        pass

    def schedule(**kwargs):
        kwargs["forward_step_func"](kwargs["data_iterator"], kwargs["model"])

    def forward(_model, input_, **_kwargs):
        active_mtp = mtp_enabled and not forward_only
        assert ("mtp_version_mask" in input_) is active_mtp
        assert ("mtp_loss_mask" in input_) is active_mtp
        assert "policy_version_mask" in input_
        raise ForwardReached

    monkeypatch.setattr(module, "get_forward_backward_func", lambda: schedule)
    monkeypatch.setattr(
        module, "validate_transport_padding", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(module, "packed_context_parallel_forward", forward)
    monkeypatch.setattr(module.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(module.mpu, "is_pipeline_last_stage", lambda **_kwargs: True)

    with pytest.raises(ForwardReached):
        engine.forward_backward_batch(
            batch, lambda *args: None, forward_only=forward_only
        )
    assert "mtp_version_mask" in batch.padded_mbs[0]
    assert "mtp_loss_mask" not in batch.padded_mbs[0]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("cp_size", "cp_rank"), [(1, 0), (4, 0), (4, 1), (4, 2), (4, 3)]
)
def test_qwen35_bridge_hidden_mode_preserves_visual_layout_and_gradients(
    monkeypatch, device, cp_size, cp_rank
):
    """Exercise the real Qwen3.5 Bridge wrapper with tiny vision/decoder modules.

    CPU checks visual fusion, THD/CP ordering and autograd. CUDA additionally
    runs AReaL's production chunked LM Head kernels against a full-logit loss.
    This is a wrapper/head contract test, not a full Qwen attention/GDN test.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is required for the production chunked LM Head kernels")

    from megatron.bridge.models.qwen_vl.modelling_qwen3_vl.model import Qwen3VLModel
    from megatron.bridge.models.qwen_vl.qwen35_vl_provider import (
        Qwen35VLMoEModelProvider,
    )

    from areal.engine.megatron_utils import packed_context_parallel as packing
    from areal.models.mcore.vocab_parallel_head import _ChunkedVocabParallelLMHead

    # The Qwen3.5 provider uses this shared VLM wrapper; do not substitute a
    # text-only model that would bypass the image embedding/fusion path.
    assert Qwen35VLMoEModelProvider.provide.__globals__["Qwen3VLModel"] is Qwen3VLModel
    torch.manual_seed(1234)
    hidden_size, vocab_size = 8, 32

    class Embedding(torch.nn.Embedding):
        def forward(self, input_ids, position_ids=None):
            return super().forward(input_ids).transpose(0, 1)

    class LanguageModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.post_process = True
            self.rotary_pos_emb = SimpleNamespace(is_thd_format=False)
            self.embedding = Embedding(vocab_size, hidden_size)
            self.decoder = torch.nn.Linear(hidden_size, hidden_size, bias=False)
            self.output_layer = torch.nn.Linear(hidden_size, vocab_size, bias=False)

        def forward(self, *, decoder_input, **kwargs):
            hidden = self.decoder(decoder_input).tanh()
            if self.post_process:
                return self.output_layer(hidden).transpose(0, 1).contiguous()
            return hidden

    class VisionModel(torch.nn.Linear):
        def forward(self, *, hidden_states, grid_thw):
            # Four patches per image merge into one image token.
            features = super().forward(hidden_states).reshape(2, 4, hidden_size).mean(1)
            return features, []

    # Avoid allocating the 35B model while retaining the installed Bridge's
    # actual forward, image replacement, mRoPE and CP packing implementations.
    model = Qwen3VLModel.__new__(Qwen3VLModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        hidden_size=hidden_size,
        params_dtype=torch.float32,
        sequence_parallel=False,
        vision_dp_when_cp=False,
        spatial_merge_size=2,
    )
    group = SimpleNamespace(size=lambda: cp_size, rank=lambda: cp_rank)
    model.pg_collection = SimpleNamespace(
        cp=group, tp=SimpleNamespace(size=lambda: 1, rank=lambda: 0)
    )
    model.pre_process = model.post_process = True
    model.use_dist_train = False
    model.image_token_id, model.video_token_id, model.vision_start_token_id = 16, 18, 17
    model.square_merge_size = 4
    model.language_model = LanguageModel()
    model.vision_model = VisionModel(3, hidden_size, bias=False)
    model.to(device)
    monkeypatch.setattr(torch.cuda.nvtx, "range_push", lambda *args: None)
    monkeypatch.setattr(torch.cuda.nvtx, "range_pop", lambda: None)
    monkeypatch.setattr(packing.mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(packing.mpu, "get_context_parallel_rank", lambda: cp_rank)
    monkeypatch.setattr(packing.mpu, "is_pipeline_last_stage", lambda **kwargs: True)

    ids = torch.tensor(
        [[17, 16, *range(2, 16)], [17, 16, *range(2, 16)]], device=device
    )
    pixels = torch.randn(8, 3, device=device, requires_grad=True)
    inputs = {
        "input_ids": ids.flatten(),
        "cu_seqlens": torch.tensor([0, 16, 32], dtype=torch.int32, device=device),
        "max_seqlen": 16,
        "pixel_values": pixels,
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 2]], device=device),
    }

    def forward(hidden):
        return packing.packed_context_parallel_forward(
            model,
            inputs,
            gather_cp_output=False,
            is_vision_model=True,
            use_model_packed_seq=True,
            return_hidden_states=hidden,
        )

    full_logits = forward(False).reshape(-1, vocab_size)
    hidden = forward(True)
    assert model.language_model.post_process is True
    assert hidden.shape == (32 // cp_size, 1, hidden_size)
    labels = torch.roll(inputs["input_ids"], shifts=-1)
    if cp_size > 1:
        labels = packing.split_packed_seqs_for_context_parallel(
            labels, inputs["cu_seqlens"]
        )
    weight = model.language_model.output_layer.weight
    if device == "cuda":
        logprobs = _ChunkedVocabParallelLMHead.apply(
            hidden,
            weight,
            None,
            labels,
            1.0,
            3,
            False,
            False,
            False,
            None,
            1.0,
            True,
        )[0]
    else:
        logprobs = (
            torch.cat(
                [
                    torch.log_softmax(chunk @ weight.t(), dim=-1)
                    for chunk in hidden.reshape(-1, hidden_size).split(3)
                ]
            )
            .gather(1, labels.reshape(-1, 1))
            .flatten()
        )
    reference = (
        torch.log_softmax(full_logits, dim=-1)
        .gather(1, labels.reshape(-1, 1))
        .flatten()
    )
    torch.testing.assert_close(logprobs, reference, rtol=1e-5, atol=2e-5)
    targets = (
        pixels,
        model.vision_model.weight,
        model.language_model.decoder.weight,
        weight,
    )
    actual_grads = torch.autograd.grad(logprobs.sum(), targets)
    expected_grads = torch.autograd.grad(reference.sum(), targets)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    if cp_rank == 0:
        assert actual_grads[0].abs().sum() > 0


def test_vision_microbatch_preparation_is_lazy_and_reusable(monkeypatch):
    from areal.engine import megatron_engine as module
    from areal.engine.core.model import SequencePackingMode
    from areal.engine.megatron_utils.packed_context_parallel import (
        prepare_vision_microbatch,
    )
    from areal.utils.data import MicroBatchList, MicroBatchSpec

    shared = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    rows = []
    for value in (shared, shared + 10):
        rows.append(
            {
                "input_ids": torch.tensor([1, 2]),
                "max_seqlen": 2,
                "pixel_values": torch.full((20, 4), -1.0),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                "multi_modal_input": [{"pixel_values": value}, {"pixel_values": value}],
            }
        )
    original_images = [item for row in rows for item in row["multi_modal_input"]]
    batch = {
        "input_ids": torch.ones(2, 2),
        "attention_mask": torch.ones(2, 2),
        "multi_modal_input": original_images,
    }
    spec = MicroBatchSpec(max_tokens_per_mb=4)
    mb_list = MicroBatchList(
        data=batch,
        mb_spec=spec,
        mbs=rows,
        group_lens=[2, 2],
        padded_mbs=[dict(row) for row in rows],
        padding_lengths=[0, 0],
        padded_to_lengths=[2, 2],
        old_cu_seqlens_list=[None, None],
    )
    engine = module.MegatronEngine.__new__(module.MegatronEngine)
    engine.parallel_strategy = SimpleNamespace(
        pipeline_parallel_size=1, context_parallel_size=1, tensor_parallel_size=1
    )
    engine.bridge_cls = "megatron-bridge"
    engine.enable_tree_training = False
    engine.enable_fp8 = False
    engine.is_vision_model = True
    engine.sequence_packing_mode = SequencePackingMode.MODEL_THD
    engine.config = SimpleNamespace(mb_spec=spec, pad_to_maximum=False)
    engine.logger = MagicMock()
    monkeypatch.setattr(module.mpu, "get_data_parallel_group", lambda: None)
    monkeypatch.setattr(
        module, "split_padded_tensor_dict_into_mb_list", lambda *args, **kwargs: mb_list
    )
    monkeypatch.setattr(module, "pack_tensor_dict", lambda row: row)
    monkeypatch.setattr(
        module,
        "prepare_microbatches_for_sequence_layout",
        lambda value, **kwargs: value,
    )
    cat = MagicMock(wraps=torch.cat)
    monkeypatch.setattr(torch, "cat", cat)

    prepared = engine._prepare_mb_list(batch)

    cat.assert_not_called()
    assert "pixel_values" not in prepared.padded_mbs[0]
    assert "multi_modal_input" not in prepared.mbs[0]
    assert "pixel_values" not in prepared.mbs[0]
    # A top-level-only grid is retained; only the overridden pixels are dropped.
    assert prepared.padded_mbs[0]["image_grid_thw"] is rows[0]["image_grid_thw"]
    source = next(iter(prepared))
    assert source.padded_mb["multi_modal_input"][0]["pixel_values"] is shared
    # Two VPP chunks can consume the same CPU source without popping its data.
    for _ in range(2):
        staged = prepare_vision_microbatch(source)
        torch.testing.assert_close(
            staged.padded_mb["pixel_values"], shared.repeat(2, 1), rtol=0, atol=0
        )
        assert "multi_modal_input" not in staged.padded_mb
        assert "pixel_values" not in staged.orig_mb
        device_mb = staged.to("meta")
        assert device_mb.padded_mb["pixel_values"].device.type == "meta"
        assert source.padded_mb["multi_modal_input"][0]["pixel_values"] is shared
        assert shared.device.type == "cpu"
    assert cat.call_count == 2
    assert "multi_modal_input" in source.padded_mb
    assert "pixel_values" not in source.padded_mb
    assert "pixel_values" not in prepared.padded_mbs[1]
    assert batch["multi_modal_input"] is original_images
    assert original_images[0]["pixel_values"] is shared


@pytest.mark.parametrize("is_vision_model", [False, True])
@pytest.mark.parametrize("payload_kind", ["missing", "empty", "top_level"])
def test_text_forward_keeps_original_microbatch_staging(
    monkeypatch, is_vision_model, payload_kind
):
    """Ordinary text and empty-image VLM input never enter lazy vision assembly."""
    from areal.engine import megatron_engine as module
    from areal.utils.data import MicroBatchItem, MicroBatchList, MicroBatchSpec

    row = {
        "input_ids": torch.tensor([1, 2]),
        "max_seqlen": 2,
        "cu_seqlens": torch.tensor([0, 2], dtype=torch.int32),
    }
    if payload_kind == "empty":
        row["multi_modal_input"] = [{}, {"pixel_values": torch.empty(0)}]
    elif payload_kind == "top_level":
        row["pixel_values"] = torch.ones(2, 4)
    batch = MicroBatchList(
        data={},
        mb_spec=MicroBatchSpec(),
        mbs=[row],
        padded_mbs=[dict(row)],
        group_lens=[2],
        padding_lengths=[0],
        padded_to_lengths=[2],
    )
    engine = module.MegatronEngine.__new__(module.MegatronEngine)
    engine._ensure_ready = lambda: None
    engine._r3_enabled = False
    engine._r3_pending_routed_experts = None
    engine._r3_pending_valid = None
    engine.tf_config = SimpleNamespace(num_moe_experts=None)
    engine.mcore_config = SimpleNamespace(enable_mtp_training=False)
    engine.process_group_initialized = True
    engine._cpu_group = object()
    engine.is_vision_model = is_vision_model
    engine.enable_tree_training = False
    engine.device = "cpu"
    engine.model = [object()]
    staged = []

    class StagingReached(Exception):
        pass

    def to(source, *args, **kwargs):
        staged.append(source)
        raise StagingReached

    def schedule(**kwargs):
        kwargs["forward_step_func"](kwargs["data_iterator"], kwargs["model"])

    monkeypatch.setattr(module, "get_forward_backward_func", lambda: schedule)
    monkeypatch.setattr(MicroBatchItem, "to", to)
    # Transport validation has separate distributed coverage; this test stops
    # at microbatch staging without initializing a process group.
    validate = MagicMock()
    monkeypatch.setattr(module, "validate_transport_padding", validate)
    lazy = MagicMock(side_effect=AssertionError("text path entered vision preparation"))
    monkeypatch.setattr(module, "prepare_vision_microbatch", lazy)

    with pytest.raises(StagingReached):
        engine.forward_backward_batch(batch, lambda *args: None, forward_only=True)

    validate.assert_called_once_with(
        batch, has_internal_objectives=False, cpu_group=engine.cpu_group
    )
    lazy.assert_not_called()
    assert staged[0].orig_mb is row
    assert staged[0].padded_mb is batch.padded_mbs[0]


@pytest.mark.parametrize("with_text_row", [False, True])
def test_lazy_vision_matches_eager_preparation_and_retains_source(with_text_row):
    """Keep image/video ordering and CP sequence metadata across repeat consumers."""
    from areal.engine.megatron_utils.packed_context_parallel import (
        extract_vision_from_multi_modal,
        prepare_vision_microbatch,
    )
    from areal.utils.data import MicroBatchItem

    images = [
        {"pixel_values": torch.ones(2, 4), "image_grid_thw": torch.tensor([[1, 1, 2]])},
        {
            "pixel_values": torch.full((3, 4), 2.0),
            "video_grid_thw": torch.tensor([[3, 1, 1]]),
        },
    ]
    if with_text_row:
        images.insert(1, {})
    padded = {
        "input_ids": torch.arange(8),
        "multi_modal_input": images,
        "cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32),
        "max_seqlen": 4,
    }
    source = MicroBatchItem({"loss_mask": torch.ones(8)}, padded, 0, None, 8)
    eager_orig, eager_padded = dict(source.orig_mb), dict(source.padded_mb)
    extract_vision_from_multi_modal(eager_orig, eager_padded)
    for _ in range(2):
        result = prepare_vision_microbatch(source)
        assert result.orig_mb.keys() == eager_orig.keys()
        assert result.padded_mb.keys() == eager_padded.keys()
        for key, value in eager_padded.items():
            if torch.is_tensor(value):
                torch.testing.assert_close(result.padded_mb[key], value, rtol=0, atol=0)
        assert result.padded_mb["cu_seqlens"] is padded["cu_seqlens"]
        assert source.padded_mb["multi_modal_input"] is images


class TestUnwrapToGptModel:
    """Test unwrap_to_gpt_model with VLM model structures."""

    def test_plain_gpt_model_unwraps(self):
        """Plain GPTModel (no wrapping) should return itself."""
        from megatron.core.models.gpt.gpt_model import GPTModel

        from areal.models.mcore.registry import unwrap_to_gpt_model

        mock_gpt = MagicMock(spec=GPTModel)
        mock_gpt.__class__ = GPTModel
        result = unwrap_to_gpt_model(mock_gpt)
        assert result is mock_gpt

    def test_ddp_wrapped_gpt_model_unwraps(self):
        """GPTModel wrapped in DDP (via .module) should unwrap correctly."""
        from megatron.core.models.gpt.gpt_model import GPTModel

        from areal.models.mcore.registry import unwrap_to_gpt_model

        mock_gpt = MagicMock(spec=GPTModel)
        mock_gpt.__class__ = GPTModel
        wrapper = MagicMock()
        wrapper.__class__ = type("DDPWrapper", (), {})
        wrapper.module = mock_gpt
        result = unwrap_to_gpt_model(wrapper)
        assert result is mock_gpt

    def test_vlm_model_with_language_model_unwraps(self):
        """VLM model (e.g. Qwen2_5VLModel) with .language_model attribute unwraps."""
        from megatron.core.models.gpt.gpt_model import GPTModel

        from areal.models.mcore.registry import unwrap_to_gpt_model

        mock_gpt = MagicMock(spec=GPTModel)
        mock_gpt.__class__ = GPTModel

        # VLM model: no .module, but has .language_model
        vlm_model = MagicMock()
        vlm_model.__class__ = type("Qwen2_5VLModel", (), {})
        del vlm_model.module  # ensure no .module attribute
        vlm_model.language_model = mock_gpt

        result = unwrap_to_gpt_model(vlm_model)
        assert result is mock_gpt

    def test_ddp_wrapped_vlm_model_unwraps(self):
        """VLM model wrapped in DDP should unwrap to language_model."""
        from megatron.core.models.gpt.gpt_model import GPTModel

        from areal.models.mcore.registry import unwrap_to_gpt_model

        mock_gpt = MagicMock(spec=GPTModel)
        mock_gpt.__class__ = GPTModel

        vlm_model = MagicMock()
        vlm_model.__class__ = type("Qwen2_5VLModel", (), {})
        del vlm_model.module
        vlm_model.language_model = mock_gpt

        wrapper = MagicMock()
        wrapper.__class__ = type("DDPWrapper", (), {})
        wrapper.module = vlm_model

        result = unwrap_to_gpt_model(wrapper)
        assert result is mock_gpt

    def test_unsupported_model_raises_type_error(self):
        """Model with neither GPTModel nor .language_model should raise TypeError."""
        from areal.models.mcore.registry import unwrap_to_gpt_model

        unsupported = MagicMock()
        unsupported.__class__ = type("RandomModel", (), {})
        del unsupported.module
        del unsupported.language_model

        with pytest.raises(TypeError, match="could not be unwrapped"):
            unwrap_to_gpt_model(unsupported)


class TestExtractVisionFromMultiModal:
    """Test _extract_vision_from_multi_modal helper."""

    def test_extracts_pixel_values_and_grid(self):
        """Vision tensors should land on padded_mb only, not duplicated on mb."""
        from areal.engine.megatron_utils.packed_context_parallel import (
            extract_vision_from_multi_modal,
        )

        mb: dict[str, Any] = {
            "multi_modal_input": [
                {
                    "pixel_values": torch.randn(10, 3, 14, 14),
                    "image_grid_thw": torch.tensor([[1, 2, 2]]),
                },
                {
                    "pixel_values": torch.randn(5, 3, 14, 14),
                    "image_grid_thw": torch.tensor([[1, 1, 1]]),
                },
            ]
        }
        padded_mb: dict[str, Any] = dict(mb)

        extract_vision_from_multi_modal(mb, padded_mb)

        # Forward side (padded_mb) gets the concatenated vision tensors.
        assert padded_mb["pixel_values"].shape[0] == 15  # 10 + 5
        assert padded_mb["image_grid_thw"].shape[0] == 2  # 2 grids
        # Loss side (mb) does not carry them.
        assert "pixel_values" not in mb
        assert "image_grid_thw" not in mb
        # multi_modal_input is consumed and removed from both sides.
        assert "multi_modal_input" not in mb
        assert "multi_modal_input" not in padded_mb

    def test_handles_video_grid_thw(self):
        """Should extract video_grid_thw onto padded_mb."""
        from areal.engine.megatron_utils.packed_context_parallel import (
            extract_vision_from_multi_modal,
        )

        mb: dict[str, Any] = {
            "multi_modal_input": [
                {
                    "pixel_values": torch.randn(4, 3, 14, 14),
                    "image_grid_thw": torch.tensor([[1, 2, 2]]),
                    "video_grid_thw": torch.tensor([[2, 2, 2]]),
                },
            ]
        }
        padded_mb: dict[str, Any] = dict(mb)

        extract_vision_from_multi_modal(mb, padded_mb)

        assert padded_mb["video_grid_thw"].shape[0] == 1
        assert "video_grid_thw" not in mb

    def test_no_multi_modal_input_is_noop(self):
        """Should do nothing if multi_modal_input not in dict."""
        from areal.engine.megatron_utils.packed_context_parallel import (
            extract_vision_from_multi_modal,
        )

        mb: dict[str, Any] = {"input_ids": torch.tensor([1, 2, 3])}
        padded_mb: dict[str, Any] = dict(mb)

        extract_vision_from_multi_modal(mb, padded_mb)

        assert "pixel_values" not in mb
        assert "image_grid_thw" not in mb

    def test_empty_multi_modal_input_is_noop(self):
        """Should not add keys if multi_modal_input items have no vision data,
        but should still pop multi_modal_input itself."""
        from areal.engine.megatron_utils.packed_context_parallel import (
            extract_vision_from_multi_modal,
        )

        mb: dict[str, Any] = {"multi_modal_input": [{}]}
        padded_mb: dict[str, Any] = dict(mb)

        extract_vision_from_multi_modal(mb, padded_mb)

        assert "pixel_values" not in mb
        assert "pixel_values" not in padded_mb
        assert "multi_modal_input" not in mb
        assert "multi_modal_input" not in padded_mb

    def test_falls_back_to_padded_mb(self):
        """When mb lacks multi_modal_input but padded_mb has it, the fallback
        branch should still concatenate vision tensors onto padded_mb."""
        from areal.engine.megatron_utils.packed_context_parallel import (
            extract_vision_from_multi_modal,
        )

        pixel_values = [torch.randn(2, 4)]
        mb: dict[str, Any] = {"input_ids": torch.ones(2, dtype=torch.long)}
        padded_mb: dict[str, Any] = {
            "input_ids": torch.ones(2, dtype=torch.long),
            "multi_modal_input": [{"pixel_values": pixel_values[0]}],
        }

        extract_vision_from_multi_modal(mb, padded_mb)

        assert "multi_modal_input" not in mb
        assert "multi_modal_input" not in padded_mb
        assert "pixel_values" not in mb
        assert torch.equal(padded_mb["pixel_values"], torch.cat(pixel_values, dim=0))


@pytest.mark.parametrize("version", ["0.19.2", "0.20.0", "0.21.0+local"])
def test_topk_router_version(monkeypatch, version):
    mcore = pytest.importorskip("megatron.core")
    from areal.models.mcore import common

    monkeypatch.setattr(mcore, "__version__", version)
    config = SimpleNamespace(
        moe_z_loss_coeff=0.1,
        context_parallel_size=1,
        sequence_parallel=False,
        recompute_granularity="full",
    )
    parts = SimpleNamespace(router=common.TopKRouter)
    mlp = SimpleNamespace(submodules=parts)
    layer = SimpleNamespace(
        module=common.TransformerLayer, submodules=SimpleNamespace(mlp=mlp)
    )
    common.configure_packed_router(layer, config)
    legacy = version == "0.19.2"
    assert parts.router is (
        common.PaddingAwareTopKRouter if legacy else common.TopKRouter
    )
    assert layer.module is common.TransformerLayer

    config.context_parallel_size = 2
    parts.router = common.TopKRouter
    common.configure_packed_router(layer, config)
    assert parts.router is (
        common.PaddingAwareTopKRouter if legacy else common.ShardedZLossRouter
    )
    assert layer.module is common.PackedTransformerLayer


def test_packed_router_preserves_custom_layer():
    pytest.importorskip("megatron.core")
    from areal.models.mcore import common

    class CustomLayer(common.TransformerLayer):
        pass

    parts = SimpleNamespace(router=common.TopKRouter)
    mlp = SimpleNamespace(submodules=parts)
    layer = SimpleNamespace(module=CustomLayer, submodules=SimpleNamespace(mlp=mlp))
    config = SimpleNamespace(
        moe_z_loss_coeff=0.1, context_parallel_size=2, recompute_granularity="full"
    )
    common.configure_packed_router(layer, config)
    assert layer.module is CustomLayer
    assert parts.router is common.TopKRouter


def test_router_recompute_guard():
    from functools import partial

    pytest.importorskip("megatron.core")
    from areal.models.mcore import common

    def configure(cp=2, tp=1, coeff=0.1, modules=("moe",), router=common.TopKRouter):
        mlp = partial(object, submodules=SimpleNamespace(router=router))
        layer = SimpleNamespace(
            module=common.TransformerLayer, submodules=SimpleNamespace(mlp=mlp)
        )
        config = SimpleNamespace(
            moe_z_loss_coeff=coeff,
            context_parallel_size=cp,
            sequence_parallel=tp > 1,
            tensor_model_parallel_size=tp,
            recompute_granularity="selective",
            recompute_modules=modules,
        )
        common.configure_packed_router(layer, config)
        assert layer.submodules.mlp is mlp
        return layer.module

    with pytest.raises(ValueError, match="full recomputation"):
        configure()
    with pytest.raises(ValueError, match="full recomputation"):
        configure(cp=1, tp=2)
    assert (
        configure(modules=("core_attn", "layernorm")) is common.PackedTransformerLayer
    )
    assert configure(cp=1) is common.TransformerLayer
    assert configure(coeff=None) is common.TransformerLayer
    assert configure(router=object) is common.TransformerLayer


def test_expert_counts_exclude_padding():
    pytest.importorskip("megatron.core")
    from areal.models.mcore.common import PaddingAwareTopKRouter

    router = PaddingAwareTopKRouter.__new__(PaddingAwareTopKRouter)
    torch.nn.Module.__init__(router)
    router.enable_expert_bias = True
    router.local_tokens_per_expert = torch.zeros(2)
    routes = torch.tensor([[True, False], [False, True], [True, False]])
    router._apply_expert_bias(routes, torch.tensor([False, True, False]))
    assert router.local_tokens_per_expert.tolist() == [2, 0]


def test_router_z_loss_ignores_padding():
    pytest.importorskip("megatron.core")
    from megatron.core.transformer.moe.moe_utils import z_loss_func

    from areal.engine.megatron_utils.packed_context_parallel import (
        build_packed_padding_mask,
    )

    mask = build_packed_padding_mask(torch.tensor([0, 4, 8]), torch.tensor([0, 3]), 8)
    assert mask.tolist() == [False] * 3 + [True] * 5
    logits = torch.randn(8, 3)
    logits[mask] = 99
    logits.requires_grad_()
    actual = z_loss_func(logits, 1.0, padding_mask=mask)
    ref = z_loss_func(logits[:3], 1.0)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(
        torch.autograd.grad(actual, logits)[0], torch.autograd.grad(ref, logits)[0]
    )


@pytest.fixture
def sharded_router(monkeypatch):
    pytest.importorskip("megatron.core")
    from areal.models.mcore import common

    router = common.ShardedZLossRouter.__new__(common.ShardedZLossRouter)
    torch.nn.Module.__init__(router)
    router.config = SimpleNamespace(
        moe_z_loss_coeff=0.25, num_layers=1, mtp_num_layers=None
    )
    router.layer_number = 1
    router.is_mtp_layer = False
    router.calculate_per_token_loss = False
    router.tp_cp_group = SimpleNamespace(size=lambda: 2)
    router.tp_dp_cp_group = object()
    metrics = []

    def record(name, value, layer, layers, avg_group):
        assert name == "z_loss" and avg_group is router.tp_dp_cp_group
        metrics.append(value)

    def reject_collective(*args, **kwargs):
        pytest.fail("Router must reuse the original pack's token count")

    # Capture both AReaL and MCore's fallback through their shared tracker.
    monkeypatch.setattr(common.get_moe_metrics_tracker(), "record", record)
    monkeypatch.setattr(torch.distributed, "all_reduce", reject_collective)
    monkeypatch.setattr(common.MoEAuxLossAutoScaler, "main_loss_backward_scale", None)

    return router, metrics


@pytest.mark.parametrize("coeff", [None, 0.0])
@pytest.mark.parametrize("per_token", [False, True])
def test_disabled_z_loss_skips_tracking(sharded_router, coeff, per_token):
    router, metrics = sharded_router
    router.config.moe_z_loss_coeff = coeff
    router.calculate_per_token_loss = per_token
    logits = torch.randn(2, 3, requires_grad=True)

    output = router.apply_z_loss(logits, torch.tensor([False, True]))

    assert metrics == []
    assert output is logits


@pytest.mark.parametrize(
    "counts,per_token,prompt_len",
    [
        (counts, per_token, 0)
        for counts in [(2, 3), (5, 0), (0, 0)]
        for per_token in [False, True]
    ]
    + [((2, 3), True, 3), ((5, 0), True, 3)],
)
def test_sharded_router_z_loss(sharded_router, counts, per_token, prompt_len):
    from areal.engine.megatron_engine import MegatronEngine
    from areal.models.mcore import common

    router, metrics = sharded_router
    router.calculate_per_token_loss = per_token
    # The valid logits have squared logsumexp [1, 1, 9, 9, 9].
    valid = torch.tensor([1.0, 1.0, 3.0, 3.0, 3.0])[
        : sum(counts), None
    ].requires_grad_()
    ref = valid.square().sum() / max(1, len(valid))
    grads = []
    for shard in valid.detach().split(counts):
        mask = torch.arange(8) >= len(shard)
        logits = torch.full((8, 1), 99.0)
        logits[~mask] = shard
        logits.requires_grad_()
        with common._packed_token_scope(torch.tensor(sum(counts))):
            output = router.apply_z_loss(logits, mask)
        (output.sum() * 0).backward()
        assert not logits.grad[mask].count_nonzero()
        grads.append(logits.grad[~mask])

    torch.testing.assert_close(torch.stack(metrics).mean(), ref)
    grad = torch.cat(grads)
    if per_token:
        # SFT routes the entire sequence, but normalizes by supervised tokens.
        inputs = {"loss_mask": torch.arange(len(valid)) >= prompt_len}
        tokens = MegatronEngine._per_token_count(inputs, torch.tensor(1.0))
        grad = grad / tokens.clamp_min(1)
        ref = valid.square().sum() / max(1, len(valid) - prompt_len)
    (ref * router.config.moe_z_loss_coeff).backward()
    torch.testing.assert_close(grad, valid.grad)


def test_router_recompute_uses_each_microbatch_token_count(sharded_router, monkeypatch):
    from functools import partial

    from torch.utils.checkpoint import checkpoint

    from areal.models.mcore import common

    router, metrics = sharded_router
    layer = common.PackedTransformerLayer.__new__(common.PackedTransformerLayer)
    torch.nn.Module.__init__(layer)

    def forward(self, x, mask, packed_seq_params):
        return router.apply_z_loss(x, mask.reshape(-1))

    monkeypatch.setattr(common.TransformerLayer, "forward", forward)
    # In-flight batches share backing storage. Saved tensors are copied before
    # replay, as can happen with activation offload.
    masks = torch.tensor([[False, False, False, True]]).expand(2, -1)
    pending = []
    with torch.autograd.graph.saved_tensors_hooks(lambda x: x.clone(), lambda x: x):
        for mask, count in zip(masks, (3, 7), strict=True):
            logits = torch.ones(4, 1, requires_grad=True)
            params = SimpleNamespace(valid_tokens=torch.tensor(count))
            run = partial(layer.forward, packed_seq_params=params)
            out = checkpoint(run, logits, mask[None], use_reentrant=True)
            pending.append((out, logits, count))
            assert common._packed_tokens.get() is None

    for out, logits, count in reversed(pending):
        (out.sum() * 0).backward()
        expected = torch.tensor([[0.5], [0.5], [0.5], [0.0]]) / count
        torch.testing.assert_close(logits.grad, expected)
        torch.testing.assert_close(metrics[-1], torch.tensor(6.0 / count))
        assert common._packed_tokens.get() is None


class TestPackedContextParallelForward:
    def test_wrapper_thd_padding_keeps_sequence_offsets_tp_aligned(self):
        from areal.utils.data import pad_packed_tensor_dict

        padded, _, _, _ = pad_packed_tensor_dict(
            {
                "input_ids": torch.tensor([10, 11, 12, 20, 21]),
                "cu_seqlens": torch.tensor([0, 3, 5], dtype=torch.int32),
                "max_seqlen": 3,
            },
            pad_to_length=16,
            seq_align_to=4,
        )

        seq_lens = padded["cu_seqlens"][1:] - padded["cu_seqlens"][:-1]
        assert seq_lens.tolist() == [4, 4, 248]
        assert torch.all(seq_lens % 4 == 0)

    @pytest.mark.parametrize(
        ("sequence_packing_mode", "expected_cu_seqlens", "expected_bshd_shape"),
        [
            ("wrapper_thd", [0, 14_010, 14_080], None),
            ("padded", [0, 14_010], (1, 14_010)),
            ("model_thd", [0, 14_010], (1, 14_010)),
        ],
    )
    def test_sequence_layout_controls_batch_padding(
        self, sequence_packing_mode, expected_cu_seqlens, expected_bshd_shape
    ):
        from areal.api.cli_args import MicroBatchSpec
        from areal.engine.core.model import SequencePackingMode
        from areal.engine.megatron_utils.packed_context_parallel import (
            _reconstruct_padded_2d,
            prepare_microbatches_for_sequence_layout,
        )
        from areal.utils.data import MicroBatchList

        input_ids = torch.arange(14_010)
        mb = {
            "input_ids": input_ids,
            "cu_seqlens": torch.tensor([0, 14_010], dtype=torch.int32),
            "max_seqlen": 14_010,
        }
        mb_list = MicroBatchList(
            data=mb,
            mb_spec=MicroBatchSpec(),
            mbs=[mb],
            group_lens=[14_010],
        )

        prepared = prepare_microbatches_for_sequence_layout(
            mb_list,
            sequence_packing_mode=SequencePackingMode(sequence_packing_mode),
            pad_to_maximum=False,
            seq_align_to=1,
        )

        assert prepared.padded_mbs is not None
        padded_mb = prepared.padded_mbs[0]
        assert padded_mb["cu_seqlens"].tolist() == expected_cu_seqlens
        if expected_bshd_shape is None:
            return

        reconstructed, _, seq_lens, _ = _reconstruct_padded_2d(
            padded_mb["input_ids"],
            padded_mb["cu_seqlens"],
            padded_mb["max_seqlen"],
        )
        assert seq_lens.tolist() == [14_010]
        assert reconstructed.shape == expected_bshd_shape

    def test_bshd_pad_to_maximum_preserves_real_rows(self):
        from areal.api.cli_args import MicroBatchSpec
        from areal.engine.core.model import SequencePackingMode
        from areal.engine.megatron_utils.packed_context_parallel import (
            prepare_microbatches_for_sequence_layout,
        )
        from areal.utils.data import MicroBatchList

        input_ids = torch.arange(14_010)
        mb = {
            "input_ids": input_ids,
            "cu_seqlens": torch.tensor([0, 14_010], dtype=torch.int32),
            "max_seqlen": 14_010,
        }
        mb_list = MicroBatchList(
            data=mb,
            mb_spec=MicroBatchSpec(max_tokens_per_mb=14_080),
            mbs=[mb],
            group_lens=[14_010],
        )

        prepared = prepare_microbatches_for_sequence_layout(
            mb_list,
            sequence_packing_mode=SequencePackingMode.PADDED,
            pad_to_maximum=True,
            seq_align_to=1,
        )

        assert prepared.padded_mbs is not None
        assert prepared.padded_mbs[0]["cu_seqlens"].tolist() == [0, 14_010]
        assert prepared.padded_mbs[0]["max_seqlen"] == 14_080

    @pytest.mark.parametrize(
        ("use_padded_seq", "expected_mask"),
        [
            (False, None),
            (True, [[True, True, True], [True, True, False]]),
        ],
    )
    def test_padded_vlm_preserves_model_specific_mask_semantics(
        self, monkeypatch, use_padded_seq, expected_mask
    ):
        from areal.engine.megatron_utils import packed_context_parallel

        model = MagicMock(return_value=torch.ones(2, 3, 4))
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "is_pipeline_last_stage",
            lambda **_kwargs: True,
        )

        output = packed_context_parallel.packed_context_parallel_forward(
            model,
            {
                "input_ids": torch.tensor([10, 11, 12, 20, 21]),
                "cu_seqlens": torch.tensor([0, 3, 5], dtype=torch.int32),
                "max_seqlen": 3,
            },
            is_vision_model=True,
            use_padded_seq=use_padded_seq,
        )

        call = model.call_args.kwargs
        assert call["input_ids"].tolist() == [[10, 11, 12], [20, 21, 0]]
        if expected_mask is None:
            assert call["attention_mask"] is None
        else:
            assert call["attention_mask"].tolist() == expected_mask
        assert call["position_ids"] is None
        assert call["packed_seq_params"] is None
        assert output.shape == (5, 4)

    @pytest.mark.parametrize("cp_rank", [0, 1])
    def test_model_thd_mtp_alignment_matches_bridge_after_padding(
        self, monkeypatch, cp_rank
    ):
        from areal.api.cli_args import MicroBatchSpec
        from areal.engine.core.model import SequencePackingMode
        from areal.engine.megatron_utils import packed_context_parallel as packing
        from areal.utils.data import MicroBatchList

        bridge_utils = pytest.importorskip(
            "megatron.bridge.models.qwen_vl.modelling_qwen3_vl.utils"
        )
        for module in (packing, bridge_utils):
            monkeypatch.setattr(
                module.mpu, "get_tensor_model_parallel_world_size", lambda: 2
            )
            monkeypatch.setattr(
                module.mpu, "get_context_parallel_world_size", lambda: 2
            )
            monkeypatch.setattr(
                module.mpu, "get_context_parallel_rank", lambda: cp_rank
            )
        ids = torch.arange(1, 21)
        mask = torch.ones_like(ids)
        mask[[12, 19]] = 0
        mb = {
            "input_ids": ids,
            "loss_mask": mask,
            "cu_seqlens": torch.tensor([0, 13, 20], dtype=torch.int32),
            "max_seqlen": 13,
        }
        batches = MicroBatchList(
            data=mb, mb_spec=MicroBatchSpec(), mbs=[mb], group_lens=[20]
        )
        prepared = packing.prepare_microbatches_for_sequence_layout(
            batches, SequencePackingMode.MODEL_THD, pad_to_maximum=False, seq_align_to=8
        ).padded_mbs[0]
        assert prepared["cu_seqlens"].tolist() == [0, 16, 24]
        assert prepared["loss_mask"].sum() == 18
        padded_ids, validity, _, _ = packing._reconstruct_padded_2d(
            prepared["input_ids"], prepared["cu_seqlens"], prepared["max_seqlen"]
        )
        bridge_ids, bridge_packed = bridge_utils.preprocess_packed_seqs(
            padded_ids, validity
        )
        padded_mask = torch.zeros_like(padded_ids)
        padded_mask[validity] = prepared["loss_mask"]
        expected_mask, _ = bridge_utils.preprocess_packed_seqs(padded_mask, validity)
        actual_mask = packing._prepare_mtp_loss_mask(
            prepared["loss_mask"],
            padded_ids,
            validity,
            cu_seqlens=prepared["cu_seqlens"],
            packed_num_tokens=24,
            uses_padded_form=True,
            uses_model_packed_seq=True,
        )
        torch.testing.assert_close(
            bridge_packed.cu_seqlens_q, prepared["cu_seqlens"], rtol=0, atol=0
        )
        torch.testing.assert_close(
            expected_mask.bool(),
            bridge_ids.ne(0) & bridge_ids.ne(13) & bridge_ids.ne(20),
        )
        torch.testing.assert_close(
            actual_mask.bool(), expected_mask.bool(), rtol=0, atol=0
        )

    @pytest.mark.parametrize("cp_size", [2, 4])
    @pytest.mark.parametrize("model_packed", [False, True])
    def test_packed_mtp_mask_uses_input_ids_cp_zigzag_layout(
        self, monkeypatch, cp_size, model_packed
    ):
        """Packed MTP masks must follow input_ids on every CP rank."""
        from areal.engine.megatron_utils import packed_context_parallel

        seq_lengths = [4 * cp_size, 2 * cp_size]
        cu_seqlens = torch.tensor(
            [0, seq_lengths[0], sum(seq_lengths)], dtype=torch.int32
        )
        input_ids = torch.arange(sum(seq_lengths), dtype=torch.long)
        loss_mask = input_ids.remainder(3).ne(0)

        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "get_context_parallel_world_size",
            lambda: cp_size,
        )
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "get_tensor_model_parallel_world_size",
            lambda: 1,
        )
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "is_pipeline_last_stage",
            lambda **_kwargs: True,
        )

        for cp_rank in range(cp_size):
            monkeypatch.setattr(
                packed_context_parallel.mpu,
                "get_context_parallel_rank",
                lambda rank=cp_rank: rank,
            )
            expected_ids = []
            offset = 0
            for seq_len in seq_lengths:
                half_chunk = seq_len // (2 * cp_size)
                expected_ids.extend(
                    range(
                        offset + half_chunk * cp_rank,
                        offset + half_chunk * (cp_rank + 1),
                    )
                )
                expected_ids.extend(
                    range(
                        offset + seq_len - half_chunk * (cp_rank + 1),
                        offset + seq_len - half_chunk * cp_rank,
                    )
                )
                offset += seq_len
            expected_ids = torch.tensor(expected_ids, dtype=torch.long)

            model = MagicMock(return_value=torch.ones(1, expected_ids.numel(), 4))
            output = packed_context_parallel.packed_context_parallel_forward(
                model,
                {
                    "input_ids": input_ids,
                    "cu_seqlens": cu_seqlens,
                    "max_seqlen": max(seq_lengths),
                    "mtp_loss_mask": loss_mask,
                },
                gather_cp_output=False,
                is_vision_model=model_packed,
                use_model_packed_seq=model_packed,
            )

            call = model.call_args.kwargs
            if model_packed:
                torch.testing.assert_close(
                    call["input_ids"][call["attention_mask"]],
                    input_ids,
                    rtol=0,
                    atol=0,
                )
            else:
                torch.testing.assert_close(
                    call["input_ids"].squeeze(0), expected_ids, rtol=0, atol=0
                )
            torch.testing.assert_close(
                call["loss_mask"].squeeze(0),
                expected_ids.remainder(3).ne(0),
                rtol=0,
                atol=0,
            )
            assert "mtp_kwargs" not in call
            assert output.shape == (expected_ids.numel(), 4)

    def test_single_row_model_thd_leaves_mask_for_bridge_cp_partition(
        self, monkeypatch
    ):
        """The bridge partitions a single THD row; AReaL must not split it first."""
        from areal.engine.megatron_utils import packed_context_parallel as packing

        monkeypatch.setattr(packing.mpu, "get_context_parallel_world_size", lambda: 2)
        mask = torch.tensor([False, True, True, False, True, False, True, True])
        ids = torch.arange(8).unsqueeze(0)
        cu_seqlens = torch.tensor([0, 8], dtype=torch.int32)
        prepared = packing._prepare_mtp_loss_mask(
            mask,
            ids,
            torch.ones_like(ids, dtype=torch.bool),
            cu_seqlens=cu_seqlens,
            packed_num_tokens=8,
            uses_padded_form=False,
            uses_model_packed_seq=True,
        )
        torch.testing.assert_close(prepared, mask.unsqueeze(0), rtol=0, atol=0)

    @pytest.mark.parametrize("calculate_per_token_loss", [False, True])
    @pytest.mark.parametrize("all_expired", [False, True])
    def test_mtp_version_filter_uses_input_versions_and_original_denominator(
        self, all_expired, calculate_per_token_loss
    ):
        """MTP target i+2/i+3 uses that target's version; counts stay unfiltered."""
        import inspect

        from megatron.core.transformer.multi_token_prediction import process_mtp_loss

        from areal.engine.megatron_utils import packed_context_parallel as packing

        if "input_ids" not in inspect.signature(process_mtp_loss).parameters:
            pytest.skip("requires Megatron-Core 0.19 input-derived MTP labels")

        class FakeGPT(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pg_collection = SimpleNamespace(cp=None)
                self.hidden_states = torch.ones((18, 1, 1), requires_grad=True)

            def compute_language_model_loss(self, labels, logits):
                return logits.transpose(0, 1)

            def _postprocess(self, *, loss_mask, labels, packed_seq_params):
                return process_mtp_loss(
                    hidden_states=self.hidden_states,
                    labels=labels,
                    loss_mask=loss_mask,
                    output_layer=lambda hidden, **_kwargs: (hidden.squeeze(-1), None),
                    output_weight=None,
                    runtime_gather_output=False,
                    is_training=False,
                    compute_language_model_loss=self.compute_language_model_loss,
                    config=SimpleNamespace(
                        mtp_num_layers=2,
                        mtp_detach_heads=False,
                        mtp_loss_scaling_factor=1.0,
                        calculate_per_token_loss=calculate_per_token_loss,
                    ),
                    cp_group=None,
                    packed_seq_params=packed_seq_params,
                    input_ids=torch.arange(6).unsqueeze(0),
                )

        model = FakeGPT()
        base = torch.ones((1, 6), dtype=torch.bool)
        fresh = (
            torch.zeros((1, 6), dtype=torch.bool)
            if all_expired
            else torch.tensor([[False, True, False, True, True, False]])
        )
        with packing._mtp_version_filtered_loss(model, fresh):
            output = model._postprocess(
                loss_mask=base, labels=None, packed_seq_params=None
            )
        output.sum().backward()

        expected_first = torch.roll(fresh, shifts=-2, dims=-1)
        expected_first[..., -2:] = False
        expected_second = torch.roll(fresh, shifts=-3, dims=-1)
        expected_second[..., -3:] = False
        original_count = 5  # MCore's first input_ids-to-labels roll.
        first_scale = 0.5 / 4  # MCore's unfiltered layer-0 token count.
        second_scale = 0.5 / 3  # MCore's unfiltered layer-1 token count.
        if calculate_per_token_loss:
            first_scale *= original_count
            second_scale *= original_count
        expected_grad = torch.cat(
            [
                torch.ones((6, 1, 1)),
                expected_first.T.unsqueeze(-1).float() * first_scale,
                expected_second.T.unsqueeze(-1).float() * second_scale,
            ],
            dim=0,
        )
        torch.testing.assert_close(
            model.hidden_states.grad, expected_grad, rtol=0, atol=0
        )
        assert "_postprocess" not in model.__dict__
        assert "compute_language_model_loss" not in model.__dict__

    def test_mtp_version_filter_uses_two_rolls_for_first_layer(self, monkeypatch):
        from areal.engine.megatron_utils import packed_context_parallel as packing

        class FakeGPT(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.pg_collection = SimpleNamespace(cp=None)

            def compute_language_model_loss(self, labels, logits):
                return logits

            def _postprocess(self, *, loss_mask, labels, packed_seq_params):
                first = self.compute_language_model_loss(
                    labels, torch.ones_like(loss_mask)
                )
                second = self.compute_language_model_loss(
                    labels, torch.ones_like(loss_mask)
                )
                return first, second, loss_mask.sum()

        rolls = []

        def roll_mask(mask, **_kwargs):
            rolled = torch.roll(mask, shifts=-1, dims=-1)
            rolled[..., -1] = False
            rolls.append(rolled.clone())
            return rolled, rolled.sum()

        monkeypatch.setattr(packing, "roll_tensor", roll_mask)
        model = FakeGPT()
        base = torch.ones((1, 6), dtype=torch.bool)
        fresh = torch.tensor([[False, True, False, True, True, False]])
        with packing._mtp_version_filtered_loss(model, fresh):
            first, second, original_count = model._postprocess(
                loss_mask=base, labels=None, packed_seq_params=None
            )
        assert original_count == 6
        torch.testing.assert_close(first.bool(), rolls[1], rtol=0, atol=0)
        torch.testing.assert_close(second.bool(), rolls[2], rtol=0, atol=0)
        assert len(rolls) == 3
        assert "_postprocess" not in model.__dict__
        assert "compute_language_model_loss" not in model.__dict__

    def test_padded_vlm_mtp_uses_padded_labels_and_mask(self, monkeypatch):
        """MTP supervision must follow the ordinary VLM padded layout."""
        from areal.engine.megatron_utils import packed_context_parallel

        model = MagicMock(return_value=torch.ones(2, 3, 4))
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "is_pipeline_last_stage",
            lambda **_kwargs: True,
        )

        output = packed_context_parallel.packed_context_parallel_forward(
            model,
            {
                "input_ids": torch.tensor([10, 11, 12, 20, 21]),
                "loss_mask": torch.tensor([False, True, True, False, True]),
                "cu_seqlens": torch.tensor([0, 3, 5], dtype=torch.int32),
                "max_seqlen": 3,
                "pixel_values": torch.ones(1, 4),
                "mtp_loss_mask": torch.tensor([False, True, True, False, True]),
            },
            is_vision_model=True,
        )

        call = model.call_args.kwargs
        assert call["input_ids"].tolist() == [[10, 11, 12], [20, 21, 0]]
        assert call["loss_mask"].tolist() == [
            [False, True, True],
            [False, True, False],
        ]
        assert "mtp_kwargs" not in call
        assert call["attention_mask"] is None
        assert call["pixel_values"].shape == (1, 4)
        assert output.shape == (5, 4)

    @pytest.mark.parametrize("supports_mask", [False, True])
    def test_model_thd_passes_padded_inputs_and_packed_metadata(
        self, monkeypatch, supports_mask
    ):
        from areal.engine.megatron_utils import packed_context_parallel

        model = MagicMock(return_value=torch.ones(1, 5, 3))
        if supports_mask:
            model.supports_packed_padding_mask = True
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "is_pipeline_last_stage",
            lambda **_kwargs: True,
        )
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "get_context_parallel_world_size",
            lambda: 1,
        )

        output = packed_context_parallel.packed_context_parallel_forward(
            model,
            {
                "input_ids": torch.tensor([10, 11, 12, 20, 21]),
                "cu_seqlens": torch.tensor([0, 3, 5], dtype=torch.int32),
                "max_seqlen": 3,
            },
            is_vision_model=True,
            use_model_packed_seq=True,
            original_cu_seqlens=torch.tensor([0, 2, 3], dtype=torch.int32),
        )

        call = model.call_args.kwargs
        assert call["input_ids"].tolist() == [[10, 11, 12], [20, 21, 0]]
        assert call["attention_mask"].tolist() == [
            [True, True, True],
            [True, True, False],
        ]
        assert call["position_ids"] is None
        assert call["packed_seq_params"].qkv_format == "thd"
        assert call["packed_seq_params"].cu_seqlens_q.tolist() == [0, 3, 5]
        assert call["packed_seq_params"].valid_tokens.item() == 3
        if supports_mask:
            assert call["padding_mask"].tolist() == [False, False, True, False, True]
        else:
            assert "padding_mask" not in call
        assert output.shape == (5, 3)

    def test_model_thd_cp_delegates_partitioning_to_bridge(self, monkeypatch):
        from areal.engine.megatron_utils import packed_context_parallel

        model = MagicMock(return_value=torch.ones(1, 4, 3))
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "is_pipeline_last_stage",
            lambda **_kwargs: True,
        )
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "get_context_parallel_world_size",
            lambda: 2,
        )

        output = packed_context_parallel.packed_context_parallel_forward(
            model,
            {
                "input_ids": torch.tensor([10, 11, 12, 13, 20, 21, 22, 23]),
                "cu_seqlens": torch.tensor([0, 4, 8], dtype=torch.int32),
                "max_seqlen": 4,
            },
            gather_cp_output=False,
            is_vision_model=True,
            use_model_packed_seq=True,
        )

        call = model.call_args.kwargs
        assert call["input_ids"].tolist() == [
            [10, 11, 12, 13],
            [20, 21, 22, 23],
        ]
        assert call["attention_mask"].all()
        assert call["packed_seq_params"].qkv_format == "thd"
        assert call["packed_seq_params"].cu_seqlens_q.tolist() == [0, 4, 8]
        assert output.shape == (4, 3)

    def test_hidden_state_mode_bypasses_post_process_and_restores_model(self):
        from areal.engine.megatron_utils import packed_context_parallel

        class HiddenModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.post_process = True
                self.seen_post_process = True

            def forward(self, **_kwargs):
                self.seen_post_process = self.post_process
                return torch.ones(2, 1, 3)

        model = HiddenModel()
        output = packed_context_parallel.packed_context_parallel_forward(
            model,
            {"input_ids": torch.ones(2, dtype=torch.long)},
            return_hidden_states=True,
        )

        assert output.shape == (2, 1, 3)
        assert model.seen_post_process is False
        assert model.post_process is True

    @pytest.mark.parametrize("fail", [False, True])
    def test_hidden_state_mode_preserves_visual_forward_and_restores_on_error(
        self, fail
    ):
        from areal.engine.megatron_utils.packed_context_parallel import (
            _hidden_states_output,
        )

        class VisionWrapper(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.visual = torch.nn.Linear(3, 3, bias=False)
                self.language_model = torch.nn.Identity()
                self.language_model.post_process = True

            def forward(self, pixels):
                assert not self.language_model.post_process
                features = self.visual(pixels)
                if fail:
                    raise RuntimeError("visual forward failed")
                return self.language_model(features)

        model = VisionWrapper()
        pixels = torch.ones(2, 3, requires_grad=True)
        try:
            with _hidden_states_output(model, True):
                output = model(pixels)
                output.sum().backward()
        except RuntimeError as exc:
            assert fail and str(exc) == "visual forward failed"
        assert model.language_model.post_process is True
        if not fail:
            assert pixels.grad is not None
            assert model.visual.weight.grad is not None

    def test_padded_lm_head_labels_and_outputs_preserve_sequence_order(self):
        from areal.engine.megatron_engine import (
            _padded_lm_head_labels,
            _repack_padded_lm_head_output,
        )

        input_ids = torch.tensor([10, 11, 12, 20, 21])
        cu_seqlens = torch.tensor([0, 3, 5], dtype=torch.int32)

        labels = _padded_lm_head_labels(input_ids, cu_seqlens, max_seqlen=3)
        assert labels.tolist() == [[11, 21], [12, 0], [10, 20]]

        # Chunked LM Head flattens [S, B] token outputs. Repacking must remove
        # the padded slot and restore sequence-major packed order.
        padded_outputs = torch.tensor([100, 200, 101, 201, 102, 0])
        repacked = _repack_padded_lm_head_output(
            padded_outputs, cu_seqlens, max_seqlen=3
        )
        assert repacked.tolist() == [100, 101, 102, 200, 201]

    def test_repack_padded_lm_head_output_rejects_wrong_token_count(self):
        from areal.engine.megatron_engine import _repack_padded_lm_head_output

        with pytest.raises(ValueError, match="does not match the BSHD token layout"):
            _repack_padded_lm_head_output(
                torch.ones(5),
                torch.tensor([0, 3, 5], dtype=torch.int32),
                max_seqlen=3,
            )

    @pytest.mark.parametrize(
        (
            "enable_chunked_logits",
            "model_dtype",
            "expected",
        ),
        [
            (True, torch.bfloat16, False),
            (True, torch.float16, False),
            (True, torch.float32, None),
            (False, torch.bfloat16, None),
        ],
    )
    def test_float16_wrapper_override_follows_areal_lm_head(
        self,
        enable_chunked_logits,
        model_dtype,
        expected,
    ):
        from areal.engine.megatron_engine import _float16_wrapper_fp32_output

        assert (
            _float16_wrapper_fp32_output(
                enable_chunked_logits,
                model_dtype,
            )
            is expected
        )

    @pytest.mark.parametrize(
        (
            "enable_chunked_logits",
            "enable_fp32_lm_head",
            "cross_entropy_loss_fusion",
            "expected",
        ),
        [
            (True, True, False, {}),
            (False, False, False, {}),
            (False, True, False, {"enable_fp32_lm_head": True}),
            (True, False, True, {"cross_entropy_loss_fusion": True}),
            (True, True, True, {"cross_entropy_loss_fusion": True}),
            (
                False,
                True,
                True,
                {
                    "enable_fp32_lm_head": True,
                    "cross_entropy_loss_fusion": True,
                },
            ),
        ],
    )
    def test_mbridge_precision_args_preserve_native_fallback(
        self,
        enable_chunked_logits,
        enable_fp32_lm_head,
        cross_entropy_loss_fusion,
        expected,
    ):
        from areal.engine.megatron_engine import _mbridge_precision_args

        assert (
            _mbridge_precision_args(
                enable_chunked_logits,
                enable_fp32_lm_head,
                cross_entropy_loss_fusion,
            )
            == expected
        )

    @pytest.mark.parametrize(
        ("enable_chunked_logits", "entropy_requires_grad", "expected"),
        [
            (False, True, False),
            (False, False, False),
            (True, True, False),
            (True, False, True),
        ],
    )
    def test_logits_reuse_respects_entropy_gradient_setting(
        self,
        enable_chunked_logits,
        entropy_requires_grad,
        expected,
    ):
        from areal.engine.megatron_engine import _reuse_chunked_logits_storage

        assert (
            _reuse_chunked_logits_storage(
                enable_chunked_logits,
                entropy_requires_grad,
            )
            is expected
        )

    @pytest.mark.parametrize(
        (
            "global_rank",
            "is_critic",
            "enable_chunked_logits",
            "entropy_requires_grad",
            "warns",
        ),
        [
            (0, False, True, False, True),
            (1, False, True, False, False),
            (0, True, True, False, False),
            (0, False, False, False, False),
            (0, False, True, True, False),
        ],
    )
    def test_areal_lm_head_warns_when_entropy_is_nondifferentiable(
        self,
        global_rank,
        is_critic,
        enable_chunked_logits,
        entropy_requires_grad,
        warns,
    ):
        from areal.engine.megatron_engine import (
            _warn_if_areal_lm_head_entropy_is_nondifferentiable,
        )

        logger = MagicMock()
        _warn_if_areal_lm_head_entropy_is_nondifferentiable(
            logger,
            global_rank=global_rank,
            is_critic=is_critic,
            enable_chunked_logits=enable_chunked_logits,
            entropy_requires_grad=entropy_requires_grad,
        )

        if warns:
            logger.warning.assert_called_once()
            assert "entropy is non-differentiable" in logger.warning.call_args.args[0]
        else:
            logger.warning.assert_not_called()

    @pytest.mark.parametrize(
        (
            "enable_chunked_logits",
            "enable_tree_training",
            "npu_available",
            "error_match",
        ),
        [
            (False, True, True, None),
            (True, False, False, None),
            (True, True, False, "tree training"),
            (True, False, True, "NPU training"),
        ],
    )
    def test_areal_lm_head_rejects_unsupported_training_modes(
        self,
        enable_chunked_logits,
        enable_tree_training,
        npu_available,
        error_match,
    ):
        from areal.engine.megatron_engine import (
            _validate_areal_lm_head_compatibility,
        )

        if error_match is None:
            _validate_areal_lm_head_compatibility(
                enable_chunked_logits,
                enable_tree_training=enable_tree_training,
                npu_available=npu_available,
            )
            return

        with pytest.raises(NotImplementedError, match=error_match):
            _validate_areal_lm_head_compatibility(
                enable_chunked_logits,
                enable_tree_training=enable_tree_training,
                npu_available=npu_available,
            )

    @pytest.mark.parametrize("fp32_output", [False, True])
    def test_forwards_explicit_fp32_output(self, monkeypatch, fp32_output):
        from areal.engine.megatron_utils import packed_context_parallel

        model = MagicMock(return_value=torch.ones(1, 2, 3))
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "is_pipeline_last_stage",
            lambda **_kwargs: True,
        )
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "get_context_parallel_world_size",
            lambda: 1,
        )

        packed_context_parallel.packed_context_parallel_forward(
            model,
            {"input_ids": torch.ones(2, dtype=torch.long)},
            fp32_output=fp32_output,
        )

        assert model.call_args.kwargs["fp32_output"] is fp32_output

    def test_omits_unspecified_fp32_output(self, monkeypatch):
        from areal.engine.megatron_utils import packed_context_parallel

        model = MagicMock(return_value=torch.ones(1, 2, 3))
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "is_pipeline_last_stage",
            lambda **_kwargs: True,
        )
        monkeypatch.setattr(
            packed_context_parallel.mpu,
            "get_context_parallel_world_size",
            lambda: 1,
        )

        packed_context_parallel.packed_context_parallel_forward(
            model,
            {"input_ids": torch.ones(2, dtype=torch.long)},
        )

        assert "fp32_output" not in model.call_args.kwargs


class TestPrepareMbListRebindCallerSafety:
    """Verify _prepare_mb_list rebinds mb_list.data to a filtered copy so the
    caller's input dict survives across repeated forward() calls.

    `split_padded_tensor_dict_into_mb_list` constructs `MicroBatchList(data=input_)`
    where `mb_list.data` is the *same object* as the caller's input dict (not a
    copy). An earlier draft did `_drop_multi_modal_payload(mb_list.data)` in-place,
    which mutated the caller's dict and broke `engine.forward(input_)` when the
    same `input_` was forwarded a second time (e.g. the save/load round-trip
    test). The current implementation rebinds `mb_list.data = {filtered copy}`
    instead — this test pins that contract.
    """

    def test_rebind_does_not_mutate_caller_input(self):
        from areal.engine.megatron_utils.packed_context_parallel import (
            _is_multi_modal_payload_key,
        )
        from areal.utils.data import MicroBatchList, MicroBatchSpec

        input_ = {
            "input_ids": torch.ones(4, dtype=torch.long),
            "multi_modal_input": [{"pixel_values": torch.randn(2, 4)}],
            "pixel_values": torch.randn(2, 4),
            "image_grid_thw": torch.tensor([[1, 1, 2]]),
        }
        snapshot_keys = set(input_.keys())

        mb_list = MicroBatchList(
            data=input_,
            mb_spec=MicroBatchSpec(),
            mbs=[],
            group_lens=[],
        )
        assert mb_list.data is input_, (
            "MicroBatchList.data must alias caller's input dict to mirror "
            "split_padded_tensor_dict_into_mb_list semantics."
        )

        mb_list.data = {
            k: v for k, v in mb_list.data.items() if not _is_multi_modal_payload_key(k)
        }

        assert set(input_.keys()) == snapshot_keys, (
            "Rebind must not mutate the caller's input dict — regression to "
            "in-place `_drop_multi_modal_payload(mb_list.data)` would fail here."
        )
        assert "multi_modal_input" not in mb_list.data
        assert "pixel_values" not in mb_list.data
        assert "image_grid_thw" not in mb_list.data
        assert "input_ids" in mb_list.data
        assert mb_list.data is not input_


class TestVisionModelDetection:
    """Test is_valid_vision_model detection."""

    def test_qwen2_5_vl_detected(self):
        from areal.engine.core.model import is_valid_vision_model

        assert is_valid_vision_model("qwen2_5_vl") is True

    def test_qwen2_vl_detected(self):
        from areal.engine.core.model import is_valid_vision_model

        assert is_valid_vision_model("qwen2_vl") is True

    def test_qwen3_vl_detected(self):
        from areal.engine.core.model import is_valid_vision_model

        assert is_valid_vision_model("qwen3_vl") is True

    def test_qwen3_vl_moe_detected(self):
        from areal.engine.core.model import (
            is_qwen3_vl_model,
            is_qwen3_vl_moe_model,
            is_valid_vision_model,
        )

        assert is_valid_vision_model("qwen3_vl_moe") is True
        assert is_qwen3_vl_moe_model("qwen3_vl_moe") is True
        # Family-level helper covers both dense and MoE.
        assert is_qwen3_vl_model("qwen3_vl_moe") is True
        assert is_qwen3_vl_model("qwen3_vl") is True
        assert is_qwen3_vl_moe_model("qwen3_vl") is False

    def test_qwen3_not_detected(self):
        from areal.engine.core.model import is_valid_vision_model

        assert is_valid_vision_model("qwen3") is False

    def test_text_model_not_detected(self):
        from areal.engine.core.model import is_valid_vision_model

        assert is_valid_vision_model("llama") is False


class TestConvertQwen25VLToHF:
    """Test mcore→HF weight name conversion for Qwen2.5-VL."""

    @pytest.fixture()
    def tf_config(self):
        """Mock TransformerConfig with Qwen2.5-VL-3B values."""
        cfg = MagicMock()
        cfg.hidden_size = 2048
        cfg.num_attention_heads = 16
        cfg.num_query_groups = 2
        cfg.kv_channels = 128
        return cfg

    @pytest.fixture()
    def hf_config(self):
        """Mock HF config with vision_config for Qwen2.5-VL-3B."""
        cfg = MagicMock()
        cfg.vision_config.num_heads = 16
        cfg.vision_config.hidden_size = 1280
        return cfg

    # --- Registry dispatch ---

    def test_registry_dispatches_qwen2_5_vl_before_qwen2(self, tf_config, hf_config):
        """convert_to_hf with model_name='qwen2_5_vl' must use the VLM converter."""
        from areal.engine.megatron_utils.megatron import convert_to_hf

        param = torch.randn(2048)
        result = convert_to_hf(
            tf_config,
            "qwen2_5_vl",
            "module.module.vision_model.decoder.final_layernorm.weight",
            param,
            hf_config=hf_config,
        )
        assert result[0][0] == "visual.merger.ln_q.weight"

    # --- Language model delegation ---

    def test_language_model_embedding_delegates(self, tf_config):
        """language_model.embedding should strip prefix and delegate to qwen2."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(151936, 2048)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.language_model.embedding.word_embeddings.weight",
            param,
        )
        assert len(result) == 1
        assert result[0][0] == "model.embed_tokens.weight"

    def test_language_model_output_layer_delegates(self, tf_config):
        """language_model.output_layer should map to lm_head."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(151936, 2048)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.language_model.output_layer.weight",
            param,
        )
        assert result[0][0] == "lm_head.weight"

    def test_language_model_decoder_layer_qkv_delegates(self, tf_config):
        """language_model decoder QKV should split into q/k/v projections."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        # Qwen2.5-VL-3B: num_query_groups=2, value_num_per_group=8, kv_channels=128
        # QKV weight shape: (num_query_groups * (value_num_per_group + 2) * kv_channels, hidden)
        qkv_dim = tf_config.num_query_groups * (8 + 1 + 1) * tf_config.kv_channels
        param = torch.randn(qkv_dim, tf_config.hidden_size)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.5.self_attention.linear_qkv.weight",
            param,
        )
        names = [n for n, _ in result]
        assert "model.layers.5.self_attn.q_proj.weight" in names
        assert "model.layers.5.self_attn.k_proj.weight" in names
        assert "model.layers.5.self_attn.v_proj.weight" in names

    def test_language_model_mlp_fc1_splits_gate_up(self, tf_config):
        """language_model MLP fc1 should split into gate_proj and up_proj."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(22016, 2048)  # gate + up stacked
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.mlp.linear_fc1.weight",
            param,
        )
        names = [n for n, _ in result]
        assert "model.layers.0.mlp.gate_proj.weight" in names
        assert "model.layers.0.mlp.up_proj.weight" in names

    # --- Vision model direct mappings ---

    def test_vision_patch_embed(self, tf_config):
        """vision_model.patch_embed maps to visual.patch_embed."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(1280, 3, 2, 14, 14)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.patch_embed.proj.weight",
            param,
        )
        assert result == [("visual.patch_embed.proj.weight", param)]

    def test_vision_merger_ln(self, tf_config):
        """vision final layernorm maps to visual.merger.ln_q."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(1280)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.final_layernorm.weight",
            param,
        )
        assert result[0][0] == "visual.merger.ln_q.weight"

    def test_vision_merger_mlp(self, tf_config):
        """vision projection MLP maps to visual.merger.mlp."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(5120, 5120)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.projection.encoder.linear_fc1.weight",
            param,
        )
        assert result[0][0] == "visual.merger.mlp.0.weight"

    # --- Vision model per-layer params ---

    def test_vision_layer_attn_qkv(self, tf_config, hf_config):
        """Vision attention QKV maps to visual.blocks.<idx>.attn.qkv with reordering."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(3840, 1280)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.7.self_attention.linear_qkv.weight",
            param,
            hf_config=hf_config,
        )
        assert result[0][0] == "visual.blocks.7.attn.qkv.weight"
        assert result[0][1].shape == param.shape  # same shape, different ordering

    def test_vision_layer_attn_proj(self, tf_config):
        """Vision attention proj maps to visual.blocks.<idx>.attn.proj."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(1280, 1280)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.3.self_attention.linear_proj.weight",
            param,
        )
        assert result[0][0] == "visual.blocks.3.attn.proj.weight"

    def test_vision_layer_norm1(self, tf_config):
        """Vision input layernorm maps to visual.blocks.<idx>.norm1."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(1280)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.0.self_attention.linear_qkv.layer_norm_weight",
            param,
        )
        assert result[0][0] == "visual.blocks.0.norm1.weight"

    def test_vision_layer_mlp_fc1_splits_gate_up(self, tf_config):
        """Vision MLP fc1 splits into gate_proj and up_proj."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(6840, 1280)  # gate + up stacked
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.2.mlp.linear_fc1.weight",
            param,
        )
        names = [n for n, _ in result]
        assert "visual.blocks.2.mlp.gate_proj.weight" in names
        assert "visual.blocks.2.mlp.up_proj.weight" in names

    def test_vision_layer_mlp_fc2(self, tf_config):
        """Vision MLP fc2 maps to visual.blocks.<idx>.mlp.down_proj."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(1280, 3420)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.10.mlp.linear_fc2.weight",
            param,
        )
        assert result[0][0] == "visual.blocks.10.mlp.down_proj.weight"

    def test_vision_layer_norm2(self, tf_config):
        """Vision post-attention layernorm maps to visual.blocks.<idx>.norm2."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        param = torch.randn(1280)
        result = convert_qwen2_5_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.1.mlp.linear_fc1.layer_norm_weight",
            param,
        )
        assert result[0][0] == "visual.blocks.1.norm2.weight"

    # --- Error handling ---

    def test_unknown_param_raises_value_error(self, tf_config):
        """Unknown parameter name should raise ValueError."""
        from areal.engine.megatron_utils.megatron import convert_qwen2_5_vl_to_hf

        with pytest.raises(ValueError, match="Unknown parameter name"):
            convert_qwen2_5_vl_to_hf(
                tf_config,
                "module.module.some_unknown.weight",
                torch.randn(10),
            )


class TestConvertQwen3VLToHF:
    """Test mcore→HF weight name conversion for Qwen3-VL (dense)."""

    @pytest.fixture()
    def tf_config(self):
        """Mock TransformerConfig matching Qwen/Qwen3-VL-2B-Instruct text_config:
        hidden=2048, attn_heads=16, kv_heads=8, head_dim=128.
        """
        cfg = MagicMock()
        cfg.hidden_size = 2048
        cfg.num_attention_heads = 16
        cfg.num_query_groups = 8
        cfg.kv_channels = 128
        return cfg

    @pytest.fixture()
    def hf_config(self):
        """Mock HF config matching Qwen/Qwen3-VL-2B-Instruct vision_config:
        hidden=1024, num_heads=16 (head_dim=64).
        """
        cfg = MagicMock()
        cfg.vision_config.num_heads = 16
        cfg.vision_config.hidden_size = 1024
        return cfg

    # --- Registry dispatch ---

    def test_registry_dispatches_qwen3_vl_before_qwen3(self, tf_config, hf_config):
        """convert_to_hf with model_name='qwen3_vl' must use the VLM converter,
        not fall through to qwen3 (substring match order)."""
        from areal.engine.megatron_utils.megatron import convert_to_hf

        param = torch.randn(1024)
        result = convert_to_hf(
            tf_config,
            "qwen3_vl",
            "module.module.vision_model.merger.patch_norm.weight",
            param,
            hf_config=hf_config,
        )
        assert result[0][0] == "model.visual.merger.norm.weight"

    # --- Language model (Qwen3-VL has model.language_model.* prefix) ---

    def test_language_model_embedding_uses_language_model_prefix(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(151936, 2048)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.embedding.word_embeddings.weight",
            param,
        )
        assert result == [("model.language_model.embed_tokens.weight", param)]

    def test_language_model_final_norm(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(2048)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.final_layernorm.weight",
            param,
        )
        assert result == [("model.language_model.norm.weight", param)]

    def test_language_model_output_layer(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(151936, 2048)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.output_layer.weight",
            param,
        )
        assert result == [("lm_head.weight", param)]

    def test_language_model_qkv_split(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        # value_num_per_group = 16/8 = 2, head_dim = 128
        # qkv_dim = num_query_groups * (value_num_per_group + 2) * head_dim
        qkv_dim = tf_config.num_query_groups * (2 + 1 + 1) * tf_config.kv_channels
        param = torch.randn(qkv_dim, tf_config.hidden_size)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.5.self_attention.linear_qkv.weight",
            param,
        )
        names = [n for n, _ in result]
        assert "model.language_model.layers.5.self_attn.q_proj.weight" in names
        assert "model.language_model.layers.5.self_attn.k_proj.weight" in names
        assert "model.language_model.layers.5.self_attn.v_proj.weight" in names

    def test_language_model_qkv_bias_split(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        qkv_dim = tf_config.num_query_groups * (2 + 1 + 1) * tf_config.kv_channels
        param = torch.randn(qkv_dim)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.self_attention.linear_qkv.bias",
            param,
        )
        names = [n for n, _ in result]
        assert "model.language_model.layers.0.self_attn.q_proj.bias" in names
        assert "model.language_model.layers.0.self_attn.k_proj.bias" in names
        assert "model.language_model.layers.0.self_attn.v_proj.bias" in names

    def test_language_model_q_norm(self, tf_config):
        """Qwen3-specific q_layernorm → self_attn.q_norm."""
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(128)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.3.self_attention.q_layernorm.weight",
            param,
        )
        assert result == [
            ("model.language_model.layers.3.self_attn.q_norm.weight", param)
        ]

    def test_language_model_k_norm(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(128)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.3.self_attention.k_layernorm.weight",
            param,
        )
        assert result == [
            ("model.language_model.layers.3.self_attn.k_norm.weight", param)
        ]

    def test_language_model_o_proj(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(2048, 2048)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.self_attention.linear_proj.weight",
            param,
        )
        assert result == [
            ("model.language_model.layers.0.self_attn.o_proj.weight", param)
        ]

    def test_language_model_input_layernorm(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(2048)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.self_attention.linear_qkv.layer_norm_weight",
            param,
        )
        assert result == [
            ("model.language_model.layers.0.input_layernorm.weight", param)
        ]

    def test_language_model_post_attention_layernorm(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(2048)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.mlp.linear_fc1.layer_norm_weight",
            param,
        )
        assert result == [
            ("model.language_model.layers.0.post_attention_layernorm.weight", param)
        ]

    def test_language_model_mlp_fc1_splits_gate_up(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(12288, 2048)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.mlp.linear_fc1.weight",
            param,
        )
        names = [n for n, _ in result]
        assert "model.language_model.layers.0.mlp.gate_proj.weight" in names
        assert "model.language_model.layers.0.mlp.up_proj.weight" in names

    def test_language_model_mlp_fc2(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(2048, 6144)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.mlp.linear_fc2.weight",
            param,
        )
        assert result == [("model.language_model.layers.0.mlp.down_proj.weight", param)]

    # --- Vision model: direct mappings (model.visual.* prefix) ---

    def test_vision_patch_embed_weight(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(1024, 3, 2, 16, 16)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.vision_model.patch_embed.proj.weight",
            param,
        )
        assert result == [("model.visual.patch_embed.proj.weight", param)]

    def test_vision_patch_embed_bias(self, tf_config):
        """Qwen3-VL adds patch_embed bias (Qwen2.5-VL was bias=False)."""
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(1024)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.vision_model.patch_embed.proj.bias",
            param,
        )
        assert result == [("model.visual.patch_embed.proj.bias", param)]

    def test_vision_pos_embed(self, tf_config):
        """Qwen3-VL has pos_embed (new vs Qwen2.5-VL)."""
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(2304, 1024)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.vision_model.pos_embed.weight",
            param,
        )
        assert result == [("model.visual.pos_embed.weight", param)]

    def test_vision_merger_patch_norm(self, tf_config):
        """merger.patch_norm.{weight,bias} → merger.norm.{weight,bias}."""
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for kind in ("weight", "bias"):
            param = torch.randn(1024)
            result = convert_qwen3_vl_to_hf(
                tf_config,
                f"module.module.vision_model.merger.patch_norm.{kind}",
                param,
            )
            assert result == [(f"model.visual.merger.norm.{kind}", param)]

    def test_vision_merger_linear_fc1_fc2(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for fc in ("linear_fc1", "linear_fc2"):
            for kind in ("weight", "bias"):
                param = (
                    torch.randn(4096, 4096) if kind == "weight" else torch.randn(4096)
                )
                result = convert_qwen3_vl_to_hf(
                    tf_config,
                    f"module.module.vision_model.merger.{fc}.{kind}",
                    param,
                )
                assert result == [(f"model.visual.merger.{fc}.{kind}", param)]

    # --- Vision model: per-layer params ---

    def test_vision_block_qkv_weight_reordered(self, tf_config, hf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        # 3 * hidden_vision = 3 * 1024 = 3072
        param = torch.randn(3072, 1024)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.7.self_attention.linear_qkv.weight",
            param,
            hf_config=hf_config,
        )
        assert result[0][0] == "model.visual.blocks.7.attn.qkv.weight"
        assert result[0][1].shape == param.shape

    def test_vision_block_qkv_bias_reordered(self, tf_config, hf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(3072)
        result = convert_qwen3_vl_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.0.self_attention.linear_qkv.bias",
            param,
            hf_config=hf_config,
        )
        assert result[0][0] == "model.visual.blocks.0.attn.qkv.bias"
        assert result[0][1].shape == param.shape

    def test_vision_block_qkv_requires_hf_config(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        param = torch.randn(3072, 1024)
        with pytest.raises(ValueError, match="vision_config.num_heads"):
            convert_qwen3_vl_to_hf(
                tf_config,
                "module.module.vision_model.decoder.layers.0.self_attention.linear_qkv.weight",
                param,
            )

    def test_vision_block_attn_proj(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for kind, shape in (("weight", (1024, 1024)), ("bias", (1024,))):
            param = torch.randn(*shape)
            result = convert_qwen3_vl_to_hf(
                tf_config,
                f"module.module.vision_model.decoder.layers.3.self_attention.linear_proj.{kind}",
                param,
            )
            assert result == [(f"model.visual.blocks.3.attn.proj.{kind}", param)]

    def test_vision_block_norm1_weight_and_bias(self, tf_config):
        """Qwen3-VL adds norm1.bias (Qwen2.5-VL was weight-only)."""
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for kind in ("weight", "bias"):
            param = torch.randn(1024)
            result = convert_qwen3_vl_to_hf(
                tf_config,
                f"module.module.vision_model.decoder.layers.0.self_attention.linear_qkv.layer_norm_{kind}",
                param,
            )
            assert result == [(f"model.visual.blocks.0.norm1.{kind}", param)]

    def test_vision_block_norm2_weight_and_bias(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for kind in ("weight", "bias"):
            param = torch.randn(1024)
            result = convert_qwen3_vl_to_hf(
                tf_config,
                f"module.module.vision_model.decoder.layers.1.mlp.linear_fc1.layer_norm_{kind}",
                param,
            )
            assert result == [(f"model.visual.blocks.1.norm2.{kind}", param)]

    def test_vision_block_mlp_is_NOT_gated(self, tf_config):
        """Regression guard: Qwen3-VL vision MLP is NOT gated.

        linear_fc1 must map 1:1 (no chunk into gate_proj/up_proj).
        """
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for kind, shape in (("weight", (4096, 1024)), ("bias", (4096,))):
            param = torch.randn(*shape)
            result = convert_qwen3_vl_to_hf(
                tf_config,
                f"module.module.vision_model.decoder.layers.2.mlp.linear_fc1.{kind}",
                param,
            )
            assert result == [(f"model.visual.blocks.2.mlp.linear_fc1.{kind}", param)]

    def test_vision_block_mlp_fc2(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for kind, shape in (("weight", (1024, 4096)), ("bias", (1024,))):
            param = torch.randn(*shape)
            result = convert_qwen3_vl_to_hf(
                tf_config,
                f"module.module.vision_model.decoder.layers.10.mlp.linear_fc2.{kind}",
                param,
            )
            assert result == [(f"model.visual.blocks.10.mlp.linear_fc2.{kind}", param)]

    # --- Deepstack mergers (new in Qwen3-VL) ---

    @pytest.mark.parametrize("idx", [0, 1, 2])
    def test_deepstack_merger_norm(self, tf_config, idx):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for kind in ("weight", "bias"):
            param = torch.randn(1024)
            result = convert_qwen3_vl_to_hf(
                tf_config,
                f"module.module.vision_model.decoder.deepstack_merger_list.{idx}.patch_norm.{kind}",
                param,
            )
            assert result == [
                (f"model.visual.deepstack_merger_list.{idx}.norm.{kind}", param)
            ]

    @pytest.mark.parametrize("idx", [0, 1, 2])
    def test_deepstack_merger_linear_fc(self, tf_config, idx):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        for fc in ("linear_fc1", "linear_fc2"):
            for kind, shape in (("weight", (4096, 4096)), ("bias", (4096,))):
                param = torch.randn(*shape)
                result = convert_qwen3_vl_to_hf(
                    tf_config,
                    f"module.module.vision_model.decoder.deepstack_merger_list.{idx}.{fc}.{kind}",
                    param,
                )
                assert result == [
                    (f"model.visual.deepstack_merger_list.{idx}.{fc}.{kind}", param)
                ]

    # --- Error handling ---

    def test_unknown_lang_param_raises(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        with pytest.raises(ValueError, match="Unknown Qwen3-VL language-model"):
            convert_qwen3_vl_to_hf(
                tf_config,
                "module.module.language_model.decoder.layers.0.unknown.weight",
                torch.randn(10),
            )

    def test_unknown_param_raises(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_to_hf

        with pytest.raises(ValueError, match="Unknown Qwen3-VL parameter"):
            convert_qwen3_vl_to_hf(
                tf_config,
                "module.module.some_unknown.weight",
                torch.randn(10),
            )


class TestConvertQwen3VLMoEToHF:
    """Test mcore→HF weight name conversion for Qwen3-VL-MoE.

    Qwen3-VL-MoE shares vision tower + language attention with dense
    Qwen3-VL; this class focuses on MoE-specific tensors (experts, router,
    pre_mlp_layernorm) plus registry-ordering and a few cross-cutting
    regression guards.
    """

    @pytest.fixture()
    def tf_config(self):
        """Mock TransformerConfig matching Qwen/Qwen3-VL-30B-A3B-Instruct text_config:
        hidden=2048, attn_heads=32, kv_heads=4, head_dim=128.
        """
        cfg = MagicMock()
        cfg.hidden_size = 2048
        cfg.num_attention_heads = 32
        cfg.num_query_groups = 4
        cfg.kv_channels = 128
        return cfg

    @pytest.fixture()
    def hf_config(self):
        """Mock HF config matching Qwen/Qwen3-VL-30B-A3B-Instruct vision_config."""
        cfg = MagicMock()
        cfg.vision_config.num_heads = 16
        cfg.vision_config.hidden_size = 1152
        return cfg

    # --- Registry dispatch (must hit MoE converter before dense) ---

    def test_registry_dispatches_qwen3_vl_moe_before_qwen3_vl(
        self, tf_config, hf_config
    ):
        """``qwen3_vl_moe`` model_name must dispatch to the MoE converter, not
        fall through to ``qwen3_vl`` / ``qwen3_moe`` / ``qwen3`` (substring match
        order). MoE-specific names like ``mlp.experts.linear_fc1.weight0`` would
        otherwise raise ``Unknown Qwen3-VL language-model parameter``.
        """
        from areal.engine.megatron_utils.megatron import convert_to_hf

        param = torch.randn(1536, 2048)  # 2 * expert_dim x hidden
        result = convert_to_hf(
            tf_config,
            "qwen3_vl_moe",
            "module.module.language_model.decoder.layers.0.mlp.experts.linear_fc1.weight5",
            param,
            hf_config=hf_config,
        )
        names = [n for n, _ in result]
        assert "model.language_model.layers.0.mlp.experts.5.gate_proj.weight" in names
        assert "model.language_model.layers.0.mlp.experts.5.up_proj.weight" in names

    def test_registry_dense_still_routes_to_dense(self, tf_config, hf_config):
        """Sanity: ``qwen3_vl`` model_name still dispatches to dense converter
        even after MoE entry is inserted. Dense MLP fc1 must chunk gate/up.
        """
        from areal.engine.megatron_utils.megatron import convert_to_hf

        param = torch.randn(12288, 2048)
        result = convert_to_hf(
            tf_config,
            "qwen3_vl",
            "module.module.language_model.decoder.layers.0.mlp.linear_fc1.weight",
            param,
            hf_config=hf_config,
        )
        names = [n for n, _ in result]
        assert "model.language_model.layers.0.mlp.gate_proj.weight" in names
        assert "model.language_model.layers.0.mlp.up_proj.weight" in names

    # --- Shared global / attention paths (regression guards on factoring) ---

    def test_lm_global_embedding_shared_with_dense(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        param = torch.randn(151936, 2048)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.embedding.word_embeddings.weight",
            param,
        )
        assert result == [("model.language_model.embed_tokens.weight", param)]

    def test_lm_attention_qkv_split_shared_with_dense(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        # value_num_per_group = 32/4 = 8, head_dim = 128
        qkv_dim = tf_config.num_query_groups * (8 + 1 + 1) * tf_config.kv_channels
        param = torch.randn(qkv_dim, tf_config.hidden_size)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.4.self_attention.linear_qkv.weight",
            param,
        )
        names = [n for n, _ in result]
        assert "model.language_model.layers.4.self_attn.q_proj.weight" in names
        assert "model.language_model.layers.4.self_attn.k_proj.weight" in names
        assert "model.language_model.layers.4.self_attn.v_proj.weight" in names

    def test_lm_attention_q_norm_shared_with_dense(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        param = torch.randn(128)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.7.self_attention.q_layernorm.weight",
            param,
        )
        assert result == [
            ("model.language_model.layers.7.self_attn.q_norm.weight", param)
        ]

    # --- MoE-specific: experts, router, pre_mlp_layernorm ---

    def test_expert_fc1_chunks_gate_up_per_expert(self, tf_config):
        """Per-expert ``linear_fc1.weight{idx}`` chunks into gate_proj and
        up_proj at the per-expert HF path.
        """
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        param = torch.randn(1536, 2048)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.3.mlp.experts.linear_fc1.weight12",
            param,
        )
        assert len(result) == 2
        names = [n for n, _ in result]
        assert "model.language_model.layers.3.mlp.experts.12.gate_proj.weight" in names
        assert "model.language_model.layers.3.mlp.experts.12.up_proj.weight" in names

    def test_expert_fc2_passthrough_per_expert(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        param = torch.randn(2048, 768)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.3.mlp.experts.linear_fc2.weight12",
            param,
        )
        assert result == [
            ("model.language_model.layers.3.mlp.experts.12.down_proj.weight", param)
        ]

    def test_router_renamed_to_mlp_gate(self, tf_config):
        """``mlp.router.weight`` → HF ``mlp.gate.weight`` (NOT ``mlp.router.weight``)."""
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        param = torch.randn(128, 2048)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.mlp.router.weight",
            param,
        )
        assert result == [("model.language_model.layers.0.mlp.gate.weight", param)]

    def test_pre_mlp_layernorm_renamed_to_post_attention(self, tf_config):
        """``pre_mlp_layernorm.weight`` → HF ``post_attention_layernorm.weight``."""
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        param = torch.randn(2048)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.5.pre_mlp_layernorm.weight",
            param,
        )
        assert result == [
            ("model.language_model.layers.5.post_attention_layernorm.weight", param)
        ]

    def test_dense_mlp_fallback_for_mixed_sparse_step(self, tf_config):
        """Layers left non-sparse by ``decoder_sparse_step > 1`` keep the dense
        MLP path. Qwen3-VL-30B-A3B-Instruct uses ``decoder_sparse_step=1`` so
        these branches are dead for that checkpoint, but they must exist for
        future variants with mixed dense/sparse layouts.
        """
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        # linear_fc1: chunk gate/up
        param = torch.randn(12288, 2048)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.mlp.linear_fc1.weight",
            param,
        )
        names = [n for n, _ in result]
        assert "model.language_model.layers.0.mlp.gate_proj.weight" in names
        assert "model.language_model.layers.0.mlp.up_proj.weight" in names

        # linear_fc1.layer_norm_weight: post_attention_layernorm
        ln_param = torch.randn(2048)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.mlp.linear_fc1.layer_norm_weight",
            ln_param,
        )
        assert result == [
            ("model.language_model.layers.0.post_attention_layernorm.weight", ln_param)
        ]

        # linear_fc2: down_proj passthrough
        fc2_param = torch.randn(2048, 6144)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.language_model.decoder.layers.0.mlp.linear_fc2.weight",
            fc2_param,
        )
        assert result == [
            ("model.language_model.layers.0.mlp.down_proj.weight", fc2_param)
        ]

    # --- Vision tower (delegates to shared helper) ---

    def test_vision_block_qkv_reordered_via_shared_helper(self, tf_config, hf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        # 3 * hidden_vision = 3 * 1152 = 3456
        param = torch.randn(3456, 1152)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.vision_model.decoder.layers.7.self_attention.linear_qkv.weight",
            param,
            hf_config=hf_config,
        )
        assert result[0][0] == "model.visual.blocks.7.attn.qkv.weight"
        assert result[0][1].shape == param.shape

    def test_deepstack_merger_via_shared_helper(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        param = torch.randn(1152)
        result = convert_qwen3_vl_moe_to_hf(
            tf_config,
            "module.module.vision_model.decoder.deepstack_merger_list.1.patch_norm.weight",
            param,
        )
        assert result == [("model.visual.deepstack_merger_list.1.norm.weight", param)]

    # --- Error handling ---

    def test_unknown_lang_param_raises(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        with pytest.raises(ValueError, match="Unknown Qwen3-VL-MoE language-model"):
            convert_qwen3_vl_moe_to_hf(
                tf_config,
                "module.module.language_model.decoder.layers.0.unknown.weight",
                torch.randn(10),
            )

    def test_unknown_expert_kind_raises(self, tf_config):
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        with pytest.raises(ValueError, match="Unknown Qwen3-VL-MoE expert"):
            convert_qwen3_vl_moe_to_hf(
                tf_config,
                "module.module.language_model.decoder.layers.0.mlp.experts.linear_fc99.weight0",
                torch.randn(10),
            )

    def test_unknown_top_level_param_raises(self, tf_config):
        """Non-LM, non-vision names should raise via the shared vision helper."""
        from areal.engine.megatron_utils.megatron import convert_qwen3_vl_moe_to_hf

        with pytest.raises(ValueError, match="Unknown Qwen3-VL parameter"):
            convert_qwen3_vl_moe_to_hf(
                tf_config,
                "module.module.some_unknown.weight",
                torch.randn(10),
            )


class TestRemovePaddingVLM:
    """Test remove_padding handles VLM language_model prefixed params."""

    def test_vlm_embedding_padding_removed(self):
        """VLM language_model embedding should be trimmed to vocab_size."""
        from areal.engine.megatron_utils.megatron import remove_padding

        vocab_size = 151936
        padded = torch.randn(vocab_size + 64, 2048)  # padded for TP alignment
        result = remove_padding(
            "module.module.language_model.embedding.word_embeddings.weight",
            padded,
            vocab_size,
        )
        assert result.shape[0] == vocab_size

    def test_vlm_output_layer_padding_removed(self):
        """VLM language_model output_layer should be trimmed to vocab_size."""
        from areal.engine.megatron_utils.megatron import remove_padding

        vocab_size = 151936
        padded = torch.randn(vocab_size + 64, 2048)
        result = remove_padding(
            "module.module.language_model.output_layer.weight",
            padded,
            vocab_size,
        )
        assert result.shape[0] == vocab_size

    def test_non_embedding_param_unchanged(self):
        """Non-embedding params should pass through unchanged."""
        from areal.engine.megatron_utils.megatron import remove_padding

        param = torch.randn(1280)
        result = remove_padding(
            "module.module.vision_model.decoder.final_layernorm.weight",
            param,
            151936,
        )
        assert result is param


def _blockwise_engine(
    monkeypatch, tp, cp, limit, mode="MODEL_THD", fixed=False, granularity=1
):
    from areal.engine import megatron_engine as module
    from areal.engine.core.model import SequencePackingMode
    from areal.utils.data import MicroBatchSpec, split_padded_tensor_dict_into_mb_list

    engine = module.MegatronEngine.__new__(module.MegatronEngine)
    engine.parallel_strategy = SimpleNamespace(
        pipeline_parallel_size=1, context_parallel_size=cp, tensor_parallel_size=tp
    )
    engine.config = SimpleNamespace(
        mb_spec=MicroBatchSpec(max_tokens_per_mb=limit, granularity=granularity),
        pad_to_maximum=fixed,
    )
    engine.fp8_config = SimpleNamespace(recipe="blockwise")
    engine.enable_fp8 = True
    engine.bridge_cls = "mbridge"
    engine.enable_tree_training = False
    engine.is_vision_model = False
    engine.sequence_packing_mode = SequencePackingMode[mode]
    engine.logger = MagicMock()
    monkeypatch.setattr(module.mpu, "get_data_parallel_group", lambda: None)
    monkeypatch.setattr(
        module,
        "split_padded_tensor_dict_into_mb_list",
        lambda *a, **kw: split_padded_tensor_dict_into_mb_list(
            *a, **kw, sync_mbs=False
        ),
    )
    return engine


@pytest.mark.parametrize(
    ("tp", "cp"),
    [(t, c) for t in (1, 2, 4, 8) for c in (1, 2, 4, 8) if t * c <= 8] + [(1, 16)],
)
@pytest.mark.parametrize("limit", [2560, 4096, 2559])
def test_blockwise_model_thd_local_rows_and_mask(monkeypatch, tp, cp, limit):
    engine = _blockwise_engine(monkeypatch, tp, cp, limit)
    lengths = torch.tensor([519, 521, 1501])
    mask = torch.arange(1501)[None, :] < lengths[:, None]
    ids = torch.arange(mask.numel()).reshape_as(mask) + 1
    batch = engine._prepare_mb_list(
        dict(input_ids=ids, attention_mask=mask, loss_mask=mask.clone())
    )
    tokens = []
    seq_align = tp * cp * (2 if cp > 1 else 1)
    for mb, old in zip(batch.padded_mbs, batch.old_cu_seqlens_list, strict=True):
        cu = mb["cu_seqlens"]
        assert cu.numel() == old.numel()
        assert (cu.diff() % seq_align == 0).all()
        assert (cu.diff() >= old.diff()).all()
        total = int(cu[-1])
        assert total <= limit and total % (16 * tp * cp) == 0
        if tp > 1 and limit == 4096:
            assert total % (128 * tp * cp) == 0
        tokens.extend(mb["input_ids"][mb["loss_mask"].bool()].tolist())
    assert sorted(tokens) == ids[mask].tolist()


@pytest.mark.parametrize(
    ("mode", "fixed"),
    [("WRAPPER_THD", False), ("WRAPPER_THD", True), ("MODEL_THD", True)],
)
def test_blockwise_pair_fits_after_alignment(monkeypatch, mode, fixed):
    engine = _blockwise_engine(monkeypatch, 4, 8, 4096, mode, fixed, granularity=2)
    mask = torch.arange(2060)[None, :] < torch.tensor([[2060], [1950]])
    batch = engine._prepare_mb_list(dict(input_ids=mask.long(), attention_mask=mask))
    assert len(batch.mbs) == 1
    assert sorted(batch.padded_mbs[0]["cu_seqlens"].diff().tolist()) == [1984, 2112]


@pytest.mark.parametrize(
    ("mode", "limit", "expected"),
    [
        ("PADDED", 4096, 512),
        ("WRAPPER_THD", None, 4096),
        ("MODEL_THD", None, 4096),
        ("WRAPPER_THD", 4096, 4096),
    ],
)
def test_blockwise_layout_alignment(monkeypatch, mode, limit, expected):
    engine = _blockwise_engine(monkeypatch, 4, 8, limit, mode)
    mask = torch.ones(1, 65, dtype=torch.bool)
    batch = engine._prepare_mb_list(dict(input_ids=mask.long(), attention_mask=mask))
    assert batch.padded_mbs[0]["input_ids"].numel() == expected


@pytest.mark.parametrize("limit", [0, 256])
def test_blockwise_too_small(monkeypatch, limit):
    engine = _blockwise_engine(monkeypatch, 4, 8, limit)
    mask = torch.ones(1, 65, dtype=torch.bool)
    with pytest.raises(ValueError, match="alignment"):
        engine._prepare_mb_list(dict(input_ids=mask.long(), attention_mask=mask))


@pytest.mark.parametrize(("mode", "width"), [("MODEL_THD", 512), ("PADDED", 256)])
def test_fixed_padding_respects_rectangular_budget(monkeypatch, mode, width):
    from areal.engine.megatron_utils.packed_context_parallel import (
        _reconstruct_padded_2d,
    )
    from areal.utils.data import unpad_logits

    engine = _blockwise_engine(monkeypatch, 4, 4, 16384, mode, fixed=True)
    ids = torch.arange(33 * 64).view(33, 64)
    mask = torch.ones_like(ids, dtype=torch.bool)
    batches = engine._prepare_mb_list(
        dict(input_ids=ids, attention_mask=mask, loss_mask=mask.clone())
    )
    assert len(batches.mbs) == 1
    item = next(iter(batches))
    mb = item.padded_mb
    cu = mb["cu_seqlens"]
    dense, valid, _, _ = _reconstruct_padded_2d(mb["input_ids"], cu, mb["max_seqlen"])
    assert dense.shape == (33, width)
    assert item.padding_length == 0
    assert int(cu[-1]) == (16384 if mode == "MODEL_THD" else 33 * 256)
    assert mb["loss_mask"].sum() == ids.numel()
    restored = unpad_logits(dense[valid], item.padding_length, cu, item.old_cu_seqlens)
    torch.testing.assert_close(restored, item.orig_mb["input_ids"])


@pytest.mark.parametrize(
    ("recipe", "tile"),
    [("mxfp8", 32), ("delayed", 16), ("tensorwise", 16), ("blockwise", 16)],
)
@pytest.mark.parametrize("mode", ["MODEL_THD", "WRAPPER_THD", "PADDED"])
def test_fp8_local_row_alignment(monkeypatch, recipe, tile, mode):
    engine = _blockwise_engine(monkeypatch, 2, 2, 4096, mode)
    engine.fp8_config.recipe = recipe
    mask = torch.ones(1, 47, dtype=torch.bool)
    batch = engine._prepare_mb_list(dict(input_ids=mask.long(), attention_mask=mask))
    assert batch.padded_mbs[0]["input_ids"].numel() % (tile * 2 * 2) == 0


@pytest.mark.parametrize("mode", ["MODEL_THD", "WRAPPER_THD"])
@pytest.mark.parametrize("fixed", [True, False])
def test_fp8_non_page_budget(monkeypatch, mode, fixed):
    # 1040 satisfies the local FP8 tile. Page rounding must not require 1280.
    engine = _blockwise_engine(monkeypatch, 1, 1, 1040, mode, fixed)
    ids = torch.arange(1031).unsqueeze(0)
    mask = torch.ones_like(ids, dtype=torch.bool)
    batch = engine._prepare_mb_list(dict(input_ids=ids, attention_mask=mask))
    padded = batch.padded_mbs[0]["input_ids"].flatten()
    assert padded.numel() == 1040
    torch.testing.assert_close(padded[:1031], ids[0])


def test_wrapper_fixed_budget_rejects_incomplete_fp8_tile(monkeypatch):
    engine = _blockwise_engine(monkeypatch, 1, 1, 1041, "WRAPPER_THD", fixed=True)
    mask = torch.ones(1, 1000, dtype=torch.bool)
    with pytest.raises(ValueError, match="multiple of 16"):
        engine._prepare_mb_list(dict(input_ids=mask.long(), attention_mask=mask))


@pytest.mark.parametrize("fp8", [False, True])
def test_wrapper_keeps_dynamic_page_padding(monkeypatch, fp8):
    engine = _blockwise_engine(monkeypatch, 1, 1, 2048, "WRAPPER_THD")
    engine.enable_fp8 = fp8
    mask = torch.ones(1, 1031, dtype=torch.bool)
    batch = engine._prepare_mb_list(dict(input_ids=mask.long(), attention_mask=mask))
    assert batch.padded_to_lengths == [1280]
