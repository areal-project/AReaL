"""Ling multimodal packing and position alignment across context ranks."""

from types import SimpleNamespace

import pytest
import torch

from areal.engine.core.model import SequencePackingMode, resolve_sequence_packing_mode


def test_ling_uses_model_owned_packing():
    assert (
        resolve_sequence_packing_mode("bailing_moe_v3_vl", "mbridge")
        == SequencePackingMode.MODEL_THD
    )


@pytest.mark.parametrize("local_images", [True, False])
@pytest.mark.parametrize("pre_process", [True, False])
def test_ling_cp_preserves_sample_positions_and_embedding_gradients(
    monkeypatch, pre_process, local_images
):
    pytest.importorskip("megatron.core")
    from megatron.core import tensor_parallel
    from megatron.core.models.gpt.gpt_model import GPTModel

    from areal.engine.megatron_utils import packed_context_parallel as packing
    from areal.models.mcore.ling_vl_bridge import LingVLGPTModel

    model = LingVLGPTModel.__new__(LingVLGPTModel)
    torch.nn.Module.__init__(model)
    model.pre_process = pre_process
    model.post_process = not pre_process
    model.config = SimpleNamespace(
        sequence_parallel=not local_images,
        context_parallel_size=2,
        tensor_model_parallel_size=1 if local_images else 2,
    )
    model._vl_config = SimpleNamespace(
        image_token_id=19,
        video_token_id=20,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        text_config=SimpleNamespace(),
    )
    weights = torch.arange(84, dtype=torch.float32).view(21, 4).requires_grad_()

    def embed(ids, positions):
        assert ids.shape == positions.shape == (1, 10 if local_images else 20)
        return torch.nn.functional.embedding(ids, weights).transpose(0, 1)

    model.embedding = embed
    # The embedding stub already returns the full sequence.
    monkeypatch.setattr(
        tensor_parallel, "gather_from_sequence_parallel_region", lambda x, **kw: x
    )
    positions = torch.arange(72).reshape(3, 2, 12)
    monkeypatch.setattr(
        "areal.models.mcore.ling_vl_bridge.ling_mrope_positions",
        lambda *args, **kwargs: positions,
    )
    monkeypatch.setattr(
        GPTModel,
        "forward",
        lambda self, ids, pos, mask, **kw: (
            ids,
            pos,
            kw["decoder_input"],
            kw["padding_mask"],
            kw["packed_seq_params"].valid_tokens,
        ),
    )
    ids = torch.arange(24).reshape(2, 12) % 19
    cu = torch.tensor([0, 8, 20], dtype=torch.int32)
    expected_ids = torch.cat((ids[0, :8], ids[1]))
    expected_positions = torch.cat(
        (positions[:, 0, :8], positions[:, 1]), dim=1
    ).unsqueeze(1)
    monkeypatch.setattr(packing.mpu, "get_context_parallel_world_size", lambda: 2)
    for rank, indices in enumerate(
        ([0, 1, 6, 7, 8, 9, 10, 17, 18, 19], [2, 3, 4, 5, 11, 12, 13, 14, 15, 16])
    ):
        monkeypatch.setattr(packing.mpu, "get_context_parallel_rank", lambda: rank)
        tp = model.config.tensor_model_parallel_size
        for tp_rank, local in enumerate(torch.tensor(indices).chunk(tp)):
            monkeypatch.setattr(
                tensor_parallel,
                "scatter_to_sequence_parallel_region",
                lambda x: x.chunk(tp)[tp_rank],
            )
            local_ids, full_positions, hidden, padding, count = (
                packing.packed_context_parallel_forward(
                    model,
                    dict(input_ids=expected_ids, cu_seqlens=cu, max_seqlen=12),
                    original_cu_seqlens=torch.tensor([0, 5, 16], dtype=torch.int32),
                    use_model_packed_seq=True,
                    is_vision_model=True,
                    return_hidden_states=True,
                )
            )
            assert count.item() == 16
            assert padding.tolist() == [[i in (5, 6, 7, 19) for i in local.tolist()]]
            torch.testing.assert_close(
                local_ids[0], expected_ids[indices], rtol=0, atol=0
            )
            torch.testing.assert_close(
                full_positions, expected_positions, rtol=0, atol=0
            )
            if pre_process:
                torch.testing.assert_close(
                    hidden[:, 0], weights[expected_ids[local]], rtol=0, atol=0
                )
                hidden.sum().backward()
            else:
                assert hidden is None
    if pre_process:
        expected_grad = (
            torch.bincount(expected_ids, minlength=21)
            .float()[:, None]
            .expand_as(weights)
        )
        torch.testing.assert_close(weights.grad, expected_grad, rtol=0, atol=0)


@pytest.mark.parametrize("rank", [0, 1])
def test_ling_packed_mrope_uses_each_samples_offsets(rank):
    pytest.importorskip("megatron.core")
    from megatron.core.models.common.embeddings.rope_utils import (
        _apply_rotary_pos_emb_bshd,
        _apply_rotary_pos_emb_thd,
    )

    from areal.models.mcore.ling_vl_rope import ling_mrope_angles

    positions = torch.arange(60).reshape(3, 1, 20)
    angles = ling_mrope_angles(positions, torch.tensor([0.1, 0.2, 0.3, 0.4]), [2, 1, 1])
    indices = (
        [0, 1, 6, 7, 8, 9, 10, 17, 18, 19],
        [2, 3, 4, 5, 11, 12, 13, 14, 15, 16],
    )[rank]
    tensor = torch.arange(160, dtype=torch.float32).reshape(10, 2, 8) / 100
    group = SimpleNamespace(size=lambda: 2, rank=lambda: rank)
    actual = _apply_rotary_pos_emb_thd(
        tensor,
        torch.tensor([0, 8, 20], dtype=torch.int32),
        angles,
        mla_rotary_interleaved=True,
        cp_group=group,
    )
    expected = _apply_rotary_pos_emb_bshd(
        tensor.unsqueeze(1),
        angles[indices],
        mla_rotary_interleaved=True,
    ).squeeze(1)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("text_only", [False, True])
def test_ling_cp_gpu_output_and_gradient_parity(tmp_path, text_only):
    import os
    import subprocess
    import sys
    from pathlib import Path

    model_path = os.environ.get("LING32_TEST_MODEL")
    if os.environ.get("LING32_TEST_CP") != "1" or not model_path:
        pytest.skip("Set LING32_TEST_CP=1 and LING32_TEST_MODEL for two-GPU parity")
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA GPUs")
    script = Path(__file__).parent / "torchrun" / "run_ling32_cp.py"
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        str(script),
        "--model",
        model_path,
        "--report",
        str(tmp_path / "parity.json"),
    ]
    if text_only:
        command.append("--text-only")
    subprocess.run(command, check=True, timeout=900)


def test_ling_mrope_centers_images_and_resets_each_row():
    from areal.models.mcore.ling_vl_rope import ling_mrope_positions

    types = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0], [0] * 11])
    grid = torch.tensor([[1, 4, 6], [1, 2, 4]])
    positions = ling_mrope_positions(types, grid, None, 2)
    expected = torch.tensor(
        [
            [0, 1, 1, 1, 1, 1, 1, 2, 3, 3, 4],
            [0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4],
            [0, 0, 1, 2, 0, 1, 2, 2, 3, 4, 4],
        ]
    )
    assert torch.equal(positions[:, 0], expected)
    assert torch.equal(positions[:, 1], torch.arange(11).expand(3, -1))


@pytest.mark.parametrize("interleaved", [False, True])
def test_ling_video_frame_stride(interleaved):
    from areal.models.mcore.ling_vl_rope import ling_mrope_positions

    types = torch.tensor([[0, 2, 2, 0, 2, 2, 0] if interleaved else [0, 2, 2, 2, 2, 0]])
    positions = ling_mrope_positions(
        types, None, torch.tensor([[2, 2, 4]]), 2, interleaved_frames=interleaved
    )
    assert positions[0, 0].tolist() == (
        [0, 1, 1, 2, 3, 3, 4] if interleaved else [0, 1, 1, 3, 3, 4]
    )


def test_ling_rejects_mismatched_image_grid():
    from areal.models.mcore.ling_vl_rope import ling_mrope_positions

    with pytest.raises(ValueError, match="does not match"):
        ling_mrope_positions(
            torch.tensor([[0, 1, 0]]), torch.tensor([[1, 4, 6]]), None, 2
        )


def test_mla_recompute_keeps_each_microbatch_positions(monkeypatch):
    pytest.importorskip("megatron.core")
    from torch.utils.checkpoint import checkpoint

    from areal.models.mcore.ling_vl_bridge import (
        BailingV3MLASelfAttention,
        LingVLMLASelfAttention,
    )

    layer = LingVLMLASelfAttention.__new__(LingVLMLASelfAttention)
    torch.nn.Module.__init__(layer)
    layer.rotary_pos_emb = torch.nn.Identity()
    monkeypatch.setattr(
        BailingV3MLASelfAttention,
        "forward",
        lambda self, hidden: hidden * self.rotary_pos_emb(hidden),
    )
    inputs = [torch.ones(3, requires_grad=True) for _ in range(2)]
    phases = [torch.arange(3.0), torch.arange(3.0) + 10]
    outputs = [
        checkpoint(
            lambda x, p: layer(x, rotary_pos_emb=p), hidden, phase, use_reentrant=True
        )
        for hidden, phase in zip(inputs, phases, strict=True)
    ]
    for output, phase in zip(outputs, phases, strict=True):
        torch.testing.assert_close(output, phase)
    sum(outputs).sum().backward()
    for hidden, phase in zip(inputs, phases, strict=True):
        torch.testing.assert_close(hidden.grad, phase)
    next_phase = torch.arange(3.0) + 20
    torch.testing.assert_close(
        layer(torch.ones(3), rotary_pos_emb=next_phase), next_phase
    )
    probe = torch.ones(3)
    torch.testing.assert_close(layer.rotary_pos_emb(probe), probe)


def test_ling_pixel_readers_are_the_heads_tp_cp_group(monkeypatch):
    pytest.importorskip("megatron.core")
    from areal.engine import megatron_engine as engine
    from areal.models.mcore.ling_vl_bridge import LingVLGPTModel

    actor = engine.MegatronEngine.__new__(engine.MegatronEngine)
    actor.process_group_initialized = True
    monkeypatch.setattr(engine.mpu, "get_pipeline_model_parallel_rank", lambda: 0)
    group = object()
    monkeypatch.setattr(
        engine.mpu, "get_tensor_and_context_parallel_group", lambda: group
    )
    monkeypatch.setattr(engine.dist, "get_process_group_ranks", {group: [4, 5]}.get)
    actor.model = [LingVLGPTModel.__new__(LingVLGPTModel)]
    assert actor.vision_pixel_ranks == (4, 5)
    actor.model = [SimpleNamespace(pre_process=True)]
    assert actor.vision_pixel_ranks is None


@pytest.mark.parametrize("supplied", [False, True])
def test_mixed_visual_embeds_only_real_positions(monkeypatch, supplied):
    pytest.importorskip("megatron.core")
    from megatron.core.models.gpt.gpt_model import GPTModel

    from areal.models.mcore import ling_vl_bridge as module

    model = module.LingVLGPTModel.__new__(module.LingVLGPTModel)
    torch.nn.Module.__init__(model)
    model.pre_process = True
    model.config = SimpleNamespace(
        sequence_parallel=False, tensor_model_parallel_size=2, context_parallel_size=1
    )
    model._vl_config = SimpleNamespace(
        image_token_id=19,
        video_token_id=20,
        vision_config=SimpleNamespace(spatial_merge_size=2),
        text_config=SimpleNamespace(),
    )
    ids = torch.tensor([[1, 19, 2, 0, 0], [3, 20, 20, 4, 5]])

    def embed(tokens, positions):
        assert tokens.tolist() == [[1, 19, 2, 3, 20, 20, 4, 5]]
        assert positions.tolist() == [[0, 1, 2, 0, 1, 1, 2, 3]]
        return tokens.T.unsqueeze(-1).float()

    model.embedding = embed
    model._vision_features = lambda pixels, grid: pixels
    monkeypatch.setattr(
        module, "split_packed_seqs_for_context_parallel", lambda tensor, cu: tensor
    )
    monkeypatch.setattr(
        GPTModel,
        "forward",
        lambda self, ids, pos, mask, **kw: (pos, kw["decoder_input"]),
    )
    with pytest.raises(RuntimeError, match="visual placeholders"):
        model(ids, None, None)
    with pytest.raises(ValueError, match="pixels and grids"):
        model(ids, None, None, image_grid_thw=torch.tensor([[1, 2, 2]]))
    image = torch.tensor([[8.0]], requires_grad=True)
    video = torch.tensor([[9.0], [10.0]], requires_grad=True)
    types = None
    if supplied:
        types = (ids == 19).long() + 2 * (ids == 20).long()
        # A processor may use placeholder IDs different from the config.
        del model._vl_config.image_token_id, model._vl_config.video_token_id
        with pytest.raises(ValueError, match="must match input_ids"):
            model(ids, None, None, mm_token_type_ids=types[:, :-1])
    metadata = dict(
        mm_token_type_ids=types,
        image_grid_thw=torch.tensor([[1, 2, 2]]),
        video_grid_thw=torch.tensor([[1, 2, 4]]),
        packed_seq_params=SimpleNamespace(cu_seqlens_q=torch.tensor([0, 3, 8])),
    )
    positions, result = model(
        ids, None, None, pixel_values=image, pixel_values_videos=video, **metadata
    )
    assert result.flatten().tolist() == [1, 8, 2, 3, 9, 10, 4, 5]
    result.sum().backward()
    torch.testing.assert_close(image.grad, torch.ones_like(image))
    torch.testing.assert_close(video.grad, torch.ones_like(video))

    model.pre_process = False
    later_positions, hidden = model(ids, None, None, **metadata)
    assert hidden is None
    torch.testing.assert_close(later_positions, positions, rtol=0, atol=0)
