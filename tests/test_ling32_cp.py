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


@pytest.mark.parametrize("flat", [True, False])
@pytest.mark.parametrize("pre_process", [True, False])
def test_ling_cp_preserves_sample_positions_and_embedding_gradients(
    monkeypatch, pre_process, flat
):
    pytest.importorskip("megatron.core")
    from megatron.core.models.gpt.gpt_model import GPTModel
    from megatron.core.packed_seq_params import PackedSeqParams

    from areal.engine.megatron_utils import packed_context_parallel as packing
    from areal.models.mcore.ling_vl_bridge import LingVLGPTModel

    model = LingVLGPTModel.__new__(LingVLGPTModel)
    torch.nn.Module.__init__(model)
    model.pre_process = pre_process
    model.config = SimpleNamespace(sequence_parallel=False)
    model._vl_config = SimpleNamespace(image_token_id=19, video_token_id=20)
    weights = torch.arange(84, dtype=torch.float32).view(21, 4).requires_grad_()
    model.embedding = lambda ids, positions: torch.nn.functional.embedding(
        ids, weights
    ).transpose(0, 1)
    positions = torch.arange(72).reshape(3, 2, 12)
    model.get_rope_index = lambda *args: (positions, None)
    monkeypatch.setattr(
        GPTModel,
        "forward",
        lambda self, ids, pos, mask, **kw: (ids, pos, kw["decoder_input"]),
    )
    ids = torch.arange(24).reshape(2, 12) % 19
    cu = torch.tensor([0, 8, 20], dtype=torch.int32)
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=12,
        max_seqlen_kv=12,
    )
    expected_ids = torch.cat((ids[0, :8], ids[1]))
    expected_positions = torch.cat(
        (positions[:, 0, :8], positions[:, 1]), dim=1
    ).unsqueeze(1)
    if flat:
        model._vl_config.vision_config = SimpleNamespace(spatial_merge_size=2)
        ids = expected_ids
        params.ling_flat_rope = True
        expected_positions = (
            torch.cat((torch.arange(8), torch.arange(12)))
            .view(1, 1, -1)
            .expand(3, 1, -1)
        )
    monkeypatch.setattr(packing.mpu, "get_context_parallel_world_size", lambda: 2)
    for rank, indices in enumerate(
        ([0, 1, 6, 7, 8, 9, 10, 17, 18, 19], [2, 3, 4, 5, 11, 12, 13, 14, 15, 16])
    ):
        monkeypatch.setattr(packing.mpu, "get_context_parallel_rank", lambda: rank)
        local_ids, full_positions, hidden = model(
            ids, None, None, packed_seq_params=params
        )
        torch.testing.assert_close(local_ids[0], expected_ids[indices], rtol=0, atol=0)
        torch.testing.assert_close(full_positions, expected_positions, rtol=0, atol=0)
        if pre_process:
            torch.testing.assert_close(
                hidden[:, 0], weights[expected_ids[indices]], rtol=0, atol=0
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
