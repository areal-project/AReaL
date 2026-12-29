# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Ulysses VLM input and deepstack visual embedding slicing."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from areal.models.transformers.ulyssess_patch import (
    patch_vlm_for_ulysses_input_slicing,
)


def _make_patched_decoder():
    class _DummyTextModel(nn.Module):
        def forward(
            self,
            inputs_embeds=None,
            visual_pos_masks=None,
            deepstack_visual_embeds=None,
            **kwargs,
        ):
            del kwargs
            return inputs_embeds, visual_pos_masks, deepstack_visual_embeds

    patch_vlm_for_ulysses_input_slicing(_DummyTextModel)
    return _DummyTextModel()


def _run_sharded_forward(
    model,
    *,
    inputs_embeds: torch.Tensor,
    visual_pos_masks: torch.Tensor,
    deepstack_visual_embeds: list[torch.Tensor],
    sp_size: int,
    sp_rank: int,
):
    with (
        patch(
            "areal.models.transformers.ulyssess_patch.get_ulysses_sequence_parallel_world_size",
            return_value=sp_size,
        ),
        patch(
            "areal.models.transformers.ulyssess_patch.get_ulysses_sequence_parallel_rank",
            return_value=sp_rank,
        ),
        patch(
            "areal.models.fsdp.ulysses.dist.get_world_size",
            return_value=sp_size,
        ),
        patch(
            "areal.models.fsdp.ulysses.get_ulysses_sequence_parallel_rank",
            return_value=sp_rank,
        ),
    ):
        return model(
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack_visual_embeds,
        )


def test_deepstack_visual_embeds_batch_gt_1_matches_local_mask_positions():
    """For B > 1, each SP rank must select the exact visual tokens in its sequence shard."""
    model = _make_patched_decoder()

    # B=2, S=8, SP=2 -> shard 0 covers [:, 0:4], shard 1 covers [:, 4:8].
    # Flattened row-major visual token indices:
    #   batch 0: pos 1 -> 0, pos 2 -> 1, pos 5 -> 2, pos 6 -> 3
    #   batch 1: pos 0 -> 4, pos 1 -> 5, pos 6 -> 6, pos 7 -> 7
    visual_mask = torch.tensor(
        [
            [False, True, True, False, False, True, True, False],
            [True, True, False, False, False, False, True, True],
        ]
    )
    hidden = 4
    inputs_embeds = torch.zeros(2, 8, hidden, dtype=torch.float32)
    layer0 = (
        torch.arange(8, dtype=torch.float32).unsqueeze(-1).expand(8, hidden).clone()
    )
    layer1 = (layer0 + 100.0).clone().requires_grad_(True)
    deepstack = [layer0, layer1]

    # Reference full-sequence injection: hidden_states[visual_mask] += deepstack[layer]
    expected_full_l0 = torch.zeros_like(inputs_embeds)
    expected_full_l0[visual_mask] = layer0
    expected_full_l1 = torch.zeros_like(inputs_embeds)
    expected_full_l1[visual_mask] = layer1

    expected_rank_ids = {
        0: [0.0, 1.0, 4.0, 5.0],
        1: [2.0, 3.0, 6.0, 7.0],
    }

    reconstructed_l0 = []
    reconstructed_l1 = []
    for rank in range(2):
        s_embeds, s_mask, s_ds = _run_sharded_forward(
            model,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_mask,
            deepstack_visual_embeds=deepstack,
            sp_size=2,
            sp_rank=rank,
        )
        assert s_embeds.shape == (2, 4, hidden)
        assert s_ds[0].shape[0] == int(s_mask.sum().item())
        assert s_ds[0][:, 0].tolist() == expected_rank_ids[rank]

        # Simulate Qwen3-VL _deepstack_process on this SP shard
        local_l0 = torch.zeros_like(s_embeds)
        local_l0[s_mask] = s_ds[0]
        reconstructed_l0.append(local_l0)

        local_l1 = torch.zeros_like(s_embeds)
        local_l1[s_mask] = s_ds[1]
        reconstructed_l1.append(local_l1)

    torch.testing.assert_close(torch.cat(reconstructed_l0, dim=1), expected_full_l0)
    torch.testing.assert_close(torch.cat(reconstructed_l1, dim=1), expected_full_l1)

    # Verify gradients flow back to every visual token exactly once across SP ranks
    total_loss = sum(chunk.sum() for chunk in reconstructed_l1)
    total_loss.backward()
    assert layer1.grad is not None
    torch.testing.assert_close(layer1.grad, torch.ones_like(layer1))


@pytest.mark.parametrize("sp_size", [2, 4])
def test_deepstack_visual_embeds_asymmetric_empty_shards_preserve_grad_flow(sp_size):
    """Shards with zero visual tokens must receive empty slices linked to autograd."""
    model = _make_patched_decoder()

    # B=3, S=8: only batch 2 positions [6, 7] have visual tokens.
    visual_mask = torch.zeros(3, 8, dtype=torch.bool)
    visual_mask[2, 6] = True
    visual_mask[2, 7] = True
    inputs_embeds = torch.zeros(3, 8, 4)
    embed = torch.tensor(
        [[10.0, 10.0, 10.0, 10.0], [20.0, 20.0, 20.0, 20.0]],
        requires_grad=True,
    )

    total_selected = 0
    for rank in range(sp_size):
        _, s_mask, s_ds = _run_sharded_forward(
            model,
            inputs_embeds=inputs_embeds,
            visual_pos_masks=visual_mask,
            deepstack_visual_embeds=[embed],
            sp_size=sp_size,
            sp_rank=rank,
        )
        assert s_ds[0].shape == (int(s_mask.sum().item()), 4)
        assert s_ds[0].requires_grad
        total_selected += s_ds[0].shape[0]
        if rank == sp_size - 1:
            torch.testing.assert_close(s_ds[0], embed)

    assert total_selected == 2


def test_deepstack_visual_embeds_batch_1_packed_unchanged():
    """Single packed sequence (B=1) continues to slice visual embeddings accurately."""
    model = _make_patched_decoder()
    visual_mask = torch.tensor([[False, True, False, True, True, False, False, True]])
    inputs_embeds = torch.zeros(1, 8, 2)
    embed = torch.arange(4, dtype=torch.float32).unsqueeze(-1).expand(4, 2).clone()

    _, _, s_ds0 = _run_sharded_forward(
        model,
        inputs_embeds=inputs_embeds,
        visual_pos_masks=visual_mask,
        deepstack_visual_embeds=[embed],
        sp_size=2,
        sp_rank=0,
    )
    _, _, s_ds1 = _run_sharded_forward(
        model,
        inputs_embeds=inputs_embeds,
        visual_pos_masks=visual_mask,
        deepstack_visual_embeds=[embed],
        sp_size=2,
        sp_rank=1,
    )
    assert s_ds0[0][:, 0].tolist() == [0.0, 1.0]
    assert s_ds1[0][:, 0].tolist() == [2.0, 3.0]
