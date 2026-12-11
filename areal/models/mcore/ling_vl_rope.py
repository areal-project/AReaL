# SPDX-License-Identifier: Apache-2.0

"""Ling 3.2 visual position encoding for Megatron MLA."""

import torch


def ling_mrope_angles(
    position_ids: torch.Tensor, inv_freq: torch.Tensor, sections: list[int]
) -> torch.Tensor:
    """Build MCore [sequence, batch, 1, rotary_dim] angles for Ling's video RoPE.

    Ling alternates height and width across the high frequencies and uses time
    for the low frequencies. Both halves use the same frequencies.
    """
    temporal, height, width = sections
    if height != width or sum(sections) != inv_freq.numel():
        raise ValueError(f"Incompatible Ling rotary sections {sections}")
    if position_ids.ndim != 3 or position_ids.size(0) != 3:
        raise ValueError("Ling M-RoPE expects [3, batch, sequence] positions")
    index = torch.arange(inv_freq.numel(), device=position_ids.device)
    axis = torch.where(index < height + width, 1 + index % 2, 0)
    positions = position_ids.permute(2, 1, 0).index_select(-1, axis)
    angles = positions.float() * inv_freq.float()
    return torch.cat((angles, angles), dim=-1).unsqueeze(2)
