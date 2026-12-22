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


def packed_ling_positions(
    ids: torch.Tensor,
    cu: torch.Tensor,
    *,
    image_id: int,
    video_id: int,
    merge: int,
    images: torch.Tensor | None = None,
    videos: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build [3, 1, T] global Ling positions before CP/SP slicing.

    Each trajectory starts at zero, including when adjacent trajectories
    start and end with the same modality. A video contributes one grid per
    frame. Never expand the packed batch to [rows, max_length].
    """
    if ids.ndim != 1 or cu.ndim != 1 or merge < 1:
        raise ValueError(
            "Expected flat packed ids, row boundaries and positive merge size"
        )
    index = torch.arange(ids.numel(), device=ids.device)
    row = torch.repeat_interleave(cu[:-1].long(), cu.diff(), output_size=ids.numel())
    if images is None and videos is None:
        return (index - row).view(1, 1, -1).expand(3, 1, -1)

    start = index == row
    visual = (ids == image_id) | (ids == video_id)
    first = visual & (start | (ids != ids.roll(1)))
    last = visual & ((ids != ids.roll(-1)) | start.roll(-1))
    origin = torch.where(first, index, 0).cummax(0).values
    offset = index - origin
    step = (~visual).long()
    height = torch.zeros_like(index)
    width = torch.zeros_like(index)
    for token, grid in ((image_id, images), (video_id, videos)):
        match = ids == token
        if grid is None or grid.size(0) == 0:
            torch._assert_async(~match.any(), "Missing Ling visual grid")
            continue
        grid = grid.to(device=ids.device, dtype=torch.long)
        torch._assert_async(
            (grid > 0).all() & (grid[:, 1:] % merge == 0).all(),
            "Invalid Ling visual grid",
        )
        runs = (first & match).long().cumsum(0)
        if token == video_id:
            frames = grid[:, 0].cumsum(0)
            owner = torch.searchsorted(frames, runs)
            count = frames[-1]
        else:
            owner = (runs - 1).clamp_min(0)
            count = grid.size(0)
        t, h, w = grid[owner.clamp_max(grid.size(0) - 1)].unbind(1)
        if token == video_id:
            t = torch.ones_like(t)
        h, w = (h // merge).clamp_min(1), (w // merge).clamp_min(1)
        torch._assert_async(
            (runs[-1] == count) & (~(last & match) | (offset + 1 == t * h * w)).all(),
            "Ling visual token spans do not match grids",
        )
        step = torch.where(first & match, torch.maximum(h, w), step)
        # The checkpoint repeats each height coordinate W*T times.
        height = torch.where(match, offset // (w * t), height)
        width = torch.where(match, offset % w, width)
    prefix = step.cumsum(0) - step
    base = prefix[torch.where(visual, origin, index)] - prefix[row]
    return torch.stack((base, base + height, base + width)).unsqueeze(1)
