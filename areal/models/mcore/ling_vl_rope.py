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


def ling_mrope_positions(
    token_types: torch.Tensor,
    image_grid_thw: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    merge_size: int,
    *,
    interleaved_frames: bool = False,
) -> torch.Tensor:
    """Build [3, batch, sequence] Bailing video-RoPE positions before packing.

    Types 0, 1 and 2 denote text, image and video. Each frame is centered
    on its temporal coordinate. Only time advances the next text position.
    """
    length = token_types.size(1)
    device = token_types.device
    indices = torch.arange(length, device=device)
    if image_grid_thw is None and video_grid_thw is None:
        torch._assert_async(
            token_types.any() == 0, "Ling visual placeholders require a matching grid"
        )
        return indices.expand(3, *token_types.shape)
    images = [] if image_grid_thw is None else image_grid_thw.tolist()
    videos = [] if video_grid_thw is None else video_grid_thw.tolist()
    if interleaved_frames:
        videos = [(1, h, w) for t, h, w in videos for _ in range(t)]
    grids = {1: iter(images), 2: iter(videos)}

    # Build increments so each row restarts at zero, even in a packed batch.
    steps = token_types.eq(0).long()
    spatial = steps.new_zeros((2, *steps.shape))
    padded = torch.nn.functional.pad(token_types, (1, 1))
    starts = (token_types != 0) & (token_types != padded[:, :-2])
    ends = (token_types != 0) & (token_types != padded[:, 2:])
    rows, start = starts.nonzero(as_tuple=True)
    end = ends.nonzero(as_tuple=True)[1] + 1
    spans = torch.stack((rows, start, end, token_types[rows, start]), dim=1)
    for row, start, end, kind in spans.tolist():
        grid = next(grids[kind], None)
        if grid is None:
            raise ValueError("Missing Ling grid for visual token span")
        t, h, w = grid
        if min(t, h, w) <= 0 or h % merge_size or w % merge_size:
            raise ValueError(f"Invalid Ling grid {grid} for merge size {merge_size}")
        h, w = h // merge_size, w // merge_size
        if t * h * w != end - start:
            raise ValueError(f"Ling grid {grid} does not match {end - start} tokens")
        patch = indices[: end - start]
        # Asystem and SGLang use a temporal stride of two for Bailing video.
        steps[row, start : end : h * w] = 2
        steps[row, start] = 1
        spatial[0, row, start:end] = (patch // w) % h - (h - 1) // 2
        spatial[1, row, start:end] = patch % w - (w - 1) // 2
    if any(next(grid, None) is not None for grid in grids.values()):
        raise ValueError("Unused Ling visual grid")
    time = steps.cumsum(dim=1) - 1
    return torch.cat((time.unsqueeze(0), spatial + time), dim=0)
