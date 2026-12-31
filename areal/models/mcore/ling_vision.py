# SPDX-License-Identifier: Apache-2.0
"""Frame selection for context-parallel vision embeddings."""

import torch


def local_image_features(encode, pixels, grid, merge_size, image_mask, local):
    """Encode whole images touching this rank, then select the owned vectors.

    A CP boundary may cut through an image. Its full attention context must be
    preserved, but only the local vectors contribute gradients on this rank.
    """
    locations = torch.where(image_mask[local])[0]
    if not locations.numel():
        return locations, None
    offsets = image_mask.long().cumsum(0)[local[locations]] - 1
    sizes = grid.prod(1)
    ends = (sizes // (merge_size**2)).cumsum(0)
    if ends[-1] != image_mask.sum():
        raise ValueError("Ling grid and image token counts differ")
    owners = torch.searchsorted(ends, offsets, right=True)
    image_ids, inverse = owners.unique(sorted=True, return_inverse=True)
    starts = ends - sizes // (merge_size**2)
    selected_sizes = sizes[image_ids] // (merge_size**2)
    selected_starts = selected_sizes.cumsum(0) - selected_sizes
    patches = pixels.split(sizes.tolist())
    selected = [patches[i] for i in image_ids.tolist()]
    features = encode(torch.cat(selected), grid[image_ids])
    return locations, features[offsets - starts[owners] + selected_starts[inverse]]
