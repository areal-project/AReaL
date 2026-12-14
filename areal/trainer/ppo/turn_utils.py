# SPDX-License-Identifier: Apache-2.0

"""Canonical turn operations shared by advantage and policy reduction code."""

from __future__ import annotations

import torch

_INTEGRAL_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


def validate_turn_ids(loss_mask: torch.Tensor, turn_ids: torch.Tensor) -> None:
    """Validate nondecreasing token-aligned turn IDs."""
    if loss_mask.ndim != 2:
        raise ValueError("turn-aware algorithms require a 2-D loss_mask")
    if turn_ids.shape != loss_mask.shape:
        raise ValueError(
            f"turn_ids must have shape {loss_mask.shape}, got {turn_ids.shape}"
        )
    if turn_ids.device != loss_mask.device:
        raise ValueError("turn_ids and loss_mask must share a device")
    if turn_ids.dtype not in _INTEGRAL_DTYPES:
        raise ValueError(f"turn_ids must use an integer dtype, got {turn_ids.dtype}")

    valid = loss_mask.bool()
    signed_ids = turn_ids.long()
    torch._assert_async(
        torch.all(~valid | (signed_ids >= 0)),
        "active loss tokens must have non-negative turn_ids",
    )
    torch._assert_async(
        torch.all(~valid | (signed_ids < loss_mask.shape[1])),
        "active turn_ids must be smaller than the sequence length",
    )
    active_ids = torch.where(valid, signed_ids, -1)
    running_max = torch.cummax(active_ids, dim=1).values
    torch._assert_async(
        torch.all(~valid | (signed_ids >= running_max)),
        "active turn_ids must be temporally nondecreasing",
    )


def align_turn_ids(turn_ids: torch.Tensor) -> torch.Tensor:
    """Shift rollout token IDs to their next-token prediction positions."""
    if turn_ids.dtype == torch.uint8:
        turn_ids = turn_ids.long()
    aligned = torch.roll(turn_ids, shifts=-1, dims=-1)
    aligned[..., -1:] = -1
    return aligned


def turn_start_mask(loss_mask: torch.Tensor, turn_ids: torch.Tensor) -> torch.Tensor:
    """Mark the first supported token of each turn in each padded response."""
    validate_turn_ids(loss_mask, turn_ids)
    valid = loss_mask.bool()
    signed_ids = turn_ids.long()
    active_ids = torch.where(valid, signed_ids, -1)
    previous_id = torch.roll(torch.cummax(active_ids, dim=1).values, shifts=1, dims=1)
    previous_id[:, :1] = -1
    return valid & (signed_ids != previous_id)


def prepare_turn_weights(
    loss_mask: torch.Tensor, turn_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return token-aligned inverse lengths and turn starts before packing."""
    starts = turn_start_mask(loss_mask, turn_ids)
    valid = loss_mask.bool()
    tokens_per_turn = torch.zeros_like(loss_mask, dtype=torch.float32)
    if loss_mask.shape[1] == 0:
        return tokens_per_turn, starts
    safe_ids = turn_ids.long().clamp(min=0, max=loss_mask.shape[1] - 1)
    tokens_per_turn.scatter_add_(1, safe_ids, valid.float())
    return valid.float() / tokens_per_turn.gather(1, safe_ids).clamp_min(1), starts
