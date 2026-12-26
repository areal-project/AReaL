# SPDX-License-Identifier: Apache-2.0
"""Megatron token layout rules shared by offline planning and training."""

import math
import warnings


def packed_token_budget(
    limit: int | None,
    tp: int,
    cp: int,
    *,
    fp8,
    prepacked: bool,
    padded: bool = False,
) -> tuple[int | None, int, int | None]:
    """Return the limit, per-sequence alignment and optional whole-pack alignment."""
    sequence = tp * cp * (2 if cp > 1 else 1)
    if fp8 is None or getattr(fp8, "only_routed_experts_fp8", False):
        # Routed experts pad their own tokens after routing.
        if not prepacked:
            return limit, sequence, None
        pack = sequence
    else:
        # Match MCore get_fp8_align_size without importing Megatron on the data
        # host. Each CP/SP partition needs a complete GEMM row tile.
        rows = (32 if fp8.recipe == "mxfp8" else 16) * tp * cp
        if padded:
            return limit, math.lcm(sequence, rows), None
        if fp8.recipe == "blockwise" and tp > 1:
            block = 128 * tp * cp
            if limit is None or limit % block == 0:
                rows = block
            else:
                warnings.warn(
                    f"Token limit {limit} is not divisible by {block}. Using {rows}-token alignment, which may require BF16 all-gather.",
                    stacklevel=2,
                )
        pack = math.lcm(sequence, rows)
    if limit is not None:
        budget = limit - limit % pack
        if budget <= 0:
            raise ValueError(f"max_tokens_per_mb is smaller than pack alignment {pack}")
        if budget < limit:
            warnings.warn(
                f"Reducing max_tokens_per_mb from {limit} to {budget} for pack alignment {pack}.",
                stacklevel=2,
            )
        limit = budget
    return limit, sequence, pack
