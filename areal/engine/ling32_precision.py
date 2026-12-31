# SPDX-License-Identifier: Apache-2.0
"""Ling inference precision, shared by checkpoint loading and AWEX."""

import re

import torch


def routed_fp8_end(num_hidden_layers: int) -> int:
    """The Ling rollout recipe keeps the final two decoder layers in BF16."""
    return max(0, num_hidden_layers - 2)


def fp8_expert(name: str, end: int) -> bool:
    match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.", name)
    return bool(match and int(match[1]) < end)


def dequantize(weight, scale):
    if weight.dtype != torch.float8_e4m3fn or weight.ndim != 2:
        raise ValueError(f"Expected FP8 matrix, got {weight.dtype} {weight.shape}")
    n, k = weight.shape
    if scale.shape != ((n + 127) // 128, (k + 127) // 128):
        raise ValueError(f"Invalid 128x128 scales {scale.shape} for {weight.shape}")
    # Multiply in FP32 before rounding, including partial blocks at either edge.
    device = "cuda" if torch.cuda.is_available() else weight.device
    factors = (
        scale.to(device, torch.float32)
        .repeat_interleave(128, 0)
        .repeat_interleave(128, 1)
    )
    return (weight.to(device, torch.float32) * factors[:n, :k]).to(
        device=weight.device, dtype=torch.bfloat16
    )


def routed_weights(weights, end):
    """Pair non-routed FP8 matrices with their scales in either iterator order."""
    pending = {}
    for key, value in weights:
        name = key.removesuffix("_scale_inv")
        if fp8_expert(name, end) or (
            key == name and value.dtype != torch.float8_e4m3fn
        ):
            yield key, value
            continue
        if name not in pending:
            pending[name] = value
            continue
        first = pending.pop(name)
        weight, scale = (first, value) if key != name else (value, first)
        yield name, dequantize(weight, scale)
    if pending:
        raise ValueError(f"Unpaired FP8 tensor: {next(iter(pending))}")
