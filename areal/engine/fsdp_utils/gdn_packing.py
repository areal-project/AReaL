# SPDX-License-Identifier: Apache-2.0
"""Keep packed samples apart in the GatedDeltaNet short convolution.

Qwen3.5 / Qwen3.5-MoE ``GatedDeltaNet`` layers run a depthwise causal conv over
the whole packed row before the gated delta recurrence. The recurrence honours
``cu_seq_lens_q``, but the conv does not: with ``causal_conv1d`` it is only
isolated when the caller passes ``seq_idx``, and the ``nn.Conv1d`` fallback
ignores packing altogether. The last ``kernel_size - 1`` tokens of one sample
then leak into the first tokens of the next.
"""

from __future__ import annotations

import types
from typing import Any

import torch
from torch import nn

_CU_SEQLENS_ATTR = "_areal_packed_cu_seqlens"


def _packed_cu_seqlens(kwargs: dict[str, Any]) -> torch.Tensor | None:
    if kwargs.get("cache_params") is not None:
        return None
    cu_seqlens = kwargs.get("cu_seq_lens_q")
    if cu_seqlens is None or cu_seqlens.numel() <= 2:
        return None
    return cu_seqlens


def _seq_idx(cu_seqlens: torch.Tensor, device: torch.device) -> torch.Tensor:
    lengths = torch.diff(cu_seqlens.to(device=device, dtype=torch.long))
    segments = torch.arange(lengths.numel(), device=device, dtype=torch.int32)
    return torch.repeat_interleave(segments, lengths).unsqueeze(0)


def _record_packing_hook(module: nn.Module, args, kwargs):
    cu_seqlens = _packed_cu_seqlens(kwargs)
    setattr(module, _CU_SEQLENS_ATTR, cu_seqlens)
    if cu_seqlens is not None and module.causal_conv1d_fn is not None:
        hidden_states = kwargs.get("hidden_states", args[0] if args else None)
        if hidden_states is not None and "seq_idx" not in kwargs:
            kwargs["seq_idx"] = _seq_idx(cu_seqlens, hidden_states.device)
    return args, kwargs


def _clear_packing_hook(module: nn.Module, args, kwargs, output):
    setattr(module, _CU_SEQLENS_ATTR, None)
    return output


def _segmented_conv_forward(owner: nn.Module):
    def forward(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
        cu_seqlens = getattr(owner, _CU_SEQLENS_ATTR, None)
        if cu_seqlens is None or x.shape[0] != 1:
            return conv._conv_forward(x, conv.weight, conv.bias)
        bounds = cu_seqlens.tolist()
        if bounds[-1] != x.shape[-1]:
            return conv._conv_forward(x, conv.weight, conv.bias)
        # The caller keeps the first ``seq_len`` outputs of a conv padded on
        # both sides. Per segment, those are its first ``length`` outputs.
        outputs = [
            conv._conv_forward(x[..., start:end], conv.weight, conv.bias)[
                ..., : end - start
            ]
            for start, end in zip(bounds[:-1], bounds[1:])
            if end > start
        ]
        return torch.cat(outputs, dim=-1)

    return forward


def isolate_packed_gated_delta_net_conv(model: nn.Module) -> int:
    """Isolate the GatedDeltaNet short conv per packed sequence.

    Returns the number of patched layers.
    """
    patched = 0
    for module in model.modules():
        if not type(module).__name__.endswith("GatedDeltaNet"):
            continue
        conv = getattr(module, "conv1d", None)
        if not isinstance(conv, nn.Conv1d) or not hasattr(module, "causal_conv1d_fn"):
            continue
        if getattr(module, "_areal_packed_conv_isolated", False):
            continue
        module.register_forward_pre_hook(_record_packing_hook, with_kwargs=True)
        module.register_forward_hook(_clear_packing_hook, with_kwargs=True)
        conv.forward = types.MethodType(_segmented_conv_forward(module), conv)
        module._areal_packed_conv_isolated = True
        patched += 1
    return patched
