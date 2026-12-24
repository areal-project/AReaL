# SPDX-License-Identifier: Apache-2.0

# NPU-specific patches to enable the FLA fast GDN implementation using triton kernels

# Adapted from ModelScope Swift
# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

import importlib
import os
from typing import Any

import torch
import torch.nn.functional as F
import torch_npu
from torch import nn

from areal.models.fsdp.ulysses import (
    gather_heads_scatter_seq,
    gather_seq_scatter_heads,
    get_ulysses_sequence_parallel_rank,
    get_ulysses_sequence_parallel_world_size,
)
from areal.utils import logging

logger = logging.getLogger("FLAPatchNPU")

modeling_qwen3_5 = importlib.import_module(
    "transformers.models.qwen3_5.modeling_qwen3_5"
)
modeling_qwen3_5_moe = importlib.import_module(
    "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"
)

_NPU_GDN_CAUSAL_CONV1D = None


def npu_swiglu_forward(self, hidden_state):
    return self.down_proj(
        torch_npu.npu_swiglu(
            torch.cat(
                (self.gate_proj(hidden_state), self.up_proj(hidden_state)), dim=-1
            ),
            dim=-1,
        )
    )


class NpuQwen3_5RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        scale = (1.0 + self.weight).to(dtype=x.dtype)
        return torch_npu.npu_rms_norm(x, scale, epsilon=self.eps)[0]

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


def npu_apply_rotary_pos_emb_qwen3_5(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)

    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    q_rot = torch_npu.npu_rotary_mul(q_rot, cos, sin)
    k_rot = torch_npu.npu_rotary_mul(k_rot, cos, sin)

    q_embed = torch.cat([q_rot, q_pass], dim=-1)
    k_embed = torch.cat([k_rot, k_pass], dim=-1)
    return q_embed, k_embed


def _get_gdn_cu_seqlens(
    kwargs: dict[str, Any], device: torch.device
) -> torch.Tensor | None:
    cu_seqlens = kwargs.get("gdn_cu_seqlens")
    if cu_seqlens is None:
        cu_seqlens = kwargs.get("cu_seqlens")
    if cu_seqlens is None:
        cu_seqlens = kwargs.get("cu_seq_lens_q")
    if cu_seqlens is None:
        return None
    return cu_seqlens.reshape(-1).to(device=device, dtype=torch.int64)


def _maybe_append_padded_total(
    cu_seqlens: torch.Tensor | None, total_len: int
) -> torch.Tensor | None:
    if cu_seqlens is None or cu_seqlens.numel() == 0:
        return cu_seqlens
    final_len = int(cu_seqlens[-1].item())
    if final_len == total_len:
        return cu_seqlens
    if final_len > total_len:
        raise ValueError(
            f"cu_seqlens last value {final_len} exceeds GDN sequence length "
            f"{total_len}."
        )
    return torch.cat([cu_seqlens, cu_seqlens.new_tensor([total_len])], dim=0)


def _get_local_gdn_qkv_param(
    param: torch.Tensor | None,
    param_name: str,
    key_dim: int,
    value_dim: int,
    local_key_dim: int,
    local_value_dim: int,
    ulysses_rank: int,
) -> torch.Tensor | None:
    if param is None:
        return None
    expected_dim = key_dim * 2 + value_dim
    if param.shape[0] != expected_dim:
        raise ValueError(
            f"{param_name} dim ({param.shape[0]}) must match "
            f"(2 * key_dim + value_dim) ({expected_dim})."
        )
    k_off = ulysses_rank * local_key_dim
    v_off = ulysses_rank * local_value_dim
    q_param = param[k_off : k_off + local_key_dim]
    k_param = param[key_dim + k_off : key_dim + local_key_dim + k_off]
    v_param = param[2 * key_dim + v_off : 2 * key_dim + local_value_dim + v_off]
    return torch.cat([q_param, k_param, v_param], dim=0)


def _get_local_gdn_conv1d_weight(
    self, ulysses_rank: int, local_key_dim: int, local_value_dim: int
) -> torch.Tensor:
    if self.conv1d.weight.shape[0] == 1:
        return self.conv1d.weight
    return _get_local_gdn_qkv_param(
        self.conv1d.weight,
        "conv1d weight",
        self.key_dim,
        self.value_dim,
        local_key_dim,
        local_value_dim,
        ulysses_rank,
    )


def _get_local_gdn_conv1d_bias(
    self, ulysses_rank: int, local_key_dim: int, local_value_dim: int
) -> torch.Tensor | None:
    if self.conv1d.bias is None or self.conv1d.bias.shape[0] == 1:
        return self.conv1d.bias
    return _get_local_gdn_qkv_param(
        self.conv1d.bias,
        "conv1d bias",
        self.key_dim,
        self.value_dim,
        local_key_dim,
        local_value_dim,
        ulysses_rank,
    )


def _expand_shared_gdn_conv1d_weight(
    weight: torch.Tensor, local_dim: int
) -> torch.Tensor:
    if weight.shape[0] == local_dim:
        return weight
    if weight.shape[0] == 1:
        return weight.expand(local_dim, *weight.shape[1:]).contiguous()
    raise ValueError(
        f"conv1d weight dim ({weight.shape[0]}) must be 1 or local GDN dim "
        f"({local_dim})."
    )


def _expand_shared_gdn_conv1d_bias(
    bias: torch.Tensor | None, local_dim: int
) -> torch.Tensor | None:
    if bias is None or bias.shape[0] == local_dim:
        return bias
    if bias.shape[0] == 1:
        return bias.expand(local_dim).contiguous()
    raise ValueError(
        f"conv1d bias dim ({bias.shape[0]}) must be 1 or local GDN dim ({local_dim})."
    )


def _as_gdn_triton_conv1d_weight(weight: torch.Tensor, local_dim: int) -> torch.Tensor:
    if weight.ndim == 3:
        if weight.shape[0] == local_dim:
            return weight.squeeze(1).transpose(-1, -2).contiguous()
        if weight.shape[0] == 1:
            weight = weight.expand(local_dim, *weight.shape[1:])
            return weight.squeeze(1).transpose(-1, -2).contiguous()
    if weight.ndim == 2:
        if weight.shape[0] == local_dim:
            return weight.transpose(-1, -2).contiguous()
        if weight.shape[0] == 1:
            weight = weight.expand(local_dim, weight.shape[1])
            return weight.transpose(-1, -2).contiguous()
        if weight.shape[-1] == local_dim:
            return weight.contiguous()
    raise ValueError(
        "conv1d weight must be depthwise [D, 1, W]/[D, W], shared "
        f"[1, 1, W]/[1, W], or kernel [W, D], got {tuple(weight.shape)} "
        f"for local GDN dim {local_dim}."
    )


def _as_torch_conv1d_weight(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim == 3:
        return weight
    if weight.ndim == 2:
        return weight.unsqueeze(1)
    raise ValueError(f"conv1d weight must be 2D or 3D, got {tuple(weight.shape)}.")


def qwen3_5_gated_deltanet_forward(
    self,
    hidden_states: torch.Tensor,
    cache_params: Any | None = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    # MindSpeed accepts neither cached initial states nor requests for final
    # states. Let Transformers handle its own cache layout and decode kernels.
    if cache_params is not None:
        return self._areal_cached_forward(
            hidden_states,
            cache_params=cache_params,
            attention_mask=attention_mask,
            **kwargs,
        )

    hidden_states = modeling_qwen3_5.apply_mask_to_padding_states(
        hidden_states, attention_mask
    )

    batch_size, local_seq_len, _ = hidden_states.shape
    mixed_qkv = self.in_proj_qkv(hidden_states)
    z = self.in_proj_z(hidden_states).reshape(
        batch_size, local_seq_len, -1, self.head_v_dim
    )
    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    ulysses_size = get_ulysses_sequence_parallel_world_size()
    use_ulysses = ulysses_size > 1
    if use_ulysses:
        ulysses_rank = get_ulysses_sequence_parallel_rank()
        if self.num_k_heads % ulysses_size != 0 or self.num_v_heads % ulysses_size != 0:
            raise ValueError(
                f"Ulysses SP size ({ulysses_size}) must divide num_k_heads "
                f"({self.num_k_heads}) and num_v_heads ({self.num_v_heads}) "
                "for Qwen3.5 GatedDeltaNet."
            )
        local_num_k_heads = self.num_k_heads // ulysses_size
        local_num_v_heads = self.num_v_heads // ulysses_size
        local_key_dim = self.head_k_dim * local_num_k_heads
        local_value_dim = self.head_v_dim * local_num_v_heads

        q_proj, k_proj, v_proj = torch.split(
            mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1
        )
        q_proj = q_proj.reshape(
            batch_size, local_seq_len, self.num_k_heads, self.head_k_dim
        )
        k_proj = k_proj.reshape(
            batch_size, local_seq_len, self.num_k_heads, self.head_k_dim
        )
        v_proj = v_proj.reshape(
            batch_size, local_seq_len, self.num_v_heads, self.head_v_dim
        )
        q_proj = gather_seq_scatter_heads(q_proj, seq_dim=1, head_dim=2)
        k_proj = gather_seq_scatter_heads(k_proj, seq_dim=1, head_dim=2)
        v_proj = gather_seq_scatter_heads(v_proj, seq_dim=1, head_dim=2)

        b = b.reshape(batch_size, local_seq_len, self.num_v_heads)
        a = a.reshape(batch_size, local_seq_len, self.num_v_heads)
        b = gather_seq_scatter_heads(b, seq_dim=1, head_dim=2)
        a = gather_seq_scatter_heads(a, seq_dim=1, head_dim=2)

        mixed_qkv = torch.cat(
            [
                q_proj.reshape(batch_size, q_proj.shape[1], local_key_dim),
                k_proj.reshape(batch_size, k_proj.shape[1], local_key_dim),
                v_proj.reshape(batch_size, v_proj.shape[1], local_value_dim),
            ],
            dim=-1,
        )
    else:
        ulysses_rank = 0
        local_num_k_heads = self.num_k_heads
        local_num_v_heads = self.num_v_heads
        local_key_dim = self.key_dim
        local_value_dim = self.value_dim

    gdn_seq_len = mixed_qkv.shape[1]
    cu_seqlens = _maybe_append_padded_total(
        _get_gdn_cu_seqlens(kwargs, hidden_states.device), gdn_seq_len
    )

    conv_weight = self.conv1d.weight
    conv_bias = self.conv1d.bias
    if use_ulysses:
        conv_weight = _get_local_gdn_conv1d_weight(
            self,
            ulysses_rank,
            local_key_dim,
            local_value_dim,
        )
        conv_bias = _get_local_gdn_conv1d_bias(
            self,
            ulysses_rank,
            local_key_dim,
            local_value_dim,
        )

    local_conv_dim = local_key_dim * 2 + local_value_dim
    causal_conv = _NPU_GDN_CAUSAL_CONV1D
    if causal_conv is not None:
        try:
            triton_conv_weight = _as_gdn_triton_conv1d_weight(
                conv_weight, local_conv_dim
            )
            triton_conv_bias = _expand_shared_gdn_conv1d_bias(conv_bias, local_conv_dim)
            mixed_qkv, _ = causal_conv(
                x=mixed_qkv,
                weight=triton_conv_weight,
                bias=triton_conv_bias,
                activation=self.activation,
                initial_state=None,
                output_final_state=False,
                cu_seqlens=cu_seqlens,
            )
        except NotImplementedError:
            causal_conv = None
    if causal_conv is None:
        # Unsegmented conv1d would read tokens from the previous sample.
        if cu_seqlens is not None and cu_seqlens.numel() > 2:
            raise RuntimeError(
                "Packed Qwen3.5 GDN requires a sequence-aware causal_conv1d. "
                "Check the Triton kernel import and unset AREAL_DISABLE_NPU_GDN_CAUSAL_CONV1D."
            )
        torch_conv_weight = _expand_shared_gdn_conv1d_weight(
            conv_weight, local_conv_dim
        )
        torch_conv_bias = _expand_shared_gdn_conv1d_bias(conv_bias, local_conv_dim)
        mixed_qkv_t = mixed_qkv.transpose(1, 2)
        mixed_qkv = F.conv1d(
            mixed_qkv_t,
            weight=_as_torch_conv1d_weight(torch_conv_weight),
            bias=torch_conv_bias,
            padding=self.conv_kernel_size - 1,
            groups=local_conv_dim,
        )[:, :, :gdn_seq_len]
        mixed_qkv = F.silu(mixed_qkv).transpose(1, 2)

    query, key, value = torch.split(
        mixed_qkv, [local_key_dim, local_key_dim, local_value_dim], dim=-1
    )
    query = query.reshape(batch_size, gdn_seq_len, local_num_k_heads, self.head_k_dim)
    key = key.reshape(batch_size, gdn_seq_len, local_num_k_heads, self.head_k_dim)
    value = value.reshape(batch_size, gdn_seq_len, local_num_v_heads, self.head_v_dim)

    beta = b.sigmoid()
    if use_ulysses:
        v_head_offset = ulysses_rank * local_num_v_heads
        v_head_slice = slice(v_head_offset, v_head_offset + local_num_v_heads)
        g = -self.A_log[v_head_slice].float().exp() * F.softplus(
            a.float() + self.dt_bias[v_head_slice]
        )
    else:
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

    if self.num_v_heads // self.num_k_heads > 1:
        repeats = self.num_v_heads // self.num_k_heads
        query = query.repeat_interleave(repeats, dim=2)
        key = key.repeat_interleave(repeats, dim=2)

    core_attn_out, _ = self._areal_chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )

    if use_ulysses:
        core_attn_out = gather_heads_scatter_seq(core_attn_out, head_dim=2, seq_dim=1)

    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    core_attn_out = self.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, local_seq_len, -1)
    return self.out_proj(core_attn_out)


def apply() -> None:
    """Bind the Transformers 5.19 dense and MoE training paths to MindSpeed."""
    global _NPU_GDN_CAUSAL_CONV1D
    if modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward is qwen3_5_gated_deltanet_forward:
        return

    # Install the L2Norm patch before MindSpeed binds the GDN operators.
    import areal.engine.megatron_utils.triton_l2norm_patch  # noqa: F401, I001
    from mindspeed.core.ssm.gdn_backend import load_gdn_operators

    from areal.engine.megatron_utils.mindspeed_gdn_patch import (
        ensure_mindspeed_gdn_native_kkt,
    )

    ensure_mindspeed_gdn_native_kkt()
    chunk_gated_delta_rule = load_gdn_operators().chunk_gated_delta_rule

    if os.environ.get("AREAL_DISABLE_NPU_GDN_CAUSAL_CONV1D") != "1":
        try:
            from areal.engine.fsdp_utils.gdn_triton.causal_conv1d import causal_conv1d
        except ImportError as exc:
            logger.warning(
                "NPU GDN causal_conv1d unavailable. Only unpacked inputs can "
                "use torch conv1d. Import failed with %s",
                exc,
            )
        else:
            _NPU_GDN_CAUSAL_CONV1D = causal_conv1d

    for cls in (
        modeling_qwen3_5.Qwen3_5GatedDeltaNet,
        modeling_qwen3_5_moe.Qwen3_5MoeGatedDeltaNet,
    ):
        cls._areal_chunk_gated_delta_rule = staticmethod(chunk_gated_delta_rule)
        cls._areal_cached_forward = cls.forward
        cls.forward = qwen3_5_gated_deltanet_forward

    modeling_qwen3_5.Qwen3_5RMSNorm = NpuQwen3_5RMSNorm
    modeling_qwen3_5.apply_rotary_pos_emb = npu_apply_rotary_pos_emb_qwen3_5
    modeling_qwen3_5.Qwen3_5MLP.forward = npu_swiglu_forward
    logger.info("Patched Qwen3.5 and Qwen3.5 MoE GDN training with MindSpeed.")


apply()
