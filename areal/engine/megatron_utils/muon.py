# SPDX-License-Identifier: Apache-2.0
"""Accumulated-momentum Muon updates on MCore's layer-wise owners."""

from __future__ import annotations

import math
import re
from typing import Any

import torch
import torch.distributed as dist

from areal.api.cli_args import MuonOptimizerConfig


def muon_param_overrides(
    config: Any, model: list, options: MuonOptimizerConfig
) -> dict:
    """Build decay and LR groups before MCore assigns scalar AdamW parameters."""
    from megatron.core.optimizer.optimizer_config import ParamKey, ParamPredicate

    # MCore validates optimizer overrides *before* it adds its own Adam
    # routing. Use the flag read by its nonlinear/embedding predicate.
    for chunk in model:
        for name, p in chunk.named_parameters():
            if (
                p.requires_grad
                and p.ndim == 2
                and (
                    name.endswith(".bias")
                    or "embedding" in name
                    or "output_layer" in name
                )
            ):
                p.is_embedding_or_output_parameter = True

    no_decay = ParamKey(
        name="*.bias",
        attr=("_no_weight_decay", "no_weight_decay"),
        predicate=ParamPredicate(
            name="skip_vectors",
            fn=lambda p: p.ndim == 1 and not options.weight_decay_norm_params,
        ),
    )
    overrides = {no_decay: {"wd_mult": 0.0}}
    if options.lr_scale_patterns:
        # MCore 0.19 schedules from max_lr/min_lr, ignoring lr_mult.
        overrides[ParamKey(name=tuple(options.lr_scale_patterns))] = {
            "max_lr": config.lr * options.lr_scale,
            "min_lr": config.min_lr * options.lr_scale,
        }
    return overrides


def _layout(
    name: str, rows: int, cfg: Any, options: MuonOptimizerConfig
) -> tuple[int, ...]:
    """Row widths within one head, or within one unheaded matrix."""
    if "visual." in name or "vision." in name:
        return ()
    if options.split_linear_fc1 and re.search(r"(?:^|\.)linear_fc1\.weight\d*$", name):
        if rows % 2:
            raise ValueError(f"Expected paired gate/up rows in {name}, got {rows}")
        return (rows // 2, rows // 2)
    if not options.split_head:
        return ()
    if name.endswith("linear_qkv.weight"):
        heads = cfg.num_attention_heads
        groups = getattr(cfg, "num_key_value_heads", None) or heads
        dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // heads
        if rows != (heads + 2 * groups) * dim:
            raise ValueError(f"Invalid fused QKV layout for {name}: {rows} rows")
        return (dim,)
    if name.endswith(("linear_q_up_proj.weight", "linear_q_proj.weight")) and hasattr(
        cfg, "qk_nope_head_dim"
    ):
        widths = (cfg.qk_nope_head_dim, cfg.qk_rope_head_dim)
    elif name.endswith("linear_kv_up_proj.weight"):
        widths = (cfg.qk_nope_head_dim, cfg.v_head_dim)
    elif name.endswith("linear_kv_down_proj.weight"):
        widths = (cfg.kv_lora_rank, cfg.qk_rope_head_dim)
        if sum(widths) != rows:
            raise ValueError(f"Invalid KV down projection {name}: {rows} rows")
        return widths
    elif name.endswith("self_attention.in_proj.weight") and hasattr(cfg, "no_kda_lora"):
        if not cfg.no_kda_lora:
            raise ValueError("KDA head splitting requires no_kda_lora=True")
        dim = (
            getattr(cfg, "kv_channels", None)
            or getattr(cfg, "head_dim", None)
            or cfg.v_head_dim
        )
        widths = (dim,) * 5
    else:
        return ()
    if rows != cfg.num_attention_heads * sum(widths):
        raise ValueError(
            f"Invalid head layout for {name}: {rows} rows, widths={widths}"
        )
    return widths


def _ns(x: torch.Tensor, options: MuonOptimizerConfig, lr: float) -> torch.Tensor:
    """Arc uses BF16 throughout NS, including the final per-block LR multiply."""
    rows, cols = x.shape[-2:]
    if rows > cols:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(options.num_ns_steps):
        gram = x @ x.mT
        polynomial = -4.775 * gram + (2.0315 * gram) @ gram
        del gram
        x = 3.4445 * x + polynomial @ x
        del polynomial
    if options.matched_adamw_rms:
        lr *= math.sqrt(max(rows, cols)) * options.matched_adamw_rms
    x.mul_(-lr)
    return x.mT if rows > cols else x


def _update(
    x: torch.Tensor, widths: tuple[int, ...], options: MuonOptimizerConfig, lr: float
) -> torch.Tensor:
    if not widths:
        return _ns(x, options, lr)
    if len(set(widths)) == 1:
        return _ns(x.reshape(-1, widths[0], x.size(1)), options, lr).reshape_as(x)
    heads = x.reshape(-1, sum(widths), x.size(1))
    parts = [_ns(part.contiguous(), options, lr) for part in heads.split(widths, dim=1)]
    return torch.cat(parts, dim=1).reshape_as(x)


def _tp_update(
    x: torch.Tensor,
    name: str,
    cfg: Any,
    options: MuonOptimizerConfig,
    lr: float,
    group: Any,
    axis: int,
) -> torch.Tensor:
    # Gather before NS. A row-sharded FC1 stores [gate_i, up_i] on each rank.
    sharded = axis in (0, 1) and group is not None and group.size() > 1
    paired = (
        options.split_linear_fc1
        and sharded
        and axis == 0
        and "linear_fc1.weight" in name
    )
    if sharded:
        shards = [torch.empty_like(x) for _ in range(group.size())]
        dist.all_gather(shards, x.contiguous(), group=group)
        if paired:
            shards = [s.view(2, -1, s.size(1)) for s in shards]
            x = torch.cat(shards, dim=1).flatten(0, 1)
        else:
            x = torch.cat(shards, dim=axis)
        del shards
    out = _update(x, _layout(name, x.size(0), cfg, options), options, lr)
    if not sharded:
        return out
    if paired:
        return (
            out.view(2, -1, out.size(1))
            .chunk(group.size(), dim=1)[group.rank()]
            .flatten(0, 1)
        )
    return out.chunk(group.size(), dim=axis)[group.rank()]


class MuonMatrixUpdate:
    """The same FP32 master update for resident weights and reusable CUDA slots."""

    def __init__(self, model: list, text_config: Any, options: MuonOptimizerConfig):
        self.names = {
            p: name
            for chunk in model
            for name, p in chunk.named_parameters()
            if p.requires_grad
        }
        self.text_config = text_config
        self.options = options

    def checkpoint_settings(self) -> dict[str, Any]:
        return {
            "update": "accumulated_bf16_ns",
            "split_head": self.options.split_head,
            "split_linear_fc1": self.options.split_linear_fc1,
            "matched_adamw_rms": self.options.matched_adamw_rms,
            "weight_decay_norm_params": self.options.weight_decay_norm_params,
            "lr_scale": self.options.lr_scale,
            "lr_scale_patterns": list(self.options.lr_scale_patterns),
        }

    def __call__(
        self,
        param: torch.Tensor,
        master: torch.Tensor,
        momentum: torch.Tensor,
        grad: torch.Tensor,
        group: dict,
        pg_collection: Any,
    ) -> None:
        # Keep identity/partition metadata on the original tensor. Staging buffers
        # are reused across unrelated shapes and must never own that metadata.
        lr, mu = group["lr"], group["momentum"]
        momentum.mul_(mu).add_(grad)
        x = (
            grad.add(momentum, alpha=mu) if self.options.use_nesterov else momentum
        ).bfloat16()
        tp = None
        if pg_collection is not None:
            tp = (
                pg_collection.expt_tp
                if getattr(param, "expert_tp", False)
                else pg_collection.tp
            )
        delta = _tp_update(
            x,
            self.names[param],
            self.text_config,
            self.options,
            lr,
            tp,
            getattr(param, "partition_dim", -1),
        )
        master.mul_(1 - lr * group["weight_decay"]).add_(delta)


@torch.no_grad()
def _muon_step(self: Any, closure=None):
    loss = None
    if closure is not None:
        with torch.enable_grad():
            loss = closure()
    for group in self.param_groups:
        self._init_group(group)
        for p in group["params"]:
            if p.grad is not None:
                self.matrix_update(
                    p,
                    p,
                    self.state[p]["momentum_buffer"],
                    p.grad,
                    group,
                    self.pg_collection,
                )
    return loss


def bind_muon(
    optimizer: Any, model: list, text_config: Any, options: MuonOptimizerConfig
) -> None:
    """Keep MCore's sharding, BF16 wrappers, checkpoint tensors and AdamW leaves."""
    from megatron.core.optimizer.emerging_optimizers import TensorParallelMuon

    update = MuonMatrixUpdate(model, text_config, options)
    for wrapper in optimizer.chained_optimizers:
        base = wrapper.optimizer
        if not isinstance(base, TensorParallelMuon):
            continue
        for params, masters in zip(
            wrapper.float16_groups, wrapper.fp32_from_float16_groups, strict=True
        ):
            for param, master in zip(params, masters, strict=True):
                update.names[master] = update.names[param]
        base.matrix_update = update
        base.step = _muon_step.__get__(base)
