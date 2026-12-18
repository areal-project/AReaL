# SPDX-License-Identifier: Apache-2.0

"""Shared Actor and Rollout layout types and native backend notation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields
from functools import cached_property

from ._validation import integer


@dataclass(frozen=True)
class ParallelLayout:
    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1

    def __post_init__(self) -> None:
        for item in fields(self):
            integer(item.name, getattr(self, item.name), minimum=1)

    @property
    def world_size(self) -> int:
        return self.dp * self.tp * self.pp * self.cp


def _dimensions(text: str, allowed: str) -> dict[str, int]:
    pairs = re.findall(r"([a-z])(\d+)", text)
    if not pairs or "".join(k + v for k, v in pairs) != text:
        raise ValueError("Use native backend:parallelism notation")
    if len(dict(pairs)) != len(pairs) or set(dict(pairs)) - set(allowed):
        raise ValueError("Repeated or unsupported parallel dimension")
    result = {k: int(v) for k, v in pairs}
    for name, value in result.items():
        integer(name, value, minimum=1)
    return result


def parse_actor_parallel(backend: str) -> tuple[int, int, int, int]:
    """Return Megatron (DP, TP, PP, CP) for dense Transformer layouts."""
    text = backend.lower().replace(" ", "")
    if not text.startswith("megatron:"):
        raise ValueError("Elastic evaluation supports Megatron Actors")
    dims = _dimensions(text.split(":", 1)[1], "dtpc")
    return tuple(dims.get(k, 1) for k in "dtpc")  # type: ignore[return-value]


@dataclass(frozen=True)
class ExecutionConfig:
    """Candidate layout pair using AReaL's native backend:parallelism syntax."""

    actor_backend: str
    rollout_backend: str
    actor_n_mbs: int | None = None
    actor_max_tokens_per_mb: int | None = None
    actor_pad_to_maximum: bool = False
    sglang_max_running_requests: int | None = None
    sglang_mem_fraction_static: float | None = None
    sglang_max_prefill_tokens: int = 16384

    @cached_property
    def actor_parallel(self) -> tuple[int, int, int, int]:
        return parse_actor_parallel(self.actor_backend)

    @cached_property
    def rollout_parallel(self) -> tuple[int, int, int]:
        text = self.rollout_backend.lower().replace(" ", "")
        if not text.startswith("sglang:"):
            raise ValueError("Elastic evaluation supports SGLang rollouts")
        dims = _dimensions(text.split(":", 1)[1], "dtp")
        return dims.get("d", 1), dims.get("t", 1), dims.get("p", 1)

    def __post_init__(self) -> None:
        _ = self.actor_parallel, self.rollout_parallel
        for name in (
            "actor_n_mbs",
            "actor_max_tokens_per_mb",
            "sglang_max_running_requests",
        ):
            val = getattr(self, name)
            if val is not None:
                integer(name, val, minimum=1)
        integer("sglang_max_prefill_tokens", self.sglang_max_prefill_tokens, minimum=1)
        if self.sglang_mem_fraction_static is not None and (
            not math.isfinite(self.sglang_mem_fraction_static)
            or not 0 < self.sglang_mem_fraction_static <= 1
        ):
            raise ValueError("sglang_mem_fraction_static must be in (0, 1]")

    @property
    def rollout_replicas(self) -> int:
        return self.rollout_parallel[0]

    @property
    def rollout_tp(self) -> int:
        return self.rollout_parallel[1]

    @property
    def rollout_pp(self) -> int:
        return self.rollout_parallel[2]

    @property
    def actor_gpus(self) -> int:
        return math.prod(self.actor_parallel)

    @property
    def rollout_gpus(self) -> int:
        return math.prod(self.rollout_parallel)


def _tp_sizes(model, node: int) -> list[int]:
    return [
        tp
        for tp in range(1, min(node, model.attention_heads) + 1)
        if model.attention_heads % tp == 0
        and (model.kv_heads % tp == 0 or tp % model.kv_heads == 0)
    ]


def legal_actor_candidates(s_t, profiles, *, max_gpus: int | None = None) -> list[str]:
    from areal.elastic.modeling.profiles import actor_config_and_gpus

    model = profiles.actor_model.model
    current = parse_actor_parallel(s_t.actor_backend)
    out = [s_t.actor_backend]
    budget = s_t.gpu_pool - 1 if max_gpus is None else max_gpus
    node = s_t.gpus_per_node
    tps = _tp_sizes(model, node)
    for pp in range(1, min(budget, model.layers) + 1):
        cfg, _ = actor_config_and_gpus(profiles, f"megatron:p{pp}")
        max_dp = s_t.batch_size // (cfg.ppo_n_minibatches * cfg.minimum_microbatches)
        for tp in tps:
            if model.intermediate_size % tp or model.vocab_size % tp:
                continue
            for cp in range(1, node // tp + 1):
                if node % (tp * cp):
                    continue
                for dp in range(1, min(budget // (tp * cp * pp), max_dp) + 1):
                    if (dp, tp, pp, cp) != current:
                        out.append(f"megatron:d{dp}t{tp}p{pp}c{cp}")
    return out


def legal_rollout_candidates(
    s_t, profiles, cur_exec: ExecutionConfig, *, exact_gpus: int | None = None
) -> list[tuple[int, int, int]]:
    model = profiles.rollout_model.model
    cur_r = cur_exec.rollout_parallel
    out = [cur_r] if exact_gpus is None or math.prod(cur_r) == exact_gpus else []
    budget = s_t.gpu_pool - 1 if exact_gpus is None else exact_gpus
    node = s_t.gpus_per_node
    for tp in _tp_sizes(model, node):
        for pp in range(1, min(budget // tp, model.layers) + 1):
            if pp == 1 and node % tp:
                continue
            if exact_gpus is not None:
                reps, remaining = divmod(exact_gpus, tp * pp)
                if remaining == 0 and (reps, tp, pp) != cur_r:
                    out.append((reps, tp, pp))
                continue
            if not any(
                pp % n == 0 and tp * (pp // n) <= min(node, s_t.gpu_pool - start)
                for n, start in enumerate(range(0, s_t.gpu_pool, node), 1)
            ):
                continue
            for reps in range(1, budget // (tp * pp) + 1):
                cand = (reps, tp, pp)
                if cand != cur_r:
                    out.append(cand)
    return out
