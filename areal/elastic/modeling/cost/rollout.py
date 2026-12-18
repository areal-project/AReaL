# SPDX-License-Identifier: Apache-2.0

"""SGLang Rollout iteration roofline and KV memory budget."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import lru_cache

from areal.elastic.layout import ExecutionConfig

from ..architecture import ModelShape
from ..contracts import Hardware, InferenceRates, RolloutConfig, ServiceSlice


def supports_layout(model: ModelShape, config: RolloutConfig) -> bool:
    tp = config.tp
    return (
        model.attention_heads % tp == 0
        and (model.kv_heads % tp == 0 or tp % model.kv_heads == 0)
        and config.pp <= model.layers
    )


@lru_cache(maxsize=256)
def memory_per_rank(model: ModelShape, config: RolloutConfig) -> tuple[float, float]:
    layers = math.ceil(model.layers / config.pp)
    attn = model.attention_parameters_per_rank(config.tp)
    mlp = model.mlp_parameters_per_layer / config.tp
    norms = model.layer_norm_parameters
    heads = 1 if config.pp > 1 or model.tied_embeddings else 2
    weights = (
        layers * (attn + mlp + norms) + heads * model.head_parameters / config.tp
    ) * config.weight_bytes
    kv = (
        2
        * layers
        * model.full_attention_fraction
        * max(1.0, model.kv_heads / config.tp)
        * model.head_dim
        * config.kv_bytes
    )
    return weights, kv


def iteration_cost(
    model: ModelShape,
    hardware: Hardware,
    rates: InferenceRates,
    config: RolloutConfig,
    slices: tuple[ServiceSlice, ...],
    kv_after: int,
    *,
    _decode_lines: list[tuple[float, float]] | None = None,
) -> tuple[float, float]:
    m, h, r, tp, pp = model, hardware, rates, config.tp, config.pp
    tokens = sum(s.query_tokens for s in slices)
    pairs = sum(s.attention_pairs for s in slices)
    emitted = sum(s.emit_token for s in slices)
    pair_flops = m.attention_flops_per_pair(m.layers)
    linear_flops = (
        2
        * tokens
        * m.layers
        * (m.attention_parameters_per_layer + m.mlp_parameters_per_layer)
        + 2 * emitted * m.head_parameters
    ) / tp
    attn_flops = (pair_flops * pairs + m.recurrent_flops_per_token * tokens) / tp
    compute = linear_flops / (h.bf16_tflops * 1e12 * r.dense) + attn_flops / (
        h.bf16_tflops * 1e12 * r.attention
    )

    weights, kv_width = memory_per_rank(m, config)
    w_bytes = (
        m.total_parameters * config.weight_bytes / tp
        if pp == 1 and tp <= m.kv_heads
        else weights * pp
    )
    kv_traffic = (sum(s.context_tokens for s in slices) + tokens) * kv_width * pp
    state_bytes = m.state_bytes_per_sequence(tp, pp)
    kv_traffic += 2 * state_bytes * pp * len(slices)
    act_bytes = tokens * m.layers * m.hidden_size * config.weight_bytes * 24 / tp
    memory = (w_bytes + kv_traffic + act_bytes) / (h.hbm_gbps * 1e9 * r.hbm)

    network = 0.0
    payload = tokens * m.hidden_size * config.weight_bytes
    if tp > 1:
        remote = tp > h.gpus_per_node
        bw = (h.inter_node_gbps if remote else h.intra_node_gbps) * 1e9 * r.network
        lat = (h.inter_latency_us if remote else h.intra_latency_us) * 1e-6
        network += (
            m.layers
            * r.collectives_per_layer
            * (2 * (tp - 1) / tp * payload / bw + (tp - 1) * lat)
        )
    if pp > 1:
        remote = tp * pp > h.gpus_per_node
        bw = (h.inter_node_gbps if remote else h.intra_node_gbps) * 1e9 * r.network
        lat = (h.inter_latency_us if remote else h.intra_latency_us) * 1e-6
        network += (pp - 1) * (payload / tp / bw + lat)

    launch = m.layers * r.launch_seconds
    seconds = max(compute, memory) + network + launch
    if _decode_lines is not None:
        fixed = network + launch
        _decode_lines.extend(
            (
                (
                    compute + fixed,
                    pair_flops
                    * len(slices)
                    / tp
                    / (h.bf16_tflops * 1e12 * r.attention),
                ),
                (
                    memory + fixed,
                    len(slices) * kv_width * pp / (h.hbm_gbps * 1e9 * r.hbm),
                ),
            )
        )
    lower_bound = (
        m.total_parameters * config.weight_bytes / tp + kv_after * kv_width
        if pp == 1 and tp <= m.kv_heads
        else weights + kv_after * kv_width
    )
    return seconds, lower_bound + config.max_batch_sequences * state_bytes


@dataclass(frozen=True)
class ExpertRolloutModel:
    model: ModelShape
    hardware: Hardware
    rates: InferenceRates
    runtime_revision: str

    def step_seconds(
        self,
        config: RolloutConfig,
        kv_tokens: int,
        ready_requests: tuple[ServiceSlice, ...],
    ) -> float:
        return self._checked_cost(config, kv_tokens, tuple(ready_requests))[0]

    def _checked_cost(self, config, kv_tokens, slices, decode_lines=None):
        tokens = sum(s.query_tokens for s in slices)
        kv_after = kv_tokens + tokens
        if config.prefill_chunk_tokens is not None:
            token_overflow = sum(
                s.query_tokens for s in slices if s.kind == "prefill"
            ) > min(config.max_batch_tokens, config.prefill_chunk_tokens)
        else:
            token_overflow = tokens > config.max_batch_tokens
        if (
            len(slices) > config.max_batch_sequences
            or token_overflow
            or kv_after > config.kv_capacity_tokens
        ):
            raise ValueError("Service batch exceeds sequence/token/KV limit")
        if not supports_layout(self.model, config):
            raise ValueError("Model dimensions do not divide the SGLang layout")
        seconds, lower = iteration_cost(
            self.model,
            self.hardware,
            self.rates,
            config,
            slices,
            kv_after,
            _decode_lines=decode_lines,
        )
        if lower > self.hardware.memory_gb * 1e9 * config.mem_fraction_static:
            raise ValueError("Rollout memory exceeds static HBM budget")
        return seconds, lower

    @lru_cache(maxsize=2048)
    def decode_cost_lines(self, config: RolloutConfig, width: int):
        """Time as a function of mean context, and maximum KV before this step."""
        slices = (ServiceSlice("", 0, 1, "decode", True),) * width
        lines = []
        _, lower = self._checked_cost(config, 0, slices, lines)
        _, kv_bytes = memory_per_rank(self.model, config)
        cap = config.kv_capacity_tokens - width
        if kv_bytes:
            free_bytes = (
                self.hardware.memory_gb * 1e9 * config.mem_fraction_static - lower
            )
            cap = min(cap, math.floor(free_bytes / kv_bytes))
        return lines[0], lines[1], cap

    def decode_interval(self, config, kv_tokens, slices, max_steps):
        if max_steps == 1:
            return self.step_seconds(config, kv_tokens, slices), 0.0, 1
        lines: list[tuple[float, float]] = []
        first, lower = self._checked_cost(config, kv_tokens, slices, lines)
        width = len(slices)
        _, kv_width = memory_per_rank(self.model, config)
        room = self.hardware.memory_gb * 1e9 * config.mem_fraction_static - lower
        steps = min(max_steps, (config.kv_capacity_tokens - kv_tokens) // width)
        step_bytes = 2 * width * kv_width
        if step_bytes > 0:
            steps = min(steps, 1 + math.floor(max(0.0, room) / step_bytes))
        base, slope = max(lines)
        for ob, os in lines:
            if os > slope:
                steps = min(steps, max(1, math.ceil((base - ob) / (os - slope))))
        return first, slope, steps


def rollout_config(
    template: RolloutConfig,
    rollout_model: ExpertRolloutModel,
    candidate: ExecutionConfig,
) -> RolloutConfig:
    config = replace(
        template,
        replicas=candidate.rollout_replicas,
        tp=candidate.rollout_tp,
        pp=candidate.rollout_pp,
        max_batch_sequences=candidate.sglang_max_running_requests
        or template.max_batch_sequences,
        max_batch_tokens=candidate.sglang_max_prefill_tokens,
        mem_fraction_static=(
            candidate.sglang_mem_fraction_static
            if candidate.sglang_mem_fraction_static is not None
            else template.mem_fraction_static
        ),
    )
    if not supports_layout(rollout_model.model, config):
        raise ValueError("Model dimensions do not divide the SGLang layout")
    weights, kv_bytes = memory_per_rank(rollout_model.model, config)
    avail = (
        rollout_model.hardware.memory_gb * 1e9 * config.mem_fraction_static - weights
    )
    avail -= config.max_batch_sequences * rollout_model.model.state_bytes_per_sequence(
        config.tp, config.pp
    )
    cap = math.floor(avail / kv_bytes)
    if cap <= 0:
        raise ValueError("SGLang weights exhaust static memory budget")
    return replace(config, kv_capacity_tokens=cap)


def __getattr__(name: str):
    """Resolve historical scheduler imports on demand."""
    if name in {
        "_SGLANG",
        "SGLANG_SCHEDULER",
        "ReplicaSimState",
        "SGLangScheduler",
        "SimCall",
        "schedule_replica_step",
    }:
        from areal.elastic.replay import sglang_sim

        return getattr(sglang_sim, "SGLANG_SCHEDULER" if name == "_SGLANG" else name)
    raise AttributeError(name)
