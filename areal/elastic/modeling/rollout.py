# SPDX-License-Identifier: Apache-2.0

"""SGLang Rollout iteration roofline, KV memory budget, and SLO capacity probing."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace
from functools import lru_cache
from heapq import heapify, heappop, heappush
from itertools import count

from .contracts import Hardware, InferenceRates, ModelShape, RolloutConfig, ServiceSlice
from .sglang_sim import (
    SGLANG_SCHEDULER,
    ReplicaSimState,
    SGLangScheduler,
    SimCall,
    schedule_replica_step,
)
from .workload import ExecutionConfig, Request

_SGLANG = SGLANG_SCHEDULER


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
    norms = 2 * model.hidden_size + 2 * model.head_dim
    heads = 1 if config.pp > 1 or model.tied_embeddings else 2
    weights = (
        layers * (attn + mlp + norms) + heads * model.head_parameters / config.tp
    ) * config.weight_bytes
    kv = (
        2
        * layers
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
    attn_flops = pair_flops * pairs / tp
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
    return seconds, lower_bound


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
    cap = math.floor(avail / kv_bytes)
    if cap <= 0:
        raise ValueError("SGLang weights exhaust static memory budget")
    return replace(config, kv_capacity_tokens=cap)


def offered_fraction(
    forecast,
    rc: RolloutConfig,
    rollout_model: ExpertRolloutModel,
    scheduler: SGLangScheduler,
    slo,
    concurrency: int,
) -> float:
    shapes = {e.episode_id: e.turns for e in forecast.episodes}
    offered = {e.episode_id: e.available_at for e in forecast.episodes}
    end = forecast.input_closes_at
    arrivals, waiting, active = deque(), {}, set()
    replicas = {i: ReplicaSimState.for_config(rc) for i in range(rc.replicas)}
    events, serial = [], count(len(offered))
    passed = 0
    routing_dirty = True

    def push(at, kind, payload=None):
        heappush(events, (at, next(serial), kind, payload))

    offers = enumerate(sorted(offered.items(), key=lambda item: item[1]))

    def push_next_offer():
        item = next(offers, None)
        if item is not None:
            idx, (key, at) = item
            heappush(events, (at, idx, "arrival", (key, at)))

    push_next_offer()
    push(end, "end")

    while events:
        now = events[0][0]
        while events and events[0][0] == now:
            _, _, kind, payload = heappop(events)
            if kind == "arrival":
                arrivals.append(payload)
                push_next_offer()
            elif kind == "tool":
                key, idx = payload
                routing_dirty = True
                turn = shapes[key][idx]
                waiting[key] = SimCall(
                    key,
                    idx,
                    next(serial),
                    now,
                    Request(f"turn-{idx}", turn.input_tokens, turn.output_tokens),
                )
            elif kind in ("tokens", "pp_tick"):
                if kind == "pp_tick":
                    rid = payload
                    items = replicas[rid].pipeline.finish_tick()  # type: ignore[union-attr]
                else:
                    rid, items = payload
                rep = replicas[rid]
                rep.busy = False
                for (key, _), item in items:
                    call = rep.rows[key]
                    rep.tracked_kv += item.query_tokens
                    if item.kind == "prefill":
                        call.prefilled += item.query_tokens
                        if not item.emit_token:
                            call.slot = None
                            if rep.pipeline is not None:
                                rep.pipeline.pending_chunks += 1
                    if not item.emit_token:
                        continue
                    if call.generated == 0:
                        call.first = now
                    call.generated += 1
                    if call.generated != call.request.output_tokens:
                        continue
                    rep.tracked_reserved -= (
                        call.request.input_tokens + call.request.output_tokens - 1
                    )
                    rep.tracked_kv -= call.kv_tokens
                    del rep.rows[key]
                    routing_dirty = True
                    if call.index == 0:
                        ttft = call.first - offered[key]  # type: ignore[operator]
                        tpot = (now - call.first) / max(1, call.generated - 1)  # type: ignore[operator]
                        passed += ttft <= slo.ttft_seconds and tpot <= slo.tpot_seconds
                    turn = shapes[key][call.index]
                    if turn.tool_seconds is None:
                        active.remove(key)
                    else:
                        push(now + turn.tool_seconds, "tool", (key, call.index + 1))
        if now >= end or not (events or arrivals or active):
            break
        while arrivals and len(active) < concurrency:
            key, at = arrivals.popleft()
            active.add(key)
            routing_dirty = True
            t0 = shapes[key][0]
            waiting[key] = SimCall(
                key,
                0,
                next(serial),
                at,
                Request("turn-0", t0.input_tokens, t0.output_tokens),
            )
        if routing_dirty:
            for key, call in tuple(waiting.items()):
                rid = scheduler.choose_replica(rc, call, replicas)
                if rid is not None:
                    replicas[rid].rows[key] = waiting.pop(key)
                    if replicas[rid].pipeline is not None:
                        replicas[rid].pipeline.pending_fresh += 1  # type: ignore[operator]
                    replicas[rid].tracked_reserved += (
                        call.request.input_tokens + call.request.output_tokens - 1
                    )
            routing_dirty = False
        for rid, rep in replicas.items():
            step_evt = schedule_replica_step(
                rep, rc, rollout_model, scheduler, now, strict_batch=True
            )
            if step_evt is not None:
                ev_kind, fire_at, items = step_evt
                push(fire_at, ev_kind, rid if ev_kind == "pp_tick" else (rid, items))
        if rc.pp == 1:
            boundary = end
            spans = []
            for idx, (when, _, kind, payload) in enumerate(events):
                if kind == "tokens":
                    rid, items = payload
                    span = replicas[rid].decode_span
                    if span is not None and span.resident_count == len(
                        replicas[rid].rows
                    ):
                        spans.append((idx, rid, span, items))
                        boundary = min(boundary, span.end(span.limit))
                        continue
                boundary = min(boundary, when)
            moved = []
            for idx, rid, span, items in spans:
                steps = span.steps_before(boundary)
                if steps:
                    replicas[rid].tracked_kv += steps * len(items)
                    for (key, _), _ in items:
                        replicas[rid].rows[key].generated += steps
                    moved.append((span.end(steps), rid, idx))
                    span.first_end = span.end(steps + 1)
                    span.first_seconds += steps * span.increment
                    span.limit -= steps
            if moved:
                for _, rid, idx in sorted(moved):
                    events[idx] = (
                        replicas[rid].decode_span.first_end,  # type: ignore[union-attr]
                        next(serial),
                        "tokens",
                        events[idx][3],
                    )
                heapify(events)
    return passed / len(offered)
