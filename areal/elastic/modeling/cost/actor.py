# SPDX-License-Identifier: Apache-2.0

"""Megatron Actor training roofline, 1F1B pipeline, peak HBM, and publication models."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, replace

from areal.elastic.layout import ExecutionConfig, ParallelLayout

from ..architecture import ModelShape
from ..contracts import ActorConfig, Hardware, positive
from .packing import Microbatch, WorkloadStats, plan_workload
from .rollout import memory_per_rank


class ActorMemoryRejected(ValueError):
    """The declared Actor recipe cannot safely train this completed batch."""


@dataclass(frozen=True)
class Efficiency:
    dense: float = 0.45
    attention: float = 0.3
    hbm: float = 0.65
    network: float = 0.65
    kernel_launch_us: float = 5.0

    def __post_init__(self) -> None:
        for item in fields(self):
            val = getattr(self, item.name)
            positive(item.name, val)
            if item.name != "kernel_launch_us" and val > 1:
                raise ValueError(f"{item.name} efficiency exceeds peak")


@dataclass(frozen=True)
class Operators:
    hardware: Hardware
    efficiency: Efficiency = field(default_factory=Efficiency)
    stage_world_size: int | None = None
    cp_rank_span: int | None = None

    def roofline(self, flops: float, moved_bytes: float, kind: str) -> float:
        fraction = getattr(self.efficiency, kind)
        return max(
            flops / (self.hardware.bf16_tflops * 1e12 * fraction),
            self.memory(moved_bytes),
        )

    def memory(self, moved_bytes: float) -> float:
        return moved_bytes / (self.hardware.hbm_gbps * 1e9 * self.efficiency.hbm)

    def collective(
        self,
        payload_bytes: float,
        size: int,
        group: str,
        world: int,
        *,
        allreduce: bool = False,
    ) -> float:
        if size <= 1:
            return 0.0
        span = (
            (self.stage_world_size or world)
            if group == "dp"
            else (world if group == "pp" else (self.cp_rank_span or size))
            if group == "cp"
            else size
        )
        remote = span > self.hardware.gpus_per_node
        peak = (
            self.hardware.inter_node_gbps if remote else self.hardware.intra_node_gbps
        )
        bandwidth = peak * self.efficiency.network
        latency = (
            self.hardware.inter_latency_us if remote else self.hardware.intra_latency_us
        )
        factor = (size - 1) / size * (2 if allreduce else 1)
        return payload_bytes * factor / (bandwidth * 1e9) + latency * 1e-6 * (size - 1)


def _partition_layers(layers: int, pp: int) -> tuple[int, ...]:
    if pp == 1:
        return (layers,)
    base, rem = divmod(layers, pp)
    if base == 0:
        raise ValueError("Pipeline stages exceed model layers")
    return tuple(base + (1 if i < rem else 0) for i in range(pp))


def _pipeline_time(
    forward: list[list[float]], backward: list[list[float]] | None
) -> float:
    stages, mbs = len(forward), len(forward[0])
    if stages == 1:
        return sum(forward[0]) + (sum(backward[0]) if backward else 0.0)
    pending: dict[str, tuple[float, tuple[str, ...]]] = {}
    for s in range(stages):
        if backward is None:
            order = [("f", m) for m in range(mbs)]
        else:
            warm = min(stages - s - 1, mbs)
            order = [("f", m) for m in range(warm)]
            for m in range(mbs - warm):
                order.extend((("f", m + warm), ("b", m)))
            order.extend(("b", m) for m in range(mbs - warm, mbs))
        prev = None
        for d, m in order:
            name = f"{d}:{s}:{m}"
            deps = [prev] if prev else []
            if d == "f" and s:
                deps.append(f"f:{s - 1}:{m}")
            if d == "b":
                deps.append(f"f:{s}:{m}")
                if s + 1 < stages:
                    deps.append(f"b:{s + 1}:{m}")
            sec = forward[s][m] if d == "f" else backward[s][m]  # type: ignore[index]
            pending[name] = (sec, tuple(deps))
            prev = name
    end: dict[str, float] = {}
    while pending:
        ready = [k for k, (_, ds) in pending.items() if all(d in end for d in ds)]
        for k in ready:
            sec, ds = pending.pop(k)
            end[k] = max((end[d] for d in ds), default=0.0) + sec
    return max(end.values(), default=0.0)


def _loss_peak_bytes(config: ActorConfig, packed_tokens: int, vocab_size: int) -> int:
    rows = math.ceil(packed_tokens / config.parallel.cp)
    row_bytes = 4 * math.ceil(vocab_size / config.parallel.tp)
    if config.enable_chunked_logits and config.lm_head_loss_chunk_size:
        return min(rows, config.lm_head_loss_chunk_size) * row_bytes
    logits = rows * row_bytes
    if config.enable_chunked_logits and not config.entropy_requires_grad:
        return logits
    chunk_rows = min(rows, config.logprobs_chunk_size)
    chunk = chunk_rows * row_bytes
    forward = logits + 2 * chunk
    last_chunk = ((rows - 1) % chunk_rows + 1) * row_bytes
    backward = logits + (logits - last_chunk)
    if rows > chunk_rows:
        backward = max(backward, 2 * logits + (logits - last_chunk - chunk))
    return logits + max(forward, backward)


@dataclass(frozen=True)
class ActorEstimate:
    duration: float | None
    peak_memory_gb: tuple[float, ...] = ()
    infeasible: bool = False
    reason: str = ""

    def duration_seconds(self) -> float:
        if self.infeasible or self.duration is None:
            raise ActorMemoryRejected(
                "Megatron candidate exceeds model/packing/memory constraints: "
                + self.reason
            )
        return self.duration


@dataclass(frozen=True)
class ExpertActorModel:
    model: ModelShape
    hardware: Hardware
    runtime_revision: str
    efficiency: Efficiency = field(default_factory=Efficiency)

    @property
    def dispatch_attention_weight(self) -> float:
        """Causal attention work per token pair, in units of linear token work."""
        m, e = self.model, self.efficiency
        dense = (
            m.layers * (m.attention_parameters_per_layer + m.mlp_parameters_per_layer)
            + m.head_parameters
        )
        linear = 2 * dense / e.dense + m.recurrent_flops_per_token / e.attention
        return m.attention_flops_per_pair(m.layers) / (2 * e.attention * linear)

    def estimate_batch(self, config: ActorConfig, batch) -> ActorEstimate:
        return self.estimate(config, WorkloadStats.from_batch(batch))

    def _owned_params(self, layers: int, tp: int, first: bool, last: bool) -> float:
        m = self.model
        heads = int(first) + int(last) - int(m.tied_embeddings and first and last)
        return (
            layers
            * (
                m.attention_parameters_per_rank(tp)
                + m.mlp_parameters_per_layer / tp
                + m.layer_norm_parameters
            )
            + heads * m.head_parameters / tp
            + (m.hidden_size if last else 0)
        )

    def parameters_per_stage_rank(self, parallel: ParallelLayout) -> tuple[float, ...]:
        """Parameter count on one rank of each pipeline stage."""
        return tuple(
            self._owned_params(
                layers, parallel.tp, stage == 0, stage == parallel.pp - 1
            )
            for stage, layers in enumerate(
                _partition_layers(self.model.layers, parallel.pp)
            )
        )

    def _mb_forward_and_comm(
        self,
        op: Operators,
        config: ActorConfig,
        layers: int,
        last: bool,
        mb: Microbatch,
    ) -> tuple[float, float, float]:
        m, p = self.model, config.parallel
        tokens = mb.compute_tokens
        t_local = tokens / (p.tp * p.cp)
        dense_params = layers * (
            m.attention_parameters_per_layer + m.mlp_parameters_per_layer
        ) + (m.head_parameters if last else 0)
        kv_rep = layers * (
            m.attention_parameters_per_rank(p.tp)
            - m.attention_parameters_per_layer / p.tp
        )
        dense_flops = 2 * t_local * dense_params + 2 * (tokens / p.cp) * kv_rep
        dense_bytes = 2 * (dense_params / p.tp + kv_rep)
        dense_s = op.roofline(dense_flops, dense_bytes, "dense")
        attn_s = op.roofline(
            (m.attention_flops_per_pair(layers) // 2)
            * mb.attention_length_squared
            / (p.tp * p.cp),
            8 * t_local * layers * m.attention_heads * m.head_dim,
            "attention",
        )
        if m.recurrent_flops_per_token:
            attn_s += op.roofline(
                m.recurrent_flops_per_token * layers / m.layers * t_local,
                0,
                "attention",
            )
        pw_s = op.memory(
            t_local * layers * m.hidden_size * 48
            + (t_local * m.vocab_size * 4 if last else 0)
        )
        launch_s = layers * 12 * op.efficiency.kernel_launch_us * 1e-6
        comp_s = dense_s + attn_s + pw_s + launch_s

        tp_comm = (
            2
            * layers
            * op.collective(
                tokens / p.cp * m.hidden_size * 2,
                p.tp,
                "tp",
                p.world_size,
                allreduce=True,
            )
        )
        cp_comm = layers * op.collective(
            tokens / p.tp * m.kv_heads * m.head_dim * 4, p.cp, "cp", p.world_size
        )
        pp_step = (
            op.collective(
                t_local * m.hidden_size * 4, 2 if p.pp > 1 else 1, "pp", p.world_size
            )
            if p.pp > 1
            else 0.0
        )
        return comp_s, tp_comm + cp_comm + (0.0 if last else pp_step), pp_step

    def _run_ranks(
        self,
        op: Operators,
        config: ActorConfig,
        partition: tuple[int, ...],
        ranks,
        training: bool,
        rounds: list | None = None,
    ) -> float:
        p = config.parallel
        fwd = [[] for _ in partition]
        bwd = [[] for _ in partition]
        for s, layers in enumerate(partition):
            first, last = (s == 0), (s == p.pp - 1)
            for idx in range(len(ranks[0])):
                parts = []
                for rank in ranks:
                    mb = rank[idx]
                    fc, fcomm, pp_step = self._mb_forward_and_comm(
                        op, config, layers, last, mb
                    )
                    ftime = fc + fcomm
                    if not training:
                        parts.append((ftime, 0.0))
                        continue
                    tc = 3 * fc
                    tcomm = 2 * (fcomm - (0.0 if last else pp_step)) + (
                        (0.0 if last else pp_step) + (0.0 if first else pp_step)
                    )
                    if config.gradient_checkpointing:
                        rc, rcomm, _ = self._mb_forward_and_comm(
                            op, config, layers, False, mb
                        )
                        tc += rc
                        tcomm += rcomm - (0.0 if p.pp == 1 else pp_step)
                    parts.append((ftime, max(0.0, tc + tcomm - ftime)))
                fwd[s].append(max(v[0] for v in parts))
                bwd[s].append(max(v[1] for v in parts))
                if rounds is not None:
                    lengths = tuple(n for rank in ranks for n in rank[idx].lengths)
                    rounds.append((fwd[s][-1] + bwd[s][-1], lengths))
        return _pipeline_time(fwd, bwd if training else None)

    def estimate(
        self,
        config: ActorConfig,
        workload: WorkloadStats,
        *,
        rounds: list | None = None,
        resume: bool = False,
    ) -> ActorEstimate:
        p, m = config.parallel, self.model
        if (rounds is not None or resume) and (
            p.pp != 1
            or p.cp != 1
            or config.ppo_n_minibatches != 1
            or config.recompute_logprob
        ):
            if resume:
                raise ValueError(
                    "Mid-step DP resize requires PP1 CP1 and one PPO update without logprob recompute"
                )
            # No resumable boundary for this recipe. Keep step-end resizing.
            rounds = None
        if (
            m.attention_heads % p.tp
            or m.intermediate_size % p.tp
            or m.vocab_size % p.tp
            or (m.kv_heads % p.tp != 0 and p.tp % m.kv_heads != 0)
        ):
            return ActorEstimate(
                None, infeasible=True, reason="Model dimensions do not divide mesh"
            )
        try:
            plan = plan_workload(config, workload)
            partition = _partition_layers(m.layers, p.pp)
        except ValueError as exc:
            return ActorEstimate(None, infeasible=True, reason=str(exc))

        op = Operators(
            self.hardware,
            self.efficiency,
            stage_world_size=p.world_size // p.pp,
            cp_rank_span=p.tp * p.cp,
        )
        logprob = (
            self._run_ranks(op, config, partition, plan.logprob, False)
            if plan.logprob
            else 0.0
        )
        dp_span = p.dp * p.cp
        opt_times = []
        for s, layers in enumerate(partition):
            owned = self._owned_params(layers, p.tp, s == 0, s == p.pp - 1)
            sharded = config.distributed_optimizer
            opt_mem = op.memory((owned / (dp_span if sharded else 1)) * 30)
            sync = op.collective(
                owned * config.grad_bytes,
                dp_span,
                "dp",
                p.world_size,
                allreduce=not sharded,
            )
            gather = (
                op.collective(owned * 2, dp_span, "dp", p.world_size)
                if sharded
                else 0.0
            )
            opt_times.append(opt_mem + sync + gather)
        opt_s = max(opt_times)

        train = sum(
            self._run_ranks(op, config, partition, ranks, True, rounds) + opt_s
            for ranks in plan.train
        )
        adv = (
            op.memory(workload.sequence_tokens / p.dp * 128)
            + 40 * op.efficiency.kernel_launch_us * 1e-6
        )

        if resume:
            adv = 0.0
        if rounds is not None:
            seconds, lengths = rounds[0]
            rounds[0] = (seconds + adv, lengths)

        max_tokens = max(
            mb.compute_tokens for upd in plan.train for rk in upd for mb in rk
        )
        max_seq = max(
            workload.sequence_lengths
            or (math.ceil(workload.sequence_tokens / workload.n_seqs),)
        )
        peaks = []
        for s, layers in enumerate(partition):
            first, last = (s == 0), (s == p.pp - 1)
            owned = self._owned_params(layers, p.tp, first, last)
            stored = (
                owned * (2 + config.grad_bytes) + (owned / dp_span) * 12
                if config.distributed_optimizer
                else owned * 18
            )
            live = min(len(plan.train[0][0]), p.pp - s)
            local_tok = max_tokens / (p.tp * p.cp)
            saved = 2 * local_tok * m.hidden_size * layers
            if not config.gradient_checkpointing:
                saved += (
                    local_tok
                    * layers
                    * (
                        8 * m.hidden_size
                        + 6 * m.intermediate_size
                        + 2 * m.attention_heads * max_seq
                    )
                )
            workspace = local_tok * (8 * m.hidden_size + 4 * m.intermediate_size)
            logits = _loss_peak_bytes(config, max_tokens, m.vocab_size) if last else 0
            peaks.append((stored + live * saved + workspace + logits) / 1e9)

        impossible = max(peaks) > self.hardware.memory_gb
        return ActorEstimate(
            logprob + adv + train,
            tuple(peaks),
            infeasible=impossible,
            reason="Peak memory exceeds GPU HBM" if impossible else "",
        )


def actor_config(template: ActorConfig, candidate: ExecutionConfig) -> ActorConfig:
    return replace(
        template,
        parallel=ParallelLayout(*candidate.actor_parallel),
        n_mbs=candidate.actor_n_mbs or template.n_mbs,
        max_tokens_per_mb=candidate.actor_max_tokens_per_mb
        or template.max_tokens_per_mb,
        pad_to_maximum=candidate.actor_pad_to_maximum,
    )


def publication_seconds(
    model, hardware, parallel, replicas, *, weight_bytes, hbm_efficiency, bandwidth
) -> float:
    """Estimate the cost of publishing Actor weights to Rollout."""
    source = weight_bytes / parallel.pp * (1 - 1 / parallel.tp)
    sent = max_endpoint = 0.0
    for config in replicas:
        weights, _ = memory_per_rank(model, config)
        sent += weights * config.world_size
        max_endpoint = max(max_endpoint, weights)
    copy_seconds = (source + max_endpoint) / (hardware.hbm_gbps * 1e9 * hbm_efficiency)
    return copy_seconds + sent / (bandwidth * 1e9)
