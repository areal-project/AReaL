# SPDX-License-Identifier: Apache-2.0

"""AutoPilot trigger gate, rolling window packaging, and white-box bottleneck attribution."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from areal.elastic.primitives import BoundarySnapshot


@dataclass(frozen=True)
class WorkloadSignature:
    """Normalized workload & bottleneck descriptor used for Experience Pool retrieval."""

    arrival_rate: float
    p80_input_tokens: int
    p75_output_tokens: int
    bottleneck_tags: tuple[str, ...]
    initial_actor: str
    initial_rollout: str

    def distance(self, other: WorkloadSignature) -> float:
        """Weighted L1 distance (lower is closer; matching bottleneck tags reduce distance)."""
        rate_diff = abs(self.arrival_rate - other.arrival_rate) / max(
            0.2, self.arrival_rate, other.arrival_rate
        )
        in_diff = abs(
            math.log2(max(64, self.p80_input_tokens))
            - math.log2(max(64, other.p80_input_tokens))
        )
        out_diff = abs(
            math.log2(max(64, self.p75_output_tokens))
            - math.log2(max(64, other.p75_output_tokens))
        )
        tag_overlap = len(set(self.bottleneck_tags) & set(other.bottleneck_tags))
        tag_union = max(1, len(set(self.bottleneck_tags) | set(other.bottleneck_tags)))
        tag_penalty = 1.0 - (tag_overlap / tag_union)
        return round(1.5 * tag_penalty + rate_diff + 0.5 * in_diff + 0.5 * out_diff, 4)


@dataclass(frozen=True)
class ReplayWindow:
    """Self-contained stateful replay slice (s_t0, E_[t0, t1]) for sandbox evaluation."""

    window_id: str
    snapshot: BoundarySnapshot
    episodes: tuple[dict[str, Any], ...]
    t0: float
    t1: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "snapshot": asdict(self.snapshot),
            "episodes": list(self.episodes),
            "t0": self.t0,
            "t1": self.t1,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ReplayWindow:
        return cls(
            window_id=str(data["window_id"]),
            snapshot=BoundarySnapshot.from_dict(data["snapshot"]),
            episodes=tuple(dict(ep) for ep in data["episodes"]),
            t0=float(data["t0"]),
            t1=float(data["t1"]),
        )


@dataclass(frozen=True)
class BottleneckReport:
    """White-box diagnostic breakdown produced on a rolling window."""

    trigger_kind: LiteralKind
    summary: dict[str, Any]
    signature: WorkloadSignature
    root_causes: tuple[str, ...]
    ttft_violations: int
    tpot_violations: int
    stale_evictions: int
    avg_gpu_utilization: float


LiteralKind = str  # "anomaly_slo" | "anomaly_eviction" | "efficiency_audit"


def analyze_window_telemetry(
    window: ReplayWindow,
    summary: dict[str, Any],
    *,
    gpu_pool: int,
    ttft_hits: int = 0,
    tpot_hits: int = 0,
    slo_floor_pct: float = 95.0,
    retention_floor_pct: float = 99.0,
    underutil_ratio: float = 0.65,
) -> BottleneckReport | None:
    """Evaluate whether AutoPilot should wake on ``window``, returning white-box attribution."""
    duration = max(1.0, window.t1 - window.t0)
    eps = window.episodes
    rate = round(len(eps) / duration, 3)
    sorted_in = sorted(int(e["input_tokens"]) for e in eps) if eps else [1024]
    sorted_out = sorted(int(e["output_tokens"]) for e in eps) if eps else [512]
    p80_in = sorted_in[min(len(sorted_in) - 1, int(0.80 * len(sorted_in)))]
    p75_out = sorted_out[min(len(sorted_out) - 1, int(0.75 * len(sorted_out)))]

    slo_pct = float(summary.get("serving_slo_pct", 100.0))
    ret_pct = float(summary.get("training_retention_pct", 100.0))
    diag = summary.get("diagnostics", {})
    blackout_s = float(diag.get("blackout_seconds", 0.0))
    reprefill_pct = float(diag.get("reprefill_waste_pct", 0.0))
    aborts = int(diag.get("aborted_requests", 0))
    transitions = int(summary.get("transitions", 0))
    g_used = float(summary.get("g_used_gpu_s", 0.0))
    avg_util = round(g_used / max(1.0, duration * gpu_pool), 3)

    tags: list[str] = []
    causes: list[str] = []

    if blackout_s > 0.1:
        tags.append("service_blackout")
        causes.append(
            f"Rollout experienced {blackout_s:.2f}s of zero-ACTIVE blackout; avoid stop-the-world barriers and prewarm or wave-roll instances."
        )
    if slo_pct < slo_floor_pct:
        tags.append("serving_slo_drop")
        causes.append(
            f"Serving SLO dropped to {slo_pct:.2f}% (< {slo_floor_pct:.1f}%): TTFT violations={ttft_hits}, TPOT violations={tpot_hits}."
        )
        if p80_in >= 16384:
            tags.append("long_context_prefill")
            causes.append(
                f"Long-context arrivals (p80 input={p80_in}) require wider Rollout TP (e.g. TP>=4) or Actor CP>=2."
            )
    if ret_pct < retention_floor_pct or int(summary.get("v_train_count", 0)) > 0:
        tags.append("ring_buffer_eviction")
        causes.append(
            f"TrajectoryRingBuffer evicted {summary.get('v_train_count', 0)} trajectories (retention={ret_pct:.2f}%); Actor training throughput or lending duration exceeded freshness window."
        )
    if reprefill_pct >= 4.0 and aborts > 0:
        tags.append("straggler_abort_waste")
        causes.append(
            f"{aborts} requests aborted during release_rollout causing {reprefill_pct:.2f}% re-prefill token waste; increase drain timeout tau or isolate long generations via Router."
        )
    if transitions >= 3 and duration <= 120.0:
        tags.append("transition_thrashing")
        causes.append(
            f"Triggered {transitions} transitions within {duration:.0f}s; tighten Trigger hysteresis or shrink confirmation window."
        )

    trigger_kind: str | None = None
    if "service_blackout" in tags or "serving_slo_drop" in tags:
        trigger_kind = "anomaly_slo"
    elif "ring_buffer_eviction" in tags:
        trigger_kind = "anomaly_eviction"
    elif (
        "straggler_abort_waste" in tags
        or "transition_thrashing" in tags
        or (
            slo_pct >= 99.0
            and ret_pct >= 99.5
            and avg_util > underutil_ratio
            and rate < 1.0
        )
    ):
        trigger_kind = "efficiency_audit"
        if not tags:
            tags.append("over_provisioned")
            causes.append(
                f"SLO={slo_pct:.2f}% at light arrival rate ({rate:.2f} req/s) while occupying {avg_util * 100:.1f}% of GPU pool; right-size replicas to save G_used."
            )

    if trigger_kind is None:
        return None

    sig = WorkloadSignature(
        arrival_rate=rate,
        p80_input_tokens=p80_in,
        p75_output_tokens=p75_out,
        bottleneck_tags=tuple(tags),
        initial_actor=window.snapshot.actor_backend,
        initial_rollout=window.snapshot.rollout_target_backend,
    )
    return BottleneckReport(
        trigger_kind=trigger_kind,
        summary=dict(summary),
        signature=sig,
        root_causes=tuple(causes),
        ttft_violations=ttft_hits,
        tpot_violations=tpot_hits,
        stale_evictions=int(summary.get("v_train_count", 0)),
        avg_gpu_utilization=avg_util,
    )
