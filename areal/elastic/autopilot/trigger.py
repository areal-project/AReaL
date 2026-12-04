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
) -> BottleneckReport | None:
    """Wake AutoPilot when Serving SLO or Training retention drops below threshold."""
    duration = max(1.0, window.t1 - window.t0)
    eps = window.episodes
    rate = round(len(eps) / duration, 3)
    avg_in = round(sum(int(e["input_tokens"]) for e in eps) / len(eps)) if eps else 1024
    avg_out = (
        round(sum(int(e["output_tokens"]) for e in eps) / len(eps)) if eps else 512
    )

    slo_pct = float(summary.get("serving_slo_pct", 100.0))
    ret_pct = float(summary.get("training_retention_pct", 100.0))
    v_train = int(summary.get("v_train_count", 0))
    g_used = float(summary.get("g_used_gpu_s", 0.0))
    avg_util = round(g_used / max(1.0, duration * gpu_pool), 3)

    tags: list[str] = []
    causes: list[str] = []
    if slo_pct < slo_floor_pct:
        tags.append("serving_slo_drop")
        causes.append(
            f"Serving SLO={slo_pct:.2f}% (< {slo_floor_pct:.1f}%, TTFT_miss={ttft_hits}, TPOT_miss={tpot_hits})."
        )
    if ret_pct < retention_floor_pct or v_train > 0:
        tags.append("train_eviction")
        causes.append(f"Training retention={ret_pct:.2f}% (evicted={v_train}).")
    if not tags:
        return None

    sig = WorkloadSignature(
        arrival_rate=rate,
        p80_input_tokens=avg_in,
        p75_output_tokens=avg_out,
        bottleneck_tags=tuple(tags),
        initial_actor=window.snapshot.actor_backend,
        initial_rollout=window.snapshot.rollout_target_backend,
    )
    return BottleneckReport(
        trigger_kind="anomaly_slo"
        if "serving_slo_drop" in tags
        else "anomaly_eviction",
        summary=dict(summary),
        signature=sig,
        root_causes=tuple(causes),
        ttft_violations=ttft_hits,
        tpot_violations=tpot_hits,
        stale_evictions=v_train,
        avg_gpu_utilization=avg_util,
    )
