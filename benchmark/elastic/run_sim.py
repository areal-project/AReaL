# SPDX-License-Identifier: Apache-2.0

"""Run elastic Serving and Training replay on CPU without PyTorch."""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import types
from collections import Counter, defaultdict, deque
from dataclasses import replace
from functools import partial
from importlib.util import find_spec
from math import ceil
from pathlib import Path
from time import monotonic
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if not __package__ and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if "areal" not in sys.modules:
    _pkg = types.ModuleType("areal")
    _pkg.__path__ = [str(REPO_ROOT / "areal")]
    sys.modules["areal"] = _pkg

DEFAULT_WORKLOAD = (
    REPO_ROOT.parent / "local/workloads/reference-qwen3-32b-transition-20261202"
)
ROLLOUT_CAPACITY_WORKLOADS = ("observed", "mean", "poisson")
EPISODE_HISTORY_S = 120
EPISODE_REPROBE_S = 60
EPISODE_PANEL_SIZE = 64
ROLLOUT_STRATEGIES = {
    "tps_always_on": "S2",
    "tps_serverless": "S2",
    "slo_always_on": "S3",
    "slo_serverless": "S3",
    "episode_packing": "S3",
    "pack_slo": "S3",
    "episode_capacity": "S_ours",
    "episode_capacity_balanced": "S_ours",
    "episode_capacity_slo": "S_ours",
}
METHODS = (
    "fixed_initial",
    *ROLLOUT_STRATEGIES,
    "v0",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="For fixed T2 compare slo_always_on, episode_packing, "
        "episode_capacity_balanced and episode_capacity. For PPO step planning "
        "compare pack_slo and episode_capacity_slo.",
    )
    parser.add_argument(
        "--workload",
        type=Path,
        default=None,
        help="Self-contained workload JSON, spec.json or workload directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for summary, timeline, and episode records",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="v0",
        help="Simulation policy to run (default: v0)",
    )
    parser.add_argument(
        "--cython",
        action=argparse.BooleanOptionalAction,
        default=(
            find_spec("Cython") is not None
            and find_spec("setuptools") is not None
            and shutil.which("cc") is not None
        ),
        help="Use cached Cython replay kernels (default when the build tools are installed)",
    )
    parser.add_argument(
        "--gpu-limit",
        type=int,
        help="Hard GPU pool shared by Actor and Rollout, including transitions",
    )
    parser.add_argument(
        "--rollout-kv-cache",
        nargs="?",
        const=True,
        default=None,
        type=Path,
        metavar="HISTORY_JSONL",
        help="Reuse local Rollout KV. Use the supplied edit history, "
        "the --segmented-reuse history, or assume append-only when lengths permit",
    )
    parser.add_argument(
        "--segmented-reuse",
        type=Path,
        metavar="HISTORY_JSONL",
        help="Reuse consecutive Actor prefixes, splitting at recorded history edits",
    )
    parser.add_argument(
        "--tps-output-capacity",
        type=float,
        help="Single-replica output tokens/s for S2 (default: workload's s2_capacity.json)",
    )
    parser.add_argument(
        "--rollout-capacity-workload",
        choices=ROLLOUT_CAPACITY_WORKLOADS,
        help="Override the workload's Rollout capacity probe pattern for v0",
    )
    parser.add_argument(
        "--parallel-rollout-scale-out",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow v0 to add same-shape Rollout replicas during an Actor DP switch",
    )
    return parser.parse_args()


# Install the extension finder before importing the simulator and its cost models.
if __name__ == "__main__":
    cli = parse_args()
    if cli.cython:
        import gc

        from benchmark.elastic.cython_replay import enable_cython

        enable_cython(REPO_ROOT)
        # Avoid repeatedly scanning the long-lived trace for temporary probe rows.
        gc.set_threshold(100_000)

from benchmark.elastic.timeline import ReplayTimeline  # noqa: E402

from areal.elastic.layout import ExecutionConfig  # noqa: E402
from areal.elastic.modeling.profiles import single_replica_rollout_config  # noqa: E402
from areal.elastic.policy import ElasticPolicy, route  # noqa: E402
from areal.elastic.policy.capacity import (  # noqa: E402
    POISSON_PASS_RATIO,
    probe_profiles,
    rate_bounds,
    single_replica_snapshot,
)
from areal.elastic.replay import (  # noqa: E402
    ReplaySimulator,
    build_loaded_profiles,
)

DEFAULT_SPEC: dict[str, Any] = {
    "workload_id": "reference-qwen3-32b-transition-20261202",
    "seed": 20261202,
    "cluster": {
        "gpu_pool": 16,
        "publication_gbps": 258.0,
        "hardware": {
            "name": "reference-job-probe",
            "bf16_tflops": 1742.116425937751,
            "hbm_gbps": 5934.150132980048,
            "intra_node_gbps": 524.1845512457303,
            "inter_node_gbps": 64.4964300172904,
            "gpus_per_node": 8,
            "memory_gb": 287.42877184,
            "intra_latency_us": 17.300499603152275,
            "inter_latency_us": 25.20349994301796,
        },
    },
    "model": {
        "name": "Qwen3-32B",
        "shape": {
            "hidden_size": 5120,
            "intermediate_size": 25600,
            "layers": 64,
            "attention_heads": 64,
            "kv_heads": 8,
            "head_dim": 128,
            "experts": 1,
            "top_k": 1,
            "vocab_size": 151936,
            "tied_embeddings": False,
            "mlp_type": "dense",
        },
    },
    "runtime": {
        "batch_size": 16,
        "max_staleness": 2,
        "max_batch_sequences": 64,
        "max_batch_tokens": 8192,
        "prefill_chunk_tokens": 8192,
        "mem_fraction_static": 0.85,
        "actor_max_tokens_per_mb": 40960,
        "stage_timings": {
            "actor_release_s": 1.0,
            "rollout_release_s": 1.0,
            "pause_disconnect_s": 0.8,
            "reconnect_resume_s": 0.8,
        },
    },
    "objective": {
        "ttft_seconds": 1.6,
        "tpot_seconds": 0.016,
        "k_serve": 10.0,
        "k_train": 4.0,
    },
    "initial_layout": {"actor": "megatron:d2t2p1c1", "rollout": "sglang:d2t2p1"},
    "phases": [
        {
            "name": "phase1_light_short",
            "start_s": 0.0,
            "end_s": 90.0,
            "arrival_rate": 0.8,
            "mix": [
                {"weight": 0.85, "input_tokens": 1024, "output_tokens": 384},
                {"weight": 0.15, "input_tokens": 1024, "output_tokens": 1536},
            ],
        },
        {
            "name": "phase2_full_pool_tp2_with_stragglers",
            "start_s": 90.0,
            "end_s": 220.0,
            "arrival_rate": 1.8,
            "mix": [
                {"weight": 0.80, "input_tokens": 1536, "output_tokens": 768},
                {"weight": 0.20, "input_tokens": 1536, "output_tokens": 4096},
            ],
        },
        {
            "name": "phase3_full_pool_long_context_tp4",
            "start_s": 220.0,
            "end_s": 380.0,
            "arrival_rate": 0.25,
            "mix": [
                {"weight": 0.85, "input_tokens": 32768, "output_tokens": 512},
                {"weight": 0.15, "input_tokens": 32768, "output_tokens": 768},
            ],
        },
        {
            "name": "phase4_cooldown_light",
            "start_s": 380.0,
            "end_s": 500.0,
            "arrival_rate": 0.6,
            "mix": [
                {"weight": 0.9, "input_tokens": 1024, "output_tokens": 384},
                {"weight": 0.1, "input_tokens": 1024, "output_tokens": 1024},
            ],
        },
    ],
}


def materialize_episodes(spec: dict[str, Any]) -> list[dict[str, Any]]:
    rng = random.Random(int(spec["seed"]))
    episodes: list[dict[str, Any]] = []
    idx = 0
    for phase in spec["phases"]:
        t, end_s, rate = (
            float(phase["start_s"]),
            float(phase["end_s"]),
            float(phase["arrival_rate"]),
        )
        mix = phase["mix"]
        weights = [m["weight"] for m in mix]
        while True:
            t += rng.uniform(0.65, 1.35) / rate
            if t >= end_s:
                break
            shape = rng.choices(mix, weights=weights, k=1)[0]
            episodes.append(
                {
                    "episode_id": f"ep-{idx:04d}",
                    "phase": phase["name"],
                    "available_at": round(t, 6),
                    "input_tokens": int(shape["input_tokens"]),
                    "output_tokens": int(shape["output_tokens"]),
                }
            )
            idx += 1
    return episodes


def _episode_source(path: Path, spec: dict) -> Path:
    """Use the same file for episode selection and automatic history discovery."""
    if path.is_dir():
        path = path / "spec.json"
    trace = path.with_name("trace.json")
    return trace if "episodes" not in spec and trace.is_file() else path


def load_workload(
    workload_path: Path | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if workload_path is None:
        if not (DEFAULT_WORKLOAD / "spec.json").is_file():
            return DEFAULT_SPEC, materialize_episodes(DEFAULT_SPEC)
        workload_path = DEFAULT_WORKLOAD

    path = workload_path / "spec.json" if workload_path.is_dir() else workload_path
    spec = json.loads(path.read_text(encoding="utf-8"))
    source = _episode_source(path, spec)
    if source != path:
        return spec, json.loads(source.read_text(encoding="utf-8"))["episodes"]
    return spec, spec["episodes"] if "episodes" in spec else materialize_episodes(spec)


def _measure_output_stream(spec, rate, stream):
    """Replay one seed on a cold replica. Only first turns arrive independently."""
    layout = spec["initial_layout"]
    _, tp, pp = ExecutionConfig(layout["actor"], layout["rollout"]).rollout_parallel
    episodes = [
        dict(ep, episode_id=str(i), available_at=ep["unit_time"] / rate)
        for i, ep in enumerate(stream)
    ]
    sim = ReplaySimulator(
        spec,
        episodes,
        build_loaded_profiles(spec),
        snapshot=single_replica_snapshot(layout["actor"], tp, pp),
        rollout_kv_cache=True,
    )
    times = [episodes[i * len(episodes) // 6]["available_at"] for i in range(1, 6)]
    samples = []
    for t in times:
        sim.run(until_time=t)
        samples.append((sim._emitted_tokens, len(sim.waiting)))
    sim.run(max_sim_seconds=float("inf"))
    if sim.active_episodes:
        raise ValueError("Calibration includes a call that cannot fit in KV")
    # Score actual call arrivals, including tool returns and late completions.
    scored = [
        r
        for ep in sim.ledger.episodes.values()
        for r in ep.calls or (ep,)
        if times[0] <= r.offered_at < times[-1]
    ]
    obj = spec["objective"]
    good = sum(
        r.passed_serving(obj["ttft_seconds"], obj["tpot_seconds"]) for r in scored
    )
    return (
        good,
        len(scored),
        samples[-1][0] - samples[0][0],
        times[-1] - times[0],
        sim.kv_hit_tokens,
        sim.prefill_tokens,
        [q for _, q in samples],
    )


def calibrate_output_tps(
    spec: dict, streams: list[list[dict]], *, map_streams=map
) -> dict:
    """Find the sustainable mixed output TPS with the replay's per-replica KV cache."""
    runtime = spec["runtime"]
    limit = runtime["batch_size"] * runtime["max_staleness"]
    if limit <= 0 or not streams or any(len(stream) < 6 for stream in streams):
        raise ValueError(
            "Calibration needs positive concurrency and six or more episodes"
        )
    # Tool waits hold idle KV but do not consume a running request slot.
    probe = dict(
        spec,
        runtime=dict(
            runtime,
            probe_serving_only=True,
            rollout_concurrency_mode="per_replica",
            max_batch_sequences=limit,
        ),
    )
    trials = []

    def sustainable(rate):
        rows = list(map_streams(partial(_measure_output_stream, probe, rate), streams))
        good, total, emitted, seconds, hits, misses = map(
            sum, zip(*(r[:-1] for r in rows))
        )
        queues = [r[-1] for r in rows]
        stable = not any(all(a < b for a, b in zip(q, q[1:])) for q in queues)
        ok = stable and good / total >= POISSON_PASS_RATIO
        trials.append(
            dict(
                qps=rate,
                output_tps=emitted / seconds,
                kv_hit_tokens=hits,
                prefill_tokens=misses,
                good=good,
                total=total,
                queues=queues,
                sustainable=ok,
            )
        )
        return ok

    low, _ = rate_bounds(sustainable)
    if not low:
        raise ValueError("No sustainable rate found for isolated Rollout")
    best = next(t for t in trials if t["qps"] == low)
    return dict(
        qps=low,
        output_tps=best["output_tps"],
        probe_concurrency=limit,
        trials=trials,
    )


def _episode_pass_ratio(spec, profiles, snapshot, stream, k, limit, kv_cache):
    """Reference replay. Refill through the last scored completion, even for long tools."""
    start, end = 2 * k, len(stream)
    runtime = dict(
        spec["runtime"],
        probe_serving_only=True,
        probe_episodes=k,
        probe_scored=end - start,
        rollout_concurrency_mode="per_replica",
        max_batch_sequences=limit,
    )
    episodes = (
        dict(
            episode_id=str(i),
            phase="scored" if start <= i < end else "padding",
            available_at=0,
            turns=[vars(t) for t in stream[i % end]],
        )
        for i in range(16 * end)
    )
    probe = ReplaySimulator(
        dict(spec, runtime=runtime),
        episodes,
        profiles,
        snapshot=snapshot,
        rollout_kv_cache=kv_cache,
    )
    probe.run(max_sim_seconds=float("inf"))
    if probe._probe_remaining:
        return 0.0
    ledger = probe.ledger
    scored = (ep for ep in ledger.episodes.values() if ep.phase == "scored")
    calls = [call for ep in scored for call in ep.calls or (ep,)]
    return sum(c.passed_serving(ledger.ttft_slo, ledger.tpot_slo) for c in calls) / len(
        calls
    )


def single_replica_episode_capacity(spec, profiles, samples, limit, kv_cache):
    """Probe the same complete sessions at each K with one replacement per finish."""
    layout = spec["initial_layout"]
    _, tp, pp = ExecutionConfig(layout["actor"], layout["rollout"]).rollout_parallel
    snapshot = single_replica_snapshot(layout["actor"], tp, pp)
    rng = random.Random(spec.get("seed", 0))
    panel = rng.choices(samples, k=EPISODE_PANEL_SIZE)
    padding = rng.choices(samples, k=2 * limit)
    cfg = None
    if find_spec("areal.elastic.replay.capacity_replica") is not None:
        from areal.elastic.replay.capacity_replica import CapacityReplica

        cfg = single_replica_rollout_config(probe_profiles(profiles, limit), tp, pp)
    trials = {}

    def passes(k):
        # Exclude the initial K starts and the first K replacements from scoring.
        stream = padding[: 2 * k] + panel
        if cfg is None:
            trials[k] = _episode_pass_ratio(
                spec, profiles, snapshot, stream, k, limit, kv_cache
            )
        else:
            obj = spec["objective"]
            probe = CapacityReplica(cfg, profiles.rollout_model)
            trials[k] = probe.episode_pass_ratio(
                stream, k, obj["ttft_seconds"], obj["tpot_seconds"], kv_cache
            )
        return trials[k] >= POISSON_PASS_RATIO

    low, high = 0, 1
    while high <= limit and passes(high):
        low, high = high, 2 * high
    high = min(high, limit + 1)
    while high - low > 1:
        mid = (low + high) // 2
        if passes(mid):
            low = mid
        else:
            high = mid
    return low, trials


class EpisodePackingReplay(ReplaySimulator):
    """Bind each episode to its first replica, with optional packing of new work."""

    def __init__(self, *args, pack_episodes=True, episode_capacity=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.pack_episodes = pack_episodes
        self.episode_capacity = episode_capacity
        self.completed_sessions = deque(maxlen=128)
        self.capacity = None
        self.measured_at = -float("inf")
        self.home = {}
        self.bound = Counter()
        self.arrivals = defaultdict(deque)
        self.closing = {}
        self.pending_quota = None
        self.quota = None
        self.window = self.elastic_policy.trigger_gate.lookback_s
        self.packing = Counter()
        self.router_fn = self._route_episode

    def _episode_demand(self, state):
        current = ExecutionConfig(
            state.actor_backend, state.rollout_target_backend
        ).rollout_replicas
        recent = self.completed_sessions
        while recent and recent[0][0] <= self.now - EPISODE_HISTORY_S:
            recent.popleft()
        trials = {}
        if (
            recent
            and recent[-1][0] > self.measured_at
            and self.now - self.measured_at >= EPISODE_REPROBE_S
        ):
            k, trials = single_replica_episode_capacity(
                self.spec,
                self.profiles,
                [turns for _, turns, _ in recent],
                self.max_concurrent_sessions,
                self.rollout_kv_cache,
            )
            self.measured_at = self.now
            self.capacity = k
        # With no passing K keep the current layout and fall back to KV-aware routing.
        quota = None
        if self.capacity:
            quota = max(1, int(self.capacity * self.elastic_policy.slo_target_util))
        active = len(self.home) - sum(self.bound[r] for r in self.closing)
        waiting = len(self.waiting) - len(self._waiting_admitted)
        free = max(0, self.max_concurrent_sessions - self._pipeline_busy())
        rate = self._episode_rate()
        horizon = self.profiles.cutover.rollout_peer_ready_s
        if self.actor_state == "TRAINING" and self._step_end <= self.now + horizon:
            free += len(self._inflight_actor_batch)
        # Estimate steady concurrency from actual binding times, excluding admission waits.
        duration = sum(d for _, _, d in recent) / len(recent) if recent else 0
        steady = ceil(rate * duration)
        arriving = ceil(rate * horizon)
        demand = min(
            max(active + waiting, steady), active + min(free, waiting + arriving)
        )
        return dict(
            current=current,
            desired=max(1, ceil(demand / quota)) if quota else current,
            rate=rate,
            mean_binding_s=duration,
            active=active,
            waiting=waiting,
            free=free,
            horizon_s=horizon,
            demand=demand,
            capacity=self.capacity,
            quota=quota,
            samples=len(recent),
            trials=trials,
            measured_at=self.measured_at if self.capacity is not None else None,
        )

    def _poll_trigger(self, state):
        if not self.pack_episodes and not self.episode_capacity:
            return super()._poll_trigger(state)
        start = monotonic()
        if self.episode_capacity:
            self.elastic_policy.rollout_episode_forecast = (
                self._episode_demand(state)
                if state.now >= self.window and self._rollout_scale_out is None
                else None
            )
        signal = super()._poll_trigger(state)
        obs = self.elastic_policy.rollout_rps_forecast
        forecast = self.elastic_policy.rollout_episode_forecast
        if forecast and self.pack_episodes and forecast["trials"]:
            self.pending_quota = self.now + (monotonic() - start), forecast["quota"]
        elif obs:
            cap = obs["capacity_low"]
            quota = (
                cap * self.elastic_policy.slo_target_util * self.window if cap else None
            )
            self.pending_quota = self.now + (monotonic() - start), quota
        return signal

    def _route_episode(self, query, state):
        owner = self.home.get(query.request_id)
        if owner is not None:
            # A temporarily full or paused home queues the call, even after a KV flush.
            home = tuple(i for i in state.instances if i.instance_id == owner)
            return route(query, replace(state, instances=home))
        if self.pending_quota and state.now >= self.pending_quota[0]:
            _, self.quota = self.pending_quota
            self.pending_quota = None
        # Only an actual scale-in closes a replica to new episodes.
        accepting = tuple(
            i
            for i in state.instances
            if i.state == "ACTIVE" and i.instance_id not in self.closing
        )
        if self.quota is not None:
            for inst in accepting:
                if self.episode_capacity:
                    occupied = self.bound[inst.instance_id]
                else:
                    recent = self.arrivals[inst.instance_id]
                    while recent and recent[0] <= state.now - self.window:
                        recent.popleft()
                    occupied = len(recent)
                if occupied + 1 <= self.quota:
                    rid = route(query, replace(state, instances=(inst,)))
                    if rid is not None:
                        return rid
        # The 80% target is soft. Keep serving during cold start and overload.
        return route(query, replace(state, instances=accepting))

    def _admit_to_replica(self, key, rid):
        if self.waiting[key].index == 0:
            assert key not in self.home and rid not in self.closing
            self.home[key] = rid
            self.bound[rid] += 1
            if self.episode_capacity:
                self._admission_times[key] = self.now
            self.packing["episodes"] += 1
        else:
            assert self.home[key] == rid
            self.packing["returns"] += 1
            if rid in self.closing:
                self.packing["returns_while_closing"] += 1
        if self.pack_episodes and not self.episode_capacity:
            self.arrivals[rid].append(self.now)
        super()._admit_to_replica(key, rid)

    def release_rollout(self, instance_id, tau=0.0):
        if self.bound[instance_id]:
            self.closing.setdefault(instance_id, self.now)
            # Do not block Actor or future scale-outs on an external tool.
            if self._running_schedule is not None:
                self._running_schedule.pending_release_rids.discard(instance_id)
        else:
            super().release_rollout(instance_id, tau)

    def _end_drain(self, rid, *, reopen):
        delay = self.now - self.closing.pop(rid)
        self.packing["drain_gpu_s"] += delay * len(self.replicas[rid].slots)
        self.packing["reopened" if reopen else "drained"] += 1
        if not reopen:
            assert not self.bound[rid] and not self.replicas[rid].inner.rows
            super().release_rollout(rid)
        self.routing_dirty = True

    def _finish_turn(self, eid, call, version):
        if self.episode_capacity and self.shapes[eid][call.index].tool_seconds is None:
            self.completed_sessions.append(
                (self.now, self.shapes[eid], self.now - self._admission_times[eid])
            )
        super()._finish_turn(eid, call, version)
        if eid not in self._tool_returns:
            rid = self.home.pop(eid)
            self.bound[rid] -= 1
            if (
                rid in self.closing
                and not self.bound[rid]
                and self.actor_state != "PUBLISHING"
            ):
                self._end_drain(rid, reopen=False)

    def _advance_schedule(self, *, rollout_scale_out=False):
        if self.closing and self.actor_state != "PUBLISHING":
            for rid in tuple(self.closing):
                if not self.bound[rid]:
                    self._end_drain(rid, reopen=False)
        super()._advance_schedule(rollout_scale_out=rollout_scale_out)

    def _apply_target(self, target, *, rollout_scale_out=False):
        if target[1] and self.closing:
            n, tp, pp = ExecutionConfig(
                self.actor_str, self.rollout_target_str
            ).rollout_parallel
            wanted = ExecutionConfig(self.actor_str, target[1]).rollout_replicas
            for rid in sorted(self.closing)[: max(0, wanted - n)]:
                self._end_drain(rid, reopen=True)
                n += 1
            self.rollout_target_str = f"sglang:d{n}t{tp}p{pp}"
        super()._apply_target(target, rollout_scale_out=rollout_scale_out)


def run_benchmark(
    workload_path: Path | None,
    output_dir: Path | None,
    *,
    method: str = "v0",
    gpu_limit: int | None = None,
    segmented_reuse: Path | None = None,
    rollout_kv_cache: bool | Path | None = None,
    tps_output_capacity: float | None = None,
    rollout_capacity_workload: str | None = None,
    parallel_rollout_scale_out: bool | None = None,
) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"Unknown simulation method: {method}")
    spec, episodes = load_workload(workload_path)
    runtime = spec["runtime"]
    strategy = ROLLOUT_STRATEGIES.get(method)
    episode_capacity = strategy == "S_ours"
    step_training = method in {"pack_slo", "episode_capacity_slo"}
    packing = step_training or method in {"episode_packing", "episode_capacity"}
    baseline = strategy is not None
    s2 = strategy == "S2"
    calibrated = s2 and tps_output_capacity is None
    if calibrated:
        if workload_path is None:
            raise ValueError("S2 needs --tps-output-capacity for the default workload")
        root = workload_path.parent if workload_path.is_file() else workload_path
        path = root / "s2_capacity.json"
        if not path.is_file():
            raise ValueError(f"S2 needs {path} or --tps-output-capacity")
        profile = json.loads(path.read_text(encoding="utf-8"))
        if not profile.get("rollout_kv_cache"):
            raise ValueError(
                f"Recalibrate {path} with multi-turn KV reuse before using S2"
            )
        if profile.get("capacity_pass_ratio") != POISSON_PASS_RATIO:
            raise ValueError(
                f"Recalibrate {path} at {POISSON_PASS_RATIO:.0%} before using S2"
            )
        ref = profile["spec"]
        if (
            ref["model"] != spec["model"]
            or ref["cluster"]["hardware"] != spec["cluster"]["hardware"]
            or ref["initial_layout"]["rollout"] != spec["initial_layout"]["rollout"]
            or ref["objective"] != spec["objective"]
            or any(
                ref["runtime"][k] != runtime[k]
                for k in (
                    "max_batch_tokens",
                    "prefill_chunk_tokens",
                    "mem_fraction_static",
                )
            )
        ):
            raise ValueError(
                f"Rollout configuration differs from calibration in {path}"
            )
        dataset = profile["workload_dataset"][spec["workload_id"]]
        concurrency = profile["probe_concurrency"][dataset]
        if concurrency != runtime["batch_size"] * runtime["max_staleness"]:
            raise ValueError(f"Recalibrate {path} for {dataset} at BS × max_staleness")
        tps_output_capacity = profile["output_tps"][dataset]
    on_demand = method in {"tps_serverless", "slo_serverless"}
    actor_prefix = None
    # Keep explicit one-sided cache ablations. Reuse never selects the Actor policy.
    if (
        baseline
        and rollout_kv_cache is None
        and segmented_reuse is None
        and any(len(ep.get("turns", ())) > 1 for ep in episodes)
    ):
        rollout_kv_cache = True
        actor_prefix = "reuse"
        source = _episode_source(workload_path or DEFAULT_WORKLOAD, spec)
        history = source.with_suffix(".history.jsonl")
        if history.is_file():
            segmented_reuse = history
    if segmented_reuse is not None:
        actor_prefix = "segmented"
    history_path = segmented_reuse
    if isinstance(rollout_kv_cache, Path):
        if history_path and history_path.resolve() != rollout_kv_cache.resolve():
            raise ValueError("Rollout and Actor must use the same history")
        history_path = rollout_kv_cache
    if history_path is not None:
        episodes = [dict(ep) for ep in episodes]
        seen = set()
        with history_path.open(encoding="utf-8") as history:
            for ep, line in zip(episodes, history, strict=True):
                record = json.loads(line)
                eid = ep["episode_id"]
                if record["episode_id"] != eid or eid in seen:
                    raise ValueError(f"History does not match workload at {eid}")
                seen.add(eid)
                turns = ep.get("turns", ())
                edits = {}
                for i, shared, old, _ in record["changes"]:
                    if (
                        any(type(v) is not int for v in (i, shared, old))
                        or not 2 <= i <= len(turns)
                        or i in edits
                        or not 0 <= shared < old
                    ):
                        raise ValueError(f"Invalid history break for {eid}")
                    edits[i] = turns[i - 2]["input_tokens"] * shared // old
                if not turns:
                    continue
                ep["turns"] = [dict(t) for t in turns]
                for i, turn in enumerate(ep["turns"], 1):
                    if segmented_reuse:
                        turn["prefix_compatible"] = i > 1 and i not in edits
                    if rollout_kv_cache and i in edits:
                        turn["shared_prefix_tokens"] = min(
                            turn["input_tokens"], edits[i]
                        )
    resize_dp = baseline and not step_training
    if (episode_capacity or step_training) and runtime.get(
        "rollout_concurrency_mode", "shared"
    ) != "shared":
        raise ValueError(f"{method} requires shared rollout concurrency")
    probe = rollout_capacity_workload or runtime.get(
        "rollout_capacity_workload", "observed"
    )
    if probe not in ROLLOUT_CAPACITY_WORKLOADS:
        raise ValueError(f"Unknown Rollout capacity workload: {probe}")
    if parallel_rollout_scale_out is not None:
        spec = dict(
            spec,
            runtime=dict(
                runtime, parallel_rollout_scale_out=parallel_rollout_scale_out
            ),
        )
    if output_dir is None:
        workload_id = spec["workload_id"]
        if Path(workload_id).name != workload_id or workload_id in ("", ".", ".."):
            raise ValueError(
                "Specify --output when workload_id is not a directory name"
            )
        outer_outputs = REPO_ROOT.parent / "local/simulation/outputs"
        base = (
            outer_outputs
            if outer_outputs.is_dir()
            else REPO_ROOT / "outputs/elastic_sim"
        )
        suffix = "_segmented" if segmented_reuse else ""
        if rollout_kv_cache:
            suffix += "_kv_history" if history_path else "_kv"
        output_dir = base / workload_id / (method + suffix)
    profiles = build_loaded_profiles(spec)
    if baseline:
        template = replace(
            profiles.actor_template,
            dispatch_attention_weight=profiles.actor_model.dispatch_attention_weight,
        )
        profiles = replace(profiles, actor_template=template)
    obs_s = float(
        spec.get("observation_seconds")
        or (max((float(e.get("available_at", 0.0)) for e in episodes), default=0.0))
    )
    timeline = ReplayTimeline(
        progress_label=f"{spec['workload_id']}/{method}",
        progress_total_s=obs_s,
    )
    simulator = (
        partial(
            EpisodePackingReplay,
            pack_episodes=packing,
            episode_capacity=episode_capacity,
        )
        if baseline
        else ReplaySimulator
    )
    sim = simulator(
        spec=spec,
        episodes=episodes,
        profiles=profiles,
        gpu_limit=gpu_limit,
        router_fn=route,
        midstep_expansion=resize_dp,
        midstep_shrink=resize_dp,
        step_training=step_training,
        actor_prefix=actor_prefix,
        rollout_kv_cache=bool(rollout_kv_cache),
        kv_routing=baseline,
        elastic_policy=ElasticPolicy(
            trajectory_scaling=baseline,
            mean_rollout_capacity=probe == "mean",
            poisson_rollout_capacity=probe == "poisson",
            elastic_actor=on_demand or step_training,
            naive_on_demand=on_demand,
            tps_rollout_mode=s2,
            single_replica_profiles=profiles if baseline and not s2 else None,
            tps_output_capacity=tps_output_capacity or 0.0,
            slo_target_util=0.80 if strategy in {"S3", "S_ours"} else 1.0,
        )
        if method != "fixed_initial"
        else None,
        timeline=timeline,
    )
    summary = sim.run(until_time=spec.get("observation_seconds"))
    if baseline:
        summary.update(
            serving_routing="episode_packing" if packing else "episode_kv_load",
            drain_scope="episode",
            serving_trigger="output_tps" if s2 else "workload_pattern",
            serving_capacity="offline_output_tps"
            if s2
            else "online_single_replica_rps",
            training_dispatch="sequence_compute",
            training_trigger="trajectory_capacity",
        )
        assert not summary["diagnostics"]["aborted_requests"]
        assert set(sim.home) == sim._admitted_episodes
        pending = sum(
            (sim.now - t) * len(sim.replicas[r].slots) for r, t in sim.closing.items()
        )
        summary["packing" if packing else "affinity"] = dict(
            sim.packing,
            pending=len(sim.closing),
            drain_gpu_h=(sim.packing["drain_gpu_s"] + pending) / 3600,
        )
    if step_training:
        summary.update(
            joint_steps=2,
            serving_routing="pack_only",
            fixed_s3=not episode_capacity,
            early_intake_stop=False,
            training_trigger="ppo_step_start",
        )
    if episode_capacity:
        summary.update(
            serving_trigger="episode_concurrency",
            serving_capacity="online_single_replica_episodes",
            serving_routing="episode_capacity_packing"
            if packing
            else "episode_kv_load",
            probe_episode_limit=sim.max_concurrent_sessions,
            probe_panel_size=EPISODE_PANEL_SIZE,
            probe_history_s=EPISODE_HISTORY_S,
            probe_history_limit=sim.completed_sessions.maxlen,
            probe_interval_s=EPISODE_REPROBE_S,
        )
    if rollout_kv_cache:
        summary["rollout_kv"]["history"] = history_path.name if history_path else None
        summary["rollout_kv"]["assumption"] = (
            "append where lengths permit, scale recorded edits by shared input blocks"
            if history_path
            else "append where lengths permit"
        )
    if actor_prefix:
        summary["actor_prefix"] = actor_prefix
        if segmented_reuse is not None:
            summary["actor_history"] = segmented_reuse.name
            summary["prefix_assumption"] = (
                "append-only except recorded edits or shorter prompts"
            )
        else:
            summary["prefix_assumption"] = "append-only where lengths permit"
    if gpu_limit is not None:
        summary["gpu_limit"] = gpu_limit
    if strategy:
        summary["rollout_strategy"] = strategy
        summary["midstep_expansion"] = sim.midstep_expansion
        summary["midstep_shrink"] = sim.midstep_shrink
    if s2:
        summary["tps_output_capacity"] = tps_output_capacity
        summary["tps_target_util"] = sim.elastic_policy.tps_target_util
    elif strategy in {"S3", "S_ours"}:
        summary["slo_target_util"] = sim.elastic_policy.slo_target_util
    if calibrated or (baseline and not s2 and not episode_capacity):
        summary["probe_concurrency"] = runtime["batch_size"] * runtime["max_staleness"]
    if (
        calibrated
        or (baseline and not s2)
        or (not s2 and probe == "poisson" and method != "fixed_initial")
    ):
        summary["capacity_pass_ratio"] = POISSON_PASS_RATIO
    timeline._emit_progress(sim.now, done=True)
    timeline.write(output_dir, spec, sim.ledger, summary, method, sim.now)

    payload = {
        "workload_id": spec["workload_id"],
        "episode_count": len(episodes),
        "results": {method: summary},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def print_table(payload: dict[str, Any]) -> None:
    print(f"Workload: {payload['workload_id']} ({payload['episode_count']} episodes)")
    print(
        f"{'Method':<28} | {'SLO out TPS':>12} | {'Actor TPS':>10} | {'Updates':>7} | "
        f"{'GPU*h':>7} | {'Good tok/GPU·h':>14} | {'Blackout(s)':>11} | {'RePrefill%':>10}"
    )
    print("-" * 114)
    for name, r in payload["results"].items():
        d = r["diagnostics"]
        print(
            f"{name:<28} | {r['rollout_output_tps_within_slo']:>12.2f} | {r['actor_tps']:>10.2f} | "
            f"{r['valid_ppo_updates']:>7d} | {r['gpu_hours']:>7.4f} | {r['goodput_per_gpu_h']:>13.2f} | "
            f"{d['blackout_seconds']:>11.2f} | {d['reprefill_waste_pct']:>9.2f}%"
        )
        print(
            f"Fresh Goodput/GPU·h {r['fresh_goodput_per_gpu_h']:,.2f} | "
            f"Call SLO {r['calls_slo_pct']:.3f}% | "
            f"Fresh tokens {r['training_token_fresh_pct']:.3f}% | "
            f"Unfinished episodes {r['episodes_total'] - r['episodes_completed']}"
        )
        kv = r["rollout_kv"]
        if kv["enabled"]:
            print(
                f"Rollout KV hit {kv['hit_pct']:.2f}% ({kv['hit_tokens']:,} tokens) | "
                f"Prefill {kv['prefill_tokens']:,} tokens"
            )


if __name__ == "__main__":
    print_table(
        run_benchmark(
            cli.workload,
            cli.output,
            method=cli.method,
            gpu_limit=cli.gpu_limit,
            segmented_reuse=cli.segmented_reuse,
            rollout_kv_cache=cli.rollout_kv_cache,
            tps_output_capacity=cli.tps_output_capacity,
            rollout_capacity_workload=cli.rollout_capacity_workload,
            parallel_rollout_scale_out=cli.parallel_rollout_scale_out,
        )
    )
