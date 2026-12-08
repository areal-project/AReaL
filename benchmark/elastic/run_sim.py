# SPDX-License-Identifier: Apache-2.0

"""Standalone 6-primitive elastic autoscaling simulation runner.

Usage (from AReaL-elastic repo root, zero GPU/PyTorch dependency required):
  python3 benchmark/elastic/run_sim.py
  python3 benchmark/elastic/run_sim.py --method fixed_initial
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import types
from importlib.util import find_spec
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if not __package__ and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if "areal" not in sys.modules:
    _pkg = types.ModuleType("areal")
    _pkg.__path__ = [str(REPO_ROOT / "areal")]
    sys.modules["areal"] = _pkg

METHODS = ("fixed_initial", "v0")
ROLLOUT_CAPACITY_WORKLOADS = ("observed", "mean", "poisson")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 6-primitive elastic autoscaling simulation."
    )
    parser.add_argument(
        "--workload",
        type=Path,
        default=None,
        help="Workload directory or spec.json path",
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
        from benchmark.elastic.cython_replay import enable_cython

        enable_cython(REPO_ROOT)

from benchmark.elastic.timeline import ReplayTimeline  # noqa: E402

from areal.elastic.policy import ElasticPolicy, route  # noqa: E402
from areal.elastic.replay import (  # noqa: E402
    ReplaySimulator,
    build_loaded_profiles,
)

DEFAULT_SPEC: dict[str, Any] = {
    "workload_id": "b300-qwen3-32b-transition-20261202",
    "seed": 20261202,
    "cluster": {
        "gpu_pool": 16,
        "publication_gbps": 258.0,
        "hardware": {
            "name": "b300-th206-job-probe",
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


def load_workload(
    workload_path: Path | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if workload_path is None:
        ext_default = (
            REPO_ROOT.parent / "local/workloads/b300-qwen3-32b-transition-20261202"
        )
        if (ext_default / "spec.json").is_file():
            workload_path = ext_default
        else:
            return DEFAULT_SPEC, materialize_episodes(DEFAULT_SPEC)

    if workload_path.is_file():
        spec = json.loads(workload_path.read_text(encoding="utf-8"))
        trace_file = workload_path.with_name("trace.json")
    else:
        spec = json.loads((workload_path / "spec.json").read_text(encoding="utf-8"))
        trace_file = workload_path / "trace.json"

    if trace_file.is_file():
        episodes = json.loads(trace_file.read_text(encoding="utf-8"))["episodes"]
    else:
        episodes = spec.get("episodes") or materialize_episodes(spec)
    return spec, episodes


def run_benchmark(
    workload_path: Path | None,
    output_dir: Path | None,
    *,
    method: str = "v0",
    rollout_capacity_workload: str | None = None,
    parallel_rollout_scale_out: bool | None = None,
) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"Unknown simulation method: {method}")
    spec, episodes = load_workload(workload_path)
    runtime = spec["runtime"]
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
        output_dir = base / workload_id / method
    profiles = build_loaded_profiles(spec)
    timeline = ReplayTimeline()
    sim = ReplaySimulator(
        spec=spec,
        episodes=episodes,
        profiles=profiles,
        router_fn=route,
        elastic_policy=ElasticPolicy(
            mean_rollout_capacity=probe == "mean",
            poisson_rollout_capacity=probe == "poisson",
        )
        if method == "v0"
        else None,
        timeline=timeline,
    )
    summary = sim.run(until_time=spec.get("observation_seconds"))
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


if __name__ == "__main__":
    print_table(
        run_benchmark(
            cli.workload,
            cli.output,
            method=cli.method,
            rollout_capacity_workload=cli.rollout_capacity_workload,
            parallel_rollout_scale_out=cli.parallel_rollout_scale_out,
        )
    )
