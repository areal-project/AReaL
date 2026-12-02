# SPDX-License-Identifier: Apache-2.0

"""Standalone 6-primitive transition & Two-Tier AutoPilot simulation runner.

Usage (from AReaL-elastic repo root, zero GPU/PyTorch dependency required):
  python3 benchmark/elastic/run_sim.py
  python3 benchmark/elastic/run_sim.py --with-autopilot-llm --autopilot-init fixed_tau
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import types
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if "areal" not in sys.modules:
    _pkg = types.ModuleType("areal")
    _pkg.__path__ = [str(REPO_ROOT / "areal")]
    sys.modules["areal"] = _pkg

from areal.elastic.autopilot import (  # noqa: E402
    AutoPilotLoop,
    BestOfNSynthesizer,
    CompiledPolicyBundle,
    ExperiencePool,
    OpenAICompatibleClient,
    PolicyBundle,
    ReplayWindow,
    SandboxVerifier,
)
from areal.elastic.modeling.profiles import LoadedProfiles  # noqa: E402
from areal.elastic.policy import ElasticPolicy, route  # noqa: E402
from areal.elastic.replay import (  # noqa: E402
    ReplaySimulator,
    build_loaded_profiles,
    compute_baseline_u0,
)
from areal.elastic.replay.objective import LedgerCursor  # noqa: E402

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
            "actor_save_s": 5.0,
            "actor_release_s": 1.0,
            "actor_load_s": 7.0,
            "rollout_release_s": 1.0,
            "rollout_warm_base_s": 10.0,
            "rollout_group_doubling_s": 1.5,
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


def run_closed_loop_with_autopilot(
    *,
    spec: dict[str, Any],
    episodes: list[dict[str, Any]],
    profiles: LoadedProfiles,
    u0_map: dict[tuple[int, int], float],
    autopilot: AutoPilotLoop,
    window_seconds: float = 90.0,
    tier1_apply_delay_s: float = 1.0,
    tier2_apply_delay_s: float = 35.0,
) -> dict[str, Any]:
    """Run continuous trace on ``ReplaySimulator`` while ``AutoPilotLoop`` reviews rolling windows."""
    init_router, init_policy = autopilot.active_compiled.instantiate()
    sim = ReplaySimulator(
        spec=spec,
        episodes=episodes,
        profiles=profiles,
        u0_map=u0_map,
        router_fn=init_router,
        elastic_policy=init_policy,
    )

    max_arrival = max((float(ep["available_at"]) for ep in episodes), default=0.0)
    t_cursor, win_idx = 0.0, 0
    pending_swap: tuple[float, CompiledPolicyBundle] | None = None
    ledger_cursor = LedgerCursor()

    while t_cursor < max_arrival + window_seconds:
        snap_t0 = sim.export_snapshot()
        t_next = t_cursor + window_seconds

        if pending_swap is not None and pending_swap[0] <= t_next:
            swap_at, compiled_new = pending_swap
            if swap_at > sim.now:
                sim.run(until_time=swap_at)
            new_r, new_p = compiled_new.instantiate()
            sim.hot_swap_policies(router_fn=new_r, elastic_policy=new_p)
            pending_swap = None

        sim.run(until_time=t_next)
        win_summary, newly_completed_n, ttft_hits, tpot_hits = (
            sim.ledger.window_summary(ledger_cursor, eval_horizon=t_next)
        )
        win_eps = tuple(
            ep
            for ep in episodes
            if t_cursor - 1e-9 <= float(ep["available_at"]) <= t_next + 1e-9
        )
        if (newly_completed_n > 0 or win_eps) and pending_swap is None:
            window = ReplayWindow(
                window_id=f"win-{win_idx:02d}-{int(t_cursor)}-{int(t_next)}",
                snapshot=snap_t0,
                episodes=win_eps,
                t0=t_cursor,
                t1=t_next,
            )
            outcome = autopilot.review_window(
                window,
                observed_summary=win_summary,
                ttft_hits=ttft_hits,
                tpot_hits=tpot_hits,
            )
            if outcome.promoted:
                delay = (
                    tier1_apply_delay_s
                    if outcome.tier_hit == "tier1_experience"
                    else tier2_apply_delay_s
                )
                pending_swap = (t_next + delay, autopilot.active_compiled)

        t_cursor = t_next
        win_idx += 1
        if (
            sim.arrivals_remaining == 0
            and not sim.active_episodes
            and not sim.waiting
            and sim._running_schedule is None
        ):
            break

    if pending_swap is not None:
        swap_at, compiled_new = pending_swap
        if swap_at > sim.now:
            sim.run(until_time=swap_at)
        new_r, new_p = compiled_new.instantiate()
        sim.hot_swap_policies(router_fn=new_r, elastic_policy=new_p)

    final_summary = sim.run()
    final_summary["autopilot_events"] = [
        {
            "window_id": o.window_id,
            "triggered": o.triggered,
            "trigger_kind": o.trigger_kind,
            "tier_hit": o.tier_hit,
            "promoted": o.promoted,
            "active_bundle_id": o.active_bundle_id,
            "delta_j": o.delta_j,
            "rounds_run": o.rounds_run,
            "candidates_evaluated": o.candidates_evaluated,
            "reason": o.reason,
        }
        for o in autopilot.history
    ]
    return final_summary


def _build_initial_bundle(init_mode: str) -> PolicyBundle:
    base = PolicyBundle.from_repo_defaults()
    if init_mode == "adaptive":
        return base
    patched = base.elastic_source.replace(
        'mode: str = "adaptive"', f'mode: str = "{init_mode}"'
    )
    return PolicyBundle.from_sources(
        base.router_source, patched, description=f"init_{init_mode}"
    )


def run_benchmark(
    workload_path: Path | None,
    output_dir: Path,
    *,
    with_autopilot_llm: bool = False,
    autopilot_init: str = "adaptive",
    only_autopilot: bool = False,
) -> dict[str, Any]:
    spec, episodes = load_workload(workload_path)
    profiles = build_loaded_profiles(spec)
    unique_shapes = {
        (int(ep["input_tokens"]), int(ep["output_tokens"])) for ep in episodes
    }
    obj = spec["objective"]
    u0_map = compute_baseline_u0(
        profiles,
        batch_size=int(spec["runtime"]["batch_size"]),
        ttft_slo=float(obj["ttft_seconds"]),
        tpot_slo=float(obj["tpot_seconds"]),
        shapes=unique_shapes,
    )

    results: dict[str, Any] = {}
    if not only_autopilot:
        methods = [
            ("fixed_initial", lambda: None),
            ("stop_the_world", lambda: ElasticPolicy(mode="stop_the_world")),
            (
                "rolling_hard_abort_tau0",
                lambda: ElasticPolicy(mode="fixed_tau", fixed_tau=0.0, wave_size=1),
            ),
            (
                "rolling_pure_soft_tau_inf",
                lambda: ElasticPolicy(mode="fixed_tau", fixed_tau=999.0, wave_size=1),
            ),
            (
                "rolling_fixed_tau3s",
                lambda: ElasticPolicy(mode="fixed_tau", fixed_tau=3.0, wave_size=1),
            ),
            ("adaptive_6prim", lambda: ElasticPolicy(mode="adaptive")),
        ]
        for name, factory in methods:
            sim = ReplaySimulator(
                spec=spec,
                episodes=episodes,
                profiles=profiles,
                u0_map=u0_map,
                router_fn=route,
                elastic_policy=factory(),
            )
            summary = sim.run()
            summary["j_pareto_by_ks"] = {
                str(ks): sim.ledger.summary(k_serve=float(ks))["j_total_gpu_s"]
                for ks in (3, 6, 10, 20)
            }
            results[name] = summary

    if with_autopilot_llm or only_autopilot:
        verifier = SandboxVerifier(spec, profiles, u0_map, max_workers=4)
        exp_pool = ExperiencePool(output_dir / "autopilot_experience_pool")
        synth = BestOfNSynthesizer(OpenAICompatibleClient(), n_candidates=4)
        ap_loop = AutoPilotLoop(
            verifier=verifier,
            experience_pool=exp_pool,
            initial_bundle=_build_initial_bundle(autopilot_init),
            synthesizer=synth,
        )
        results[f"autopilot_llm({autopilot_init})"] = run_closed_loop_with_autopilot(
            spec=spec,
            episodes=episodes,
            profiles=profiles,
            u0_map=u0_map,
            autopilot=ap_loop,
        )

    payload = {
        "workload_id": spec["workload_id"],
        "episode_count": len(episodes),
        "u0_gpu_seconds_by_shape": {
            f"{k[0]}->{k[1]}": round(v, 3) for k, v in sorted(u0_map.items())
        },
        "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    return payload


def print_table(payload: dict[str, Any]) -> None:
    print(f"Workload: {payload['workload_id']} ({payload['episode_count']} episodes)")
    print("Baseline u0 (GPU*s/ep):", payload["u0_gpu_seconds_by_shape"])
    print(
        f"{'Method':<28} | {'Serve SLO%':>10} | {'Train Ret%':>10} | {'Updates':>7} | "
        f"{'GPU*h':>7} | {'J (GPU*s)':>10} | {'Blackout(s)':>11} | {'RePrefill%':>10}"
    )
    print("-" * 114)
    for name, r in payload["results"].items():
        d = r["diagnostics"]
        print(
            f"{name:<28} | {r['serving_slo_pct']:>9.2f}% | {r['training_retention_pct']:>9.2f}% | "
            f"{r['valid_ppo_updates']:>7d} | {r['gpu_hours']:>7.4f} | {r['j_total_gpu_s']:>10.1f} | "
            f"{d['blackout_seconds']:>11.2f} | {d['reprefill_waste_pct']:>9.2f}%"
        )
        for ev in r.get("autopilot_events", ()):
            if ev["triggered"]:
                print(
                    f"  -> [{ev['window_id']}] {ev['trigger_kind']} | tier={ev['tier_hit']} "
                    f"| promoted={ev['promoted']} | dJ={ev['delta_j']:+.1f} | {ev['reason']}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 6-primitive & Two-Tier AutoPilot simulation."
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
        help="Directory for comparison.json and experience pool",
    )
    parser.add_argument(
        "--with-autopilot-llm",
        action="store_true",
        help="Run closed-loop Two-Tier AutoPilot with LLM API",
    )
    parser.add_argument(
        "--autopilot-init",
        choices=("adaptive", "fixed_tau", "stop_the_world"),
        default="adaptive",
        help="Initial ElasticPolicy mode for AutoPilot online evolution",
    )
    parser.add_argument(
        "--only-autopilot",
        action="store_true",
        help="Skip the 6 static baselines and run only AutoPilot",
    )
    args = parser.parse_args()

    out_dir = args.output
    if out_dir is None:
        outer_outputs = REPO_ROOT.parent / "local/simulation/outputs"
        base_out = (
            outer_outputs
            if outer_outputs.is_dir()
            else (REPO_ROOT / "outputs/elastic_sim")
        )
        out_dir = base_out / "b300-qwen3-32b-transition-20261202"

    payload = run_benchmark(
        args.workload,
        out_dir,
        with_autopilot_llm=args.with_autopilot_llm,
        autopilot_init=args.autopilot_init,
        only_autopilot=args.only_autopilot,
    )
    print_table(payload)


if __name__ == "__main__":
    main()
