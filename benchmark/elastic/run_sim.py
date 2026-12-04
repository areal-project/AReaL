# SPDX-License-Identifier: Apache-2.0

"""Standalone 6-primitive transition & Two-Tier AutoPilot simulation runner.

Usage (from AReaL-elastic repo root, zero GPU/PyTorch dependency required):
  python3 benchmark/elastic/run_sim.py
  python3 benchmark/elastic/run_sim.py --method autopilot
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
import types
from concurrent.futures import ThreadPoolExecutor, wait
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if not __package__ and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if "areal" not in sys.modules:
    _pkg = types.ModuleType("areal")
    _pkg.__path__ = [str(REPO_ROOT / "areal")]
    sys.modules["areal"] = _pkg

METHODS = ("fixed_initial", "v0", "autopilot")
progress = logging.getLogger("areal.elastic.autopilot.progress")
replay_log = progress.getChild("Replay")
policy_log = progress.getChild("Policy")


class ProgressFormatter(logging.Formatter):
    colors = {"Replay": "2", "AutoPilot": "36", "Policy": "35"}

    def __init__(self, color: bool):
        super().__init__()
        self.color = color

    def format(self, record: logging.LogRecord) -> str:
        source = record.name.rsplit(".", 1)[-1]
        label = f"{source:<9}"
        if self.color:
            label = f"\033[{self.colors[source]}m{label}\033[0m"
        return f"[{record.sim_time:7.2f}s] {label} | {record.getMessage()}"


def parse_args() -> argparse.Namespace:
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
        help="Output directory for summary, timeline, episode records and experience pool",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="v0",
        help="Simulation policy to run (default: v0)",
    )
    parser.add_argument(
        "--llm-client",
        metavar="MODULE:FACTORY",
        help="Import a zero-argument factory returning an LLMClient for autopilot "
        "(default: built-in OpenAI-compatible client)",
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
    args = parser.parse_args()
    if args.llm_client is not None and args.method != "autopilot":
        parser.error("--llm-client requires --method autopilot")
    return args


# Install the extension finder before importing the simulator and its cost models.
if __name__ == "__main__":
    cli = parse_args()
    if cli.method == "autopilot":
        handler = logging.StreamHandler(sys.stderr)
        color = (
            sys.stderr.isatty()
            and "NO_COLOR" not in os.environ
            and os.getenv("TERM") != "dumb"
        )
        handler.setFormatter(ProgressFormatter(color))
        progress.addHandler(handler)
        progress.setLevel(logging.INFO)
        progress.propagate = False
        print(
            f"Trace {cli.workload or 'default'}  |  AutoPilot",
            file=sys.stderr,
            flush=True,
        )
    if cli.cython:
        from benchmark.elastic.cython_replay import enable_cython

        enable_cython(REPO_ROOT)

from benchmark.elastic.timeline import ReplayTimeline  # noqa: E402

from areal.elastic.autopilot import (  # noqa: E402
    AutoPilotLoop,
    BestOfNSynthesizer,
    ExperiencePool,
    LLMClient,
    OpenAICompatibleClient,
    ReplayWindow,
    SandboxVerifier,
)
from areal.elastic.modeling.profiles import LoadedProfiles  # noqa: E402
from areal.elastic.policy import ElasticPolicy, route  # noqa: E402
from areal.elastic.replay import (  # noqa: E402
    ReplaySimulator,
    build_loaded_profiles,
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


def run_closed_loop_with_autopilot(
    *,
    spec: dict[str, Any],
    episodes: list[dict[str, Any]],
    profiles: LoadedProfiles,
    autopilot: AutoPilotLoop,
    window_seconds: float = 90.0,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run continuous trace on ``ReplaySimulator`` while ``AutoPilotLoop`` reviews rolling windows."""
    init_router, init_policy = autopilot.active_compiled.instantiate()
    timeline = ReplayTimeline() if output_dir is not None else None
    sim = ReplaySimulator(
        spec=spec,
        episodes=episodes,
        profiles=profiles,
        router_fn=init_router,
        elastic_policy=init_policy,
        timeline=timeline,
    )

    max_arrival = max((float(ep["available_at"]) for ep in episodes), default=0.0)
    t_cursor, win_idx = 0.0, 0
    ledger_cursor = LedgerCursor()
    review_times = {}
    horizon = spec.get("observation_seconds")
    pending = None

    def review(window, summary, ttft, tpot):
        outcome = autopilot.review_window(
            window, observed_summary=summary, ttft_hits=ttft, tpot_hits=tpot
        )
        return outcome, perf_counter()

    def drained():
        return (
            sim.arrivals_remaining == 0
            and not sim.active_episodes
            and not sim.waiting
            and sim._running_schedule is None
            and sim.actor_state == "IDLE"
        )

    def advance(limit):
        """Advance under the deployed policy up to the next review result or limit."""
        nonlocal pending
        while pending is not None:
            if limit is None and drained():
                break
            future, window, started = pending
            # While the result is unknown, only replay time already elapsed on the
            # review clock. A faster-than-real-time simulator must not outrun it.
            elapsed = perf_counter() - started
            if future.done():
                outcome, finished = future.result()
                ready_at = window.t1 + (finished - started)
                review_times[window.window_id]["ready_at"] = ready_at
                if limit is not None and ready_at > limit:
                    break
                sim.run(until_time=ready_at)
                if outcome.promoted:
                    router, policy = autopilot.active_compiled.instantiate()
                    sim.hot_swap_policies(router_fn=router, elastic_policy=policy)
                    review_times[window.window_id]["applied_at"] = ready_at
                    policy_log.info(
                        "策略生效 | %s | Δgoodput %+.2f/GPU·h",
                        outcome.tier_hit,
                        outcome.delta_goodput,
                        extra={"sim_time": ready_at},
                    )
                elif outcome.triggered:
                    policy_log.info(
                        "保留当前策略 | 已评估 %d 个候选",
                        outcome.candidates_evaluated,
                        extra={"sim_time": ready_at},
                    )
                replay_log.info(
                    "%s | %s | 评审实际耗时 %.1f s",
                    window.window_id,
                    outcome.trigger_kind,
                    finished - started,
                    extra={"sim_time": ready_at},
                )
                pending = None
                break
            safe_until = window.t1 + elapsed
            if limit is not None and safe_until >= limit:
                break
            if safe_until > sim.now:
                sim.run(until_time=safe_until)
            # Wake immediately on completion, otherwise keep advancing ongoing RL.
            wait(
                (future,),
                timeout=1.0 if limit is None else min(1.0, limit - safe_until),
            )
        return sim.run(until_time=limit)

    with ThreadPoolExecutor(max_workers=1) as reviewer:
        while horizon is not None or t_cursor < max_arrival + window_seconds:
            t_next = t_cursor + window_seconds
            if horizon is not None and t_next > horizon:
                break
            replay_log.info(
                "窗口 #%d | 回放 %g–%g s",
                win_idx + 1,
                t_cursor,
                t_next,
                extra={"sim_time": t_cursor},
            )
            snap_t0 = sim.export_snapshot()
            advance(t_next)
            summary, completed, ttft, tpot = sim.ledger.window_summary(
                ledger_cursor, eval_horizon=t_next
            )
            replay_log.info(
                "窗口 #%d | SLO %.1f%% | goodput %.2f/GPU·h",
                win_idx + 1,
                summary["serving_slo_pct"],
                summary["goodput_per_gpu_h"],
                extra={"sim_time": t_next},
            )
            if pending is not None:
                busy_window = pending[1].window_id
                review_times[busy_window]["skipped_checks"].append(t_next)
                replay_log.info(
                    "跳过评审 | %s 仍在评审", busy_window, extra={"sim_time": t_next}
                )
            elif horizon is None or t_next < horizon:
                win_eps = tuple(
                    ep
                    for ep in episodes
                    if t_cursor - 1e-9 <= float(ep["available_at"]) <= t_next + 1e-9
                )
                if completed or win_eps or summary["v_serve_count"]:
                    window = ReplayWindow(
                        window_id=f"win-{win_idx:02d}-{int(t_cursor)}-{int(t_next)}",
                        snapshot=snap_t0,
                        episodes=win_eps,
                        t0=t_cursor,
                        t1=t_next,
                    )
                    started = perf_counter()
                    future = reviewer.submit(review, window, summary, ttft, tpot)
                    pending = future, window, started
                    review_times[window.window_id] = {
                        "reviewed_at": t_next,
                        "skipped_checks": [],
                    }

            t_cursor = t_next
            win_idx += 1
            if drained():
                break

        final_summary = advance(horizon)
        if pending is not None:
            replay_log.info(
                "已到观察终点 | 等待末次评审收尾", extra={"sim_time": sim.now}
            )
            future, window, started = pending
            _, finished = future.result()
            review_times[window.window_id]["ready_at"] = window.t1 + (
                finished - started
            )
    final_summary["autopilot_events"] = [
        {
            "window_id": o.window_id,
            **review_times.get(o.window_id, {}),
            "triggered": o.triggered,
            "trigger_kind": o.trigger_kind,
            "tier_hit": o.tier_hit,
            "promoted": o.promoted,
            "active_bundle_id": o.active_bundle_id,
            "delta_goodput": o.delta_goodput,
            "rounds_run": o.rounds_run,
            "candidates_evaluated": o.candidates_evaluated,
            "reason": o.reason,
        }
        for o in autopilot.history
    ]
    if timeline is not None and output_dir is not None:
        timeline.write(
            output_dir, spec, sim.ledger, final_summary, "autopilot", sim.now
        )
    return final_summary


def load_llm_client(reference: str) -> LLMClient:
    module, separator, factory = reference.partition(":")
    if not separator or not module or not factory.isidentifier():
        raise ValueError("--llm-client expects MODULE:FACTORY")
    client = getattr(import_module(module), factory)()
    if not callable(getattr(client, "complete", None)):
        raise TypeError(f"{reference} must return a client with a complete method")
    return client


def run_benchmark(
    workload_path: Path | None,
    output_dir: Path | None,
    *,
    method: str = "v0",
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"Unknown simulation method: {method}")
    if llm_client is not None and method != "autopilot":
        raise ValueError("llm_client requires method='autopilot'")
    spec, episodes = load_workload(workload_path)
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
    if method == "autopilot":
        replay_log.info(
            "输出目录 %s | 方括号内为模拟时间", output_dir, extra={"sim_time": 0.0}
        )
        verifier = SandboxVerifier(spec, profiles, max_workers=4)
        exp_pool = ExperiencePool(output_dir / "autopilot_experience_pool")
        client = llm_client if llm_client is not None else OpenAICompatibleClient()
        synth = BestOfNSynthesizer(client, n_candidates=4)
        ap_loop = AutoPilotLoop(
            verifier=verifier,
            experience_pool=exp_pool,
            synthesizer=synth,
        )
        summary = run_closed_loop_with_autopilot(
            spec=spec,
            episodes=episodes,
            profiles=profiles,
            autopilot=ap_loop,
            output_dir=output_dir,
        )
    else:
        timeline = ReplayTimeline()
        sim = ReplaySimulator(
            spec=spec,
            episodes=episodes,
            profiles=profiles,
            router_fn=route,
            elastic_policy=ElasticPolicy() if method == "v0" else None,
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
        f"{'Method':<28} | {'Serve SLO%':>10} | {'Train Ret%':>10} | {'Updates':>7} | "
        f"{'GPU*h':>7} | {'Goodput/GPU·h':>13} | {'Blackout(s)':>11} | {'RePrefill%':>10}"
    )
    print("-" * 114)
    for name, r in payload["results"].items():
        d = r["diagnostics"]
        print(
            f"{name:<28} | {r['serving_slo_pct']:>9.2f}% | {r['training_retention_pct']:>9.2f}% | "
            f"{r['valid_ppo_updates']:>7d} | {r['gpu_hours']:>7.4f} | {r['goodput_per_gpu_h']:>13.2f} | "
            f"{d['blackout_seconds']:>11.2f} | {d['reprefill_waste_pct']:>9.2f}%"
        )
        for ev in r.get("autopilot_events", ()):
            if ev["triggered"]:
                print(
                    f"  -> [{ev['window_id']}] {ev['trigger_kind']} | tier={ev['tier_hit']} "
                    f"| promoted={ev['promoted']} | dGP={ev['delta_goodput']:+.2f} | {ev['reason']}"
                )


if __name__ == "__main__":
    client = load_llm_client(cli.llm_client) if cli.llm_client is not None else None
    print_table(
        run_benchmark(cli.workload, cli.output, method=cli.method, llm_client=client)
    )
