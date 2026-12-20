# SPDX-License-Identifier: Apache-2.0

"""Run Legato elastic Serving and Training replay on CPU without PyTorch."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import types
from dataclasses import asdict, replace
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

from areal.elastic.policy.replay_policy import (  # noqa: E402
    ROUTING,
    SERVING,
    TRAINING,
    ReplayPolicy,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing", type=str.lower, choices=ROUTING)
    parser.add_argument("--serving", type=str.upper, choices=SERVING)
    parser.add_argument(
        "--training",
        type=lambda s: s.lower() if s.lower() == "slo-driven" else s.upper(),
        choices=TRAINING,
    )
    parser.add_argument(
        "--arrival",
        action="store_true",
        help="Use external episode arrivals for T2/T3 Actor sizing, keeping the original trigger.",
    )
    parser.add_argument(
        "--resident",
        action="store_true",
        help="Keep a positive Actor size while idle with SLO-driven training.",
    )
    parser.add_argument(
        "--fixed-initial", action="store_true", help="Keep the initial layout fixed"
    )
    parser.add_argument(
        "--workload",
        type=Path,
        required=True,
        help="Self-contained workload JSON, spec.json or workload directory",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output directory for summary, timeline, and episode records",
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
    args = parser.parse_args()
    axes = (args.routing, args.serving, args.training)
    if args.fixed_initial:
        if any(value is not None for value in axes):
            parser.error("--fixed-initial cannot be combined with an elastic policy.")
        args.policy = None
    elif None in axes:
        parser.error(
            "Specify --routing, --serving and --training together, or --fixed-initial."
        )
    else:
        try:
            args.policy = ReplayPolicy(*axes)
        except ValueError as exc:
            parser.error(str(exc))
    if args.arrival and args.training not in ("T2", "T3"):
        parser.error("--arrival requires --training T2 or T3")
    if args.resident and args.training != "slo-driven":
        parser.error("--resident requires --training slo-driven")
    if args.tps_output_capacity is not None and args.serving != "S2":
        parser.error("--tps-output-capacity requires S2")
    return args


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

from areal.elastic.policy import ElasticPolicy  # noqa: E402
from areal.elastic.policy.capacity import (  # noqa: E402
    POISSON_PASS_RATIO,
    TRAIN_TARGET_UTIL,
)
from areal.elastic.replay import (  # noqa: E402
    ReplaySimulator,
    build_loaded_profiles,
)
from areal.elastic.replay_timing import PLANNER_MS  # noqa: E402, F401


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
        raise ValueError("--workload is required")
    path = workload_path / "spec.json" if workload_path.is_dir() else workload_path
    spec = json.loads(path.read_text(encoding="utf-8"))
    source = _episode_source(path, spec)
    if source != path:
        return spec, json.loads(source.read_text(encoding="utf-8"))["episodes"]
    return spec, spec["episodes"]


def _load_s2_capacity(workload_path: Path | None, spec: dict, runtime: dict) -> float:
    if workload_path is None:
        raise ValueError("S2 needs --tps-output-capacity for the default workload")
    root = workload_path.parent if workload_path.is_file() else workload_path
    path = root / "s2_capacity.json"
    if not path.is_file():
        raise ValueError(f"S2 needs {path} or --tps-output-capacity")
    profile = json.loads(path.read_text(encoding="utf-8"))
    if not profile.get("rollout_kv_cache"):
        raise ValueError(f"Recalibrate {path} with multi-turn KV reuse before using S2")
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
        raise ValueError(f"Rollout configuration differs from calibration in {path}")
    dataset = profile["workload_dataset"][spec["workload_id"]]
    concurrency = profile["probe_concurrency"][dataset]
    if concurrency != runtime["batch_size"] * runtime["max_staleness"]:
        raise ValueError(f"Recalibrate {path} for {dataset} at BS × max_staleness")
    return float(profile["output_tps"][dataset])


def _apply_edit_history(
    episodes: list[dict[str, Any]],
    history_path: Path,
    *,
    segmented_reuse: bool,
    rollout_kv_cache: bool,
) -> list[dict[str, Any]]:
    result = [dict(ep) for ep in episodes]
    seen = set()
    with history_path.open(encoding="utf-8") as history:
        for ep, line in zip(result, history, strict=True):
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
                    turn["shared_prefix_tokens"] = min(turn["input_tokens"], edits[i])
    return result


def run_benchmark(
    workload_path: Path | None,
    output_dir: Path | None,
    *,
    policy: ReplayPolicy | None = None,
    arrival: bool = False,
    resident: bool = False,
    fixed_initial: bool = False,
    gpu_limit: int | None = None,
    segmented_reuse: Path | None = None,
    rollout_kv_cache: bool | Path | None = None,
    tps_output_capacity: float | None = None,
) -> dict[str, Any]:
    if fixed_initial == (policy is not None):
        raise ValueError("Specify either fixed_initial or a ReplayPolicy")
    if arrival and (not policy or policy.training not in ("T2", "T3")):
        raise ValueError("Arrival sizing requires a T2 or T3 baseline")
    if resident and (not policy or policy.training != "slo-driven"):
        raise ValueError("Resident ablation requires SLO-driven training")
    method = policy.key if policy else "fixed_initial"
    strategy = policy.serving if policy else None
    if tps_output_capacity is not None and strategy != "S2":
        raise ValueError("tps_output_capacity requires S2")
    step_training = policy is not None and policy.training == "slo-driven"
    spec, episodes = load_workload(workload_path)
    runtime = spec["runtime"]
    if step_training and runtime.get("rollout_concurrency_mode", "shared") != "shared":
        raise ValueError(f"{method} requires shared rollout concurrency")
    s2 = strategy == "S2"
    calibrated = s2 and tps_output_capacity is None
    if calibrated:
        tps_output_capacity = _load_s2_capacity(workload_path, spec, runtime)

    actor_prefix = None
    # Keep explicit one-sided cache ablations. Reuse never selects the Actor policy.
    if (
        policy is not None
        and rollout_kv_cache is None
        and segmented_reuse is None
        and any(len(ep.get("turns", ())) > 1 for ep in episodes)
    ):
        rollout_kv_cache = True
        actor_prefix = "reuse"
        if workload_path is not None:
            history = _episode_source(workload_path, spec).with_suffix(".history.jsonl")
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
        episodes = _apply_edit_history(
            episodes,
            history_path,
            segmented_reuse=segmented_reuse is not None,
            rollout_kv_cache=bool(rollout_kv_cache),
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
        suffix = "_arrival" if arrival else "_resident" if resident else ""
        if segmented_reuse:
            suffix += "_segmented"
        if rollout_kv_cache:
            suffix += "_kv_history" if history_path else "_kv"
        output_dir = base / workload_id / (method + suffix)

    profiles = build_loaded_profiles(spec)
    if policy is not None:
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
    elastic_policy = (
        ElasticPolicy(
            policy=policy,
            single_replica_profiles=profiles if strategy == "S3" else None,
            probe=runtime.get("rollout_capacity_workload", "observed"),
            arrival=arrival,
            resident=resident,
            tps_output_capacity=tps_output_capacity or 0.0,
        )
        if policy is not None
        else None
    )
    sim = ReplaySimulator(
        spec=spec,
        episodes=episodes,
        profiles=profiles,
        gpu_limit=gpu_limit,
        actor_prefix=actor_prefix,
        rollout_kv_cache=bool(rollout_kv_cache),
        elastic_policy=elastic_policy,
        timeline=timeline,
    )
    summary = sim.run(until_time=spec.get("observation_seconds"))
    if policy is not None:
        summary.update(
            policy=asdict(policy),
            serving_routing="s3_concentrated"
            if policy.routing == "concentrated"
            else "episode_kv_load",
            drain_scope="episode",
            serving_trigger="output_tps" if s2 else "workload_pattern",
            serving_capacity="offline_output_tps"
            if s2
            else "online_single_replica_rps",
            training_dispatch="sequence_compute",
            training_trigger="serving_poll" if step_training else "trajectory_capacity",
        )
        assert not summary["diagnostics"]["aborted_requests"]
        assert set(sim.home) == sim._admitted_episodes
        pending = sum(
            (sim.now - t) * len(sim.replicas[r].slots) for r, t in sim.closing.items()
        )
        summary["affinity"] = dict(
            sim.affinity,
            pending=len(sim.closing),
            drain_gpu_h=(sim.affinity["drain_gpu_s"] + pending) / 3600,
        )
    if step_training:
        summary.update(
            joint_steps=2,
            training_poll_s=sim.poll_interval_s,
            fixed_s3=strategy == "S3",
            early_intake_stop=False,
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
    if policy is not None:
        assert sim.elastic_policy is not None
        summary["training_target_util"] = TRAIN_TARGET_UTIL
        summary["rollout_strategy"] = policy.serving
        summary["midstep_expansion"] = sim.midstep_expansion
        summary["midstep_shrink"] = sim.midstep_shrink
        if s2:
            summary["tps_output_capacity"] = tps_output_capacity
            summary["tps_target_util"] = sim.elastic_policy.tps_target_util
        else:
            summary["slo_target_util"] = sim.elastic_policy.slo_target_util
            summary["routing_window_s"] = sim.elastic_policy.trigger_gate.lookback_s
        if calibrated or strategy == "S3":
            summary["probe_concurrency"] = (
                runtime["batch_size"] * runtime["max_staleness"]
            )
            summary["capacity_pass_ratio"] = POISSON_PASS_RATIO

    timeline._emit_progress(sim.now, done=True)
    timeline.write(output_dir, spec, sim.ledger, summary, method, sim.now)
    if policy is not None:
        assert set(sim.pending_event) == set(sim.closing)
        (output_dir / "scale_in.json").write_text(
            json.dumps(dict(events=sim.scale_events, admitted=sim.bound_at))
        )

    payload = {
        "workload_id": spec["workload_id"],
        "episode_count": len(episodes),
        "results": {method: summary},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    # Keep the archived result schema. Record the two ablations alongside it.
    (output_dir / "selection.json").write_text(
        json.dumps(
            dict(
                policy=asdict(policy) if policy else None,
                arrival=arrival,
                resident=resident,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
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
            policy=cli.policy,
            arrival=cli.arrival,
            resident=cli.resident,
            fixed_initial=cli.fixed_initial,
            gpu_limit=cli.gpu_limit,
            segmented_reuse=cli.segmented_reuse,
            rollout_kv_cache=cli.rollout_kv_cache,
            tps_output_capacity=cli.tps_output_capacity,
        )
    )
