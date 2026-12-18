# SPDX-License-Identifier: Apache-2.0

"""Event records for plotting a benchmark run, separate from candidate replays."""

from __future__ import annotations

import gzip
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

from areal.elastic.replay.objective import EpisodeRecord, TraceLedger


@dataclass
class ReplayTimeline:
    layouts: list[tuple] = field(default_factory=list)
    switches: list[dict] = field(default_factory=list)
    ppo_updates: list[float] = field(default_factory=list)
    polls: list[dict] = field(default_factory=list)
    searches: list[dict] = field(default_factory=list)
    progress_label: str = ""
    progress_total_s: float = 0.0
    _progress_start_wall: float = field(default_factory=time.monotonic, repr=False)
    _progress_last_wall: float = field(default=0.0, repr=False)
    _progress_last_pct: int = field(default=-1, repr=False)

    def _emit_progress(self, now: float, *, done: bool = False) -> None:
        if not self.progress_total_s or self.progress_total_s <= 0:
            return
        wall = time.monotonic()
        frac = 1.0 if done else min(1.0, max(0.0, float(now) / self.progress_total_s))
        pct_int = int(frac * 100)
        is_tty = sys.stderr.isatty()
        if not done:
            if is_tty and (wall - self._progress_last_wall) < 0.5:
                return
            if not is_tty and pct_int < self._progress_last_pct + 10:
                return
        self._progress_last_wall = wall
        self._progress_last_pct = pct_int
        elapsed = wall - self._progress_start_wall
        eta = (elapsed * (1.0 - frac) / frac) if (frac > 0.01 and not done) else 0.0
        filled = int(frac * 20)
        bar = (
            "=" * filled
            + (">" if filled < 20 and not done else "")
            + " " * max(0, 20 - filled - (1 if filled < 20 and not done else 0))
        )
        prefix = f"[{self.progress_label}] " if self.progress_label else ""
        msg = (
            f"{prefix}[{bar}] {frac * 100:5.1f}% "
            f"({min(now, self.progress_total_s):.0f}/{self.progress_total_s:.0f}s | "
            f"PPO={len(self.ppo_updates)} | {elapsed:.0f}s"
            + (f" ETA {eta:.0f}s)" if not done and frac > 0.01 else ")")
        )
        end = "\n" if (done or not is_tty) else ""
        lead = "\r" if is_tty else ""
        sys.stderr.write(f"{lead}{msg}{end}")
        sys.stderr.flush()

    def record_layout(self, now, actor_gpus, rollout_gpus, actor, rollout):
        layout = (actor_gpus, rollout_gpus, actor, rollout)
        if not self.layouts or self.layouts[-1][1:] != layout:
            self.layouts.append((now, *layout))

    def record_switch_start(self, now, actor, rollout, plan):
        self.switches.append(
            {
                "start": now,
                "end": None,
                "source_actor": actor,
                "source_rollout": rollout,
                "target_actor": plan.target_actor,
                "target_rollout": plan.target_rollout,
                "stages": [stage.name for stage in plan.stages],
            }
        )
        return len(self.switches) - 1

    def record_switch_end(self, now, index=-1):
        self.switches[index]["end"] = now

    def record_ppo_update(self, now):
        self.ppo_updates.append(now)
        self._emit_progress(now)

    def record_poll(self, now, signal):
        self.polls.append({"time": now, "signal": asdict(signal) if signal else None})
        self._emit_progress(now)

    def record_planner_result(self, started, ready_at, layer, target):
        self.searches.append(
            dict(time=started, ready_at=ready_at, layer=layer, target=target)
        )

    def record_search(self, now, plan):
        target = [plan.target_actor, plan.target_rollout] if plan else None
        self.searches.append({"time": now, "target": target})

    def write(self, directory: Path, spec, ledger: TraceLedger, summary, method, end):
        directory.mkdir(parents=True, exist_ok=True)
        records = [ep for ep in ledger.episodes.values() if ep.offered_at <= end]
        cohorts = defaultdict(list)
        with gzip.open(directory / "episodes.jsonl.gz", "wt", encoding="utf-8") as out:
            for ep in records:
                cohorts[ep.phase].append(ep)
                out.write(json.dumps(asdict(ep), separators=(",", ":")) + "\n")

        def metrics(episodes: list[EpisodeRecord]):
            offered = len(episodes)
            served = sum(ep.completed_at is not None for ep in episodes)
            trained = sum(ep.trained for ep in episodes)
            passed = good = 0
            for ep in episodes:
                if ep.passed_serving(ledger.ttft_slo, ledger.tpot_slo):
                    passed += 1
                    good += ep.trained
            calls = [call for ep in episodes for call in (ep.calls or [ep])]
            call_hits = sum(
                call.passed_serving(ledger.ttft_slo, ledger.tpot_slo) for call in calls
            )
            return {
                "offered": offered,
                "served": served,
                "trained": trained,
                "slo_pct": round(100 * passed / offered, 3) if offered else None,
                "actor_utilization_pct": round(100 * trained / served, 3)
                if served
                else None,
                "goodput_pct": round(100 * good / offered, 3) if offered else None,
                "calls": len(calls),
                "calls_slo_pct": round(100 * call_hits / len(calls), 3)
                if calls
                else None,
                "tool_waiting": sum(
                    bool(
                        ep.calls
                        and ep.completed_at is None
                        and ep.calls[-1].completed_at is not None
                    )
                    for ep in episodes
                ),
            }

        phase_specs = spec.get("phases", [{"name": name} for name in cohorts])
        phases = [phase | metrics(cohorts[phase["name"]]) for phase in phase_specs]
        result = {
            "trace": spec["workload_id"],
            "method": method,
            "end_s": end,
            **metrics(records),
            "phases": phases,
            "ppo": ledger.valid_ppo_updates,
            "gpu_s": ledger.g_used_gpu_seconds,
            "rollout_kv": summary["rollout_kv"],
            **{
                key: summary[key]
                for key in (
                    "rollout_output_tps_within_slo",
                    "actor_tps",
                    "good_output_tokens",
                    "goodput_per_gpu_h",
                )
            },
        }
        timeline = {
            "layouts": self.layouts,
            "switches": self.switches,
            "ppo_updates": self.ppo_updates,
        }
        control = {"polls": self.polls, "searches": self.searches}
        for name, data in (
            ("result", result),
            ("timeline", timeline),
            ("control", control),
        ):
            (directory / f"{name}.json").write_text(
                json.dumps(data, indent=2) + "\n", encoding="utf-8"
            )
