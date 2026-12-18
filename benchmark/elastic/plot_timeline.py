# SPDX-License-Identifier: Apache-2.0

"""Render Autoscaling timelines from CPU replay workloads and receipts."""

import argparse
import gzip
import json
import math
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.ticker import MaxNLocator
from PIL import Image

if __package__:
    from ._timeline_style import SHAPES, draw_deployment, draw_panel
    from .run_sim import load_workload
else:
    from _timeline_style import SHAPES, draw_deployment, draw_panel
    from run_sim import load_workload


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interpolate(first, last, fraction):
    return first + (last - first) * fraction


def passed(call, ttft, tpot):
    start, first, end = call["offered_at"], call["first_token_at"], call["completed_at"]
    return (
        first is not None
        and end is not None
        and first - start <= ttft
        and (end - first) / max(1, call["output_tokens"] - 1) <= tpot
    )


def workload_band(name, phase, depth_buckets=None):
    duration = phase["end_s"] - phase["start_s"]
    ramp = phase["name"].startswith("ramp")
    start = phase.get("arrival_rate_start", phase.get("arrival_rate", 0))
    end = phase.get("arrival_rate_end", start)
    label = "↔" if ramp else f"{start:g}"
    depth_shapes = ["hotpot_shallow", "hotpot_deep"]
    if depth_buckets:
        for index, (low, high) in enumerate(depth_buckets):
            style = depth_shapes[index]
            key = f"{style}_{low}_{high}"
            SHAPES[key] = (SHAPES[style][0], f"{low}–{high} calls")
            depth_shapes[index] = key
    spans = []
    width = 5 if ramp else duration
    for index in range(math.ceil(duration / width)):
        offset = index * width
        length = min(width, duration - offset)
        position = (offset + length / 2) / duration
        shape = "all"
        if name.startswith("aops"):
            shape = "aops"
        elif name.startswith("hotpot"):
            shape = "hotpot"
        if "deep_share_start" in phase:
            fraction = interpolate(
                phase["deep_share_start"], phase["deep_share_end"], position
            )
            shape = [*depth_shapes, fraction]
        elif "long_share_start" in phase:
            fraction = interpolate(
                phase["long_share_start"], phase["long_share_end"], position
            )
            shape = ["aops_short_output", "aops_long_output", fraction]
        elif phase.get("synthetic_tool_delay_start_s") or phase.get(
            "synthetic_tool_delay_end_s"
        ):
            delay = interpolate(
                phase["synthetic_tool_delay_start_s"],
                phase["synthetic_tool_delay_end_s"],
                position,
            )
            shape = ["aops", "aops_wait", delay / 3.0]
        spans.append((shape, interpolate(start, end, position), length))
    if not ramp and "deep_share_start" in phase:
        if depth_buckets and phase["deep_share_start"] in (0, 1):
            low, high = depth_buckets[int(phase["deep_share_start"])]
            label += f" · {low}–{high} calls"
        else:
            label += f" · {phase['deep_share_start']:.0%} deep"
    if not ramp and "long_share_start" in phase:
        label += " · long" if phase["long_share_start"] else " · short"
    if not ramp and phase.get("synthetic_tool_delay_start_s"):
        label += f" · +{phase['synthetic_tool_delay_start_s']:g} s"
    return dict(label=label, spans=spans)


def add_interval(events, start, stop, end):
    if start <= end and (stop is None or start < stop):
        events[start] += 1
        if stop is not None and stop <= end:
            events[stop] -= 1


def fresh_trajectory_finishes(episodes, updates, max_staleness):
    for episode in episodes:
        at = episode["completed_at"]
        if at is None:
            continue
        version = min(call["policy_version"] for call in episode["calls"])
        if bisect_right(updates, at) - version <= max_staleness:
            yield at


def count_series(events, end):
    count, series = 0, [(0, 0)]
    for at, change in sorted(events.items()):
        if change:
            count += change
            assert count >= 0
            series.append((at, count))
    return [*series, (end, count)]


def count_track(series):
    times, counts = zip(*series)
    peak = max(counts)
    tick = 10 ** max(0, math.floor(math.log10(max(1, peak))) - 1)
    top = max(2, math.ceil(peak / (2 * tick)) * (2 * tick))
    return times, counts, top


def receipt_tracks(episodes, bounds, end, ttft, tpot):
    offered, goodput = [], []
    inflight, overdue = Counter(), Counter()
    measured, violated = Counter(), Counter()
    phase_offers, phase_hits = Counter(), Counter()
    minute_served, minute_trained = Counter(), Counter()
    for ep in episodes:
        at = ep["offered_at"]
        minute = int(at // 60)
        good = ep["trained"]
        if ep["completed_at"] is not None:
            minute_served[minute] += 1
            minute_trained[minute] += good
        for call in ep.get("calls") or [ep]:
            start, first, done = (
                call["offered_at"],
                call["first_token_at"],
                call["completed_at"],
            )
            success = passed(call, ttft, tpot)
            good = good and success
            offered.append((start, success))
            cohort = bisect_right(bounds, start) - 1
            phase_offers[cohort] += 1
            phase_hits[cohort] += success
            add_interval(inflight, start, done, end)
            add_interval(overdue, start + ttft, first, end)
            if first is not None and done is not None:
                complete_minute = int(done // 60)
                measured[complete_minute] += 1
                avg_tpot = (done - first) / max(1, call["output_tokens"] - 1)
                violated[complete_minute] += avg_tpot > tpot
        goodput.append((at, good))
    return dict(
        offered=offered,
        goodput=goodput,
        task_offers=[at for at, _ in goodput],
        phase_slo=[
            phase_hits[i] / phase_offers[i] if phase_offers[i] else math.nan
            for i in range(len(bounds) - 1)
        ],
        minute_ppo_utilization={
            i: minute_trained[i] / count for i, count in minute_served.items()
        },
        queue=count_series(overdue, end),
        queue_ttft_seconds=ttft,
        task_tpot=dict(
            unit="calls",
            limit_seconds=tpot,
            offered=len(offered),
            minutes=[(i, measured[i], violated[i]) for i in sorted(measured)],
        ),
    ), count_track(count_series(inflight, end))


def control_tracks(timeline, control, end):
    gpu, occupied = [], []
    gpu_cost, last, gpus = 0.0, 0.0, 0
    for at, actor_gpus, rollout_gpus, *_ in timeline["layouts"]:
        gpu_cost += (at - last) * gpus
        gpu.append((at, gpu_cost))
        last, gpus = at, actor_gpus + rollout_gpus
        occupied.append((at, gpus))
    gpu_cost += (end - last) * gpus
    gpu.append((end, gpu_cost))
    occupied.append((end, gpus))
    searches = [
        dict(
            at=row["time"],
            search_at=row["time"],
            ready_at=end if row["ready_at"] is None else row["ready_at"],
            pending=row["ready_at"] is None,
        )
        for row in control["searches"]
    ]
    return gpu_cost, gpu, occupied, searches


def decorate_panel(fig, layout, spec, result, timeline, peak_gpus, phases):
    title, subtitle = fig.texts[-2:]
    title.set_y(0.964)
    ttft, tpot = (spec["objective"][key] for key in ("ttft_seconds", "tpot_seconds"))
    runtime = spec["runtime"]
    batch_size = runtime["batch_size"]
    if runtime.get("rollout_concurrency_mode", "shared") == "shared":
        slots = batch_size * runtime["max_staleness"]
        concurrency = f"{slots:,} shared session slots"
    else:
        slots = runtime.get("max_batch_sequences", batch_size)
        concurrency = f"{slots:,} call slots per replica"
    subtitle.set_text(
        f"{result['end_s'] / 60:g} min CPU replay  ·  PPO batch {batch_size}  ·  {concurrency}  ·  "
        f"TTFT ≤ {ttft:g} s  ·  TPOT ≤ {1000 * tpot:g} ms\n"
        f"{result['calls']:,} model calls  ·  " + subtitle.get_text()
    )
    subtitle.set_y(0.924)
    metrics = (
        (
            "Rollout output TPS within SLO",
            f"{result['rollout_output_tps_within_slo']:,.0f}",
        ),
        ("Actor TPS", f"{result['actor_tps']:,.0f}"),
        ("Total GPU·h", f"{result['gpu_s'] / 3600:,.2f}"),
        ("Goodput / GPU·h", f"{result['goodput_per_gpu_h']:,.0f} tokens/GPU·h"),
    )
    for x, (label, value) in zip((0.031, 0.35, 0.52, 0.70), metrics):
        fig.text(x, 0.907, label, color="#b6c1c4", fontsize=11)
        fig.text(x, 0.882, value, color="#eff4f3", fontsize=17, weight="semibold")
    gpu_ax = fig.axes[-2]
    if peak_gpus > 96:
        top = 8 * math.ceil(peak_gpus / 8)
        gpu_ax.set_yticks([0, top // 2, top])
    box = layout.get_subplotspec()
    grid = box.get_gridspec()
    heights = list(grid.get_height_ratios())
    previous_total = sum(heights)
    heights[box.rowspan.stop] = 0.65
    heights[box.rowspan.start] = 3.0
    fig.set_figheight(fig.get_figheight() * sum(heights) / previous_total)
    grid.set_height_ratios(heights)
    fig.subplots_adjust()
    layout.set_visible(False)
    draw_deployment(
        fig, layout.get_position().bounds, timeline, result["end_s"], phases
    )
    for axis in fig.axes[-2:]:
        low, high = axis.get_ylim()
        if high - low > 12:
            axis.yaxis.set_major_locator(MaxNLocator(5, integer=True))


def tool_wait_track(source, episodes, end):
    by_id = {episode["episode_id"]: episode for episode in source}
    waiting = Counter()
    for episode in episodes:
        turns = by_id[episode["episode_id"]].get("turns", ())
        for call, turn in zip(episode.get("calls", ()), turns):
            done, delay = call["completed_at"], turn.get("tool_seconds")
            if done is not None and delay:
                add_interval(waiting, done, done + delay, end)
    series = [(0.0, 0)]
    count = 0
    for at, change in sorted(waiting.items()):
        count += change
        series.append((at, count))
    return count_track([*series, (end, count)])


def plot_phases(spec, end):
    phases = [
        phase | {"end_s": min(end, phase["end_s"])}
        for phase in spec.get("phases", ())
        if phase["start_s"] < end
    ]
    return phases or [{"name": "Replay", "start_s": 0, "end_s": end}]


def fraction(value):
    return value / 100 if value is not None else math.nan


def render_panel(workload, run, output, number, title=None):
    spec, source = load_workload(workload)
    result, timeline, control = (
        load(run / f"{key}.json") for key in ("result", "timeline", "control")
    )
    with gzip.open(run / "episodes.jsonl.gz", "rt", encoding="utf-8") as stream:
        episodes = [json.loads(line) for line in stream]
    end = result["end_s"]
    phases = plot_phases(spec, end)
    by_phase = {phase["name"]: phase for phase in result["phases"]}
    bounds = [phase["start_s"] for phase in phases] + [phases[-1]["end_s"]]
    ttft, tpot = (spec["objective"][key] for key in ("ttft_seconds", "tpot_seconds"))
    tracks, inflight = receipt_tracks(episodes, bounds, end, ttft, tpot)
    gpu_cost, gpu, occupied, searches = control_tracks(timeline, control, end)
    offered = tracks["offered"]
    call_slo = (
        sum(success for _, success in offered) / len(offered) if offered else math.nan
    )
    goodput = (
        sum(good for _, good in tracks["goodput"]) / len(episodes)
        if episodes
        else math.nan
    )
    adapted_result = dict(
        completed=result["served"],
        offered=result["offered"],
        updates=result["ppo"],
        end=end,
        switches=timeline["switches"],
        searches=searches,
        pool_label="On-demand GPUs",
        gpu_seconds=gpu_cost,
        publications=timeline["ppo_updates"],
        offered_slo=call_slo,
        phase_slo=tracks.pop("phase_slo"),
        ppo_utilization=fraction(result["actor_utilization_pct"]),
        phase_ppo_utilization=[
            fraction(by_phase.get(phase["name"], result)["actor_utilization_pct"])
            for phase in phases
        ],
        offered_goodput=goodput,
        phase_goodput=[
            fraction(by_phase.get(phase["name"], result)["goodput_pct"])
            for phase in phases
        ],
    )
    tracks.update(
        gpu=gpu, occupied=occupied, tool_waiting=tool_wait_track(source, episodes, end)
    )
    trace = dict(
        phases=[(p["start_s"], p["end_s"], p["name"]) for p in phases],
        episodes=[ep for ep in source if ep["available_at"] <= end],
        call_arrivals=[at for at, _ in offered],
        plan=[
            workload_band(spec["workload_id"], p, spec.get("depth_buckets"))
            for p in phases
        ],
    )
    if source and all(len(episode.get("turns", ())) > 1 for episode in source):
        trace["fresh_trajectory_finishes"] = list(
            fresh_trajectory_finishes(
                episodes,
                timeline["ppo_updates"],
                spec["runtime"]["max_staleness"],
            )
        )
    title = title or spec.get("title", spec["workload_id"])
    method = {
        "v0": "Autoscaling v0",
        "elastic_actor": "Elastic Actor",
    }.get(result["method"], "Fixed")
    peak_gpus = max(count for _, count in occupied)

    def decorate(fig, layout):
        decorate_panel(fig, layout, spec, result, timeline, peak_gpus, phases)

    return draw_panel(
        trace,
        adapted_result,
        tracks,
        output=output,
        title=f"Trace {number}   ·   {title}   ·   {method}",
        inflight=inflight,
        decorate=decorate,
    )


def stitch(panels, output):
    sizes = []
    for path in panels:
        with Image.open(path) as panel:
            sizes.append(panel.size)
    gap = 16
    width = sum(w for w, _ in sizes) + gap * (len(sizes) - 1)
    height = max(h for _, h in sizes)
    sheet = Image.new("RGB", (width, height), "#434849")
    left = 0
    for path in panels:
        with Image.open(path) as panel:
            sheet.paste(panel, (left, 0))
            left += panel.width + gap
    sheet.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--run",
        type=Path,
        nargs=2,
        metavar=("WORKLOAD", "RESULT_DIR"),
        action="append",
        help="Repeat to arrange multiple panels side by side",
    )
    source.add_argument(
        "--directory",
        type=Path,
        help="Experiment with trace_labels in manifest.json and results/<trace>/v0",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.directory:
        root = args.directory
        runs = [
            (root / f"{name}.json", root / "results" / name / "v0", title)
            for name, title in load(root / "manifest.json")["trace_labels"].items()
        ]
    else:
        runs = [(workload, run, None) for workload, run in args.run]
    if not runs:
        parser.error("at least one replay is required")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if len(runs) == 1:
        workload, run, title = runs[0]
        render_panel(workload, run, args.output, 1, title)
    else:
        with TemporaryDirectory() as temp:
            panels = [
                render_panel(workload, run, Path(temp) / f"{index}.png", index, title)
                for index, (workload, run, title) in enumerate(runs, 1)
            ]
            stitch(panels, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
