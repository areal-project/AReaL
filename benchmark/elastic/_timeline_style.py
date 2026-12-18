# SPDX-License-Identifier: Apache-2.0

"""Matplotlib layout shared by the Elastic replay timeline panels."""

import math
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter

BACKGROUND = "#191919"
GRID = "#393939"
FOREGROUND = "#f3f3f3"
MUTED = "#9a9a9a"
BLUE = "#487de0"
GREEN = "#64d597"
RED = "#ff696b"
ORANGE = "#ff984f"
PURPLE = "#ad85ed"
PINK = "#ef88bd"
TEAL = "#67c9ba"


def time_label(seconds, _=None):
    seconds = round(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


SHAPES = {
    "aops": ("#aa91d9", "AoPS"),
    "aops_wait": ("#ebaa6a", "Added tool wait"),
    "aops_short_output": ("#aa91d9", "Short output"),
    "aops_long_output": ("#ebaa6a", "Long output"),
    "hotpot": ("#79aacf", "HotpotQA"),
    "hotpot_shallow": ("#79aacf", "1–3 calls"),
    "hotpot_deep": ("#ebaa6a", "4+ calls"),
    "all": ("#79aacf", "Workload"),
}


def draw_reconfigurator(search, events):
    for event in events:
        trigger, start, ready = event["at"], event["search_at"], event["ready_at"]
        search.plot(trigger, 0.50, marker="o", ms=5, color=PURPLE)
        search.hlines(0.50, trigger, start, color=MUTED, lw=1.5, ls="--")
        search.vlines(start, 0.50, 0.73, color=PURPLE, lw=1.3)
        search.hlines(0.73, start, ready, color=PURPLE, lw=3)
        if not event["pending"]:
            search.plot(ready, 0.73, marker="s", ms=4, color=TEAL, zorder=4)
    handles = [
        Line2D([], [], marker="o", ls="none", color=PURPLE, label="Trigger"),
        Line2D([], [], ls="--", color=MUTED, label="Waiting to search"),
        Line2D([], [], color=PURPLE, lw=3, label="Search"),
        Line2D([], [], marker="s", ls="none", color=TEAL, label="Search ready"),
    ]
    handles.append(Patch(color=PURPLE, alpha=0.3, label="Waiting to apply"))
    search.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(1.004, 1.30),
        frameon=False,
        labelcolor=MUTED,
        fontsize=9,
        ncol=len(handles),
    )


def draw_task_tpot(ax, data, end):
    if data is None or not data["minutes"]:
        ax.set_yticks([])
        ax.text(
            0.5,
            0.5,
            "No TPOT receipts",
            transform=ax.transAxes,
            color=MUTED,
            ha="center",
            va="center",
        )
        return
    bins = data["minutes"]
    measured = sum(count for _, count, _ in bins)
    violations = sum(failed for _, _, failed in bins)
    peak = max(failed for _, _, failed in bins)
    for minute, _, failed in bins:
        left = 60 * minute
        right = min(left + 60, end)
        ax.hlines(failed, left, right, color=ORANGE, linewidth=1.7)
        if failed:
            ax.fill_between([left, right], 0, failed, color=ORANGE, alpha=0.32)
    top = max(1, peak)
    ax.set_ylim(-0.07 * top, 1.2 * top)
    ax.set_yticks([0, top])
    unit = data.get("unit", "tasks")
    caption = (
        f"{violations:,} violations · {measured:,}/{data['offered']:,} {unit} measured"
    )
    ax.text(
        1, 1.04, caption, transform=ax.transAxes, ha="right", color=MUTED, fontsize=9
    )


def slo_label(value):
    return f"{value:.2%}" if math.isfinite(value) else "N/A"


def draw_workload(arrival, trace, bounds):
    """Draw the offered rate and the short/long composition of each phase."""
    edges, rates, phase_notes = [0], [], []
    shape_keys = set()
    for phase in trace["plan"]:
        phase_notes.append(phase["label"])
        for shape, rate, duration in phase["spans"]:
            left = edges[-1]
            edges.append(left + duration)
            rates.append(rate)
            if isinstance(shape, list):
                old, new, fraction = shape
                split = 0.095 * (1 - fraction)
                bands = [(old, 0, split), (new, split, 0.095)]
            else:
                bands = [(shape, 0, 0.095)]
            for key, bottom, top in bands:
                arrival.axvspan(
                    left,
                    edges[-1],
                    ymin=bottom,
                    ymax=top,
                    color=SHAPES[key][0],
                    alpha=0.85,
                    lw=0,
                    zorder=5,
                )
                shape_keys.add(key)
    arrival.stairs(rates, edges, color=BLUE, lw=2, label="Target rate")
    arrival.stairs(rates, edges, color=BLUE, alpha=0.10, fill=True, lw=0)
    samples = Counter(int(ep["available_at"] // 30) for ep in trace["episodes"])
    bins = sorted(samples)
    arrival.plot(
        [30 * i + 15 for i in bins],
        [samples[i] / 30 for i in bins],
        color=BLUE,
        alpha=0.52,
        lw=1,
        label="30 s sample",
    )
    call_samples = Counter(int(at // 30) for at in trace.get("call_arrivals", ()))
    if call_samples:
        call_bins = sorted(call_samples)
        arrival.plot(
            [30 * i + 15 for i in call_bins],
            [call_samples[i] / 30 for i in call_bins],
            color=TEAL,
            alpha=0.82,
            lw=1.2,
            label="Model calls/s",
        )
    fresh = Counter(int(at // 30) for at in trace.get("fresh_trajectory_finishes", ()))
    if fresh:
        fresh_bins = range(max(fresh) + 1)
        arrival.plot(
            [30 * i + 15 for i in fresh_bins],
            [fresh[i] / 30 for i in fresh_bins],
            color="#ebaa6a",
            alpha=0.92,
            lw=1.2,
            label="Fresh trajectories/s",
        )
    height = (
        max(
            rates
            + [
                max(series.values(), default=0) / 30
                for series in (samples, call_samples, fresh)
            ]
        )
        * 1.25
    )
    arrival.set_ylim(0, height or 1)
    for start, stop, label in zip(bounds, bounds[1:], phase_notes):
        arrival.text(
            (start + stop) / 2,
            height * 0.84,
            label,
            color=FOREGROUND,
            fontsize=10,
            ha="center",
        )
    handles, _ = arrival.get_legend_handles_labels()
    handles.extend(
        Patch(color=color, label=label)
        for key, (color, label) in SHAPES.items()
        if key in shape_keys
    )
    arrival.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(1.004, 1.31),
        ncol=len(handles),
        frameon=False,
        labelcolor=MUTED,
        fontsize=9,
    )


def draw_panel(trace, result, tracks, *, output, title, inflight, decorate):
    end = result["end"]
    tpot = tracks["task_tpot"]
    bound = [p[0] for p in trace["phases"]] + [trace["phases"][-1][1]]
    search_height = 0.65 if result["searches"] else 0.50
    ratios = [1.2, 1, 1, 1.35, 1, 1, 1, 0.72, 0.39, 0.9, search_height, 0.70, 0.88]
    overdue = tracks["queue_ttft_seconds"]
    occupied = tracks["occupied"]
    tool_waiting = tracks["tool_waiting"]
    peak_gpus = max(count for _, count in occupied)
    labels = [
        (
            "Workload trace",
            "Tasks/s · calls/s" if trace["call_arrivals"] else "Tasks/s",
        ),
        ("Inflight model calls", f"Peak {max(inflight[1]):,} model calls"),
        ("Waiting for tools", f"Peak {max(tool_waiting[1]):,} tasks"),
        ("Rollout SLO", f"Overall {result['offered_slo']:.3%}"),
        ("Actor utilization", f"Overall {slo_label(result['ppo_utilization'])}"),
        ("Overall Goodput", f"Overall {result['offered_goodput']:.2%}"),
        ("Waiting for first token", f"Wait > {overdue:g} s (TTFT)"),
        ("TPOT violations", f"> {1000 * tpot['limit_seconds']:g} ms/token · calls/min"),
        ("Actor PPO", ""),
        ("Deployment config", "Actor / Rollout"),
        ("Reconfigurator", ""),
        ("GPUs in use", f"Peak {peak_gpus} GPUs"),
        ("Cumulative GPU·h", f"{result['gpu_seconds'] / 3600:.2f} GPU·h"),
    ]
    fig, axes = plt.subplots(
        len(ratios),
        1,
        figsize=(14, 12.2 + 1.4 * 4),
        sharex=True,
        gridspec_kw=dict(height_ratios=ratios),
    )
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0.206, right=0.975, top=0.842, bottom=0.076, hspace=0.34)
    (
        arrival,
        inflight_ax,
        tool_ax,
        slo,
        utilization,
        goodput,
        waiting,
        tpot_ax,
        versions,
        layout,
        search,
        pilot,
        gpu,
    ) = axes
    for ax in axes:
        ax.set_facecolor(BACKGROUND)
        ax.set_xlim(0, end)
        ax.tick_params(colors=MUTED, labelsize=10, length=0, pad=5)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        for boundary in bound[1:-1]:
            ax.axvline(boundary, color="#575757", lw=0.9, zorder=1)
    for ax in (arrival, slo, waiting, tpot_ax, gpu):
        ax.grid(axis="y", color=GRID, alpha=0.65, lw=0.8)
    for ax in (versions, layout, search):
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.axhline(0.5, color=GRID, lw=0.7, ls="--")
    for ax, (main, sub) in zip(axes, labels):
        ax.text(
            -0.23,
            0.61 if sub else 0.5,
            main,
            transform=ax.transAxes,
            va="center",
            color=FOREGROUND,
            fontsize=12,
        )
        if sub:
            ax.text(
                -0.23,
                0.30,
                sub,
                transform=ax.transAxes,
                va="center",
                color=MUTED,
                fontsize=10,
            )

    def legend(ax, ncol):
        ax.legend(
            loc="upper right",
            bbox_to_anchor=(1.004, 1.22),
            ncol=ncol,
            frameon=False,
            labelcolor=MUTED,
            fontsize=9,
            handlelength=1.6,
            columnspacing=1.15,
        )

    draw_workload(arrival, trace, bound)
    for axis, series, color in (
        (inflight_ax, inflight, PURPLE),
        (tool_ax, tool_waiting, "#89aee7"),
    ):
        if axis is not None:
            times, counts, top = series
            axis.step(times, counts, where="post", color=color, lw=1.2)
            axis.fill_between(times, counts, step="post", color=color, alpha=0.14)
            axis.set_ylim(0, 1.04 * top)
            axis.set_yticks([0, top // 2, top])
            axis.grid(axis="y", color=GRID, alpha=0.65, lw=0.8)

    totals, passes = Counter(), Counter()
    for time, passed in tracks["offered"]:
        minute = int(time // 60)
        totals[minute] += 1
        passes[minute] += passed
    minutes = sorted(totals)
    slo.plot(
        [60 * i + 30 for i in minutes],
        [passes[i] / totals[i] for i in minutes],
        color=GREEN,
        alpha=0.53,
        lw=1.4,
        label="Per minute",
    )
    slo.stairs(
        result["phase_slo"], bound, color=GREEN, lw=1.9, label="By phase", baseline=None
    )
    slo.set_ylim(0, 1.42)
    slo.set_yticks([0, 1])
    slo.yaxis.set_major_formatter(PercentFormatter(1))
    for start, stop, raw in zip(bound, bound[1:], result["phase_slo"]):
        slo.text(
            (start + stop) / 2,
            1.09,
            slo_label(raw),
            color=GREEN,
            ha="center",
            va="center",
            fontsize=9,
        )
    legend(slo, 6)

    phase_utilization = result["phase_ppo_utilization"]
    minute_utilization = tracks["minute_ppo_utilization"]
    utilization.plot(
        [60 * i + 30 for i in minutes],
        [minute_utilization.get(i, math.nan) for i in minutes],
        color=ORANGE,
        alpha=0.53,
        lw=1.4,
        label="Per minute",
    )
    utilization.stairs(
        phase_utilization, bound, color=ORANGE, lw=1.9, label="By phase", baseline=None
    )
    utilization.set_ylim(0, 1.34)
    utilization.set_yticks([0, 1])
    utilization.yaxis.set_major_formatter(PercentFormatter(1))
    utilization.grid(axis="y", color=GRID, alpha=0.65, lw=0.8)
    for start, stop, value in zip(bound, bound[1:], phase_utilization):
        utilization.text(
            (start + stop) / 2,
            1.15,
            slo_label(value),
            color=ORANGE,
            ha="center",
            va="center",
            fontsize=9,
        )
    legend(utilization, 2)

    good_by_minute = Counter()
    for time, good in tracks["goodput"]:
        good_by_minute[int(time // 60)] += good
    task_totals = Counter(int(at // 60) for at in tracks["task_offers"])
    task_minutes = sorted(task_totals)
    goodput.plot(
        [60 * i + 30 for i in task_minutes],
        [good_by_minute[i] / task_totals[i] for i in task_minutes],
        color=TEAL,
        alpha=0.53,
        lw=1.4,
        label="Per minute",
    )
    goodput.stairs(
        result["phase_goodput"],
        bound,
        color=TEAL,
        lw=1.9,
        label="By phase",
        baseline=None,
    )
    goodput.set_ylim(0, 1.34)
    goodput.set_yticks([0, 1])
    goodput.yaxis.set_major_formatter(PercentFormatter(1))
    goodput.grid(axis="y", color=GRID, alpha=0.65, lw=0.8)
    for start, stop, value in zip(bound, bound[1:], result["phase_goodput"]):
        goodput.text(
            (start + stop) / 2,
            1.15,
            slo_label(value),
            color=TEAL,
            ha="center",
            va="center",
            fontsize=9,
        )
    legend(goodput, 2)

    times, queue = zip(*tracks["queue"])
    waiting.plot(
        times, queue, color=RED, lw=1.5, drawstyle="steps-post", label="Overdue"
    )
    waiting.fill_between(times, queue, color=RED, alpha=0.09, step="post")
    peak = max(queue)
    peak_time = times[queue.index(peak)]
    waiting.set_ylim(0, max(30, peak * 1.18))
    if peak:
        waiting.text(
            peak_time,
            peak * 1.045,
            str(peak),
            ha="right" if peak_time > end * 0.90 else "center",
            color=FOREGROUND,
            fontsize=10,
        )
    legend(waiting, 2)
    draw_task_tpot(tpot_ax, tpot, end)

    versions.vlines(result["publications"], 0.18, 0.82, color=ORANGE, lw=1.2)
    draw_reconfigurator(search, result["searches"])
    x, y = zip(*occupied)
    pilot.step(x, y, where="post", color=TEAL, lw=1.8)
    pilot.axhline(32, color=MUTED, ls=":", lw=0.9)
    top = max(40, 8 * math.ceil(peak_gpus / 8))
    pilot.set_ylim(0, top * 1.08)
    pilot.set_yticks(sorted({0, 16, 32, top}))
    pilot.grid(axis="y", color=GRID, alpha=0.5)
    times, cost = zip(*tracks["gpu"])
    gpu.plot(times, [value / 3600 for value in cost], color=PINK, lw=2)
    top = max(1, math.ceil(max(cost) / 3600))
    gpu.set_ylim(0, top * 1.07)
    gpu.set_yticks([0, top])
    ticks = list(range(0, int(end) - 120, 600)) + [end]
    gpu.set_xticks(ticks)
    gpu.xaxis.set_major_formatter(FuncFormatter(time_label))
    gpu.set_xlabel("Simulation time", color=MUTED, loc="right", fontsize=10)
    fig.text(0.03, 0.955, title, color=FOREGROUND, fontsize=22, weight="semibold")
    fig.text(
        0.031,
        0.913,
        f"{result['completed']:,}/{result['offered']:,} tasks completed  ·  "
        f"{len(result['switches'])} layout switches  ·  "
        f"{result['updates']} PPO updates  ·  {result['pool_label']}",
        color=MUTED,
        fontsize=11,
    )
    try:
        decorate(fig, layout)
        with TemporaryDirectory(dir=output.parent) as tmp:
            staged = Path(tmp) / output.name
            fig.savefig(staged, dpi=154, facecolor=BACKGROUND)
            staged.replace(output)
    finally:
        plt.close(fig)
    return output


COLORS = {"up": "#66D4AD", "down": "#FFAB72"}
TEXT = "#e7edef"
DEPLOYMENT_GRID = "#52575b"


def draw_deployment(fig, bounds, timeline, end, phases):
    x, y, w, h = bounds
    initial = timeline["layouts"][0]
    axes = []
    for idx, (key, label) in enumerate(
        (("actor", "Actor DP"), ("rollout", "Rollout replicas"))
    ):
        origin = initial[3 + idx]
        grammar = (
            r"megatron:d(\d+)t(\d+)p(\d+)c(\d+)"
            if idx == 0
            else r"sglang:d(\d+)t(\d+)p(\d+)"
        )
        count, *shape = map(int, re.fullmatch(grammar, origin).groups())
        shapes = {tuple(shape)}
        changes = []
        levels = [count]
        times = [0]
        for evt in sorted(
            timeline["switches"],
            key=lambda item: item["end"] if item["end"] is not None else end,
        ):
            target = evt["target_" + key]
            if target == evt["source_" + key]:
                continue
            n, *new_shape = map(int, re.fullmatch(grammar, target).groups())
            shapes.add(tuple(new_shape))
            stop = evt["end"]
            changes.append(
                (evt["start"], end if stop is None else stop, n > levels[-1])
            )
            if stop is not None:
                times.append(stop)
                levels.append(n)
        ax = fig.add_axes(
            [x, y + (1 - idx) * h * 0.57, w, h * 0.41], facecolor="#191c1e"
        )
        axes.append(ax)
        ax.step(times + [end], levels + levels[-1:], where="post", color=TEXT, lw=1.35)
        for start, stop, up in changes:
            color = COLORS["up" if up else "down"]
            ax.axvspan(start, stop, color=color, alpha=0.46, lw=0)
            ax.axvline(start, color=color, lw=0.55, alpha=0.85)
        for phase in phases[1:]:
            ax.axvline(phase["start_s"], color=DEPLOYMENT_GRID, lw=0.65, zorder=0)
        ax.set_xlim(0, end)
        lo, hi = min(levels), max(levels)
        ax.set_ylim(lo - 0.65, hi + 0.65)
        ax.set_yticks(sorted(set(levels)))
        ax.tick_params(axis="both", colors=TEXT, labelsize=9, length=0)
        ax.tick_params(axis="x", bottom=False, labelbottom=False)
        for spine in ax.spines.values():
            spine.set_color(DEPLOYMENT_GRID)
        title = label + f"  (TP{shape[0]})" if len(shapes) == 1 else label
        ax.text(
            -0.23,
            0.5,
            title,
            transform=ax.transAxes,
            va="center",
            fontsize=11,
            color=TEXT,
        )
    axes[0].legend(
        handles=[
            Patch(color=COLORS["up"], label="Scaling out"),
            Patch(color=COLORS["down"], label="Scaling in"),
        ],
        loc="lower right",
        bbox_to_anchor=(1, 1.01),
        borderaxespad=0,
        ncol=2,
        frameon=False,
        labelcolor=TEXT,
        fontsize=8,
    )
