# SPDX-License-Identifier: Apache-2.0

"""Single-replica Rollout RPS probing, multi-turn forecasting and Actor DP sizing."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from importlib.util import find_spec
from itertools import cycle, islice
from math import ceil
from typing import NamedTuple

from areal.elastic.layout import ExecutionConfig, parse_actor_parallel
from areal.elastic.modeling.profiles import (
    actor_config_and_gpus,
    single_replica_rollout_config,
)
from areal.elastic.replay.inputs import Turn

POISSON_PASS_RATIO = 0.95
TRAIN_TARGET_UTIL = 0.8


def probe_profiles(profiles, sequence_limit):
    """Limit the isolated probe without changing the replay's replica limits."""
    if sequence_limit <= 0:
        raise ValueError("Capacity probes need positive concurrency")
    return replace(
        profiles,
        rollout_template=replace(
            profiles.rollout_template, max_batch_sequences=sequence_limit
        ),
    )


def rate_bounds(passes, replicas=None):
    """Bracket the passing rate to 1%, or stop once sizing cannot change."""
    low, high = 0.0, 1.0
    while passes(high):
        low, high = high, 2 * high
    while high - low > 0.01 * low:
        if low and replicas and replicas(low) == replicas(high):
            break
        mid = (low + high) / 2
        if passes(mid):
            low = mid
        else:
            high = mid
        if high < 1e-6:
            return 0.0, high
    return low, high


def single_replica_rps(
    state, profiles, arrivals, lengths, window, replicas=None, *, prefills=()
):
    """Measure one isolated replica. Global admission and routing stay in the replay."""
    _, tp, pp = ExecutionConfig(
        state.actor_backend, state.rollout_target_backend
    ).rollout_parallel
    n = state.batch_size * state.max_staleness
    if not n:
        return 0.0, 0.0
    profiles = probe_profiles(profiles, n)
    cfg = single_replica_rollout_config(profiles, tp, pp)
    offsets = sorted((e.offered_at - (state.now - window)) / window for e in arrivals)
    size = len(offsets)
    times = [(j // size + offsets[j % size]) * size for j in range(6 * n)]
    calls = []
    prompts = cycle(prefills)
    for j, (i, o) in enumerate(islice(cycle(lengths), len(times))):
        full, miss = next(prompts) if prefills else (i, i)
        if full + o - 1 > cfg.kv_capacity_tokens:
            return 0.0, 0.0
        calls.append(
            dict(
                episode_id=str(j),
                input_tokens=full,
                output_tokens=o,
                cached_tokens=full - miss,
            )
        )
    deadline = state.ttft_slo + (max(o for _, o in lengths) - 1) * state.tpot_slo

    def passes(rate):
        for call, t in zip(calls, times):
            call["available_at"] = t / rate
        advance = _capacity_runner(state, profiles, tp, pp)
        until = calls[-1]["available_at"] + deadline
        required = ceil(POISSON_PASS_RATIO * 4 * n)
        if hasattr(advance, "passes_slo"):
            return advance.passes_slo(
                calls, until, n, state.ttft_slo, state.tpot_slo, required
            )
        done = advance(calls, until)
        # A short burst may drain within the SLO even at an unsustainable rate.
        finished = sorted(r.completed_at for r in done)
        pending = [
            k + 1 - bisect_right(finished, calls[k]["available_at"])
            for k in range(n, 6 * n, n)
        ]
        if all(a < b for a, b in zip(pending, pending[1:])):
            return False
        # Score the middle four blocks by arrival, counting misses even if unfinished.
        good = sum(
            n <= int(r.episode_id) < 5 * n
            and r.passed_serving(state.ttft_slo, state.tpot_slo)
            for r in done
        )
        return good >= required

    return rate_bounds(passes, replicas)


def _capacity_runner(state, profiles, tp, pp):
    if find_spec("areal.elastic.replay.capacity_replica") is not None:
        from areal.elastic.replay.capacity_replica import CapacityReplica

        config = single_replica_rollout_config(profiles, tp, pp)
        return CapacityReplica(config, profiles.rollout_model)

    from areal.elastic.replay.simulator import ReplaySimulator

    spec = dict(
        cluster=dict(gpu_pool=tp * pp, gpus_per_node=state.gpus_per_node),
        runtime=dict(
            batch_size=profiles.rollout_template.max_batch_sequences,
            max_staleness=1,
            probe_serving_only=True,
            stage_timings=state.stage_timings,
        ),
        objective=dict(
            ttft_seconds=state.ttft_slo,
            tpot_seconds=state.tpot_slo,
        ),
        initial_layout=dict(
            actor=state.actor_backend,
            rollout=f"sglang:d1t{tp}p{pp}",
        ),
    )
    sim = ReplaySimulator(spec, [], profiles)

    def advance(block, until):
        sim._add_arrivals(block)
        sim.run(until_time=until)
        return [r for r in sim.ledger.episodes.values() if r.completed_at is not None]

    return advance


def agentic_forecast(history, active, rate, window, queued, slots, needed):
    """Match observed prefixes to completed turns, never to future trace events."""
    samples = defaultdict(list)
    for calls in history:
        for i, (start, end, tokens) in enumerate(calls):
            samples[i, False].append((tokens, calls))
            if i + 1 < len(calls):
                samples[i, True].append((calls[i + 1][0] - end, calls))
    if not samples:
        return rate, []

    groups = defaultdict(list)
    for turn, tool, progress in active:
        groups[turn, tool].append(progress)
    returns = 0
    ends = []
    # Integrate over all past suffixes. Sorting future arrivals by length would
    # put every short trajectory at the beginning of the forecast window.
    for calls in history:
        for start, _, _ in calls[1:]:
            slack = window - (start - calls[0][0])
            if slack > 0:
                returns += min(slots, queued + rate * slack)
    returns /= len(history)
    # Tool returns keep their original slot. Only external arrivals consume a new one.
    count = min(slots, needed if rate else min(needed, queued))
    for j, calls in enumerate(islice(cycle(reversed(history)), count)):
        start = 0.0 if j < queued else (j - queued + 0.5) / rate
        service = sum(end - begin for begin, end, _ in calls)
        ends.append((start + calls[-1][1] - calls[0][0] - service, service))
    for (turn, tool), prefixes in groups.items():
        # No observed suffix at this depth yet. Back off to the deepest known turn.
        while turn and (turn, tool) not in samples:
            turn -= 1
        pool = samples.get((turn, tool))
        if not pool:
            continue
        pool.sort(key=lambda pair: pair[0])
        sizes = [n for n, _ in pool]
        for j, seen in enumerate(prefixes):
            lo = bisect_right(sizes, seen)
            if lo == len(pool):
                lo, seen = 0, 0
            # Stratify the conditional distribution across sessions without random draws.
            n, calls = pool[lo + int((j + 0.5) * (len(pool) - lo) / len(prefixes))]
            origin, finish, _ = calls[turn]
            at = finish + seen if tool else origin + (finish - origin) * seen / n
            wait = 0.0
            for k in range(turn + 1, len(calls)):
                nxt = calls[k][0]
                wait += nxt - max(at, calls[k - 1][1])
                returns += nxt - at <= window
            ends.append((wait, calls[-1][1] - at - wait))
    return rate + returns / window, ends


class _StepTarget(NamedTuple):
    name: str
    prepare: float | None
    period: float
    first: float
    midstep: bool = False
    second: float | None = None
    tier: int = 0


def next_step_target(
    following,
    current_gpus,
    first,
    fill,
    publish,
    switch_s,
    *,
    rate,
    slots,
    waiting,
    slack,
    batch_size,
    budget,
    midstep_end=None,
    warming=False,
    planning_s=0.0,
):
    """Choose the smallest steady Actor, then check only the current release."""
    headroom = slots - waiting - rate * max(0.0, first - slack)
    recoverable = headroom >= rate * (switch_s[0] + switch_s[1] + publish + planning_s)
    best = None
    for name, (gpus, estimate) in sorted(following.items(), key=lambda x: x[1][0]):
        if gpus > budget:
            break
        duration = estimate()
        if duration is None:
            continue
        period = duration + publish
        if best is None or period < best[0]:
            best = period, name, gpus
        target_util = (
            1.0
            if recoverable and gpus <= current_gpus and not warming
            else TRAIN_TARGET_UTIL
        )
        if rate * period / target_util <= batch_size:
            best = period, name, gpus
            break
    if best is None:
        return None
    period, name, gpus = best
    # Existing warmups can only append. The executor decides when to join.
    if warming:
        return _StepTarget(name, planning_s, period, first)

    # If headroom is negative, do not shrink. Otherwise avoid unnecessary growth.
    live = next(
        ((k, f()) for k, (g, f) in following.items() if g == current_gpus), None
    )
    if live is not None and live[1] is not None:
        if (headroom >= 0 and gpus > current_gpus) or (
            headroom < 0 and gpus < current_gpus
        ):
            return _StepTarget(live[0], None, live[1] + publish, first)
    delta = gpus - current_gpus
    if delta and midstep_end is not None:
        end = midstep_end(name)
        if (
            end is not None
            and (delta > 0 or gpus * end < current_gpus * first)
            and (end <= first or waiting + rate * max(0.0, end - slack) <= slots)
        ):
            return _StepTarget(name, 0.0, period, end, midstep=True)
    # Prewarm for the next batch. No forecast of when it will release slots.
    prepare = None
    if delta > 0:
        engine, reshard, _ = switch_s
        handoff = max(first + publish, fill - reshard - publish)
        prepare = max(planning_s, handoff - engine)
    return _StepTarget(name, prepare, period, first)


_ACTOR_BATCH_EST_CACHE: dict[tuple, float | None] = {}


@lru_cache(maxsize=512)
def _joint_duration(model, actor, workload, *, resume=False):
    estimate = model.estimate(actor, workload, resume=resume)
    return None if estimate.infeasible else estimate.duration_seconds()


def actor_target(state, profiles, rate, trajectories):
    samples = tuple(
        tuple(Turn(i, o) for i, o in traj.turn_lengths) for traj in trajectories
    )
    batch = tuple(islice(cycle(samples), state.batch_size))
    batch_sig = (
        profiles.actor_model,
        profiles.actor_template,
        state.batch_size,
        tuple((t.input_tokens, t.output_tokens) for ep in batch for t in ep),
    )
    current_dp, tp, pp, cp = parse_actor_parallel(state.actor_backend)
    cfg, _ = actor_config_and_gpus(profiles, state.actor_backend)
    max_dp = state.batch_size // (cfg.ppo_n_minibatches * cfg.minimum_microbatches)
    for dp in range(1, max_dp + 1):
        backend = (
            state.actor_backend
            if dp == current_dp
            else f"megatron:d{dp}t{tp}p{pp}c{cp}"
        )
        key = (backend, batch_sig)
        if key in _ACTOR_BATCH_EST_CACHE:
            dur = _ACTOR_BATCH_EST_CACHE[key]
        else:
            cand_cfg, _ = actor_config_and_gpus(profiles, backend)
            est = profiles.actor_model.estimate_batch(cand_cfg, batch)
            dur = None if est.infeasible else est.duration_seconds()
            if len(_ACTOR_BATCH_EST_CACHE) > 4096:
                _ACTOR_BATCH_EST_CACHE.clear()
            _ACTOR_BATCH_EST_CACHE[key] = dur
        if dur is not None and dur * rate / TRAIN_TARGET_UTIL <= state.batch_size:
            return backend
    return None
