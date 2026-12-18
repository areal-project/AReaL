# SPDX-License-Identifier: Apache-2.0

"""Size Rollout with routed SLO probes and Actor with a PPO batch cost model."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from importlib.util import find_spec
from itertools import cycle, islice
from math import ceil, log, prod

from areal.elastic.layout import (
    ExecutionConfig,
    _tp_sizes,
    legal_actor_candidates,
    parse_actor_parallel,
)
from areal.elastic.modeling.profiles import (
    actor_config_and_gpus,
    single_replica_rollout_config,
)
from areal.elastic.primitives import BoundarySnapshot, SnapshotReplica
from areal.elastic.replay.inputs import Turn

POISSON_PASS_RATIO = 0.95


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


def _routed_probe_samples(state):
    batch = state.batch_size
    if state.rollout_concurrency_mode == "per_replica":
        batch = state.rollout_per_replica_limit or batch
    return min(256, batch * state.max_staleness)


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


def single_replica_snapshot(actor_backend, tp, pp):
    return BoundarySnapshot(
        0.0,
        actor_backend,
        "OFFLINE",
        0,
        (),
        "DETACHED",
        f"sglang:d1t{tp}p{pp}",
        (SnapshotReplica(0, tp, pp, tuple(range(tp * pp)), 0, "ACTIVE"),),
    )


def _capacity_runner(state, profiles, tp, pp):
    if find_spec("areal.elastic.replay.capacity_replica") is not None:
        from areal.elastic.replay.capacity_replica import CapacityReplica

        config = single_replica_rollout_config(profiles, tp, pp)
        return CapacityReplica(config, profiles.rollout_model)

    from areal.elastic.replay.simulator import ReplaySimulator

    snap = single_replica_snapshot(state.actor_backend, tp, pp)
    spec = dict(
        cluster=dict(gpu_pool=tp * pp, gpus_per_node=state.gpus_per_node),
        runtime=dict(
            # This isolated replica has no Actor. Match its admission limit to
            # the native probe, including when several replicas share the budget.
            batch_size=profiles.rollout_template.max_batch_sequences,
            max_staleness=1,
            probe_serving_only=True,
            stage_timings=state.stage_timings,
        ),
        objective=dict(
            ttft_seconds=state.ttft_slo,
            tpot_seconds=state.tpot_slo,
            k_serve=0,
            k_train=0,
        ),
    )
    sim = ReplaySimulator(spec, [], profiles, snapshot=snap)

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


def _next_step_start(first, fill, publish, switch_s, delta, start=0.0):
    """Overlap engine warmup with this step, never the weight handoff."""
    engine, reshard, release = switch_s
    ready = first + publish
    prepare = retire = None
    if delta > 0:
        handoff = max(ready, fill - reshard - publish)
        prepare = max(start, handoff - engine)
        ready = max(ready, prepare + engine) + reshard + publish
    elif delta < 0:
        retire = ready + (reshard + release)
        ready = retire + publish
    return max(fill, ready), prepare, retire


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
):
    """Fix this PPO step. Prefer the smallest sustainable DP in each tier."""
    # First and second release BS slots each, before publishing their weights.
    free_after_first = slots + batch_size - waiting
    best = None
    for name, (gpus, estimate) in sorted(following.items(), key=lambda x: x[1][0]):
        if gpus > budget:
            break
        duration = estimate()
        if duration is None:
            continue
        start, prepare, _ = _next_step_start(
            first, fill, publish, switch_s, gpus - current_gpus
        )
        second = start + duration
        period = duration + publish
        incoming = rate * period
        if incoming <= batch_size and rate * (second - slack) <= free_after_first:
            tier = 1  # The next release meets the admission deadline.
        elif incoming <= batch_size and rate * second <= free_after_first + batch_size:
            tier = 2  # This release drains the queue.
        elif incoming < batch_size and rate * (second - first) < batch_size:
            tier = 3  # Even the next interval, including the handoff, drains work.
        else:
            tier = 4
        # If no layout drains immediately, take the smallest that drains in
        # steady state. Only maximize throughput when even that is impossible.
        fallback = period if tier == 4 and incoming >= batch_size else 0
        key = (tier, fallback, gpus)
        if best is None or key < best[0]:
            best = key, (name, prepare, second, period, tier)
        if tier == 1:
            break
    return best[1] if best else None


def _replica_count(current, limit, fits):
    """Bracket a feasible count from the current deployment, then bisect."""
    n = min(current, limit)
    if fits(n):
        high = n
        while high > 1:
            low = (high + 1) // 2
            if not fits(low):
                break
            high = low
        else:
            return 1
    else:
        low = n
        while low < limit:
            high = min(2 * low, limit)
            if fits(high):
                break
            low = high
        else:
            return None

    while high - low > 1:
        mid = (low + high) // 2
        if fits(mid):
            high = mid
        else:
            low = mid
    return high


_ROUTED_PROBE_CACHE: dict[tuple, bool] = {}


def _q1pct(value: float) -> int:
    return int(round(log(max(value, 1e-6)) * 100.0))


def _routed_within_slo(
    state,
    profiles,
    tp,
    pp,
    replicas,
    offsets,
    lengths,
    rate,
    *,
    min_pass_ratio=1.0,
    enforce_shared_cap=True,
    cached_tokens=0,
):
    """Route the observed burst pattern through the entire candidate deployment."""
    warmup = _routed_probe_samples(state)
    total = 4 * warmup
    allowed_failures = total - ceil(min_pass_ratio * total)
    is_shared = enforce_shared_cap and state.rollout_concurrency_mode == "shared"
    cache_key = None
    if len(lengths) == 1 and len(offsets) >= 1:
        inp0, out0 = lengths[0]
        cache_key = (
            id(profiles.rollout_model),
            profiles.rollout_template.max_batch_sequences,
            tp,
            pp,
            replicas,
            warmup,
            total,
            allowed_failures,
            is_shared,
            state.batch_size * state.max_staleness if is_shared else 0,
            round(state.ttft_slo, 3),
            round(state.tpot_slo, 4),
            len(offsets),
            _q1pct(rate),
            _q1pct(inp0),
            _q1pct(out0),
            inp0 - cached_tokens if cached_tokens else None,
        )
        cached = _ROUTED_PROBE_CACHE.get(cache_key)
        if cached is not None:
            return cached
    if find_spec("areal.elastic.replay.capacity_replica") is not None:
        from areal.elastic.replay.capacity_replica import CapacityGroup

        config = single_replica_rollout_config(profiles, tp, pp)
        group_sim = CapacityGroup(
            config,
            profiles.rollout_model,
            replicas,
            state.batch_size * state.max_staleness,
            is_shared,
        )
        ok = bool(
            group_sim.check_within_slo(
                offsets,
                lengths,
                rate,
                warmup,
                total,
                allowed_failures,
                state.ttft_slo,
                state.tpot_slo,
                cached_tokens,
            )
        )
        if cache_key is not None:
            if len(_ROUTED_PROBE_CACHE) > 8192:
                _ROUTED_PROBE_CACHE.clear()
            _ROUTED_PROBE_CACHE[cache_key] = ok
        return ok

    from areal.elastic.replay.simulator import ReplaySimulator

    width = tp * pp
    group = tuple(
        SnapshotReplica(
            r, tp, pp, tuple(range(r * width, (r + 1) * width)), 0, "ACTIVE"
        )
        for r in range(replicas)
    )
    snapshot = BoundarySnapshot(
        0.0,
        state.actor_backend,
        "OFFLINE",
        0,
        (),
        "DETACHED",
        f"sglang:d{replicas}t{tp}p{pp}",
        group,
    )
    spec = dict(
        cluster=dict(gpu_pool=width * replicas, gpus_per_node=state.gpus_per_node),
        runtime=dict(
            batch_size=state.batch_size,
            max_staleness=state.max_staleness,
            rollout_concurrency_mode="shared" if is_shared else "per_replica",
            probe_serving_only=True,
            probe_cached_tokens=cached_tokens,
            max_batch_sequences=profiles.rollout_template.max_batch_sequences,
            stage_timings=state.stage_timings,
        ),
        objective=dict(
            ttft_seconds=state.ttft_slo,
            tpot_seconds=state.tpot_slo,
            k_serve=0,
            k_train=0,
        ),
    )
    sim = ReplaySimulator(spec, [], profiles, snapshot=snapshot)
    # The concurrency budget belongs to the deployment; route one combined input stream.
    issued = 0
    while True:
        block = []
        for i in range(issued, issued + warmup):
            period, index = divmod(i, len(offsets))
            at = (period + offsets[index]) * len(offsets) / rate
            inp, out = lengths[i % len(lengths)]
            block.append(
                dict(
                    episode_id=str(i),
                    available_at=at,
                    input_tokens=inp,
                    output_tokens=out,
                )
            )
        issued += len(block)
        sim._add_arrivals(block)
        sim.run(until_time=at)
        done = sorted(
            (r for r in sim.ledger.episodes.values() if r.completed_at is not None),
            key=lambda r: r.completed_at,
        )
        cohort = done[warmup : 5 * warmup]
        failures = sum(
            not r.passed_serving(state.ttft_slo, state.tpot_slo) for r in cohort
        )
        if failures > allowed_failures:
            return False
        if len(cohort) == total:
            return True


def rollout_targets(
    state,
    profiles,
    rate,
    arrivals,
    lengths,
    window,
    *,
    min_pass_ratio=1.0,
):
    """Yield the current shape sized to demand, then the cheapest overall target."""
    c = _routed_probe_samples(state)
    if c <= 0:
        raise ValueError("Rollout capacity sizing needs a positive probe window")
    sequence_limit = (
        min(
            profiles.rollout_template.max_batch_sequences,
            state.batch_size * state.max_staleness,
        )
        if state.rollout_concurrency_mode == "shared"
        else (state.rollout_per_replica_limit or state.batch_size)
    )
    profiles = probe_profiles(profiles, sequence_limit)
    offsets = sorted((e.offered_at - (state.now - window)) / window for e in arrivals)
    model = profiles.rollout_model.model
    current = ExecutionConfig(
        state.actor_backend, state.rollout_target_backend
    ).rollout_parallel
    need = max(i + o - 1 for i, o in lengths)

    def size(tp, pp):
        try:
            cfg = single_replica_rollout_config(profiles, tp, pp)
        except ValueError as exc:
            if "exhaust static memory" in str(exc):
                return None
            raise
        if cfg.kv_capacity_tokens < need:
            return None
        width = tp * pp

        def fits(count, enforce_shared_cap=True):
            return _routed_within_slo(
                state,
                profiles,
                tp,
                pp,
                count,
                offsets,
                lengths,
                rate,
                min_pass_ratio=min_pass_ratio,
                enforce_shared_cap=enforce_shared_cap,
            )

        def smallest(limit, check):
            return _replica_count(current[0], limit, check)

        if state.rollout_concurrency_mode == "shared":
            max_unthrottled = max(
                current[0],
                min(max(32, c), int(ceil(rate * 60.0))),
            )
            phys_cap = smallest(
                max_unthrottled,
                lambda count: fits(count, enforce_shared_cap=False),
            )
            if phys_cap is None:
                return None
            if phys_cap >= c or not fits(phys_cap):
                n = min(c, phys_cap)
            elif phys_cap == 1 or not fits(phys_cap - 1):
                n = phys_cap
            else:
                n = smallest(phys_cap - 1, fits)
                if n is None:
                    n = phys_cap
        else:
            n = smallest(c, fits)
            if n is None:
                return None
        backend = (
            state.rollout_target_backend
            if (n, tp, pp) == current
            else f"sglang:d{n}t{tp}p{pp}"
        )
        return n * width, backend

    best = size(*current[1:])
    yield best[1] if best else None
    shapes = sorted(
        (tp * pp, pp, tp)
        for tp in _tp_sizes(model, state.gpus_per_node)
        for pp in range(1, model.layers + 1)
        if pp > 1 or state.gpus_per_node % tp == 0
    )
    for width, pp, tp in shapes:
        if best and width >= best[0]:
            break
        if (tp, pp) == current[1:]:
            continue
        candidate = size(tp, pp)
        if candidate and (best is None or candidate[0] < best[0]):
            best = candidate
    yield best[1] if best else None


def rollout_target(state, profiles, rate, arrivals, lengths, window):
    _, target = rollout_targets(state, profiles, rate, arrivals, lengths, window)
    return target


_ACTOR_BATCH_EST_CACHE: dict[tuple, float | None] = {}


@lru_cache(maxsize=512)
def _joint_duration(model, actor, workload, *, resume=False):
    estimate = model.estimate(actor, workload, resume=resume)
    return None if estimate.infeasible else estimate.duration_seconds()


def actor_target(state, profiles, rate, trajectories, *, dp_only=False):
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
    if dp_only:
        current_dp, tp, pp, cp = parse_actor_parallel(state.actor_backend)
        cfg, _ = actor_config_and_gpus(profiles, state.actor_backend)
        max_dp = state.batch_size // (cfg.ppo_n_minibatches * cfg.minimum_microbatches)
        choices = (
            state.actor_backend
            if dp == current_dp
            else f"megatron:d{dp}t{tp}p{pp}c{cp}"
            for dp in range(1, max_dp + 1)
        )
    else:
        bound = (
            state.batch_size * state.gpus_per_node * profiles.actor_model.model.layers
        )
        choices = sorted(
            legal_actor_candidates(state, profiles, max_gpus=bound),
            key=lambda b: prod(parse_actor_parallel(b)),
        )
    for backend in choices:
        key = (backend, batch_sig)
        if key in _ACTOR_BATCH_EST_CACHE:
            dur = _ACTOR_BATCH_EST_CACHE[key]
        else:
            cfg, _ = actor_config_and_gpus(profiles, backend)
            est = profiles.actor_model.estimate_batch(cfg, batch)
            dur = None if est.infeasible else est.duration_seconds()
            if len(_ACTOR_BATCH_EST_CACHE) > 4096:
                _ACTOR_BATCH_EST_CACHE.clear()
            _ACTOR_BATCH_EST_CACHE[key] = dur
        if dur is not None and dur * rate <= state.batch_size:
            return backend
    return None
