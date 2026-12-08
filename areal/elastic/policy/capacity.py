# SPDX-License-Identifier: Apache-2.0

"""Size Rollout with routed SLO probes and Actor with a PPO batch cost model."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from importlib.util import find_spec
from itertools import cycle, islice
from math import ceil, prod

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


@dataclass(frozen=True)
class RateSample:
    rate: float
    good_tps: float
    stable: bool
    isolated: bool


def _rollout_probe_samples(state):
    batch = state.batch_size
    if state.rollout_concurrency_mode == "per_replica":
        batch = state.rollout_per_replica_limit or batch
    return batch * state.max_staleness


def _capacity_runner(state, profiles, tp, pp):
    if find_spec("areal.elastic.replay.capacity_replica") is not None:
        from areal.elastic.replay.capacity_replica import CapacityReplica

        config = single_replica_rollout_config(profiles, tp, pp)
        return CapacityReplica(config, profiles.rollout_model).advance

    from areal.elastic.replay.simulator import ReplaySimulator

    width = tp * pp
    rollout = f"sglang:d1t{tp}p{pp}"
    snap = BoundarySnapshot(
        0.0,
        state.actor_backend,
        "OFFLINE",
        0,
        (),
        "DETACHED",
        rollout,
        (SnapshotReplica(0, tp, pp, tuple(range(width)), 0, "ACTIVE"),),
    )
    spec = dict(
        cluster=dict(gpu_pool=width, gpus_per_node=state.gpus_per_node),
        runtime=dict(
            # This isolated replica has no Actor. Match its admission limit to
            # the native probe, including when several replicas share the budget.
            batch_size=profiles.rollout_template.max_batch_sequences,
            max_staleness=1,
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


def _measure(state, profiles, tp, pp, offsets, lengths, rate):
    advance = _capacity_runner(state, profiles, tp, pp)
    c = _rollout_probe_samples(state)
    arrivals = []
    completed = []
    while len(completed) < 5 * c:
        block = []
        # Repeat the observed window at the offered rate, including its wrap-around gap.
        for i in range(len(arrivals), len(arrivals) + max(c, len(offsets))):
            period, idx = divmod(i, len(offsets))
            at = (period + offsets[idx]) * len(offsets) / rate
            inp, out = lengths[i % len(lengths)]
            arrivals.append(at)
            block.append(
                dict(
                    episode_id=str(i),
                    available_at=at,
                    input_tokens=inp,
                    output_tokens=out,
                )
            )
        completed = sorted(advance(block, arrivals[-1]), key=lambda r: r.completed_at)
    cohort = completed[c : 5 * c]
    times = [r.completed_at for r in completed]
    checks = [times[i * c - 1] for i in range(1, 6)]
    outstanding = [bisect_right(arrivals, t) - bisect_right(times, t) for t in checks]
    stable = not all(x < y for x, y in zip(outstanding, outstanding[1:]))
    seconds = checks[-1] - checks[0]
    good = sum(
        r.output_tokens
        for r in cohort
        if r.passed_serving(state.ttft_slo, state.tpot_slo)
    )
    # Equal-time arrivals form one burst even when the offered rate tends to zero.
    isolated = True
    for r in completed[: 5 * c]:
        next_group = bisect_right(arrivals, r.offered_at)
        if next_group < len(arrivals) and r.completed_at > arrivals[next_group]:
            isolated = False
            break
    return RateSample(rate, good / seconds if seconds else 0.0, stable, isolated)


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


def _routed_within_slo(
    state, profiles, tp, pp, replicas, offsets, lengths, rate, *, min_pass_ratio=1.0
):
    """Route the observed burst pattern through the entire candidate deployment."""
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
            rollout_concurrency_mode=state.rollout_concurrency_mode,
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
    warmup = _rollout_probe_samples(state)
    total = 4 * warmup
    allowed_failures = total - ceil(min_pass_ratio * total)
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
    state, profiles, rate, arrivals, lengths, window, *, min_pass_ratio=1.0
):
    """Yield the current shape sized to demand, then the cheapest overall target."""
    c = _rollout_probe_samples(state)
    if c <= 0:
        raise ValueError("Rollout capacity sizing needs a positive probe window")
    sequence_limit = c
    if state.rollout_concurrency_mode == "per_replica":
        sequence_limit = state.rollout_per_replica_limit or state.batch_size
    profiles = replace(
        profiles,
        rollout_template=replace(
            profiles.rollout_template, max_batch_sequences=sequence_limit
        ),
    )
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

        def fits(count):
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
            )

        n = _replica_count(current[0], c, fits)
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


def actor_target(state, profiles, rate, trajectories, *, dp_only=False):
    samples = [tuple(Turn(i, o) for i, o in traj.turn_lengths) for traj in trajectories]
    batch = tuple(islice(cycle(samples), state.batch_size))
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
        cfg, _ = actor_config_and_gpus(profiles, backend)
        est = profiles.actor_model.estimate_batch(cfg, batch)
        if not est.infeasible and est.duration_seconds() * rate <= state.batch_size:
            return backend
    return None
