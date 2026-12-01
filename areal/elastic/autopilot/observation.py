# SPDX-License-Identifier: Apache-2.0

"""Causal workload and cluster features shared by training and replay."""


def job_constraints(config, devices, plan=None):
    constraints = dict(
        gpus=len(devices),
        nodes=len({device.node for device in devices}),
        batch_size=config.train_dataset.batch_size,
        rollout_slots=config.rollout.max_concurrent_rollouts,
    )
    if plan is not None:
        constraints.update(
            actor_instances=plan.actor_instances,
            rollout_instances=plan.rollout_instances,
        )
    return constraints


def observation(
    now,
    requests,
    batch_ids,
    initial_layout,
    events,
    *,
    origin=0.0,
    ttft_seconds=5.0,
    tpot_seconds=0.05,
):
    """Build a causal snapshot. Request times use the producer clock; events use run seconds.

    Each request supplies (id, issue, admission, finish, call receipts). A call's
    first-token timing becomes visible only when its completion receipt is visible.
    """
    batch = set(batch_ids)
    offered = admitted = finished = overdue_without_timing = passed = known = 0
    batch_count = turns = inputs = outputs = 0
    gaps = 0.0
    arrivals = [0, 0, 0]
    window_passed = [0, 0, 0]
    window_known = [0, 0, 0]
    cutoff = origin + now
    outcome_horizon = max(90, ttft_seconds + 30)
    current, target = initial_layout, None
    last_done = 0.0
    signal_at = slo_observe_from = None
    visible_events = sorted(
        (e for e in events if e["at"] <= now), key=lambda e: e["at"]
    )
    for event in visible_events:
        kind = event["kind"]
        if kind == "search_started":
            signal_at = event["at"]
        if kind in ("search_started", "layout_ready", "cutover_started"):
            slo_observe_from = None
        if kind == "cutover_started":
            current, target = event["source"], event["target"]
        elif kind == "cutover_completed":
            current, target, last_done = event["target"], None, event["at"]
            slo_observe_from = last_done
        elif kind == "layout_held":
            slo_observe_from = event["at"]
    for key, issued, admission, finish, calls in requests:
        if issued > cutoff:
            continue
        age = cutoff - issued
        offered += 1
        for i, window in enumerate((10, 30, 120)):
            arrivals[i] += age < window
        has_session = admission is not None and admission <= cutoff
        admitted += has_session
        done = finish is not None and finish <= cutoff
        finished += done
        visible = (
            [c for c in calls if c["completed_at"] <= cutoff] if has_session else []
        )
        first = min(visible, key=lambda c: c["ready_at"], default=None)
        has_timing = first is not None and first.get("ttft_seconds") is not None
        overdue_without_timing += age > ttft_seconds and not has_timing
        if ttft_seconds <= age <= outcome_horizon:
            outcome = None
            if has_timing:
                outcome = first["ready_at"] - issued + first[
                    "ttft_seconds"
                ] <= ttft_seconds and (
                    first["output_tokens"] == 1
                    or (
                        first.get("tpot_seconds") is not None
                        and first["tpot_seconds"] <= tpot_seconds
                    )
                )
            elif not has_session or admission - issued > ttft_seconds:
                # A session can still be admitted exactly at its deadline.
                if has_session or age > ttft_seconds:
                    outcome = False
            if outcome is not None:
                if age <= 90:
                    known += 1
                    passed += outcome
                # Group offers by issue time, with a TTFT grace period before
                # the newest window ends. Each sample belongs to one window.
                window = int((age - ttft_seconds) // 10)
                if (
                    window < 3
                    and slo_observe_from is not None
                    and issued >= origin + slo_observe_from
                ):
                    window_known[window] += 1
                    window_passed[window] += outcome
        if key in batch and done and visible:
            ordered = sorted(visible, key=lambda c: c["ready_at"])
            turns += len(ordered)
            batch_count += 1
            inputs += sum(c["input_tokens"] for c in ordered)
            outputs += sum(c["output_tokens"] for c in ordered)
            gaps += sum(
                max(0, b["ready_at"] - a["completed_at"])
                for a, b in zip(ordered, ordered[1:])
            )
    return dict(
        now=now,
        current=current,
        target=target,
        switching=target is not None,
        since_switch=0.0 if target is not None else now - last_done,
        rate_10=arrivals[0] / 10,
        rate=arrivals[1] / 30,
        rate_120=arrivals[2] / 120,
        not_admitted=offered - admitted,
        outstanding=offered - finished,
        waiting_for_first_token_upper_bound=overdue_without_timing,
        signal_at=signal_at,
        slo_observe_from=slo_observe_from,
        slo_windows=[
            dict(passed=p, count=n)
            for p, n in zip(reversed(window_passed), reversed(window_known))
        ],
        slo_passed=passed,
        slo_count=known,
        slo=passed / known if known else 1.0,
        avg_rounds=turns / max(1, batch_count),
        avg_input=inputs / max(1, turns),
        avg_output=outputs / max(1, turns),
        avg_tool_s=gaps / max(1, turns),
    ), visible_events
