# SPDX-License-Identifier: Apache-2.0

"""Data-plane Router policy (pi_theta^router).

Runs inside the InferenceRouter service on the <1 ms per-request hot path.
Consumes only local InferenceState s_t^inf without calling back to Trainer.
"""

from __future__ import annotations

from areal.elastic.primitives import InferenceState, RequestRoutingQuery


def route(query: RequestRoutingQuery, s_inf: InferenceState) -> int | None:
    """Select an ACTIVE instance_id for arriving or prefix-resumed request *query*."""
    need_tokens = query.input_tokens + query.remaining_output_tokens - 1
    best_id: int | None = None
    best_key: tuple[float, ...] | None = None

    for inst in s_inf.instances:
        if inst.state != "ACTIVE" or inst.paused:
            continue
        if inst.active_requests >= inst.max_batch_sequences:
            continue
        if inst.reserved_kv_tokens + need_tokens > inst.kv_capacity_tokens:
            continue

        kv_util = inst.reserved_kv_tokens / max(1, inst.kv_capacity_tokens)
        # Prefix/session affinity: prefer cached replica unless heavily loaded,
        # otherwise prefer wider TP and lowest KV load.
        affinity_rank = (
            0
            if (
                query.preferred_instance_id is not None
                and inst.instance_id == query.preferred_instance_id
                and kv_util < 0.85
            )
            else 1
        )
        key = (
            float(affinity_rank),
            -float(inst.tp),
            kv_util,
            float(inst.active_requests),
            float(inst.instance_id),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_id = inst.instance_id

    return best_id
