# SPDX-License-Identifier: Apache-2.0
"""Fixed costs for the independent serving and training replay policies."""

# P95 of incremental stage costs in milliseconds, pooled across all policies
# sharing each stage. A poll uses exactly one of the first two entries.
PLANNER_MS = {
    "rollout_trigger": 0.17,
    "single_replica_rps": 13.58,
    "homogeneous_target": 0.22,
    "actor_dp_target": 5.53,
    "agentic_target": 1.25,
    "actor_step_target": 358.86,
}


def trigger_stage(forecast: dict | None) -> str:
    return "single_replica_rps" if forecast else "rollout_trigger"
