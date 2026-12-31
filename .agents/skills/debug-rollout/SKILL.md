---
name: debug-rollout
description: Diagnose stalled, missing, duplicated or stale rollouts in AReaL using request lifecycle evidence.
---

# Trace a rollout

1. Identify V1 or V2 from the failing entry point. Record the revision, backend, worker,
   request and retry IDs, logical rollout group and weight version from existing logs.
   Redact prompts, credentials and endpoint details.
1. For one affected request compare timestamps with a successful neighbor. Follow
   admission, queueing, generation, reward, export, filtering and collection. Locate the
   first missing transition. Compare worker errors before increasing timeouts or
   restarting services.
1. For V1 inspect the selected workflow and `areal/api/workflow_api.py`. A rejected
   episode, a zero reward and a truncated completion have different meanings. Reconcile
   group counts separately from exported rows. Inspect retry and filter paths for double
   delivery or dropped groups.
1. For V2 follow the agent worker, inference controller and data proxy under
   `areal/v2/`. Check pause/resume ordering and the version actually served around an
   update. Correlate failures across workers before diagnosing a collective hang.
1. Reproduce the smallest failing transition locally where possible. Start from
   `tests/test_rollout_submit_retry.py`, `tests/test_rollout_version_race.py`,
   `tests/test_workflow_executor_filtering.py` or
   `tests/v2/inference_service/test_data_proxy_version.py`. Use `debug-distributed` for
   evidence of a rank mismatch.
1. Report the last verified transition, supporting evidence and a falsifiable next
   check.
