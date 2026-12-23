---
name: v2-development
description: Trace and change AReaL V2 service, CLI, data engineering or weight-update behavior across process boundaries.
---

# Work on AReaL V2

Start with the affected command or request. Map the producer, serialized fields,
transport, owning service and consumer under `areal/v2/`. Confirm shared V1 dependencies
from imports before changing them.

| Area             | Trace                                                                          | First tests                                |
| ---------------- | ------------------------------------------------------------------------------ | ------------------------------------------ |
| CLI              | Parser, client, lifecycle and persisted state under `areal/v2/cli/`            | `tests/v2/cli/`                            |
| Agent session    | `areal/v2/agent_service/README.md`, protocol, routing and worker               | `tests/v2/agent_service/`                  |
| Inference        | Gateway, data proxy, controller and chosen SGLang or vLLM bridge               | `tests/v2/inference_service/`              |
| Training         | Controller, router, data proxy and worker ownership                            | `tests/v2/training_service/`               |
| Weight update    | Controller and gateway, producer/consumer registration and version publication | `tests/v2/weight_update/`                  |
| Data engineering | Runner, selection, snapshot and storage                                        | `tests/test_data_engineering_execution.py` |

For a protocol change test both ends with old and new payloads. Check timeout, duplicate
delivery, cancellation and cleanup of owned resources. For a version change trace
in-flight requests through pause, install and resume, including the failure path. Read
`.agents/rules/distributed.md` before touching collectives. For data changes check
deterministic selection and snapshot reuse on restart.

Start with local protocol, parser or controller tests. Inspect integration fixtures for
service, device and model prerequisites. Do not start a live deployment merely to check
parsing or serialization.
