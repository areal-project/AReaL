---
paths:
  - "areal/**/*.py"
  - "examples/**/*.py"
---

# Code Style Rules

Rules beyond pre-commit (ruff format/lint).

## Design and ownership

- Keep a decision and the state it depends on together. Resolve configuration where it
  takes effect. Avoid threading a backend flag through unrelated layers.
- Share logic when callers rely on the same contract. For example, V1 and V2 both parse
  vLLM generation results in `areal/utils/vllm_response.py`. A change to that wire
  format belongs in the parser. A V2 retry policy belongs in the service.
- Validate external inputs at the boundary. Rely on established internal contracts and
  keep checks for invariants that can fail locally. Add compatibility fallbacks for
  specific supported variants and test the condition that selects them.
- Keep functions focused on one responsibility. Extract a helper when it names a
  meaningful operation or isolates a dependency. Prefer composition and explicit
  delegation over deep inheritance or layers of mixins.
- Use names to describe what the code does. Reserve comments for constraints and
  decisions a reader could miss, such as why an empty rank still joins a collective.

## Logging

- Use `areal.utils.logging.getLogger(name)` with PascalCase descriptive name, NOT
  `print` or stdlib `logging`
  - Good: `getLogger("RLVRWorkflow")`, `getLogger("ArchonEngine")`,
    `getLogger("GSM8KReward")`
  - Avoid: `getLogger(__name__)` or dotted paths like `getLogger("areal.engine.fsdp")`
- For per-rank loggers: `[{Component} Rank {N}]` (e.g., `[FSDPEngine Rank 0]`)
- Log levels:
  - DEBUG: Detailed tracing (avoid in hot paths)
  - INFO: Milestones (training start, checkpoint saved)
  - WARNING: Recoverable issues
  - ERROR: Failures requiring attention
- Register new loggers in `areal/utils/logging.py` (`LOGGER_COLORS_EXACT` or
  `LOGGER_PATTERNS`)
- Run `python -m areal.utils.logging` to preview the built-in examples. Check the new
  logger name against the exact map or first matching pattern.

**Color Scheme:**

| Color        | Category                               | Examples                           |
| ------------ | -------------------------------------- | ---------------------------------- |
| blue         | Infrastructure (Schedulers, Launchers) | `LocalScheduler`, `RayLauncher`    |
| white        | Orchestration (Controllers, RPC)       | `TrainController`, `SGLangWrapper` |
| light_purple | Workflows                              | `RLVRWorkflow`                     |
| purple       | Rewards                                | `GSM8KReward`                      |
| light_green  | Data/Metrics (Stats, Dataset)          | `StatsLogger`, `RLTrainer`         |
| light_cyan   | Compute backends (Engines, Platforms)  | `FSDPEngine`, `CUDAPlatform`       |
| yellow/red   | Warning/Error levels (override)        | Any logger at WARNING+             |

## Performance Patterns

- Keep device-to-host synchronization out of hot paths. Inspect uses of `.item()`,
  `.tolist()` and tensor formatting on accelerator tensors.
- **Prefer batch operations**: Avoid Python loops over tensor elements
- **In-place ops**: Use when safe, but careful with autograd (`.add_()` vs `+`)

## Naming Conventions

| Type             | Pattern         | Example                             |
| ---------------- | --------------- | ----------------------------------- |
| Config dataclass | `XxxConfig`     | `GRPOConfig`, `FSDPEngineConfig`    |
| Engine class     | `XxxEngine`     | `FSDPEngine`, `ArchonEngine`        |
| Workflow class   | `XxxWorkflow`   | `RLVRWorkflow`, `MultiTurnWorkflow` |
| Reward function  | `xxx_reward_fn` | `gsm8k_reward_fn`                   |

## Tensor Conventions

- Shape convention: `[batch, seq_len, hidden]` or document clearly
- Use `torch.Size` assertions for shape validation in debug
- Prefer explicit dtype/device over implicit conversion

## Import Style

- Group: stdlib, third-party, areal (ruff handles order)
- Avoid `from x import *`
- Prefer explicit imports over module-level imports for large modules
