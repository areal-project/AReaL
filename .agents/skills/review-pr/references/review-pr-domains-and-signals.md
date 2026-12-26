# PR Review: Domain & Signal Detection Reference

Use these path and symbol examples to select [review templates](review-pr-templates.md).
Check the actual diff and callers. A broad directory match alone does not establish
severity. Apply the highest relevant risk when several domains overlap, including
configuration that changes runtime behavior.

______________________________________________________________________

## Severity-to-Review-Depth Mapping

- **CRITICAL**: use `comprehensive` review depth
- **HIGH**: use `comprehensive` review depth
- **MEDIUM**: use `targeted` review depth
- **LOW**: use `basic` review depth

______________________________________________________________________

## L1 Domains and L2 Signals

## Domain 1: Distributed Runtime (CRITICAL/HIGH)

| L2 Signal                  | File Path Pattern                                                                                                                                                        | Code Pattern                                                                                                                                                             |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `archon_core`              | `areal/experimental/engine/archon_engine.py`, `areal/experimental/engine/archon_checkpoint.py`                                                                           | `ArchonEngine`, `DCPState`, `save_to_dcp`                                                                                                                                |
| `archon_parallel`          | `areal/experimental/models/archon/`, `**/parallel_dims.py`, `**/parallelize.py`                                                                                          | `ArchonParallelDims`, `build_mesh`, `apply_moe_ep_tp`, `apply_tp`, `apply_cp`, `ExpertTensorParallel`, `etp`, `parallelize_module`, `ColwiseParallel`, `RowwiseParallel` |
| `process_group`            | `areal/engine/fsdp_utils/`, `areal/engine/megatron_utils/`, `areal/experimental/engine/`                                                                                 | `new_group`, `ProcessGroup`, `dist.get_rank(`                                                                                                                            |
| `fsdp_core`                | `areal/engine/fsdp_engine.py`, `areal/engine/fsdp_utils/`                                                                                                                | `FSDP`, `fully_shard`, `FullyShardedDataParallel`                                                                                                                        |
| `megatron_core`            | `areal/engine/megatron_engine.py`, `areal/engine/megatron_utils/`, `areal/models/mcore/`, `areal/engine/r3/`                                                             | `MegatronEngine`, `pipeline`, `micro-batch`                                                                                                                              |
| `collectives`              | `areal/engine/`, `areal/infra/rpc/`                                                                                                                                      | `all_reduce`, `all_gather`, `reduce_scatter`, `all_to_all`, `broadcast`, `barrier`                                                                                       |
| `mesh_dtensor`             | `areal/experimental/models/archon/`, `areal/engine/fsdp_utils/`                                                                                                          | `DeviceMesh`, `DTensor`, `Shard(`, `Replicate(`, `distribute_tensor`                                                                                                     |
| `activation_checkpointing` | `areal/experimental/models/archon/activation_checkpoint.py`, `areal/models/`, `areal/engine/`                                                                            | `activation_checkpoint`, `checkpoint_wrapper`, `selective_checkpoint`                                                                                                    |
| `weight_sync`              | `areal/experimental/engine/archon_weight_sync.py`, `areal/api/engine_api.py`, `areal/engine/`, `areal/api/io_struct.py`, `areal/v2/weight_update/`, `areal/engine/awex/` | `WeightUpdateMeta`, `set_version`, `update_weights`                                                                                                                      |

## Domain 2: Model Compute & Attention (HIGH/MEDIUM)

| L2 Signal                | File Path Pattern                                                                                                                                          | Code Pattern                                                                                           |
| ------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `tree_attn`              | `areal/models/tree_attn/`                                                                                                                                  | `TreeAttentionWrapper`, `build_tree_attn_kwargs`, `TrieNode`                                           |
| `sdpa_varlen`            | `areal/experimental/models/archon/attention/`, `areal/engine/fsdp_utils/attn_impl.py`, `areal/models/tree_attn/`                                           | `sdpa`, `flash_attn`, `varlen`, `causal_mask`                                                          |
| `sp_cp_attention_mask`   | `areal/models/tree_attn/`, `areal/experimental/models/archon/attention/`, `areal/models/transformers/`, `areal/models/fsdp/ulysses.py`                     | `SequenceParallel`, `context_parallel`, `mask`                                                         |
| `triton_kernel`          | `areal/models/tree_attn/triton_kernel.py`                                                                                                                  | `triton`, `kernel`, `autotune`                                                                         |
| `archon_model_family`    | `areal/experimental/models/archon/model_spec.py`, `areal/experimental/models/archon/qwen*/`                                                                | `ModelSpec`, `register_model_spec`, `supported_model_types`, `state_dict_adapter`, `rope`              |
| `archon_attention_stack` | `areal/experimental/models/archon/attention/`, `areal/experimental/models/archon/ulysses.py`                                                               | `ulysses_slice_inputs`, `ulysses_gather_output`, `gather_seq_scatter_heads`, `sdpa`, `varlen`          |
| `archon_moe_modeling`    | `areal/experimental/models/archon/moe/`, `areal/experimental/models/archon/expert_parallel.py`, `areal/experimental/models/archon/moe_weight_converter.py` | `TokenChoiceTopKRouter`, `RouterGateLinear`, `GroupedExperts`, `MoEWeightConverter`, `expert_parallel` |

## Domain 3: Inference Backend & Serving (HIGH)

| L2 Signal                  | File Path Pattern                                                                                                                                                            | Code Pattern                                                     |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| `sglang_ext`               | `areal/engine/sglang_*.py`, `areal/engine/sglang_processors/`, `areal/infra/launcher/sglang_server.py`                                                                       | `sglang`, `register`, `patch`                                    |
| `vllm_ext`                 | `areal/engine/vllm_ext/`, `areal/infra/launcher/vllm_server.py`                                                                                                              | `areal_vllm_server`, `vllm_worker_extension`, `pause_generation` |
| `remote_inference_backend` | `areal/engine/vllm_remote.py`, `areal/engine/sglang_remote.py`, `areal/v2/inference_service/sglang/`, `areal/v2/inference_service/vllm/`, `areal/infra/remote_inf_engine.py` | `vllm`, `sglang`, `OpenAI`, `request`, `response`                |
| `request_lifecycle`        | `areal/engine/`, `areal/infra/launcher/`, `areal/v2/inference_service/`, `areal/infra/async_task_runner.py`                                                                  | `enqueue`, `dequeue`, `cancel`, `timeout`                        |

## Domain 4: Service Orchestration (HIGH)

| L2 Signal                  | File Path Pattern                                                                                                                                                                                                                                                  | Code Pattern                                                     |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------- |
| `service_routing_dataflow` | `areal/v2/agent_service/gateway/`, `areal/v2/agent_service/router/`, `areal/v2/inference_service/data_proxy/`, `areal/v2/inference_service/controller/`, `areal/v2/inference_service/gateway/`, `areal/v2/inference_service/router/`, `areal/v2/training_service/` | `route`, `gateway`, `router`, `DataProxy`, `controller`, `batch` |
| `session_consistency`      | `areal/v2/agent_service/`, `areal/v2/inference_service/`                                                                                                                                                                                                           | `session`, `affinity`, `history`, `state`                        |

## Domain 5: Workflow & Trainer Contract (HIGH/MEDIUM)

| L2 Signal                  | File Path Pattern                                                                                                                                       | Code Pattern                                        |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------- |
| `workflow_engine_boundary` | `areal/workflow/`, `areal/trainer/`, `areal/engine/`, `areal/api/workflow_api.py`, `areal/infra/workflow_executor.py`, `areal/infra/dist_rollout.py`    | `RolloutWorkflow`, `arun_episode`, `agenerate`      |
| `dataset_surface`          | `areal/dataset/`, `areal/v2/data_engineering/`, `areal/infra/data_service/`                                                                             | `DataLoader`, `IterableDataset`, `get_*_dataset`    |
| `async_contract`           | `areal/workflow/`, `areal/v2/agent_service/`, `areal/v2/inference_service/`, `areal/infra/workflow_executor.py`                                         | `async def`, `await`, `aiofiles`, `asyncio`         |
| `weight_version_contract`  | `areal/api/engine_api.py`, `areal/workflow/`, `areal/trainer/`, `areal/api/io_struct.py`, `areal/v2/weight_update/`, `areal/infra/staleness_manager.py` | `WeightUpdateMeta`, `set_version`, `weight version` |

## Domain 6: API & Config Compatibility (MEDIUM)

| L2 Signal                   | File Path Pattern                                                                                                                                               | Code Pattern                                                                     |
| --------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| `dataclass_schema`          | `areal/api/`                                                                                                                                                    | `@dataclass`, `field(`, `__post_init__`                                          |
| `cli_compat`                | `areal/api/cli_args.py`, `areal/v2/cli/`                                                                                                                        | `Literal`, `help`, `default`                                                     |
| `backward_compat`           | `areal/api/`, `areal/infra/launcher/`                                                                                                                           | `deprecated`, `compat`, `version`                                                |
| `project_dependency_config` | `pyproject.toml`, `uv.lock`, `pyproject.vllm.toml`, `uv.vllm.lock`, `scripts/uv_lock.sh`, `areal/tools/check_pyproject_consistency.py`, `requirements-rocm.txt` | `requires-python`, `dependencies`, `optional-dependencies`, `build-system`, `uv` |

## Domain 7: Numerics & Tensor Semantics (MEDIUM)

| L2 Signal             | File Path Pattern                                                                                      | Code Pattern                                            |
| --------------------- | ------------------------------------------------------------------------------------------------------ | ------------------------------------------------------- |
| `shape_dtype`         | `areal/engine/`, `areal/models/`, `areal/trainer/`                                                     | `.view(`, `.reshape(`, `dtype=`, `.contiguous(`         |
| `numerical_stability` | `areal/engine/`, `areal/reward/`, `areal/utils/functional/`, `areal/api/loss.py`, `areal/trainer/ppo/` | `log(`, `softmax`, `eps=`, `.clamp(`, `nan`, `inf`      |
| `reward_surface`      | `areal/reward/`, `areal/api/reward_api.py`                                                             | `reward_fn`, `AsyncRewardWrapper`, `MathVerifyWorker`   |
| `compile_dynamo`      | `areal/experimental/models/archon/compile.py`, `areal/models/`, `areal/engine/`                        | `torch.compile`, `_dynamo`, `mark_dynamic`, `fullgraph` |
| `mixed_precision_fp8` | `areal/engine/megatron_utils/fp8/`, `areal/experimental/models/archon/`                                | `fp8`, `bf16`, `fp16`, `mixed precision`                |

## Domain 8: Checkpoint & Recovery (CRITICAL/HIGH)

| L2 Signal         | File Path Pattern                                                                                                                                            | Code Pattern                                    |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------- |
| `dcp_consistency` | `areal/utils/async_checkpoint.py`, `areal/engine/**/checkpoint*.py`, `areal/experimental/engine/archon_checkpoint.py`                                        | `dcp.save`, `dcp.load`, `DistributedCheckpoint` |
| `optimizer_state` | `areal/engine/fsdp_utils/checkpoint.py`, `areal/utils/saver.py`, `areal/engine/megatron_utils/checkpointer.py`, `areal/engine/megatron_utils/*optimizer*.py` | `optimizer state`, `state_dict`                 |
| `resume_compat`   | `areal/utils/recover.py`, `areal/utils/saver.py`                                                                                                             | `resume`, `load_state_dict`, `migration`        |

## Domain 9: Launcher & Infrastructure (HIGH/MEDIUM)

| L2 Signal                 | File Path Pattern                                                                   | Code Pattern                                              |
| ------------------------- | ----------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `launcher_resource_match` | `areal/infra/launcher/`, `areal/infra/utils/launcher.py`, `areal/api/alloc_mode.py` | `ClusterSpecConfig`, `RayLauncher`, `SlurmLauncher`       |
| `scheduler_contract`      | `areal/infra/scheduler/`, `areal/api/scheduler_api.py`                              | `Scheduler`, `placement`, `resource`                      |
| `rpc_transport`           | `areal/infra/rpc/`, `areal/v2/inference_service/data_proxy/`                        | `RTensor`, `serialize`, `rpc`, `fetch`                    |
| `runtime_image_config`    | `Dockerfile`, `.dockerignore`, `Dockerfile.rocm`, `requirements-rocm.txt`           | `FROM`, `ARG`, `RUN`, `ENV`, `COPY`, `uv sync`, `VARIANT` |

## Domain 10: Low-Risk Hygiene (LOW)

| L2 Signal                 | File Path Pattern                                                                                                                                                       | Code Pattern                                                                                                 |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `tests_docs_config`       | `tests/`, `docs/`, `*.md`, `*.yaml`, `*.json`, `*.toml`, `*.yml`                                                                                                        | -                                                                                                            |
| `logging_import_security` | `areal/`, `examples/`                                                                                                                                                   | `getLogger`, `print(`, `import *`, `api_key`, `token`, `password`                                            |
| `project_docs_metadata`   | `docs/build_all.sh`, `docs/generate_cli_docs.py`, `docs/en/`, `docs/zh/`, `README.md`, `CONTRIBUTING.md`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/` | `jupyter-book`, `generate_cli_docs`, `build_all`, `_build`, `checklist`, `template`, `contributing`, `usage` |

## Domain 11: Harness & Agent Infrastructure (MEDIUM/HIGH)

| L2 Signal               | File Path Pattern                                                                                                                                                                     | Code Pattern                                                   |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `skill_definition`      | `.agents/skills/**/SKILL.md`, `.agents/skills/**/references/`, `.agents/skills/**/checklists/`, `.agents/skills/**/scripts/`, `.agents/skills/**/CHECKLIST_MAINTENANCE.md`            | `description:`, `## Workflow`, `## Reference Files`, `skill`   |
| `platform_command_data` | `.claude/commands/`, `.claude/skills`, `.claude/rules`, `.agents/rules/`, `.agents/references/`, `.claude/hooks/`, `.claude/settings.json`                                            | `@.`, `/review-pr`, `/create-pr`, `references/`, `PostToolUse` |
| `agent_registry_config` | `.codex/config.toml`, `.codex/agents/`, `.agents/experts/`, `.claude/agents/`, `.opencode/agents/`, `AGENTS.md`, `CLAUDE.md`, `tests/test_agent_harness.py`, `tests/agent_clients.py` | `agents`, `skills`, `registry`, `subagent`, `config.toml`      |

## Domain 12: CI/CD & Release Automation (HIGH/CRITICAL)

| L2 Signal              | File Path Pattern                                                                                                          | Code Pattern                                              |
| ---------------------- | -------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `github_workflow_jobs` | `.github/workflows/*.yml`, `.github/workflows/*.yaml`                                                                      | `jobs:`, `runs-on:`, `needs:`, `if:`, `workflow_dispatch` |
| `runner_provisioning`  | `.github/workflows/bake-gcp-image.yml`, `.github/workflows/runner-heartbeat.yml`                                           | `gcp`, `runner`, `image`, `heartbeat`                     |
| `release_delivery`     | `.github/workflows/build-docker-image.yml`, `.github/workflows/tag-release-image.yml`, `.github/workflows/deploy-docs.yml` | `docker`, `tag`, `release`, `pages`, `publish`            |

______________________________________________________________________

## Cross-Domain Linkage Rules

| Detected Signal                                | Auto-Linked Review                                  |
| ---------------------------------------------- | --------------------------------------------------- |
| `archon_core` or `archon_parallel`             | Model Compute & Attention checks                    |
| `archon_model_family` or `archon_moe_modeling` | Numerics & Tensor Semantics checks                  |
| `tree_attn`                                    | Numerics & Tensor Semantics checks                  |
| `reward_surface`                               | Workflow & Trainer Contract checks                  |
| `compile_dynamo`                               | Distributed Runtime checks                          |
| `vllm_ext` or `sglang_ext`                     | Launcher & Infrastructure checks                    |
| `service_routing_dataflow`                     | Workflow & Trainer async-contract checks            |
| `weight_sync`                                  | DTensor/process-group/checkpoint interaction checks |
| `rpc_transport`                                | Distributed Runtime synchronization checks          |
| `mixed_precision_fp8` + Distributed Runtime    | mesh + weight-sync compatibility checks             |
| `runtime_image_config`                         | Inference Backend & Serving checks                  |
| `project_dependency_config`                    | API & Config Compatibility checks                   |
| `github_workflow_jobs` or `release_delivery`   | Launcher & Infrastructure checks                    |
| `skill_definition` or `platform_command_data`  | Low-Risk Hygiene checks                             |

______________________________________________________________________

## Risk Identification Guidance

### Distributed Runtime Risks

- Archon mesh construction or parallel-dims mismatch
- EP/TP/CP application order errors in Archon parallelization
- Activation checkpoint placement violating TP/CP/FSDP ordering assumptions
- Archon engine lifecycle drift around distributed setup and checkpoint boundaries
- Collective call order mismatch across ranks
- Wrong process-group scope in rank-sensitive logic
- Mesh dimension mismatch and invalid DTensor placement
- Weight version drift between rollout and training workers

### Model Compute & Attention Risks

- Attention mask inconsistency under TP/SP/CP paths
- Tree attention index/routing mismatch
- Archon model-family registration or per-family wiring drift
- Archon MoE router/expert behavior diverging from weight-conversion expectations
- Archon Ulysses slicing/gather semantics mismatching attention layout assumptions
- Kernel assumptions violating dtype/shape invariants
- Sequence packing alignment errors

### Service Orchestration Risks

- Session affinity or history drift across gateway/router/data proxy
- Async message handling holes and dropped tasks
- Controller/worker lifecycle desynchronization

### Inference Backend & Serving Risks

- Request lifecycle inconsistencies (enqueue/cancel/timeout)
- Worker state transitions leaving requests stranded
- Backend extension hooks drifting from runtime expectations

### Workflow & Trainer Contract Risks

- Workflow-engine contract drift across async boundaries
- Weight version handshake mismatch between rollout and train
- Trainer lifecycle transition inconsistencies

### API & Config Compatibility Risks

- Breaking config/schema changes without migration path
- Dataclass or CLI default changes altering behavior silently
- Missing validation for newly introduced fields
- Dependency or build-system pin changes breaking supported environments

### Numerics & Tensor Semantics Risks

- Silent shape/dtype mismatch under distributed paths
- Unstable numerical operations in loss/reward logic
- torch.compile or dynamo guard changes breaking graph assumptions
- Mixed-precision interaction regressions

### Checkpoint & Recovery Risks

- Partial-rank checkpoint participation
- Incompatible state key evolution
- Resume path breaking optimizer/model synchronization

### Launcher & Infrastructure Risks

- Resource assignment mismatching parallel strategy assumptions
- RPC transport metadata loss (shape/dtype/device)
- Startup/shutdown ordering races across processes
- Runtime image or build-arg drift from supported inference/training variants

### Low-Risk Hygiene Risks

- Docs/config drift from actual runtime behavior
- Logging or import hygiene regressions
- Sensitive data exposure in logs or config
- Documentation/build scripts or project templates drifting from actual workflow

### Harness & Agent Infrastructure Risks

- Skill and command docs drifting from actual platform behavior
- Broken relative links or missing guidance after changing a client adapter
- Agent registry/config changes breaking expert routing or command discovery

### CI/CD & Release Automation Risks

- Workflow trigger or job dependency changes skipping required validation
- Runner provisioning drift causing flaky or non-reproducible CI
- Release or docs deployment jobs publishing the wrong artifacts
