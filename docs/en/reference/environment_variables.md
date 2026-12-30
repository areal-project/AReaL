# Environment variables

Set variables before launch. Launchers or runtime processes normally supply internal
values. Defaults describe unset behavior, not the generator's environment. Edit
`areal/utils/environ.py` and run `python docs/generate_env_docs.py` to regenerate this
page.

- Booleans accept `true`, `false`, `1` and `0` case-insensitively. Unless noted, invalid
  values warn and count as false.
- DTE booleans also accept `yes`, `no`, `on` and `off` and trim whitespace. Primary
  names take precedence over legacy names. Blank values are skipped except for the
  parameter suffix list.
- Rank filters accept lists and inclusive ranges such as `0,2-4`. Unset, blank and `all`
  select every rank.

## Runtime, paths and access

| Variable                        | Type   | Default                 | Legacy name | Scope    | Description                                                                                      |
| ------------------------------- | ------ | ----------------------- | ----------- | -------- | ------------------------------------------------------------------------------------------------ |
| `AREAL_SPMD_MODE`               | `bool` | `False`                 | —           | Internal | Run one trainer per rank instead of a single controller.                                         |
| `AREAL_IS_IN_CI`                | `bool` | `False`                 | —           | User     | Enable CI-specific behavior.                                                                     |
| `AREAL_HOME`                    | `str`  | `~/.areal`              | —           | User     | Root for CLI state and configuration.                                                            |
| `AREAL_CACHE_DIR`               | `str`  | `/tmp/areal-<user>`     | —           | User     | Root for launcher-managed kernel and server caches.                                              |
| `AREAL_ADMIN_KEY`               | `str`  | `areal-data-admin`      | —           | User     | Data service administrator key.                                                                  |
| `AREAL_ROUTER_ADMIN_API_KEY`    | `str`  | `areal-admin-key`       | —           | User     | API key for router administration.                                                               |
| `AREAL_ALLOW_DEFAULT_ADMIN_KEY` | `str`  | `0`                     | —           | User     | Set exactly 1 to allow the default key on non-loopback interfaces. Use only on trusted networks. |
| `AREAL_RAY_ADDRESS`             | `str`  | `http://127.0.0.1:8265` | —           | User     | Ray Dashboard URL for standalone CLI submissions.                                                |
| `AREAL_REMOTE_USER`             | `str`  | `<local username>`      | —           | User     | Remote username for standalone CLI submissions.                                                  |

## Cluster and inference

| Variable                              | Type   | Default                  | Legacy name | Scope    | Description                                                                                  |
| ------------------------------------- | ------ | ------------------------ | ----------- | -------- | -------------------------------------------------------------------------------------------- |
| `AREAL_NODE_RANK`                     | `str`  | `None`                   | —           | User     | Ray bootstrap node rank, checked before RANK and OMPI_COMM_WORLD_RANK.                       |
| `AREAL_NODE_IP`                       | `str`  | `None`                   | —           | User     | Override the Ray node IP before POD_IP or hostname detection.                                |
| `AREAL_MASTER_ADDR`                   | `str`  | `None`                   | —           | User     | Ray head address, preferred over MASTER_ADDR.                                                |
| `AREAL_LLM_SERVER_ADDRS`              | `str`  | `None`                   | —           | User     | Comma-separated inference server addresses.                                                  |
| `AREAL_SGLANG_MULTI_NODE_RANK`        | `int`  | `None`                   | —           | Internal | Node rank within the SGLang instance.                                                        |
| `AREAL_SGLANG_MULTI_NODE_MASTER_ADDR` | `str`  | `None`                   | —           | Internal | SGLang rendezvous host.                                                                      |
| `AREAL_SGLANG_MULTI_NODE_MASTER_PORT` | `int`  | `None`                   | —           | Internal | SGLang rendezvous port.                                                                      |
| `AREAL_VLLM_MULTI_NODE_RANK`          | `int`  | `None`                   | —           | Internal | Node rank within the vLLM instance.                                                          |
| `AREAL_VLLM_MULTI_NODE_MASTER_ADDR`   | `str`  | `None`                   | —           | Internal | vLLM rendezvous host.                                                                        |
| `AREAL_VLLM_MULTI_NODE_MASTER_PORT`   | `int`  | `None`                   | —           | Internal | vLLM rendezvous port.                                                                        |
| `AREAL_SGLANG_BASE_GPU_ID`            | `int`  | `None`                   | —           | User     | First logical GPU for colocated SGLang. Must be nonnegative and zero under device isolation. |
| `AREAL_SGLANG_FORK`                   | `str`  | `""`                     | —           | User     | Select the Theta fork with theta.                                                            |
| `AREAL_SGLANG_DROP_LD_PRELOAD`        | `bool` | `AWEX: 1 / otherwise: 0` | —           | User     | Drop LD_PRELOAD for SGLang on 1, true, yes, y or on. Enabled by default with AWEX.           |
| `AREAL_XPU_DEVICE_OFFSET`             | `int`  | `0`                      | —           | Internal | Offset added to local rank to select the XPU.                                                |

## Training and multimodal inputs

| Variable                               | Type   | Default    | Legacy name | Scope    | Description                                                                                               |
| -------------------------------------- | ------ | ---------- | ----------- | -------- | --------------------------------------------------------------------------------------------------------- |
| `AREAL_USE_WEFTMOE`                    | `str`  | `0`        | —           | User     | Set exactly 1 to use WeftMoE in Megatron training and colocated SGLang rollout.                           |
| `AREAL_FLEX_ATTENTION_BLOCK_SIZE`      | `int`  | `128`      | —           | User     | FlexAttention block size for tree attention.                                                              |
| `AREAL_USE_TRITON_TREE_ATTN`           | `int`  | `0`        | —           | User     | Enable experimental Triton tree attention when the integer equals 1.                                      |
| `AREAL_DISABLE_FLEX_ATTENTION_DYNAMIC` | `str`  | `0`        | —           | User     | Set exactly 1 to disable dynamic FlexAttention compilation.                                               |
| `AREAL_VLM_ALIGN_SGLANG`               | `bool` | `True`     | —           | User     | Align image processing with SGLang. Accepts true/false, 1/0, yes/no and y/n; other values raise an error. |
| `AREAL_NODE_SHARED_VISION`             | `str`  | `0`        | —           | User     | Set exactly 1 to share vision inputs within a node.                                                       |
| `AREAL_VISION_SHM_DIR`                 | `str`  | `/dev/shm` | —           | User     | Directory for shared vision data.                                                                         |
| `AREAL_AWEX_FORCE_SGLANG_METRICS`      | `str`  | `1`        | —           | User     | Only 1 forces SGLang metrics for AWEX.                                                                    |
| `AREAL_AWEX_RESULT_IPC`                | `str`  | `None`     | —           | Internal | IPC path for scheduler results.                                                                           |

## Profiling, proxy and debugging

| Variable                                 | Type          | Default   | Legacy name | Scope    | Description                                                          |
| ---------------------------------------- | ------------- | --------- | ----------- | -------- | -------------------------------------------------------------------- |
| `AREAL_PERF_TRACER_RANKS`                | `rank filter` | `all`     | —           | User     | Ranks that emit performance traces.                                  |
| `AREAL_MEMORY_PROFILER_RANKS`            | `rank filter` | `all`     | —           | User     | Ranks that collect memory profiles.                                  |
| `AREAL_TORCH_PROFILER_PROFILE_MEMORY`    | `bool`        | `True`    | —           | User     | Record memory usage in the PyTorch profiler.                         |
| `AREAL_PROXY_WARN_ONCE`                  | `str`         | `0`       | —           | User     | Set exactly 1 to suppress repeated proxy warnings.                   |
| `AREAL_OPENAI_CACHE_MISMATCH_DUMP_DIR`   | `str`         | `None`    | —           | User     | Write mismatched cache messages here; unset or empty disables dumps. |
| `AREAL_OPENAI_CACHE_MISMATCH_DUMP_LIMIT` | `int`         | `20`      | —           | User     | Maximum mismatch dumps; nonpositive means unlimited.                 |
| `AREAL_SESSION_ID`                       | `str`         | `subproc` | —           | Internal | Proxy workflow subprocess session identifier.                        |
| `AREAL_EXPORT_STYLE`                     | `str`         | `None`    | —           | Internal | Proxy workflow subprocess export style.                              |

## AWEX weight synchronization

| Variable                             | Type    | Default  | Legacy name | Scope    | Description                                                                    |
| ------------------------------------ | ------- | -------- | ----------- | -------- | ------------------------------------------------------------------------------ |
| `AWEX_META_SERVER_ADDR`              | `str`   | `None`   | —           | User     | AWEX metadata server address. An empty address skips plugin registration.      |
| `AWEX_TRANSFER_RANK`                 | `int`   | `None`   | —           | Internal | Explicit weight transfer rank.                                                 |
| `AWEX_TRANSFER_RANK_BASE`            | `int`   | `None`   | —           | Internal | First transfer rank assigned to the inference server.                          |
| `AWEX_COLOCATE_TIMEOUT_S`            | `float` | `1800.0` | —           | User     | Colocated transfer timeout in seconds. Callers may supply a different default. |
| `AWEX_WU_USE_GROUP`                  | `int`   | `1`      | —           | User     | Use grouped weight updates for any nonzero integer.                            |
| `AWEX_P2P_HCCL_BUFFER_SIZE`          | `int`   | `200`    | —           | User     | HCCL buffer size for point-to-point transfers.                                 |
| `AWEX_PAUSED_POLL_INTERVAL_S`        | `float` | `0.01`   | —           | User     | Polling interval in seconds while paused.                                      |
| `AWEX_WRITER_VERSION_POLL_TIMEOUT_S` | `float` | `5.0`    | —           | User     | Timeout in seconds for a writer version poll.                                  |
| `AWEX_WRITER_VERSION_LOG_INTERVAL_S` | `float` | `60.0`   | —           | User     | Seconds between logs while waiting for the writer version.                     |
| `AWEX_READER_MAX_RETRIES`            | `int`   | `1000`   | —           | User     | Maximum reader retries during weight transfer.                                 |

## DTE delta transfer

| Variable                                   | Type    | Default            | Legacy name                                 | Scope | Description                                                                         |
| ------------------------------------------ | ------- | ------------------ | ------------------------------------------- | ----- | ----------------------------------------------------------------------------------- |
| `DTE_SEPARATION_WEIGHT_UPDATE`             | `bool`  | `False`            | `AWEX_SEPARATION_WEIGHT_UPDATE`             | User  | Enable weight updates across separate training and inference devices.               |
| `DTE_DELTA_TRANSFER`                       | `bool`  | `False`            | `AWEX_DELTA_TRANSFER`                       | User  | Transfer sparse weight deltas with separated weight updates.                        |
| `DTE_DELTA_ANCHOR_INTERVAL`                | `int`   | `0`                | `AWEX_DELTA_ANCHOR_INTERVAL`                | User  | Interval between full weight snapshots; zero disables periodic anchors.             |
| `DTE_STREAMING_RECONSTRUCT`                | `bool`  | `False`            | `PYQ_STREAMING_RECONSTRUCT`                 | User  | Reconstruct pre-step tensors lazily during HF conversion.                           |
| `DTE_DELTA_INVERSION_DEBUG`                | `bool`  | `False`            | `AWEX_DELTA_INVERSION_DEBUG`                | User  | Enable inversion diagnostics.                                                       |
| `DTE_INVERSION_ALLREDUCE_WINDOW_MB`        | `float` | `512.0`            | `AWEX_INVERSION_ALLREDUCE_WINDOW_MB`        | User  | In-flight inversion all-reduce budget in MiB. Zero forces synchronous operation.    |
| `DTE_INVERSION_COMPUTE_ON_CPU`             | `bool`  | `False`            | `AWEX_INVERSION_COMPUTE_ON_CPU`             | User  | Run AdamW inversion on the CPU instead of the payload device.                       |
| `DTE_DELTA_INVERSION_BF16_MARGIN_REL`      | `float` | `0.0001`           | `AWEX_DELTA_INVERSION_BF16_MARGIN_REL`      | User  | Relative margin for BF16 rounding boundaries.                                       |
| `DTE_DELTA_INVERSION_DENSE_PARAM_SUFFIXES` | `str`   | `.mlp.gate.weight` | `AWEX_DELTA_INVERSION_DENSE_PARAM_SUFFIXES` | User  | Comma-separated parameter suffixes sent densely. An empty string disables the list. |
| `DTE_BOUNDARY_CHUNK_ELEMS`                 | `int`   | `50000000`         | `PYQ_BOUNDARY_CHUNK_ELEMS`                  | User  | Elements per rounding-boundary check chunk. Nonpositive values disable chunking.    |
