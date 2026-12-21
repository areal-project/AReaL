# 环境变量

请在启动前设置变量。内部变量通常由启动器或运行时注入。默认值一栏显示未设置时的行为，不会读取当前进程的配置。修改 `areal/utils/environ.py` 后运行
`python docs/generate_env_docs.py` 重新生成本页。

- 布尔值默认接受 `true`、`false`、`1`、`0`，不区分大小写。除另有说明外，无效值会告警并视为假。
- DTE 布尔值还接受 `yes`、`no`、`on`、`off`，并忽略首尾空白。优先读取主名称，再读取旧名称。除参数后缀列表外，跳过空值和纯空白值。
- Rank 过滤器支持 `0,2-4` 等列表和闭区间。未设置、空值或 `all` 表示全部 rank。

## 运行环境、路径与访问控制

| 变量                            | 类型   | 默认值                  | 旧名称 | 范围 | 说明                                                    |
| ------------------------------- | ------ | ----------------------- | ------ | ---- | ------------------------------------------------------- |
| `AREAL_SPMD_MODE`               | `bool` | `False`                 | —      | 内部 | 每个 rank 运行一个训练进程，而非使用单控制器。          |
| `AREAL_IS_IN_CI`                | `bool` | `False`                 | —      | 用户 | 启用持续集成环境下的行为。                              |
| `AREAL_HOME`                    | `str`  | `~/.areal`              | —      | 用户 | CLI 状态和配置的根目录。                                |
| `AREAL_CACHE_DIR`               | `str`  | `/tmp/areal-<user>`     | —      | 用户 | 启动器管理的内核和推理服务缓存根目录。                  |
| `AREAL_ADMIN_KEY`               | `str`  | `areal-data-admin`      | —      | 用户 | 数据服务管理密钥。                                      |
| `AREAL_ROUTER_ADMIN_API_KEY`    | `str`  | `areal-admin-key`       | —      | 用户 | 路由器管理接口密钥。                                    |
| `AREAL_ALLOW_DEFAULT_ADMIN_KEY` | `str`  | `0`                     | —      | 用户 | 仅设为 1 时允许在非回环接口使用默认密钥。仅限可信网络。 |
| `AREAL_RAY_ADDRESS`             | `str`  | `http://127.0.0.1:8265` | —      | 用户 | 独立 CLI 提交任务时使用的 Ray Dashboard 地址。          |
| `AREAL_REMOTE_USER`             | `str`  | `<local username>`      | —      | 用户 | 独立 CLI 提交任务时使用的远端用户名。                   |

## 集群与推理

| 变量                                  | 类型   | 默认值                   | 旧名称 | 范围 | 说明                                                                           |
| ------------------------------------- | ------ | ------------------------ | ------ | ---- | ------------------------------------------------------------------------------ |
| `AREAL_NODE_RANK`                     | `str`  | `None`                   | —      | 用户 | Ray 启动时优先于 RANK 和 OMPI_COMM_WORLD_RANK 的节点序号。                     |
| `AREAL_NODE_IP`                       | `str`  | `None`                   | —      | 用户 | 指定 Ray 节点 IP，优先于 POD_IP 和主机地址探测。                               |
| `AREAL_MASTER_ADDR`                   | `str`  | `None`                   | —      | 用户 | Ray 头节点地址，优先于 MASTER_ADDR。                                           |
| `AREAL_LLM_SERVER_ADDRS`              | `str`  | `None`                   | —      | 用户 | 用逗号分隔的推理服务地址。                                                     |
| `AREAL_SGLANG_MULTI_NODE_RANK`        | `int`  | `None`                   | —      | 内部 | SGLang 实例内的节点序号。                                                      |
| `AREAL_SGLANG_MULTI_NODE_MASTER_ADDR` | `str`  | `None`                   | —      | 内部 | SGLang 多节点初始化主机。                                                      |
| `AREAL_SGLANG_MULTI_NODE_MASTER_PORT` | `int`  | `None`                   | —      | 内部 | SGLang 多节点初始化端口。                                                      |
| `AREAL_VLLM_MULTI_NODE_RANK`          | `int`  | `None`                   | —      | 内部 | vLLM 实例内的节点序号。                                                        |
| `AREAL_VLLM_MULTI_NODE_MASTER_ADDR`   | `str`  | `None`                   | —      | 内部 | vLLM 多节点初始化主机。                                                        |
| `AREAL_VLLM_MULTI_NODE_MASTER_PORT`   | `int`  | `None`                   | —      | 内部 | vLLM 多节点初始化端口。                                                        |
| `AREAL_SGLANG_BASE_GPU_ID`            | `int`  | `None`                   | —      | 用户 | 共置 SGLang 的起始逻辑 GPU 编号。必须非负，设备隔离时必须为零。                |
| `AREAL_SGLANG_FORK`                   | `str`  | `""`                     | —      | 用户 | 设为 theta 选择 Theta 分支。                                                   |
| `AREAL_SGLANG_DROP_LD_PRELOAD`        | `bool` | `AWEX: 1 / otherwise: 0` | —      | 用户 | 设为 1、true、yes、y 或 on 时移除 SGLang 的 LD_PRELOAD。使用 AWEX 时默认开启。 |
| `AREAL_XPU_DEVICE_OFFSET`             | `int`  | `0`                      | —      | 内部 | 加到本地 rank 上以选择 XPU 的偏移量。                                          |

## 训练与多模态输入

| 变量                                   | 类型   | 默认值     | 旧名称 | 范围 | 说明                                                                      |
| -------------------------------------- | ------ | ---------- | ------ | ---- | ------------------------------------------------------------------------- |
| `AREAL_USE_WEFTMOE`                    | `str`  | `0`        | —      | 用户 | 仅设为 1 时在 Megatron 训练和共置 SGLang 采样中启用 WeftMoE。             |
| `AREAL_FLEX_ATTENTION_BLOCK_SIZE`      | `int`  | `128`      | —      | 用户 | 树注意力使用的 FlexAttention 块大小。                                     |
| `AREAL_USE_TRITON_TREE_ATTN`           | `int`  | `0`        | —      | 用户 | 整数值等于 1 时启用实验性 Triton 树注意力。                               |
| `AREAL_DISABLE_FLEX_ATTENTION_DYNAMIC` | `str`  | `0`        | —      | 用户 | 仅设为 1 时禁用 FlexAttention 动态编译。                                  |
| `AREAL_VLM_ALIGN_SGLANG`               | `bool` | `True`     | —      | 用户 | 图像处理与 SGLang 对齐。接受 true/false、1/0、yes/no 和 y/n；其他值报错。 |
| `AREAL_NODE_SHARED_VISION`             | `str`  | `0`        | —      | 用户 | 仅设为 1 时在节点内共享视觉输入。                                         |
| `AREAL_VISION_SHM_DIR`                 | `str`  | `/dev/shm` | —      | 用户 | 视觉数据共享目录。                                                        |
| `AREAL_AWEX_FORCE_SGLANG_METRICS`      | `str`  | `1`        | —      | 用户 | 仅设为 1 时为 AWEX 强制开启 SGLang 指标。                                 |
| `AREAL_AWEX_RESULT_IPC`                | `str`  | `None`     | —      | 内部 | 调度器结果的 IPC 路径。                                                   |

## 性能分析、代理与调试

| 变量                                     | 类型          | 默认值    | 旧名称 | 范围 | 说明                                             |
| ---------------------------------------- | ------------- | --------- | ------ | ---- | ------------------------------------------------ |
| `AREAL_PERF_TRACER_RANKS`                | `rank filter` | `all`     | —      | 用户 | 记录性能追踪的 rank。                            |
| `AREAL_MEMORY_PROFILER_RANKS`            | `rank filter` | `all`     | —      | 用户 | 采集内存分析数据的 rank。                        |
| `AREAL_TORCH_PROFILER_PROFILE_MEMORY`    | `bool`        | `True`    | —      | 用户 | 在 PyTorch profiler 中记录内存使用情况。         |
| `AREAL_PROXY_WARN_ONCE`                  | `str`         | `0`       | —      | 用户 | 仅设为 1 时抑制代理的重复告警。                  |
| `AREAL_OPENAI_CACHE_MISMATCH_DUMP_DIR`   | `str`         | `None`    | —      | 用户 | 缓存消息不匹配时的转储目录；未设置或为空时禁用。 |
| `AREAL_OPENAI_CACHE_MISMATCH_DUMP_LIMIT` | `int`         | `20`      | —      | 用户 | 不匹配转储次数上限；非正数表示不限。             |
| `AREAL_SESSION_ID`                       | `str`         | `subproc` | —      | 内部 | 代理工作流子进程的会话标识。                     |
| `AREAL_EXPORT_STYLE`                     | `str`         | `None`    | —      | 内部 | 代理工作流子进程的导出方式。                     |

## AWEX 权重同步

| 变量                                 | 类型    | 默认值   | 旧名称 | 范围 | 说明                                       |
| ------------------------------------ | ------- | -------- | ------ | ---- | ------------------------------------------ |
| `AWEX_META_SERVER_ADDR`              | `str`   | `None`   | —      | 用户 | AWEX 元数据服务地址，空地址跳过插件注册。  |
| `AWEX_TRANSFER_RANK`                 | `int`   | `None`   | —      | 内部 | 显式指定权重传输 rank。                    |
| `AWEX_TRANSFER_RANK_BASE`            | `int`   | `None`   | —      | 内部 | 推理服务的起始传输 rank。                  |
| `AWEX_COLOCATE_TIMEOUT_S`            | `float` | `1800.0` | —      | 用户 | 共置传输超时秒数，调用方可指定其他默认值。 |
| `AWEX_WU_USE_GROUP`                  | `int`   | `1`      | —      | 用户 | 任意非零整数均启用分组权重更新。           |
| `AWEX_P2P_HCCL_BUFFER_SIZE`          | `int`   | `200`    | —      | 用户 | 点对点传输的 HCCL 缓冲区大小。             |
| `AWEX_PAUSED_POLL_INTERVAL_S`        | `float` | `0.01`   | —      | 用户 | 暂停期间的轮询间隔（秒）。                 |
| `AWEX_WRITER_VERSION_POLL_TIMEOUT_S` | `float` | `5.0`    | —      | 用户 | 单次写端版本轮询的超时时间（秒）。         |
| `AWEX_WRITER_VERSION_LOG_INTERVAL_S` | `float` | `60.0`   | —      | 用户 | 等待写端版本时的日志间隔（秒）。           |
| `AWEX_READER_MAX_RETRIES`            | `int`   | `1000`   | —      | 用户 | 权重传输时读取端的最大重试次数。           |

## DTE 增量传输

| 变量                                       | 类型    | 默认值             | 旧名称                                      | 范围 | 说明                                                       |
| ------------------------------------------ | ------- | ------------------ | ------------------------------------------- | ---- | ---------------------------------------------------------- |
| `DTE_SEPARATION_WEIGHT_UPDATE`             | `bool`  | `False`            | `AWEX_SEPARATION_WEIGHT_UPDATE`             | 用户 | 启用训练和推理分卡时的权重更新。                           |
| `DTE_DELTA_TRANSFER`                       | `bool`  | `False`            | `AWEX_DELTA_TRANSFER`                       | 用户 | 分卡更新时传输稀疏权重增量。                               |
| `DTE_DELTA_ANCHOR_INTERVAL`                | `int`   | `0`                | `AWEX_DELTA_ANCHOR_INTERVAL`                | 用户 | 完整权重快照的间隔，零表示禁用周期性快照。                 |
| `DTE_STREAMING_RECONSTRUCT`                | `bool`  | `False`            | `PYQ_STREAMING_RECONSTRUCT`                 | 用户 | 在 HF 转换期间按需重建更新前的张量。                       |
| `DTE_DELTA_INVERSION_DEBUG`                | `bool`  | `False`            | `AWEX_DELTA_INVERSION_DEBUG`                | 用户 | 启用反演诊断。                                             |
| `DTE_INVERSION_ALLREDUCE_WINDOW_MB`        | `float` | `512.0`            | `AWEX_INVERSION_ALLREDUCE_WINDOW_MB`        | 用户 | 反演时在途 all-reduce 的预算（MiB），零表示同步执行。      |
| `DTE_INVERSION_COMPUTE_ON_CPU`             | `bool`  | `False`            | `AWEX_INVERSION_COMPUTE_ON_CPU`             | 用户 | 在 CPU 而非载荷设备上执行 AdamW 反演。                     |
| `DTE_DELTA_INVERSION_BF16_MARGIN_REL`      | `float` | `0.0001`           | `AWEX_DELTA_INVERSION_BF16_MARGIN_REL`      | 用户 | BF16 舍入边界的相对裕量。                                  |
| `DTE_DELTA_INVERSION_DENSE_PARAM_SUFFIXES` | `str`   | `.mlp.gate.weight` | `AWEX_DELTA_INVERSION_DENSE_PARAM_SUFFIXES` | 用户 | 以稠密方式传输的参数后缀，用逗号分隔。空字符串禁用该列表。 |
| `DTE_BOUNDARY_CHUNK_ELEMS`                 | `int`   | `50000000`         | `PYQ_BOUNDARY_CHUNK_ELEMS`                  | 用户 | 每块舍入边界检查的元素数，非正数禁用分块。                 |
