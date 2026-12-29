# Data Engine

在仓库根目录使用已安装 AReaL 的 Python 环境。以下两个离线示例会在临时目录创建并验证产物，退出后清理。

```bash
python -m examples.data_engineering.harbor_resume
python -m examples.data_engineering.tool_parity_dag
```

## 生产和核验

将下面的配置保存为 `pipeline.yaml`，同目录创建 `questions.jsonl`。每行包含
`task_id`、`question`、`answer`、`family` 和 `split`。示例中的求解函数只用于验证数据流，使用真实模型时替换
`implementation` 和 `grader`，并在 `params` 中声明模型、采样参数和外部依赖版本。

```yaml
executor:
  backend: thread
  max_workers: 4
  batch_size: 32
  requests_per_second: 5
  burst: 1
  max_retries: 2
  retry_delay: 1.0
steps:
  - name: ingest
    params:
      path: questions.jsonl
  - name: dedup_exclude
    params:
      dedup_fields: [question]
      exclude_splits: [test]
  - name: calibrate
    params:
      implementation: my_algo:solve
      grader: my_algo:grade
      input_fields: [question]
      grader_fields: [answer]
      attempts: 4
      k: 2
  - name: filter_select
    params:
      where: {pass_rate: {">=": 0, "<": 0.5}}
      sort_by: pass_rate
      seed: 42
      limit: 100
  - name: export
    params:
      format: jsonl
      fields: [question, answer]
```

```bash
areal data run --config pipeline.yaml --work-dir run
areal data inspect run
areal data inspect run/dataset
python -m areal.v2.data_engineering inspect run
```

- 仅执行受信任的配置。算法使用可导入的 Python 同步函数。进程模式使用 `spawn`，调用脚本需要主入口保护。Python SDK 入口是
  `Pipeline(DataPipelineConfig.from_yaml(path)).run(work_dir)`。也可以用
  `default_registry().register` 注册自定义算子，或在 `OperatorContext.create` 生命周期内单独消费
  `execute(inputs, ctx).records`。自定义源设置 `is_source = True`。
- 每条内部记录采用中性结构 `DataRecord(task_id, data, files)`，不内置特定业务视图假设：文件路径相对配置文件解析；`ingest` 支持
  `table`（单文件、分片通配符 glob 或原生导出目录，含 `hf_arrow`，可选 `id_field`、`fields` 投影与
  `source_path_field`）、`directory`（fail-closed，必须显式声明 `include` glob，并支持可选 `exclude`、
  `text_fields`、`json_file`）、`harbor`（按 Harbor Task Spec 导入 `instruction.md` 与任务文件）以及
  `harbor_trials`（读取 Harbor Job/Trial 目录中的 `result.json` 与 ATIF v1/v2 `trajectory.json`
  / `.atif.jsonl`，严格区分正常 0 分与执行/超时故障，仅记录标量 `usage` 计数而不保存 `token_ids`，并投影为干净的
  `messages`/`tools`）。省略平铺行的 ID 时，以记录字段摘要作为 ID。
- `dedup_exclude` 支持 `dedup_fields`、`exclude` 文件列表、`exclude_splits` 和 `exclude_families`
  （可配置 `split_field`/`family_field`）。按 ID、规范化内容或家族任一命中排除，重复内容但字段或文件冲突时报错。
  `filter_select` 对 `data` 中字段的比较条件取交集，空值不参与比较；`group_by` + `quotas` 限定各组上限，`seed`
  决定抽样及同分顺序。
- `group_by` 算子按字段分组，支持组级数量约束（`min_size` / `max_size`）、去重检查（`distinct_fields`）、条件计数校验
  （`where_count`）、违规策略（`on_group_fail: error | drop`）、组内筛选（`select: all | top_k`）以及可选缓存归约回调
  `implementation`。
- `calibrate` 以关键字参数 `task_id, data, attempt, params` 调用求解函数（`attempt` 从 0 开始），可通过
  `input_fields` / `grader_fields` 显式限定求解器与评分器可见的字段；省略 `grader` 时要求求解函数返回布尔判定。`map` 调用
  `implementation(*, task_id, data, params) -> dict`（支持 `input_fields`、`replace_data` 与
  `expand: true` 一对多展开），默认将返回字典合并回 `record.data`。`join` 算子以声明式配置合并多路标量输入（支持
  `join: {strategy, anchor, on}` 外键 N-to-1
  关联、`fields`、`prefixes`、`on_conflict: error|anchor|overwrite` 与
  `include_files`）。`pack_sft` 算子复用 `areal/dataset/swe_sft` 清洗、模板补丁与掩码逻辑，将干净的 `messages`
  或 ATIF `steps` 打包为目标模型 tokenizer 对应的 `input_ids`/`loss_mask`（自动剔除加密/脱敏思考块、支持
  `compaction` 切段、按回合监督列表 `supervised_turns_field`、`max_length` 过滤与 `RequestCache`
  缓存），可直接衔接 `export(format="hf_arrow")` 输出标准预分词 SFT 数据集。
- `BusinessFailure` 标记业务拒绝，映射时丢弃该行，标定时计一次未通过。只有 `TransientInfraError`
  触发指数退避。重试耗尽后映射中止，标定从有效分母剔除该次请求。其他异常停止调度并向上传播。重复执行原命令可以恢复已提交的请求，运行时计数见命令输出。
  请求键包含操作类型、实现及源码摘要、参数、输入载荷和尝试序号。外部状态变化需显式更新参数。
- 默认工作目录为配置文件去掉扩展名后加 `.work`。每步在独立临时目录中读取只读副本，使用私有 `workspace`，在 `output` 写入结果。单 Sink
  输出发布到 `work_dir/dataset`，多 Sink DAG 按步骤 ID 发布到 `work_dir/datasets/<sink_id>`；
  导出目录仅保留纯原生数据文件，不写入额外外层元数据；运行统计与各 Sink 独立的祖先血缘统一记录在 `work_dir/run_summary.json`， 可通过
  `store.root` 跨工作目录共享请求缓存。`areal data inspect` 可直接读取 `work_dir`（展示 `run_summary.json`）
  或任意原生导出目录（识别格式与条数）。
- 输出格式可选 `jsonl`、`parquet`、`hf_arrow` 或 `harbor`。表格格式导出单一干净的 `data.jsonl` /
  `data.parquet` （可选 `fields` 与 `include_task_id` 控制导出列），Parquet 需要统一无损 Arrow
  schema；`hf_arrow` 通过 HuggingFace `Dataset.save_to_disk` 导出，当包含预分词列 `input_ids` 与
  `loss_mask` 时会校验对齐性并写入 `.areal_swe_sft.json` 标记。 Harbor 与 `directory` 资产文件存入
  `BlobStore` 并按摘要引用流转，导出时按需物化。多阶段场景可通过 `steps[].id` 与 `steps[].inputs`（支持标量角色和 `[a, b]`
  集合角色）声明扇出/扇入 DAG，通过 `join: {strategy: strict|inner|left|gate, anchor, on}`
  显式指定多输入关联与外键 N-to-1 关联策略（默认 `strict`），通过 `external_tool` 算子以只读
  `inputs/`、`contract/inputs.json` 与可写 `output/` 契约调用任意外部进程/独立环境工具（支持 `expand: true`
  一对多输出）：配置类环境变量（`pass_env`）的值经单向哈希计入缓存身份，凭据仅通过 `secret_env`
  注入且不落盘，影响算法结果的模型/提示词/版本建议显式写入 `params`；`outputs` 契约默认拒绝空产物透传（可配置
  `result_required`、`required_files`、`schema` 或显式 `allow_passthrough`）。多路产物可由
  `export(format="harbor")` 通过显式 `harbor` 槽位映射
  （`instruction`/`environment`/`solution`/`tests`/`task_toml`/`extra_dirs`/`metadata_files`）打包成标准
  Harbor 任务目录。
- `get_custom_dataset(path=..., type=...)` 可直接读取原生导出目录，训练配置的 `train_dataset.path`
  指向该目录即可：Harbor 目录（`type="rl"`）返回 `task_id` 和 `task_path`，预分词
  `hf_arrow`（`type="sft"`）直连 `SWESFTDataset`，表格目录读取 `data.{jsonl|parquet}`。评测或下游脚本也可用
  `load_snapshot` 直接读取表格或 `hf_arrow` 目录。

## 设计依据与本地约定

下列链接指向采用的规范或核对过的源码。字段名、默认值和业务规则中由 AReaL 决定的部分在各项中单独说明。

1. [RFC 8785 §3.2 与附录 B](https://www.rfc-editor.org/rfc/rfc8785#section-3.2) 用于确定性 JSON
   编码、UTF-16 键序和数字规范化，为请求缓存键与步骤参数摘要提供跨平台一致的身份计算。超过 I-JSON 安全范围的整数需显式转字符串。
1. [DB-API 2.0](https://peps.python.org/pep-0249/)
   提供协调进程事务与检查点规范。[fsspec AbstractFileSystem](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem)
   提供对象读写和下载语义。SQLite 的冲突处理只在本地适配器内，远端驱动可实现 `MetadataStore` 和
   `BlobStore`。大文件经流式复制和摘要校验后才提交引用。
1. [Data-Juicer OP](https://github.com/modelscope/data-juicer/blob/439b98b7eb808e52029da3722da3a87e68d2008d/data_juicer/ops/base_op.py#L724)
   和
   [DataTrove PipelineStep](https://github.com/huggingface/datatrove/blob/441859a817523971db38ced2612b08f80b194d76/src/datatrove/pipeline/base.py#L99)
   给出算子分类、逐条迭代和统计。三目录隔离由 `OperatorContext` 约束，字段可见性由各算子的 `input_fields` / `fields` 投影与
   DAG `inputs` 接线显式声明。
1. [Curator 请求处理](https://github.com/bespokelabsai/curator/blob/fab184b26578429568c39c6b1e6b1d67e1650ae1/src/bespokelabs/curator/request_processor/online/base_online_request_processor.py#L342)
   和
   [容量补充](https://github.com/bespokelabsai/curator/blob/fab184b26578429568c39c6b1e6b1d67e1650ae1/src/bespokelabs/curator/status_tracker/online_status_tracker.py#L594)
   提供按完成请求恢复、容量限流和重试的参考。此处按内容键索引并在协调进程按秒限流，指数退避上限 60 秒，异常按 `TransientInfraError` 与
   `BusinessFailure` 分类。
   [Ray Data Executor](https://github.com/ray-project/ray/blob/7794ed92221ed8a8d9112897a5d5e40db2b1bcf1/python/ray/data/_internal/execution/interfaces/executor.py#L40)
   是可替换执行接口的参考。目前只提供线程和进程后端。
1. [HumanEval 的估计器](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/human_eval/evaluation.py#L13)
   给出 `pass@k = 1 - C(n-c,k)/C(n,k)`。n 为有效尝试，c 为正确次数。n 小于 k 时该值为空，n
   为零时通过率也为空，基础设施故障不计入有效分母。
1. [DataTrove ExactDedup](https://github.com/huggingface/datatrove/blob/441859a817523971db38ced2612b08f80b194d76/src/datatrove/pipeline/dedup/exact_dedup.py#L139)
   和
   [文本预处理](https://github.com/huggingface/datatrove/blob/441859a817523971db38ced2612b08f80b194d76/src/datatrove/utils/text.py#L236)
   支持按规范化内容建索引。本地针对文本保留数字和标点，使用
   [Unicode NFKC](https://unicode.org/reports/tr15/)、casefold 和空白折叠。
   大小写敏感任务应自定义规范化；冲突字段直接报错，分组配额与带 seed 的哈希排序由 `FilterSelectOperator` 提供。
1. [HF Datasets Parquet](https://github.com/huggingface/datasets/blob/d3e75e657a64c552c5f1588f213d8629cb2de681/src/datasets/io/parquet.py#L117)
   提供按批写 Arrow 表的参考。表格导出输出单一 `data.jsonl` 或 `data.parquet`，`hf_arrow` 直接使用标准 HuggingFace
   `save_to_disk` 格式。
   [Harbor TaskPaths](https://github.com/harbor-framework/harbor/blob/3fec2719c2e0e4270e55d771df5898557eeba9c0/src/harbor/models/task/paths.py#L14)
   与
   [Task.is_valid_dir](https://github.com/harbor-framework/harbor/blob/3fec2719c2e0e4270e55d771df5898557eeba9c0/src/harbor/models/task/task.py#L101)
   定义任务目录与验证入口。优先使用 SDK，缺失时沿用 [HarborDatasetLoader](../../dataset/harbor.py)
   的本地检查并额外检查测试脚本。
