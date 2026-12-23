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
      public_fields: [question]
      reference_fields: [answer]
      metadata_fields: [family, split]
  - name: dedup_exclude
    params: {exclude_splits: [test]}
  - name: calibrate
    params:
      implementation: my_algo:solve
      grader: my_algo:grade
      attempts: 4
      k: 2
  - name: filter_select
    params:
      where: {pass_rate: {">=": 0, "<": 0.5}}
      sort_by: pass_rate
      seed: 42
      limit: 100
  - name: export
    params: {format: jsonl, training_reference_fields: [answer]}
```

```bash
areal data run --config pipeline.yaml --work-dir run
areal data inspect run/dataset
python -m areal.v2.data_engineering inspect run/dataset
```

- 仅执行受信任的配置。算法使用可导入的 Python 同步函数。进程模式使用 `spawn`，调用脚本需要主入口保护。Python SDK 入口是
  `Pipeline(DataPipelineConfig.from_yaml(path)).run(work_dir)`。也可以用
  `default_registry().register` 注册自定义算子，或在 `OperatorContext.create` 生命周期内单独消费
  `execute(inputs, ctx).records`。自定义源设置 `is_source = True`。
- 文件路径相对配置文件解析。内置算子只读取显式投影的平铺字段，另一种输入格式是
  `{"task_id":"a","public":{"question":"q"},"reference":{"answer":"a"},"metadata":{}}`。
  `public`、`task_id` 和 `metadata` 会进入公开视图。只把答案和私有文件放在 `reference`。 省略平铺行的 ID
  时，以公开内容的摘要作为 ID。再次导入本模块的快照目录时，先校验摘要，再按任务 ID 合并公开行和私有行。
- `dedup_exclude` 支持 `exclude` 文件列表、`exclude_splits` 和
  `exclude_families`。文件可使用旧快照的公开行或新记录。按 ID、规范化内容或家族任一命中排除。 `filter_select` 对 metadata
  的比较条件取交集，空分数不参与比较。用 `group_by: family` 和 `quotas: {math: 3, code: 1}`
  限定各组最多选入的条数，未列组跳过。 `seed` 决定抽样及同分顺序。排序和抽样需在本地内存容纳候选集。
- `calibrate` 以关键字参数 `task_id, public, attempt, params` 调用求解函数， `attempt` 从 0 开始。提供本地
  `grader(response, reference) -> bool` 时缓存原始响应， 修改参考答案后重新评分。省略 grader 时要求求解函数返回布尔判定。
  `map` 调用 `implementation(*, task_id, public, params) -> dict`，返回替换后的公开内容。
  若重写改变题意，需要自定义算子重新生成参考答案。两个回调都拿不到私有视图。
- `BusinessFailure` 标记业务拒绝，映射时丢弃该行，标定时计一次未通过。 只有 `TransientInfraError`
  触发指数退避。重试耗尽后映射中止，标定从有效分母剔除该次请求。 其他异常停止调度并向上传播。重复执行原命令可以恢复已提交的请求，运行时计数见命令输出。
  请求键包含操作类型、实现及源码摘要、参数、公开任务和尝试序号。外部状态变化需显式更新参数。
- 默认工作目录为配置文件去掉扩展名后加 `.work`。SQLite、缓存和中间文件含有私有数据。 每步在独立临时目录中读取只读副本，使用私有 workspace，在
  output 写入结果。 同用户权限下的 Python 插件仍然可以访问进程文件系统。分发公开数据时只能复制 `public.jsonl` 或
  `public.parquet`。Harbor 的 tests 和 solution 也需要受控分发。
- `run/dataset` 通过目录改名发布。相同产物可重用，原始 receipt 保留首次发布的统计。 结果变化时使用新工作目录，可通过 `store.root`
  共享缓存。 `inspect --digest sha256:…` 可用外部可信摘要核对身份。无外部摘要时只验证内部一致性。 receipt 的执行统计不计入内容摘要。
- 输出格式可选 `jsonl`、`parquet` 或 `harbor`。Parquet 需要统一的 Arrow schema，空的可选 metadata 和
  reference 对象会省略。Harbor 与 `directory_query` 资产文件存入 `BlobStore` 并按摘要引用流转，导出时按需物化。
  多阶段场景可通过 `steps[].id` 与 `steps[].inputs`（支持标量角色和 `[a, b]` 集合角色）声明扇出/扇入 DAG， 通过
  `external_tool` 算子以只读 `inputs/`、`contract/inputs.json` 与可写 `output/`
  契约调用任意外部进程/独立环境工具， 并由 `export(format="harbor")` 汇总上游多路产物打包成标准 Harbor 任务目录。
- `get_custom_dataset(path=..., type="rl")` 可直接读取产物根目录，训练配置的 `train_dataset.path`
  指向该目录即可。普通快照仅读取 train 视图，训练行需满足所用 driver 的字段约定。Harbor 返回 `task_id` 和
  `task_path`。评测消费者可用 `load_snapshot` 或 `verify_artifact`。

## 设计依据与本地约定

下列链接指向采用的规范或核对过的源码。字段名、默认值和业务规则中由 AReaL 决定的部分在各项中单独说明。

1. [OCI 1.1.1 manifest](https://github.com/opencontainers/image-spec/blob/v1.1.1/manifest.md)
   和
   [descriptor](https://github.com/opencontainers/image-spec/blob/v1.1.1/descriptor.md)
   规定 schemaVersion、config、layers、mediaType、digest 和 size。 本地将 report 设为 config，用 title
   注解保存文件名，receipt 在外部引用 manifest， 避免摘要自引用。只实现目录形式的产物，未实现镜像仓库传输。
   [RFC 8785 §3.2 与附录 B](https://www.rfc-editor.org/rfc/rfc8785#section-3.2) 用于规范
   JSON、UTF-16 键序和数字编码。超过 I-JSON 安全范围的整数需显式转字符串。
1. [DB-API 2.0](https://peps.python.org/pep-0249/)
   提供协调进程事务与检查点规范。[fsspec AbstractFileSystem](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem)
   提供对象读写和下载语义。SQLite 的冲突处理只在本地适配器内，远端驱动可实现 MetadataStore 和
   BlobStore。大文件经流式复制和摘要校验后才提交引用。
1. [Data-Juicer OP](https://github.com/modelscope/data-juicer/blob/439b98b7eb808e52029da3722da3a87e68d2008d/data_juicer/ops/base_op.py#L724)
   和
   [DataTrove PipelineStep](https://github.com/huggingface/datatrove/blob/441859a817523971db38ced2612b08f80b194d76/src/datatrove/pipeline/base.py#L99)
   给出算子分类、逐条迭代和统计。三目录隔离与公开/私有视图边界由 `OperatorContext` 和 `DataRecord`
   约束。[Slime 的训练数据转换](https://github.com/THUDM/slime/blob/50f2d94466681258b2300753441e48540cc91e04/slime/ray/rollout.py#L709)
   在采样之后消费 token、reward 和 mask，本层只生成任务视图。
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
   支持按规范化内容建索引。本地针对题目保留数字和标点，使用
   [Unicode NFKC](https://unicode.org/reports/tr15/)、casefold 和空白折叠。
   大小写敏感任务应自定义规范化；冲突参考答案直接报错，分组配额与带 seed 的哈希排序由 `FilterSelectOperator` 提供。
1. [HF Datasets Parquet](https://github.com/huggingface/datasets/blob/d3e75e657a64c552c5f1588f213d8629cb2de681/src/datasets/io/parquet.py#L117)
   提供按批写 Arrow 表的参考。JSONL 沿用已有快照 public、references、train 三个视图。
   [Harbor TaskPaths](https://github.com/harbor-framework/harbor/blob/3fec2719c2e0e4270e55d771df5898557eeba9c0/src/harbor/models/task/paths.py#L14)
   与
   [Task.is_valid_dir](https://github.com/harbor-framework/harbor/blob/3fec2719c2e0e4270e55d771df5898557eeba9c0/src/harbor/models/task/task.py#L101)
   定义任务目录与验证入口。优先使用 SDK，缺失时沿用 [HarborDatasetLoader](../../dataset/harbor.py)
   的本地检查并额外检查测试脚本。
