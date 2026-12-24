# 评估

AReaL 支持使用与训练相同的控制器基础设施进行分布式推理。这允许您利用现有的工作流和调度器在多个 GPU 和节点上扩展评估。

**注意：** AReaL 为您训练好的模型提供分布式推理，而不是包含数据集获取和指标计算的完整评估管道。您可以直接将 AReaL
检查点与第三方评估框架配合使用——无需转换，因为 AReaL 保存的是 HuggingFace 兼容的检查点。

## 快速开始

在 GSM8K 上运行评估：

```bash
python3 examples/math/gsm8k_eval.py \
    --config examples/math/gsm8k_grpo.yaml \
    scheduler.type=local \
    actor.path=/path/to/checkpoint
```

对于分布式评估：

```bash
# 使用 Ray（3 个节点，12 个 GPU）
python3 examples/math/gsm8k_eval.py \
    --config examples/math/gsm8k_grpo.yaml \
    scheduler.type=ray \
    rollout.backend=sglang:d12p1t1 \
    cluster.n_nodes=3

# 使用 Slurm（12 个节点，96 个 GPU）
python3 examples/math/gsm8k_eval.py \
    --config examples/math/gsm8k_grpo.yaml \
    scheduler.type=slurm \
    rollout.backend=sglang:d96p1t1 \
    cluster.n_nodes=12
```

## 在 PPO 或 GRPO 训练中评测一个或多个验证集

单集沿用原有的 `valid_dataset` 字段和指标名称。

```yaml
valid_dataset: {path: openai/gsm8k, type: rl, split: test, batch_size: 256}
```

多集在 `valid_dataset.suites` 下按名称分组。使用 `examples/math/gsm8k_rl.py` 时，将 `AIME24_DIR` 指向用
Hugging Face 的 `save_to_disk` 保存的数据集目录。以下两个验证集共用评测 worker，每 10 步使用同一份权重评测一次。

```yaml
evaluator:
  experiment_name: ${experiment_name}
  trial_name: ${trial_name}
  fileroot: ${cluster.fileroot}
  freq_steps: 10
log_passrate: true
valid_dataset:
  suites:
    gsm8k:
      path: openai/gsm8k
      type: rl
      batch_size: 256
      num_workers: 4
      n_samples: 1
      temperature: 0.0
    aime24:
      path: "${oc.env:AIME24_DIR}"
      type: rl
      batch_size: 32
      num_workers: 4
      n_samples: 4
      temperature: 0.8
```

在各验证集内同时指定 `path` 和 `type`，或使用 `sources` 评测混合数据集。上述字段不能与 `suites` 同级。每个验证集的全局
`batch_size` 必须能被数据并行度整除。

如果训练脚本自行构建数据集，可以按名称将数据集传给 `PPOTrainer`。例如，直接传入 AIME24 数据集，同时按上面的配置加载 GSM8K。

```python
trainer = PPOTrainer(
    config,
    train_dataset=train_dataset,
    valid_dataset={"aime24": aime_dataset},
)
```

传入的名称必须与配置中的验证集名称一致。该验证集可以省略 `path`、`type` 和 `sources`，仍沿用配置中的加载和采样参数。 训练器会调用
`get_custom_dataset()` 加载其余验证集。

单控制器模式下，远程数据集共用一个数据服务。远程训练集决定 `scheduling_spec`、`num_dataset_workers`、 `num_workers` 和
`setup_timeout`。如果训练集在本地加载，则由第一个远程验证集决定。训练器会在启动 worker 前检查所有远程验证集的这些设置是否一致。需要本地加载的数据集可设置
`scheduling_spec: null`。

每个集默认使用 `eval_gconfig.n_samples` 和传给 `trainer.train()` 的评测工作流。将 `workflow`
设为导入路径可改用其他工作流及其默认参数。 采样和列名选项见{ref}`具名验证集参数 <section-validation-suite>`。数学工作流读取
`messages` 和 `answer`。`input_key` 指定的纯文本会被包装成一条用户消息，`label_key` 指定答案列。同时提供
`messages_chat` 的数据集（如多模态数据集）不能使用 `input_key`。自定义 Agent 接收 `max_new_tokens`、`top_k`
等同名采样参数，并自行转换为 SDK 所需的参数。

使用确定性采样且每题生成多个回答时，请将工作流的 `seed` 留空，让每次采样使用独立的种子。代理工作流使用
`rollout.agent.chat_template_type: concat` 时，`stop` 列表必须为空或省略。PRM 评分要求使用该模板。

在 `eval/<name>/` 下，`prompt_count` 是题数，`sample_count` 是已评分的回答数，`mean_reward` 是这些回答的均分。
多轮回答优先取 rollout reward，缺省时取最后一行的分数。`log_passrate` 开启的 `pass@k` 表示每题采样 `k` 次、至少一次得分等于 1
的题目占比。缺少评分的题目计入 `incomplete_prompt_count`，该集在这一步省略 `pass@k`。部分 PRM
评分失败时，已评分的回答仍计入样本数和均分。工作流指标位于 `eval/<name>/workflow/`。

## 评估指标

为您的任务选择合适的数据集和指标，然后将评估逻辑集成到工作流中。请参阅[智能体 RL 指南](./agentic_rl.md)了解详情。

以下是使用智能体数学评估器的示例（评估代码独立于 AReaL）：

```python
from agents import Agent, OpenAIProvider, RunConfig, SQLiteSession, function_tool
from agents import Runner as OpenAIRunner
from math_verify import parse, verify
from openai import AsyncOpenAI


@function_tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@function_tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


def math_reward_fn(completions: str, answer: str) -> float:
    return float(verify(parse(completions), parse(answer)))


class MathAgent:
    async def run(self, data, **extra_kwargs):
        http_client = extra_kwargs.get("http_client")
        base_url = extra_kwargs.get("base_url") or os.getenv("OPENAI_BASE_URL")
        api_key = extra_kwargs.get("api_key") or os.getenv("OPENAI_API_KEY")
        client = AsyncOpenAI(base_url=base_url, api_key=api_key, http_client=http_client, max_retries=0)

        run_config = RunConfig(
            model_provider=OpenAIProvider(openai_client=client),
            model="default",
            tracing_disabled=True,
        )
        agent = Agent(
            name="RLVR Math with Calculator",
            instructions="Answer math questions using the calculator tools.",
            tools=[add, multiply],
        )
        result = await OpenAIRunner.run(
            agent,
            input=data["messages"][-1]["content"],
            session=SQLiteSession("math"),
            run_config=run_config,
        )
        return math_reward_fn(result.final_output, data["answer"])
```

## 架构

评估使用单一控制器架构，没有训练 worker：

```
Controller Process
    │
    └─> Inference Engine Controller (SGLang/vLLM)
        ├─> Scheduler creates inference workers
        ├─> Submits evaluation tasks with workflow
        └─> Collects results and computes metrics
```

控制器在 CPU 进程中协调评估，而推理 worker 在 GPU 上运行。

## 实现

有关完整示例，请参阅
[`examples/math/gsm8k_eval.py`](https://github.com/areal-project/AReaL/blob/main/examples/math/gsm8k_eval.py)。关键模式如下：

```python
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import GRPOConfig, SGLangConfig, load_expr_config, vLLMConfig
from areal.engine.sglang_remote import RemoteSGLangEngine
from areal.engine.vllm_remote import RemotevLLMEngine
from areal.infra import LocalScheduler, RayScheduler, SlurmScheduler

# 加载配置并解析 rollout 后端
config, _ = load_expr_config(args, GRPOConfig)
rollout_alloc = ModelAllocation.from_str(config.rollout.backend, name="rollout")

# 根据配置初始化调度器
if config.scheduler.type == "local":
    scheduler = LocalScheduler(exp_config=config)
elif config.scheduler.type == "ray":
    scheduler = RayScheduler(exp_config=config)
elif config.scheduler.type == "slurm":
    scheduler = SlurmScheduler(exp_config=config)

# 选择推理引擎并构建服务器参数
if rollout_alloc.backend == "sglang":
    engine_cls = RemoteSGLangEngine
    server_args = SGLangConfig.build_args(
        sglang_config=config.sglang,
        tp_size=rollout_alloc.parallel.tp_size,
        base_gpu_id=0,
    )
elif rollout_alloc.backend == "vllm":
    engine_cls = RemotevLLMEngine
    server_args = vLLMConfig.build_args(
        vllm_config=config.vllm,
        tp_size=rollout_alloc.parallel.tp_size,
        pp_size=rollout_alloc.parallel.pp_size,
    )

# 创建控制器并初始化
eval_rollout = engine_cls.as_controller(config.rollout, scheduler)
eval_rollout.initialize(
    role="eval-rollout",
    server_args=server_args,
)

# 定义工作流及其配置
workflow = "areal.workflow.rlvr.RLVRWorkflow"
workflow_kwargs = dict(
    reward_fn="areal.reward.gsm8k.gsm8k_reward_fn",
    gconfig=config.gconfig,
    tokenizer=config.tokenizer_path,
    enable_thinking=False,
)

# 提交评估任务
cnt = 0
for data in valid_dataloader:
    for item in data:
        eval_rollout.submit(
            item,
            workflow=workflow,
            workflow_kwargs=workflow_kwargs,
            group_size=config.gconfig.n_samples,
        )
        cnt += 1

# 等待完成并收集结果
eval_rollout.wait(cnt, timeout=None)
eval_stats = eval_rollout.export_stats()
```

这遵循与训练相同的控制器模式，但没有训练组件。

## 配置

独立评测脚本 `gsm8k_eval.py` 使用 `valid_dataset` 的单集写法。可以在 `examples/math/gsm8k_grpo.yaml`
中设置以下参数。

```yaml
experiment_name: gsm8k-eval
trial_name: eval0
seed: 1

scheduler:
  type: local  # 或 'ray', 'slurm'

rollout:
  backend: "sglang:d4p1t1"  # 仅推理分配
  max_concurrent_rollouts: 256
  # max_head_offpolicyness 在内部设置为 1e12 用于评估

gconfig:
  n_samples: 8
  temperature: 1.0
  max_new_tokens: 1024

actor:
  path: Qwen/Qwen2.5-1.5B-Instruct
  dtype: bfloat16
  scheduling_spec:
    - task_type: worker
      port_count: 2
      gpu: 1
      cmd: python3 -m areal.infra.rpc.rpc_server

valid_dataset:
  path: openai/gsm8k
  type: rl
  split: test
  batch_size: 32
```

## 记录结果

使用 `tabulate_stats` 来格式化评估指标：

```python
from areal.utils.printing import tabulate_stats

eval_stats = eval_rollout.export_stats()
logger.info(f"Evaluation Results: {tabulate_stats(eval_stats)}")
```

## 自定义工作流

重用训练工作流或创建自定义工作流。请参阅[智能体 RL 教程](../tutorial/agentic_rl.md)和[自定义：Rollout 工作流](../customization/agent.md)获取完整指南。

## 下一步

- {ref}`使用 Ray 或 Slurm 的分布式实验 <distributed-experiments-with-ray-or-slurm>`
- [自定义：工作流](../customization/agent.md)
- [智能体 RL 教程](../tutorial/agentic_rl.md)
- [大型 MoE 训练](../tutorial/megatron.md)
