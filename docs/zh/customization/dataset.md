# 数据集

**AReaL** 直接集成 HuggingFace `datasets` 包中的 `Dataset` 类。这使您可以在训练前完全灵活地加载、处理和过滤数据。

所需的列名（键）和数据格式取决于 Agent Workflow（用于在线强化学习）或训练引擎（用于离线训练，例如用于监督微调 SFT 的 `LMEngine`）的具体实现。

以下是现有实现中的两个具体示例：

## SFT（离线训练）

在 SFT 示例中，加载的数据直接传递给 `train_lm` 方法：

```python
# areal/trainer/sft_trainer.py
for global_step in range(start_step, max_steps):
    batch = self._load_bcast_from(data_generator)
    self.actor.train_lm(batch)
```

在这种情况下，`train_lm` 方法需要 "input_ids"、"attention_mask" 和 "loss_mask" 键才能工作。我们首先对数据集进行分词以提取
"input_ids" 和 "loss_mask"。然后，使用 `pad_sequences_to_tensors` 方法来批量处理多个序列并附加
"attention_mask"：

```python
# areal/dataset/gsm8k.py
def get_gsm8k_sft_dataset(
    path: str,
    split: str,
    tokenizer,
    max_length: int | None = None,
):
    dataset = load_dataset(path=path, name="main", split=split)

    def process(sample):
        seq_token = tokenizer.encode(
            sample["question"] + sample["answer"] + tokenizer.eos_token
        )
        prompt_token = tokenizer.encode(sample["question"])
        loss_mask = [0] * len(prompt_token) + [1] * (len(seq_token) - len(prompt_token))
        return {"input_ids": seq_token, "loss_mask": loss_mask}

    dataset = dataset.map(process).remove_columns(["question", "answer"])

    if max_length is not None:
        # Filter out sequences longer than max_length
        dataset = dataset.filter(lambda x: len(x["input_ids"]) <= max_length)

    return dataset
```

## GRPO（在线训练）

在 GRPO 示例中，加载的数据首先用于推理而不是训练：

```python
# areal/trainer/rl_trainer.py
self.train_dataloader = self._create_dataloader(
    train_dataset,
    dataset_config=self.config.train_dataset,
    rank=self.actor.data_parallel_rank,
    world_size=self.actor.data_parallel_world_size,
)
for global_step in range(start_step, max_steps):
    rollout_batch = self.actor.prepare_batch(
        self.train_dataloader,
        workflow=workflow,
        workflow_kwargs=workflow_kwargs,
        should_accept_fn=dynamic_filter_fn,
        group_size=config.gconfig.n_samples,
        dynamic_bs=self.config.dynamic_bs,
    )
```

请注意，这里的 `collate_fn` 是一个恒等函数，这意味着它只是将各个数据项的列表作为一个批次返回。在 `prepare_batch` 中，数据随后被分派到
Workflow 的多个并发执行中，其中每个分派的数据对应一个单独的 episode。

在以下部分中，我们以
[`RLVRWorkflow`](https://github.com/areal-project/AReaL/blob/main/areal/workflow/rlvr.py)
为例。Agent Workflow 使用输入数据的模式相同。只要符合您的 Workflow 实现，您可以随意修改自定义数据集以包含任何键。

`RLVRWorkflow` 实现从数据字典中提取 "messages" 字段作为生成响应的提示。此外，此数据作为关键字参数传递给
`reward_fn`，这允许奖励函数利用数据集中的其他字段，如 "answers"。示例如下：

```python
# areal/workflow/rlvr.py
class RLVRWorkflow(RolloutWorkflow):

    async def arun_episode(self, engine: InferenceEngine, data):
        input_ids = self.tokenizer.apply_chat_template(
            data["messages"],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=self.enable_thinking,
        )
        req = ModelRequest(
            input_ids=input_ids,
            ...
        )
        ...
        reward = self.reward_fn(
            prompt=prompt_str,
            completions=completions_str,
            prompt_ids=resp.input_tokens,
            completion_ids=resp.output_tokens,
            **data,
        )
```

因此，必须在加载数据集时构建 "messages" 字段，并且奖励函数应该被定义为处理数据集的特定字段。以下是您可以如何为此示例处理数据集：

```python
from datasets import load_dataset

from areal.utils.hf_utils import apply_chat_template

def get_gsm8k_rl_dataset(
    path: str,
    split: str,
    tokenizer,
    max_length: int | None = None,
):
    dataset = load_dataset(path=path, name="main", split=split)

    def process(sample):
        messages = [
            {
                "role": "user",
                "content": sample["question"]
                + "\nPlease put your final answer within \\boxed{}.",
            }
        ]
        return {"messages": messages}

    dataset = dataset.map(process).remove_columns(["question"])

    # Filter out sequences longer than max_length if tokenizer and max_length are provided
    if max_length is not None:

        def filter_length(sample):
            prompt_ids = apply_chat_template(
                tokenizer, sample["messages"], add_generation_prompt=True, tokenize=True
            )
            return len(prompt_ids) <= max_length

        dataset = dataset.filter(filter_length)

    return dataset
```

## 本地自定义数据集

如果数据已经准备好，可以不写自定义 adapter，直接用 `Dataset.from_list()` 构造记录、`save_to_disk()` 保存，再通过
`get_custom_dataset()` 加载。下面的示例全部在 CPU 上运行，不下载数据集或模型权重。

文本强化学习的数据结构与 GSM8K adapter 输出一致：`messages` 列表用于构造提示，`answer` 字段传给奖励函数。

```python
MATH_SAMPLES = [
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "A library has 24 shelves with 15 books on each shelf. "
                    "After lending out 42 books, how many books remain?\n"
                    "Please put your final answer within \\boxed{}."
                ),
            }
        ],
        "answer": "24 * 15 - 42 = 318.\n\\boxed{318}",
    },
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "A train travels at 80 km/h for 2.5 hours. "
                    "How many kilometers does it cover?\n"
                    "Please put your final answer within \\boxed{}."
                ),
            }
        ],
        "answer": "80 * 2.5 = 200.\n\\boxed{200}",
    },
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "A baker packs 96 muffins into boxes of 8 and sells 7 boxes. "
                    "How many boxes are left?\n"
                    "Please put your final answer within \\boxed{}."
                ),
            }
        ],
        "answer": "96 / 8 - 7 = 5.\n\\boxed{5}",
    },
]
```

保存到磁盘后用 `get_custom_dataset()` 读回：

```python
import tempfile
from pathlib import Path

from datasets import Dataset

from areal.dataset import get_custom_dataset

workdir = Path(tempfile.mkdtemp(prefix="areal-offline-tutorial-"))
dataset_dir = workdir / "math-rl"

Dataset.from_list(MATH_SAMPLES).save_to_disk(str(dataset_dir))
reloaded = get_custom_dataset(path=str(dataset_dir), type="rl")

assert len(reloaded) == 3
assert [row["messages"] for row in reloaded] == [s["messages"] for s in MATH_SAMPLES]
assert [row["answer"] for row in reloaded] == [s["answer"] for s in MATH_SAMPLES]
print("columns =", reloaded.column_names)
print("len     =", len(reloaded))
```

输出：

```text
(AReaL) 20261220-22:45:04.608 Dataset WARNING: dataset_config is not provided
columns = ['messages', 'answer']
len     = 3
```

使用通用加载路径时的注意点：

- **预期警告**：直接传 `path` 和 `type` 会进入无 `dataset_config` 分支并打印
  `dataset_config is not provided`。在训练配置中设置 `train_dataset.path` 和 `train_dataset.type`
  不会出现该警告。
- **目录名避开内置关键词**：加载器按路径子串分发内置 adapter（`gsm8k`、`geometry3k`、`clevr_count_70k`、
  `virl39k`、`hh-rlhf`、`torl_data`、`dapo-math-17k`，以及作为路径片段的 `swe`）。例如 `my-gsm8k-copy`
  会被交给 GSM8K adapter 并失败，因此示例使用 `math-rl`。
- **不做自动预处理**：通用路径原样返回保存的记录，不会执行分词或 `max_length` 过滤。如需这两步，请在保存前处理或参照前两节实现 adapter。
- **字段如何进入训练**：`RLVRWorkflow` 把 `data["messages"]` 交给 `apply_chat_template`
  构造提示，并把整行记录作为关键字参数展开传给奖励函数。`answer` 不会参与分词，会直接传给 `gsm8k_reward_fn`；其他自定义字段同理。

## 校验已准备好的数据

占用 GPU 前，可以用 `python -m areal.dataset.validate` 在 CPU 上校验数据格式：

```bash
python -m areal.dataset.validate /tmp/areal-offline-tutorial-xxxx/math-rl \
    --profile text-rl --require-field answer
```

```text
checked=3 valid=3 invalid=0
```

也支持直接校验 JSONL 文件：

```bash
python -m areal.dataset.validate samples.jsonl --profile text-rl --max-errors 5
```

| 选项              | 说明                                                  |
| ----------------- | ----------------------------------------------------- |
| `--profile`       | `text-rl` 或 `tokenized-sft`（必填）                  |
| `--split`         | 输入为 `DatasetDict` 时必填                           |
| `--require-field` | 额外要求存在的字段名；可重复（如 `answer`）           |
| `--max-length`    | 拒绝超过 N 个 token 的记录（仅 `tokenized-sft` 可用） |
| `--max-errors`    | 限制打印的诊断条数（默认 `20`），不影响全量扫描       |
| `--report`        | 将完整结果写入 JSON 文件                              |

两个 profile 覆盖的是 AReaL 文本 RL 和 SFT 的常用子集，而非通用 schema。退出码 `0` 表示全部有效，`1` 表示存在非法记录或输入为空，`2`
表示参数或 IO 错误（路径错误、缺少或未知 split、不支持的参数组合或 `--report` 不可写）。诊断会标出位置和字段路径，例如
`line 7: messages[1].role [unsupported_role] ...`。

## 划分训练集与验证集

单个 `Dataset` 没有 split 概念；需要按名字选择 split 时，保存为 `DatasetDict`：

```python
from datasets import Dataset, DatasetDict

split_dir = workdir / "math-rl-split"
DatasetDict(
    {
        "train": Dataset.from_list(MATH_SAMPLES[:2]),
        "validation": Dataset.from_list(MATH_SAMPLES[2:]),
    }
).save_to_disk(str(split_dir))

train = get_custom_dataset(path=str(split_dir), type="rl", split="train")
validation = get_custom_dataset(path=str(split_dir), type="rl", split="validation")

assert (len(train), len(validation)) == (2, 1)
```

校验 `DatasetDict` 中的某个 split 时，加上 `--split`：

```bash
python -m areal.dataset.validate /tmp/areal-offline-tutorial-xxxx/math-rl-split \
    --profile text-rl --split train --require-field answer
```

```text
checked=2 valid=2 invalid=0
```

请求不存在的 split 会抛出 `ValueError`。由于加载器会在受支持数据集列表之后包装原始信息，断言时匹配子串即可：

```python
try:
    get_custom_dataset(path=str(split_dir), type="rl", split="test")
except ValueError as exc:
    message = str(exc)
    assert "test" in message
    assert "train" in message and "validation" in message
```

```text
Dataset /tmp/areal-offline-tutorial-xxxx/math-rl-split with split test and
training type rl is not supported. Supported datasets are: ['gsm8k',
'clevr_count_70k', 'geometry3k', 'virl39k', 'hh-rlhf', 'torl_data',
'dapo-math-17k', 'swe_sft', 'harbor']. Also failed to load from disk: Requested split
'test' not found in DatasetDict at /tmp/areal-offline-tutorial-xxxx/math-rl-split.
Available splits: ['train', 'validation']
```
