# Dataset

**AReaL** directly integrates with the `Dataset` class from the HuggingFace `datasets`
package. This gives you full flexibility to load, process, and filter your data before
training.

The required column names (keys) and data format depend on the specific implementation
of the agent workflow (for online reinforcement learning) or the training engines (for
offline training, such as `LMEngine` for Supervised Fine-Tuning (SFT)).

Here are two concrete examples from the existing implementation:

## SFT (Offline Training)

In the SFT example, we see that the loaded data is directly passed to the `train_lm`
method:

```python
# areal/trainer/sft_trainer.py
for global_step in range(start_step, max_steps):
    batch = self._load_bcast_from(data_generator)
    self.actor.train_lm(batch)
```

In this case, the `train_lm` method requires the keys "input_ids", "attention_mask", and
"loss_mask" to function. We first tokenize the dataset to extract the "input_ids" and
"loss_mask". Then, the `pad_sequences_to_tensors` method is used to batch multiple
sequences and append the "attention_mask":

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

## GRPO (Online Training)

In the GRPO example, the loaded data is first used for inference rather than training:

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

Note that the `collate_fn` here is an identity function, meaning it simply returns the
list of individual data items as a batch. In `prepare_batch`, the data is then
dispatched to multiple concurrent executions of workflows, where each dispatched data
corresponds to a single episode.

In the following sections, we take
[`RLVRWorkflow`](https://github.com/areal-project/AReaL/blob/main/areal/workflow/rlvr.py)
as an example. Agent workflows have the same pattern of using input data. You are free
to modify the customized dataset to include any keys as long as they accord with your
workflow implementation.

The `RLVRWorkflow` implementation extracts the "messages" field from the data dictionary
as the prompt for generating a response. Additionally, this data is passed to the
`reward_fn` as keyword arguments, which allows the reward function to make use of other
dataset fields, like "answers". Here’s an example:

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

Thus, the "messages" field must be constructed when loading the dataset, and the reward
function should be defined to handle the dataset's specific fields. Here’s how you can
process the dataset for this example:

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

## Custom datasets on disk

For prepared local data, you can skip writing a custom adapter: build records with
`Dataset.from_list()`, save them with `save_to_disk()`, and load them via
`get_custom_dataset()`. The examples below run on CPU with no dataset downloads or model
weights.

For text RL, match the schema produced by the GSM8K adapter: a `messages` list for the
prompt and an `answer` field for the reward function.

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

Save the dataset to disk and reload it with `get_custom_dataset()`:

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

Output:

```text
(AReaL) 20261220-22:45:04.608 Dataset WARNING: dataset_config is not provided
columns = ['messages', 'answer']
len     = 3
```

Notes on the generic loading path:

- **Expected warning:** passing `path` and `type` directly hits the branch without a
  `dataset_config` object and logs `dataset_config is not provided`. Setting
  `train_dataset.path` and `train_dataset.type` in a training config avoids this
  warning.
- **Directory name matters:** the loader selects built-in adapters by matching path
  substrings (`gsm8k`, `geometry3k`, `clevr_count_70k`, `virl39k`, `hh-rlhf`,
  `torl_data`, `dapo-math-17k`, and `swe` as a path token). A directory such as
  `my-gsm8k-copy` would route to the GSM8K Hub adapter and fail, so this example uses
  `math-rl`.
- **No automatic preprocessing:** saved rows are returned unchanged. The generic path
  does not tokenize or apply `max_length` filtering; handle those before saving or
  implement a custom adapter.
- **How fields reach training:** `RLVRWorkflow` passes `data["messages"]` to
  `apply_chat_template` for the prompt and unpacks the whole row as keyword arguments to
  the reward function. `answer` reaches `gsm8k_reward_fn` without being tokenized, and
  custom fields follow the same path.

## Validating prepared data

Use `python -m areal.dataset.validate` to check prepared data on CPU before allocating
GPUs:

```bash
python -m areal.dataset.validate /tmp/areal-offline-tutorial-xxxx/math-rl \
    --profile text-rl --require-field answer
```

```text
checked=3 valid=3 invalid=0
```

It also accepts JSONL files:

```bash
python -m areal.dataset.validate samples.jsonl --profile text-rl --max-errors 5
```

| Option            | Description                                                      |
| ----------------- | ---------------------------------------------------------------- |
| `--profile`       | `text-rl` or `tokenized-sft` (required)                          |
| `--split`         | required when the input is a `DatasetDict`                       |
| `--require-field` | require an extra key to be present; repeatable (e.g. `answer`)   |
| `--max-length`    | reject `tokenized-sft` rows longer than N (`tokenized-sft` only) |
| `--max-errors`    | cap printed diagnostics (default `20`); scan still finishes      |
| `--report`        | write the full report as JSON                                    |

Both profiles represent supported subsets of AReaL's text RL and SFT schemas rather than
a universal format. Exit code `0` means all scanned records are valid, `1` means at
least one record is invalid or the input is empty, and `2` indicates usage or I/O errors
(bad path, missing or unknown split, unsupported option combination, or unwritable
`--report` target). Diagnostics include the location and field path, for example
`line 7: messages[1].role [unsupported_role] ...`.

## Splitting into train and validation

A single `Dataset` has no named splits. Save a `DatasetDict` when you want to select
splits by name:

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

To validate one split from a `DatasetDict`, pass `--split`:

```bash
python -m areal.dataset.validate /tmp/areal-offline-tutorial-xxxx/math-rl-split \
    --profile text-rl --split train --require-field answer
```

```text
checked=2 valid=2 invalid=0
```

Requesting an unavailable split raises `ValueError`. Because the loader wraps the
underlying error after the supported-dataset list, match on substrings:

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
