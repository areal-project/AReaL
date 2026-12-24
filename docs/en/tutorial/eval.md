# Evaluation

AReaL supports distributed inference using the same controller infrastructure as
training. This allows you to leverage existing workflows and schedulers to scale
evaluation across multiple GPUs and nodes.

**Note:** AReaL provides distributed inference for your trained model, not a complete
evaluation pipeline with dataset retrieval and metrics computation. You can use
third-party evaluation frameworks with AReaL checkpoints directly --- no conversion
required since AReaL saves HuggingFace-compatible checkpoints.

## Quick Start

Run evaluation on GSM8K:

```bash
python3 examples/math/gsm8k_eval.py \
    --config examples/math/gsm8k_grpo.yaml \
    scheduler.type=local \
    actor.path=/path/to/checkpoint
```

For distributed evaluation:

```bash
# With Ray (3 nodes, 12 GPUs)
python3 examples/math/gsm8k_eval.py \
    --config examples/math/gsm8k_grpo.yaml \
    scheduler.type=ray \
    rollout.backend=sglang:d12p1t1 \
    cluster.n_nodes=3

# With Slurm (12 nodes, 96 GPUs)
python3 examples/math/gsm8k_eval.py \
    --config examples/math/gsm8k_grpo.yaml \
    scheduler.type=slurm \
    rollout.backend=sglang:d96p1t1 \
    cluster.n_nodes=12
```

## Validation datasets for PPO and GRPO

For one benchmark, keep the existing `valid_dataset` fields and metric names.

```yaml
valid_dataset: {path: openai/gsm8k, type: rl, split: test, batch_size: 256}
```

For multiple benchmarks, place each dataset under `valid_dataset.suites.<name>`. In
`examples/math/gsm8k_rl.py`, point `AIME24_DIR` at a Hugging Face dataset saved with
`save_to_disk`. Both benchmarks share workers and run every ten steps on the same
weights.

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

Use `path` and `type` together or `sources` for a mixture. Put these fields inside each
suite. They cannot appear alongside `suites`. Each global `batch_size` must be divisible
by the data parallel world size.

If your script builds its own datasets, pass them by name to `PPOTrainer`. For example,
to supply AIME24 and load GSM8K from the configuration above, use

```python
trainer = PPOTrainer(
    config,
    train_dataset=train_dataset,
    valid_dataset={"aime24": aime_dataset},
)
```

Each supplied name must match a configured suite. You can omit `path`, `type`, and
`sources` for that suite. The trainer uses the supplied dataset with the suite's loader
and sampling settings. It calls `get_custom_dataset()` for the remaining suites.

In single-controller mode, remote datasets share one data service. The remote training
dataset sets `scheduling_spec`, `num_dataset_workers`, `num_workers`, and
`setup_timeout`. If training loads data locally, the first remote validation dataset
sets them instead. The trainer checks that all remote suites agree on these settings
before starting the workers. Set `scheduling_spec: null` on a dataset to load it
locally.

Each benchmark inherits `eval_gconfig.n_samples` and the evaluation workflow passed to
`trainer.train()`. Set `workflow` to an import path to use another workflow with its own
defaults. See the {ref}`per-benchmark settings <section-validation-suite>` for sampling
and column overrides. The math workflow reads `messages` and `answer`. `input_key` wraps
plain text in a user message and `label_key` selects the answer. Datasets that also
provide `messages_chat`, such as multimodal ones, cannot use `input_key`. Custom agents
receive sampling overrides such as `max_new_tokens` and `top_k` under their
configuration names and translate them to their SDK's arguments.

For deterministic sampling with multiple answers per prompt, leave the workflow's `seed`
unset so each answer gets its own seed. Proxy workflows using
`rollout.agent.chat_template_type: concat` (required for PRM scoring) cannot use
nonempty `stop` lists.

Under `eval/<name>/`, `prompt_count` counts prompts, `sample_count` counts scored
answers, and `mean_reward` averages their scores. A multi-turn answer uses its rollout
reward or the final row's score. `log_passrate` adds `pass@k`, the fraction of prompts
with at least one reward equal to 1 in `k` attempts. Any prompt missing a score counts
toward `incomplete_prompt_count` and suppresses `pass@k` for that benchmark and step. If
a PRM call fails, successful answers still contribute to the sample count and mean.
Workflow metrics use `eval/<name>/workflow/`.

## Evaluation Metrics

Select an appropriate dataset and metrics for your task, then integrate the evaluation
logic as a workflow. See the [Agentic RL guide](./agentic_rl.md) for details.

Example with an agentic math evaluator (the evaluation code is independent with AReaL):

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

## Architecture

Evaluation uses a single-controller architecture without training workers:

```
Controller Process
    │
    └─> Inference Engine Controller (SGLang/vLLM)
        ├─> Scheduler creates inference workers
        ├─> Submits evaluation tasks with workflow
        └─> Collects results and computes metrics
```

The controller orchestrates evaluation from a CPU process while inference workers run on
GPUs.

## Implementation

See
[`examples/math/gsm8k_eval.py`](https://github.com/areal-project/AReaL/blob/main/examples/math/gsm8k_eval.py)
for a complete example. The key pattern:

```python
from areal.api.alloc_mode import ModelAllocation
from areal.api.cli_args import GRPOConfig, SGLangConfig, load_expr_config, vLLMConfig
from areal.engine.sglang_remote import RemoteSGLangEngine
from areal.engine.vllm_remote import RemotevLLMEngine
from areal.infra import LocalScheduler, RayScheduler, SlurmScheduler

# Load config and parse rollout backend
config, _ = load_expr_config(args, GRPOConfig)
rollout_alloc = ModelAllocation.from_str(config.rollout.backend)

# Initialize scheduler based on config
if config.scheduler.type == "local":
    scheduler = LocalScheduler(exp_config=config)
elif config.scheduler.type == "ray":
    scheduler = RayScheduler(exp_config=config)
elif config.scheduler.type == "slurm":
    scheduler = SlurmScheduler(exp_config=config)

# Select inference engine and build server args
if rollout_alloc.backend == "sglang":
    engine_cls = RemoteSGLangEngine
    server_args = SGLangConfig.build_args(
        sglang_config=config.sglang,
        tp_size=rollout_alloc.tp_size,
        base_gpu_id=0,
    )
elif rollout_alloc.backend == "vllm":
    engine_cls = RemotevLLMEngine
    server_args = vLLMConfig.build_args(
        vllm_config=config.vllm,
        tp_size=rollout_alloc.tp_size,
        pp_size=rollout_alloc.pp_size,
    )

# Create controller and initialize
eval_rollout = engine_cls.as_controller(config.rollout, scheduler)
eval_rollout.initialize(
    role="eval-rollout",
    rollout_alloc=rollout_alloc,
    server_args=server_args,
)

# Define workflow and its configuration
workflow = "areal.workflow.rlvr.RLVRWorkflow"
workflow_kwargs = dict(
    reward_fn="areal.reward.gsm8k.gsm8k_reward_fn",
    gconfig=config.gconfig,
    tokenizer=config.tokenizer_path,
    enable_thinking=False,
)

# Submit evaluation tasks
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

# Wait for completion and collect results
eval_rollout.wait(cnt, timeout=None)
eval_stats = eval_rollout.export_stats()
```

This follows the same controller pattern as training but without training components.

## Configuration

The standalone `gsm8k_eval.py` script uses the single-dataset form of `valid_dataset`.
The following settings can be used in `examples/math/gsm8k_grpo.yaml`.

```yaml
experiment_name: gsm8k-eval
trial_name: eval0
seed: 1

rollout:
  backend: "sglang:d4p1t1"  # Inference-only allocation
  max_concurrent_rollouts: 256

scheduler:
  type: local  # or 'ray', 'slurm'
  # max_head_offpolicyness is set to 1e12 internally for eval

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

## Logging Results

Use `tabulate_stats` to format evaluation metrics:

```python
from areal.utils.printing import tabulate_stats

eval_stats = eval_rollout.export_stats()
logger.info(f"Evaluation Results: {tabulate_stats(eval_stats)}")
```

## Custom Workflows

Reuse training workflows or create custom ones. See the
[Agentic RL tutorial](../tutorial/agentic_rl.md) and
[Customization: Rollout Workflows](../customization/agent.md) for complete guides.

## Next Steps

- {ref}`Distributed Experiments <distributed-experiments-with-ray-or-slurm>`
- [Customization: Workflows](../customization/agent.md)
- [Agentic RL Tutorial](../tutorial/agentic_rl.md)
- [Large MoE Training](../tutorial/megatron.md)
