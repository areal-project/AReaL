## SAO recipe

`gsm8k_sao.yaml` is the stock-AReaL SAO math recipe (G=1 + critic + `rejection_sampling`
mask `[0.3, 5]`), based on the PPO example path. It does **not** add paper K=2 critic
passes or skip-observation GAE. See
[docs/en/algorithms/sao.md](../../docs/en/algorithms/sao.md) /
[docs/zh/algorithms/sao.md](../../docs/zh/algorithms/sao.md).

## Hyper-parameters for GSM8K Finetuning on Qwen2.5-1.5b-Instruct

`gsm8k_grpo.yaml` uses `6e-6`, retuned for the current FSDP FP32-master optimizer path.

### Current FP32-Master Recipe

A seed-1 run on 8 NVIDIA A800 GPUs completed the official 10-epoch schedule with the
following held-out evaluation results:

| lr     | weight decay | group size | best eval reward | final eval reward |
| ------ | ------------ | ---------- | ---------------- | ----------------- |
| 6.0E-6 | 0.017        | 4          | **0.78412**      | 0.77767           |

### Historical Pre-FP32-Master Sweep

The results below were collected with BF16 parameter and optimizer-state storage. They
are retained for reference and are not directly comparable with the current recipe.

| lr       | weight decay | group size | max task_reward |
| -------- | ------------ | ---------- | --------------- |
| 1.70E-05 | 0.017        | 4          | **0.79570**     |
| 1.30E-05 | 0.015        | 8          | 0.79355         |
| 1.50E-05 | 0.01         | 4          | 0.79043         |
| 1.50E-05 | 0.02         | 4          | 0.78984         |
| 1.00E-05 | 0.02         | 4          | 0.78311         |
| 1.00E-05 | 0.01         | 8          | 0.78066         |

#### Training Details

- Devices: 8 Nvidia H800 GPUs
- Optimizer: Adam
- LR Scheduler: Constant
- Gradient Clipping: 1.0
- Max_new_tokens: 1024
- Max_head_offpolicyness: 2
- Training Time: ~35 minutes (batchsize 4), ~65 minutes (batchsize 8)

## Score centering with SGLang

`gsm8k_score_centering.py` uses the native single-turn `RLVRWorkflow` to carry SGLang's
sampler head IDs and probabilities into FSDP or Megatron training. Unlike `gsm8k_rl.py`,
it does not use the OpenAI agent transport, which does not carry these heads.

Start from the existing recipe with these overrides, and set model paths, resource
allocation and output directories for your environment:

```bash
python3 examples/math/gsm8k_score_centering.py \
  --config examples/math/gsm8k_grpo.yaml scheduler.type=local \
  actor.use_score_centering=true actor.recompute_logprob=false \
  actor.use_decoupled_loss=false actor.rejection_sampling=null \
  gconfig.score_centering_top_k=128 gconfig.top_k=-1 gconfig.top_p=1.0 \
  gconfig.temperature=1.0 actor.temperature=1.0
```

Enabling score centering selects REINFORCE with a detached head/tail correction,
replacing the clipped PPO surrogate. With `actor.rejection_sampling=null`, scores remain
unweighted. To enable token-level truncated importance sampling (TIS), use AReaL's
existing configuration:

```yaml
actor:
  use_score_centering: true
  recompute_logprob: false
  use_decoupled_loss: false
  rejection_sampling:
    level: token
    metric: ratio
    action: clamp
    upper: 2.0
    lower: null
```

TIS uses detached current-trainer/sampler probability ratios, capped at `upper`. The
correction centers the weighted scores; it is not multiplied by the sampled weight
again. TIS requires `lower: null`. `upper` must be finite, greater than one and
representable in FP32. The existing default cap remains unchanged.

To combine SC with token-level IcePop, replace the rejection configuration with:

```yaml
actor:
  use_score_centering: true
  recompute_logprob: false
  use_decoupled_loss: false
  rejection_sampling:
    level: token
    metric: ratio
    action: mask
    lower: 0.5
    upper: 5.0
```

The sampled-token weight is the detached current-trainer/sampler probability ratio
inside the inclusive bounds and zero outside. A null lower bound means zero; the upper
bound must be finite, greater than one and representable in FP32. The correction centers
this same weighted score using the sampler heads and a tail modeled as proportional to
the trainer distribution. All correction coefficients are detached; only the final
trainer log-probability factor is differentiated.

With SC enabled, rejecting a sampled token does **not** remove its context from the
correction or change the original loss normalization. This differs from the ordinary
rejection path's loss-mask filtering. Sampling itself remains untruncated:
`score_centering_top_k` collects a head for the correction, rather than restricting
which tokens can be sampled. Sequence-level rejection, KL-based filters and decoupled
PPO remain unsupported with SC.

IcePop reuses the existing FSDP and Megatron loss paths without new configuration fields
or dependencies. The proportional-tail model, denominator floor and floating-point
behavior at hard thresholds remain approximation/numerical limits. This support does not
establish a reward or convergence improvement over IcePop alone.

Ordinary FSDP training supports TP and Ulysses CP, including TP=2/CP=2. Configure the
actor allocation with the existing parallelism syntax, for example `fsdp:d1t2c2`, and
allocate four trainer GPUs plus the rollout resources. Vocabulary size must divide
evenly across TP ranks; model attention-head divisibility constraints also apply. FSDP
does not provide pipeline parallelism.

Megatron also supports TP, packed CP and PP with the same SC/TIS settings. Use the
existing actor allocation syntax, for example `megatron:d1t2c2p2` for eight trainer
GPUs, plus separate rollout resources. The correction is computed on the last pipeline
stage. See the [Megatron validation notes](score_centering_megatron.md) for tested
layouts and the corrected-verifier Countdown experiment.

The calculation uses PyTorch operations and checkpointed chunks. TP normalizes across
vocabulary shards without gathering full-vocabulary logits. CP partitions sampler heads
with the input tokens and differentiably gathers token outputs. Full local logits remain
live. No new dependency or SGLang runtime patch is required.

Support requires native SGLang rollout, temperature 1, and no sampling truncation or
penalties. SAPO/CISPO, decoupled PPO, tree training, OpenAI agent workflows and
distillation remain unsupported. Megatron additionally requires ordinary packed logits:
chunked LM-head loss, MTP training and differentiable entropy are unsupported.
Evaluation disables head collection. Other training paths retain their existing behavior
when score centering is disabled.

Tests cover dense-reference gradients and optimizer updates, vocabulary shards, CP
padding and inactive partitions, actor alignment and sampler metadata. Run:

```bash
python -m pytest tests/test_score_centering.py tests/test_score_centering_tis.py \
  tests/test_score_centering_icepop.py \
  tests/test_score_centering_vocab_parallel.py tests/test_score_centering_parallel.py \
  tests/test_score_centering_megatron.py -q
```

The opt-in real-model tests require a local Qwen3 checkpoint and four CUDA devices:

```bash
AREAL_TEST_MODEL=/path/to/local/qwen3-checkpoint python -m pytest \
  tests/test_score_centering_parallel.py -k local_checkpoint -q
```

The Megatron checkpoint tests additionally cover PP and CP=4; the largest layout needs
eight CUDA devices. Set the same `AREAL_TEST_MODEL` and select
`tests/test_score_centering_megatron.py -k local_checkpoint` to run them.

The earlier [Countdown reproduction notes](score_centering_countdown.md) describe plain
SC. Multi-node and NPU execution have not been validated. This feature makes no
performance claim.
