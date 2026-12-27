# Ling-3.2-flash with AReaL

## Geometry3K GRPO with Megatron FP8

The training recipe uses native `PPOTrainer` on two nodes with eight GPUs each. Megatron
splits the decoder across two pipeline stages, with TP1, attention DP8 and expert EP8.
BF16 training parameters feed TransformerEngine's blockwise hybrid FP8 compute. Each
node also hosts one TP8 SGLang replica. The trainer alternates generation and
optimization on the same GPUs, exports the updated policy to the shared filesystem, then
refreshes both replicas. Use the released FP8 checkpoint as `actor.path`.

From the AReaL environment on the Ray head, with `RAY_ADDRESS` set and both workers
registered, run:

```bash
python examples/vlm/geometry3k_grpo.py \
  --config examples/vlm/ling32_flash/geometry3k_grpo.yaml
```

Set the shared model, dataset, log and name-resolver paths in the YAML for your cluster.
On both workers, `AREAL_SGLANG_PYTHON` and `AREAL_SGLANG_PYTHONPATH` select the Ling
SGLang runtime. The controller and the serving workers need the same
`SGLANG_ADMIN_API_KEY` for weight refresh. Supply `WANDB_API_KEY` in the training
environment for online metrics.

The two runtimes used for this experiment have different package versions.

| Runtime               | Verified versions                                                                                                    |
| --------------------- | -------------------------------------------------------------------------------------------------------------------- |
| AReaL training        | PyTorch 2.13.0+cu130, TransformerEngine 2.20.2, Megatron Core 0.19.0, mbridge 0.15.1                                 |
| Native SGLang rollout | SGLang commit `11249fb587ad0d909e34990020a59767751e98da`, PyTorch 2.14.1+cu130, Triton 3.8.0, FlashInfer 0.7.6.post1 |

Each update uses 16 Geometry3K prompts and four sampled answers per image. Track
`ppo_actor/task_reward/avg` for the unnormalized task score,
`ppo_actor/train_infer/logp_abs_diff/avg` for agreement on sampled tokens, and
`ppo_actor/update/lr` for the learning rate used by the optimizer. The recipe runs 64
updates with an 8192-token serving context and up to 2048 generated tokens per answer.

### Colocated AWEX weight transfer

The three-step Geometry3K recipe uses the same two nodes and sets
`actor.weight_update_mode=awex`. Megatron converts locally owned experts to the
block-FP8 layout of the destination TP ranks. Each SGLang replica loads the initial
checkpoint at startup and receives subsequent policy versions through the AWEX colocated
writer and reader.

The Megatron actor publishes TP-local attention and dense projections. The vision
encoder and projector are replicated. Shared experts use attention TP and routed experts
use expert TP. Each expert is quantized on its destination grid, since a 1280-wide FFN
split across eight ranks has 160 entries per shard and crosses 128-wide FP8 blocks. When
an inference shard spans source shards, or expert TP differs from attention TP, the
converter gathers the affected components within their own group before quantizing.
SGLang still requires pure TP for experts (`ep_size=1`).

Ling readers pack adjacent expert weights and scales into aligned byte buffers. This
preserves FIFO order while combining interleaved FP8 and FP32 tensors.
`AWEX_EXPERT_PACK_OPS` and `AWEX_EXPERT_PACK_MB` bound each packet, with the AWEX
defaults of 64 operations and 64 MiB. Every rollout rank validates the same packing
protocol before transferring weights.

Use the AReaL worktree and the native Ling Python and SGLang source on both nodes. The
native interpreter needs to import AReaL and AWEX as well. In the AIS image with the
Ling runtime under `/tmp/ling-oci`, start the trainer from the worktree root with the
same Ray and W&B settings as above.

```bash
ling_runtime=/tmp/ling-oci
ling_python="$ling_runtime/opt/sglang/bin/python"
ling_source="$ling_runtime/sgl-workspace/sglang/python"
ling_packages="$ling_runtime/opt/sglang/lib/python3.12/site-packages"
train_packages=/opt/.venv/lib/python3.12/site-packages
processor_deps=/storage/users/dh183333/ling3.2/processor-deps

python examples/vlm/geometry3k_grpo.py \
  --config examples/vlm/ling32_flash/geometry3k_grpo_awex.yaml \
  +rollout.scheduling_spec.0.env_vars.AREAL_SGLANG_PYTHON="$ling_python" \
  +rollout.scheduling_spec.0.env_vars.AREAL_SGLANG_PYTHONPATH="$PWD:$ling_source:$ling_packages:$train_packages:$processor_deps"
```

### Routed-expert FP8 and FP32 logits

The 64-step `geometry3k_grpo_awex_asystem.yaml` recipe selects blockwise E4M3 GEMMs for
the routed experts' two linear layers. The TransformerEngine kernel used here requires
power-of-two block scale factors, selected with `NVTE_FP8_BLOCK_SCALING_FP32_SCALES=0`.
The asystem FP8 feature sets the variable to `1`. This recipe uses `0` because the
installed kernel rejects unrestricted scale factors. The shared experts, dense MLPs,
attention and vision projections retain their higher precision. Both Megatron and SGLang
set `enable_fp32_lm_head: true`. For the dense LM head, native SGLang's CUDA path with
BF16 hidden states and BF16 weights requests FP32 logits via
`torch.mm(..., out_dtype=torch.float32)`. The rollout configuration disables
shared-expert fusion so that shared and routed weights can use their respective dtypes
on each TP rank. With the Ling runtime at commit `11249fb5`, the shared MLP's FP8
TP-tail setup must be gated on
`isinstance(self.down_proj.quant_method, Fp8LinearMethod)` in
`sglang/srt/models/bailing_moe_v3.py`. BF16 projections do not define its FP8-specific
`orig_dtype` field. The adapted native source includes this fix.

For the initial rollout, prepare the checkpoint from the released model and a matching
BF16 copy. The preparer retains the routed experts and their scales, uses BF16 copies of
the other released FP8 matrices, and links unchanged shards. Keep both input checkpoints
accessible from every node.

```bash
python examples/vlm/ling32_flash/prepare_routed_fp8.py \
  /storage/models/Ling-3.2-flash \
  /storage/users/dh183333/ling3.2/bf16 \
  /storage/users/dh183333/ling3.2/routed-fp8
```

Use the colocated launcher above with
`--config examples/vlm/ling32_flash/geometry3k_grpo_awex_asystem.yaml`. The existing
checkpoint at the configured path can be reused across runs.

### Context parallel training

`geometry3k_grpo_cp.yaml` runs the routed-FP8 recipe with PP2, TP1, CP2, attention DP4
and expert EP8 on the same sixteen GPUs. The two rollout replicas each use TP8. Use this
configuration with the colocated launcher above.

For packed text and images, the Ling bridge computes multimodal positions from full rows
and image grids. It applies the zigzag CP split before embedding and keeps the resulting
SP slices local. Each pipeline stage computes the full packed M-RoPE angles for MLA. KDA
exchanges sequence and head partitions and uses the packed sequence boundaries for its
convolution and recurrent state. The verified Megatron Core 0.19.0 runtime handles
per-sequence offsets in packed RoPE with `apply_rope_fusion=False`. The Ling MLA bridge
preserves the released Q/K head dimension of 192 and V head dimension of 128 when
calling fused attention. Padding V to 192 in the generic MLA path is incompatible with
the installed cuDNN THD kernel.

For blockwise FP8 with `only_routed_experts_fp8=false`, the model-owned THD path aligns
each sample for the CP zigzag split and pads the final sample to align the whole pack
for TE. The pack budget includes the masked tail. Each SP rank gets a multiple of 16
rows, or a multiple of 128 when SP is enabled and the configured limit accommodates
complete blocks. For example, with TP4 and CP2 a 2560-token budget leaves 320 rows per
rank. Ling requires the attention head count to be divisible by TP times CP.

The GPU regression compares CP1 and CP2 logits, loss and parameter gradients with
activation recomputation. It includes two images, different sequence lengths, image
tokens across CP boundaries, and a text-only case. It also compares packed CP1 outputs
with the padded forward path. Run it on two visible GPUs in the training environment.

```bash
LING32_TEST_CP=1 LING32_TEST_MODEL="$MODEL_PATH" \
  python -m pytest tests/test_ling32_cp.py -q
```

## Supervised fine-tuning from OpenAI messages

Use one JSON object per line. Each object contains a complete conversation in `messages`
and an optional `tools` array. For example, a two-turn trajectory is

```jsonl
{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"images/diagram.png"}},{"type":"text","text":"What is the shape?"}]},{"role":"assistant","content":"A square."},{"role":"user","content":"How many sides?"},{"role":"assistant","content":"Four."}]}
```

Set `train_dataset.path` to a single JSONL file, an ordered list of JSONL files, or a
pretokenized Arrow directory. Relative image paths resolve from each JSONL file. The
loader preserves file and line order before packing. It caches each source independently
on shared storage. All training workers must see the same cache paths.

```yaml
train_dataset:
  type: sft
  path:
    - /shared/data/first.jsonl
    - /shared/data/second.jsonl
  max_length: 262144
  batch_size: 64
  shuffle: true
  num_workers: 0
  dataset_kwargs:
    cache_dir: /shared/cache/sft
    preprocessing_workers: 4
    pack_window_size: 8
    fixed_pack_token_budget: 262144
```

JSONL preprocessing defaults to the configured tokenizer. Set `dataset_kwargs.model` to
override its source, `chat_template` to a Jinja file, and `image_size` to the image
processor's size mapping when reproducing a particular preprocessing recipe. Use
`preprocessing_workers: 1` for serial conversion.

### Choosing a pack tail policy

Set `train_dataset.dataset_kwargs.pack_tail_policy` to keep the same training examples
in each optimizer update when switching between `local` and `global`. For example, this
recipe shuffles trajectories before forming windows and keeps a short final update.

```yaml
train_dataset:
  microbatch_planner: local  # or global
  batch_size: 32
  shuffle: true
  dataset_kwargs:
    pack_window_size: 8
    fixed_pack_token_budget: 262144
    pack_tail_policy: keep
```

Use a positive `pack_window_size` or set `packing: true` alone for a split-wide window.
The training batch size counts real packs. An explicit policy overrides training
`drop_last`. Only `split` and `rollover` accept `pack_batches_per_epoch`.

| Policy     | Treatment of the final update                                                                                              |
| ---------- | -------------------------------------------------------------------------------------------------------------------------- |
| `keep`     | Keep all natural packs. Only the last update may be short.                                                                 |
| `drop`     | Discard an incomplete update. An empty epoch is an error.                                                                  |
| `split`    | Split packs within their windows at trajectory boundaries to reach full batches. Reject impossible counts before training. |
| `rollover` | Fill batches from a continuous pack stream. An epoch can include repeated trajectories or end before a full pass.          |

With `keep`, `drop` or `split`, each epoch starts from the input order and optionally
shuffles rows with `seed + epoch`. Both `keep` and `split` use each retained trajectory
once. The default step count for `split` rounds the natural pack count up to full
batches each epoch. For `rollover`, the first pass determines a constant step count
unless overridden. With `shuffle: true` it reshuffles and repacks at each pass boundary.
To replay the AntLLM recipe, use `rollover`, `shuffle: false`, top-level `seed: 12345`,
window size 8 and a fixed token budget of 262144. This recipe forms seeded windows once
and permutes the fixed packs on subsequent passes.

Each scheduled pack runs as one microbatch. A single controller balances whole packs by
input tokens across multiple DP replicas. With one replica, it retains the historical
row-count sort. SPMD uses strided assignment for `local` and token balancing for
`global`. If the pack count fails to align with DP or pipeline requirements, masked
slots complete the schedule without changing the pack membership or batch boundaries.
Both planners use the shared Arrow reader and the empty-slot restrictions described
below. Validation uses the global planner on original trajectories with its own
`drop_last` setting.

Omit `pack_tail_policy` to replay older configurations. The historical local and global
defaults differ, so switching only the planner in those recipes may change the data seen
by an update.

### Legacy local packing defaults

The default `train_dataset.microbatch_planner: local` preserves existing recipes.
Windowed packing counts batch size in packs. Set `shuffle: true` and `num_workers: 0` to
shuffle the input rows with `seed + epoch` before forming windows. Each complete epoch
uses every retained trajectory exactly once. The last window closes at the end of the
epoch. To make full batches, the planner splits long packs at trajectory boundaries
within their original window. The sampler preserves the resulting order.

The planner counts steps for all epochs before initializing training. Each epoch rounds
its own pack count up to a multiple of the global batch size. The optimizer uses the sum
of those step counts. Specify `pack_batches_per_epoch` only if every epoch can reach
that count by splitting packs. An impossible count fails before worker creation. For
split-wide packing, use only `packing: true` as the packing option.

For historical windowed runs keep `shuffle: false`. With a fixed budget, the same packs
rotate across passes and the next pass fills the last batch. Without a fixed budget,
incomplete windows continue across passes.

For prepacked training, the global batch size must be divisible by the attention DP
size. Each pack runs as one microbatch. With multiple replicas, the single controller
assigns equal numbers of whole packs to replicas and balances their input token counts,
including prompts and excluding padding. With one replica it preserves the original
ordering by row count. SPMD keeps its distributed sampler.

### Batching by trajectory

To count original conversations in the global batch, remove `packing`,
`pack_tail_policy`, `pack_window_size`, `fixed_pack_token_budget` and
`pack_batches_per_epoch` from `train_dataset.dataset_kwargs`. Setting only
`packing: false` leaves windowed packing active if the other keys still have values.
Keep the same model, input files and worker options. The following settings give a
global batch of 128 trajectories and a 256 Ki-token limit per microbatch including
alignment padding.

```yaml
actor:
  pad_to_maximum: false
  mb_spec:
    max_tokens_per_mb: 262144
train_dataset:
  batch_size: 128
  shuffle: true
  drop_last: false
  max_length: 262144
  dataset_kwargs:
    supervised_lm_head: true
    # expert_placement: /shared/placement.csv
```

With the local planner and a finite JSONL split, the single controller visits every
retained row once per complete epoch. With 1,302 rows this gives ten full updates and a
final update of 22 rows. Check the learning rate schedule and any step limit after
switching batch units. The controller balances DP shards by input token count, including
prompts. Megatron dynamically groups each shard into microbatches and synchronizes the
count across DP. Each trajectory keeps its own attention, position and label boundaries
in THD layout. The final batch must still supply enough real microbatches per DP replica
for the pipeline. MoE training rejects dummy microbatches. SPMD uses a distributed
sampler that can drop rows when the split size is uneven across replicas.

### Global microbatch planner

To plan each update before DP dispatch, merge these keys into the training recipe.

```yaml
train_dataset:
  microbatch_planner: global
  shuffle: true
  drop_last: false
```

Global planning uses `seed + epoch` for ordinary trajectory shuffling. Without packing,
the sampler selects `batch_size` trajectories and the planner groups them using aligned
token lengths, the configured packing algorithm and the microbatch token limit. When a
greedy allocation needs empty slots, the planner tries a compact allocation and then a
bounded search over the shortest rows. This search is deterministic and can still leave
empty slots if it reaches its limit.

Without an explicit tail policy, global windowed packing shuffles before window
formation when enabled and `batch_size` counts natural packs. With `packing: true` alone
the window spans the split. Each epoch closes independently, including when shuffle is
disabled. Remove `pack_batches_per_epoch` so the schedule follows the actual number of
updates. Setting `drop_last: true` drops an incomplete final update.

A fixed pack token budget counts raw tokens. Leave room in
`actor.mb_spec.max_tokens_per_mb` for each row's TP/CP alignment and the final FP8
alignment. For example, at TP4 CP1 with eight rows per window, a raw budget of 262144
and an aligned limit of 262272 cover up to 15 extra tokens per row.

Each DP replica receives the same number of microbatches, balanced by unpadded input
tokens. Plain 1F1B can drain a short pipeline. The planner respects an explicit
`n_mbs_divisor` and uses PP-sized groups for interleaving on backends supporting it.
Only the legacy global packing default can split existing packs for that alignment, at
trajectory boundaries. When full batches already align, the planner prefers to split
within the final window. It compares DP token loads in the last two updates and can move
the two fragments to the end of the same window. If the final window cannot supply
enough splits, earlier windows in that epoch can contribute. For example, 257 natural
packs at BS32 and DP2 can become 258 packs in nine updates. The last update then runs
one microbatch per replica.

If too few trajectories can be separated, empty slots participate in communication and
backward with zero training weight. At DP2 a single 256 Ki-token trajectory uses one
real slot and one empty slot. Ling excludes those empty slots from expert counts, bias
updates and z-loss, and compensates for averaging over the scheduled slots. The MoE
fallback requires Ling's SFT adapter, load balancing type `none`, no expert capacity
limit, no MTP, no router replay, no selective recomputation and no overlapped MoE expert
parallel communication. Other MoE or MTP configurations reject empty slots before the
forward pass.

Global planning requires Megatron with model-owned THD, `pad_to_maximum: false`,
`mb_spec.granularity: 1`, an aligned microbatch token budget and a complete disk-backed
Arrow split shared by all workers. The JSONL preprocessing cache supplies this format.
Workers reopen the original files by path. Materialize any custom transforms or column
changes with `map`, `save_to_disk` and `load_from_disk` before training. With full-model
blockwise FP8, the token budget must be divisible by `16 * TP * CP`. An optional integer
or boolean `attention_mask` must contain a nonempty sequence of ones followed by zero or
more zeros. Only attended tokens enter planning and training. The planner checks each
row for at least one supervised target after the first token before dispatch. When a
validation split is configured it uses its own shared Arrow files, batch size, shuffle
and `drop_last` settings. Validation counts trajectories and handles short final batches
through the same global planner.

Only row indices, masks, lengths and pack counts cross the controller boundary. SPMD
replicas reconstruct the same global plan locally. Use the default all-to-all MoE
dispatcher when expert groups span attention replicas. Ling's current bridge supports
plain pipeline parallelism only.

### SFT alignment and routing

Both batching modes use the same Ling SFT adapter. With full-model blockwise FP8 and TP
greater than one, Ling SFT prefers 128 rows per sequence-parallel rank for the FP8
all-gather. Each pack keeps the required 16-row alignment if the extra padding would
exceed 2% of its aligned size or the microbatch token budget. Only the final masked tail
can grow. Pack membership and supervised targets stay fixed.

For Ling SFT, router z-loss excludes the alignment padding in every row. Prompt, image
and response tokens all contribute. The default reduction uses the number of real tokens
in the pack across TP and CP. Full activation recomputation reuses that count. Selective
MoE-only recomputation can require a scalar reduction to recover it. Per-token training
keeps Megatron's final loss normalization. Expert-bias updates exclude padding. The
dispatch map and the expert-load metrics still include alignment padding within real
packs.

### SFT output projection

The default Ling training path removes alignment tails after computing per-token losses
and diagnostics. This keeps full-vocabulary tensors out of the per-row backward copies.
One CPU index maps all six token scalars back to their original rows. With CP, the
training path gathers log probabilities and the five diagnostics in two collectives. KDA
shares the convolution sequence indices across layers and activation recomputation
within each microbatch.

For sparse supervision, set `train_dataset.dataset_kwargs.supervised_lm_head: true`. The
final PP stage selects shifted prediction rows, balances them across TP and CP, and
applies the native output layer. All real tokens still pass through attention, vision
fusion and MoE. The loss uses the original token counts. Only the selected positions
contribute to `sft/supervised_vocab_{min,max,mean,norm}_logits`, reduced over the TP
vocabulary shards. Leave this option disabled for the existing all-token `sft/vocab_*`
diagnostics. Dense training and evaluation now reduce the same four statistics across TP
shards over all tokens. Their token population differs from the supervised metrics, and
older dense runs reported shard-local values. Evaluation uses the full output
projection. Both training paths preserve entropy gradients through row restoration when
`actor.megatron.entropy_requires_grad` is true. The built-in SFT loss only logs entropy.

This option requires Ling mbridge SFT and sequence parallelism for TP > 1. Keep MTP,
score centering, tree training and `lm_head_loss_chunk_size` disabled. It is independent
of the fused logprob kernel. A batch with very dense supervision can cost more to
redistribute than it saves in projection work.

### Reusing packed projection in a bridge

A new mbridge model can register its exact Hugging Face architecture in
`areal/models/mcore/registry.py` and supply a `ModelLayout` on the bridge. Use
`MODEL_THD` when the model packs its own token rows. Vision support, a chunked output
head and router replay each require their own validated layout. Models using
`WRAPPER_THD` let the forward wrapper partition the tokens and positions. A bridge can
implement `prepare_positions(batch, *, processor, language_model_only)` to supply
positions before microbatch splitting. Return a batch with `[B, S, 3]` position IDs for
multimodal mRoPE or return `None` to use the default position handling.

For model-owned THD with zigzag context parallelism, create a `PackedSFTAdapter` per
worker for SFT. The bridge factory's `packed_sft` flag refers to the THD execution
layout for both ordinary and prepacked data. Its forward plan holds model inputs and the
output projection for one microbatch. Dense and supervised projections share the label
and restoration logic. When the adapter supplies an `image_planner`, the loader reads
local pixels and the base adapter forwards `packed_image_plan` to the model, including
on ranks with no local pixels. The Ling adapter extends this plan with router padding
and packed RoPE. It also controls vision sharding, optional expert placement, blockwise
FP8 alignment and KDA tuning.

A bridge can provide `checkpoint_metadata(parallel)` to save replicated metadata and
check it before any rank loads model or optimizer tensors. Ling also checks native runs
with no placement file so they reject checkpoints stored in a different expert order.

### SFT tuning

The following settings are independent. Keep the other fields of the existing recipe,
including its checkpoint, data and microbatch budget. For a controlled comparison,
change one setting at a time. Compare steady-state tokens/s, step time, peak memory and
loss on identical packs. FP8 and distributed reduction order can change rounding.

```yaml
actor:
  logprobs_chunk_size: 4096
  megatron:
    moe_permute_fusion: true
train_dataset:
  dataset_kwargs:
    supervised_lm_head: true
    # expert_placement: /shared/placement.csv
```

Larger logprob chunks reduce the number of vocabulary collectives per pack and can
increase workspace memory. MoE permutation fusion needs the Transformer Engine
permutation and chunk-sort kernels supported by the installed Megatron Core. Verify
these settings on the training GPU before combining them with expert placement.

### Ling SFT cold start and recomputation

These are opt-in worker settings for Ling mbridge SFT. Merge the following keys into the
existing `actor.scheduling_spec[0].env_vars`. Keep the other worker settings. Each
worker reads these options once before model construction and logs the resolved settings
under `Ling SFT`. The FLA adapters are active during warmup and each synchronous
training schedule. They restore the original kernels on exit and reuse the same tuner
across steps in that worker. Concurrent packed Ling schedules in one Python process are
rejected if any of them needs a module-level FLA patch. Use separate worker processes in
that case. The guard only covers schedules that enter the adapter's context. Other code
in the same process can see the patched FLA globals. No persistent or cross-job kernel
cache is required.

```yaml
AREAL_LING_L2NORM_REUSE: "1"
AREAL_LING_KDA_WARMUP_TOKENS: "32768"
AREAL_LING_PACKED_ROPE: "1"
```

- L2Norm reuse applies the idea from
  [FLA #1795](https://github.com/fla-org/flash-linear-attention/pull/1795) to the actor
  process. It maps the unused row-count key on the 0.4.2 tiled kernels to one bucket.
  Launch dimensions and masks still use the true length. The adapter verifies the old
  kernel bodies and leaves the newer dimension-only keys intact.
- Each pipeline stage runs an independent synthetic packed KDA forward and backward
  before entering the first training schedule. The warmup derives head counts from TP
  and CP, uses a private generator and runs without the model's parameter or optimizer
  buffers. Choose a multiple of 64 at least 128. Omit or use zero to disable. Include
  this work when comparing time through the first ten steps.
- Packed RoPE computes global three-axis positions from aligned row boundaries and
  visual grids before CP and sequence parallel slicing. Text and images can bypass
  reconstruction of the rectangular token batch. Video embedding retains the rectangular
  layout.

Use the following options independently or together. Monitor peak memory and
steady-state speed with the same data order.

- `AREAL_LING_KDA_PRUNE: "1"` limits two autotuners to six configurations each with FLA
  0.4.2 on supported GPUs. The reduced search applies to varlen BF16 inputs with 8 or 16
  local heads, K=V=128 and BT=64. The cache key includes the local head count so TP4 and
  TP8 tune independently. Other shapes use the original tuner. The WY search avoids the
  configurations flagged in
  [FLA #1109](https://github.com/fla-org/flash-linear-attention/pull/1109).
- `AREAL_LING_KDA_REPLAY: "1"` lets FLA reuse intermediates during TE's FP8 activation
  replay under full, uniform, single-layer checkpointing. The initial forward still
  drops them. Verify forward values, gradients and peak memory on long sequences.
- `AREAL_LING_KEEP_LAYERS: "0,0,0,1"` leaves the last layer of the last PP stage out of
  activation checkpointing. Use one nonnegative count per stage. Each affected stage
  switches from full/uniform/1 to full/block with its own local layer count minus the
  requested number. Leave at least one checkpointed layer. With KDA replay enabled, the
  checkpointed layers still replay individually. Retained layers run only their regular
  forward and never take the TE replay path.

### Optional static expert placement

For stable expert load skew, fit a fixed placement from an earlier run using the same
model and data distribution. Supply a single run's local W&B
`files/media/table/moe_balance` directory. Steps are one-based, inclusive, and require a
table for every step. Reserve later steps to check generalization.

```bash
python examples/vlm/ling32_flash/fit_expert_placement.py \
  "$TABLES" "$PLACEMENT_CSV" --first-step 11 --last-step 48 --ep 8 --swaps 16
```

The fitter averages normalized routing counts and swaps up to sixteen pairs per layer in
this example. It writes only changed slots, with zero-based layer, logical expert,
original EP rank and local slot, then destination EP rank and local slot. Set
`train_dataset.dataset_kwargs.expert_placement` to the resulting shared CSV path.
Omitting it keeps native dispatch. The controller reads the file once at initialization.
In SPMD mode, rank 0 reads it and broadcasts the snapshot or the read error over the
actor CPU group.

This path requires grouped experts in Ling mbridge SFT without MTP or tree training.
Grouped Top-K, router bias, z-loss, W&B tables and HF keys retain logical expert IDs.
Only dispatch and local expert ownership change. Extra indexing can outweigh the benefit
of reduced imbalance. The per-expert W&B metric still measures individual experts, so
aggregate counts by the proposed EP slots to assess rank balance.

DCP stores physical expert and optimizer shards together with the placement. Resume with
the same layout and TP, CP, PP, EP and expert TP sizes. Rank 0 checks the shared
checkpoint once and broadcasts validation failures before any rank restores tensors. Use
the accompanying `convert_ling32_dcp_to_hf.py` for offline export. Older tools that
ignore the placement can silently mislabel experts. To start a new run with a different
layout, use logical HF weights and a fresh optimizer.

### SFT vision

For image SFT, the first pipeline stage assigns each whole image to one rank in the TP ×
CP group. Prepacked batches read local patches directly from Arrow. Ordinary batches
assemble images on CPU and select local patches before device transfer. A differentiable
all-to-all sends each projected vector to its token position, including images that
cross CP or SP boundaries. Repeated image references and activation recomputation still
run separately. Megatron sums trainable vision and projector gradients across TP once
per step. A prepacked split known to contain only text skips this extra reduction.

This path runs automatically with native Megatron DDP, sequence parallelism when TP
exceeds one, and gradient reduction and parameter gathering overlap disabled. Look for
`Sharding packed Ling images` in the worker log. Other layouts use replicated vision
features within TP. Video inputs retain the full-row path.

A rank can receive a final microbatch with no images. If either visual module is
trainable, the worker disables parameter gathering overlap before constructing native
DDP. It preserves the original gradient bucket layout during construction, then disables
gradient reduction overlap before the first backward pass. Freezing both modules
preserves the configured overlap settings.

For distributed Adam recovery, keep the original bucket size and overlap settings. MCore
checks the unpadded element count of each bucket. If a checkpoint came from a run that
disabled overlap before building DDP, keep gradient overlap off for that checkpoint to
reproduce its single-bucket layout.

To prepare the Arrow directory separately, run the converter before training.

```bash
python -m examples.vlm.ling32_flash.prepare_messages_sft \
  --model "$MODEL_PATH" \
  --input train.jsonl --validation validation.jsonl \
  --output "$SFT_DATASET_PATH" --max-length 262144
```

- Pass a file or directory to `--input`. Directories are scanned recursively for
  `*.jsonl` files in sorted order. Keep validation files outside the training directory.
- Supply local paths relative to the JSONL file, absolute paths, `file://` paths or
  base64 image data URLs. Enable HTTP(S) only for trusted inputs with
  `--allow-remote-images`. Text-only rows and multiple context images are supported.
- Each conversation becomes one training row. All assistant turns, including
  `reasoning_content`, `tool_calls` and turn terminators, are supervised by default. Set
  `weight: 0` or `learnable: false` to keep a turn as context. If both fields are
  present they must agree. Only supervised turns determine the trajectory's thinking
  mode. The assistant generation prompt, system, developer, user, tool and image tokens
  are masked. The template determines which thinking tokens are prefilled.
- Use `--chat-template FILE` to pin a compatible Jinja template. Tool definitions retain
  their original structure. JSON strings in function arguments are decoded into objects
  before rendering.
- Content blocks accept `value` as an alias for `text` or `image` (including
  `{"type":"image","value":{"url":"images/a.png"}}`). An ordered `multi_modal_sources`
  list can supply relocated files with matching names. Use `--path-map FROM TO` for
  local path prefixes, repeatable in priority order. Set `--pixels MIN MAX` to override
  the image processor's pixel bounds. The converter expands image placeholders without
  inserting extra newlines.
- The maximum length includes expanded image tokens. Overlength conversations are
  skipped intact. Malformed records stop conversion with the file and line.
- Omit `--validation` for a train-only dataset and set `valid_dataset=null` when
  training. Set `actor.mb_spec.max_tokens_per_mb` to fit the longest row. The short
  Geometry3K recipe below defaults to 2,560 tokens.
- The converter stores FP32 image patches. Allow space for both the temporary Arrow
  cache and the final dataset during conversion.

## Supervised fine-tuning from Geometry3K trajectories

Prepare a dataset from a completed GRPO trial's `rollout` directory. The converter
selects responses with task reward at least 0.9 and joins each prompt to its original
Geometry3K image. Prompts shared by multiple source diagrams are excluded. It verifies
the complete prompt token sequence with the released image processor before saving. The
converter groups examples by image pixel hash to keep training and validation diagrams
disjoint. The manifest records the filter counts, source indices, preparation settings
and per-sample trajectory provenance.

```bash
python -m examples.vlm.ling32_flash.prepare_sft \
  --model "$MODEL_PATH" \
  --source "$GEOMETRY3K_PATH" \
  --rollout "$RL_TRIAL_LOG_DIR/rollout" \
  --output "$SFT_DATASET_PATH" \
  --max-length 2560 --max-train-samples 256 --max-valid-samples 32
```

Training reads only pretokenized Arrow data. Each split contains `input_ids`,
`loss_mask`, `mm_token_type_ids` and `multi_modal_input` (FP32 pixel values and image
grids). The converter supervises only completion tokens, including any recorded
termination token. Use the same Ling model for preparation and training.

`geometry3k_sft_cp.yaml` uses native `SFTTrainer` with Megatron PP2, TP1, CP2, attention
DP4 and expert EP8 on sixteen GPUs. It retains the RL recipe's BF16 parameters, FP32
master weights, BF16 optimizer moments, routed-expert E4M3 computation and FP32 LM head.
The example performs eight updates with batch size 16, evaluates every four updates and
saves an HF checkpoint after update eight. Supply at least 128 training examples for
this one-epoch recipe. W&B uses the `ling32-flash-geometry3k-sft` project.

```bash
python -m examples.vlm.ling32_flash.sft \
  --config examples/vlm/ling32_flash/geometry3k_sft_cp.yaml \
  train_dataset.path="$SFT_DATASET_PATH"
```

Set `RAY_ADDRESS`, `WANDB_API_KEY`, and the cluster paths as for the GRPO recipe. Run
this after the colocated GRPO workers release the two training nodes.

## Standalone inference

Use the published Ling SGLang runtime for the server and the AReaL environment for the
rollout client. The client uses `RemoteSGLangEngine.agenerate` and checks that every
generated token has a finite log probability.

On a node with four visible GPUs, run the server from the worktree with the checkpoint
mounted at `MODEL_PATH`. Use the environment from `lmsysorg/sglang:ling-3.2-flash`
(linux/amd64 manifest
`sha256:eb8cfa5c52178f0b877ea6ff22bce2aec53b9fada5e11e08c74dc5411daf711a`). The
following settings are for a short single-request smoke test.

```bash
export MODEL_PATH=/path/to/Ling-3.2-flash
CUDA_VISIBLE_DEVICES=0,1,2,3 TP_SIZE=4 PORT=30000 \
  bash examples/vlm/ling32_flash/serve.sh \
    --context-length 8192 --mem-fraction-static 0.85 --max-running-requests 4 \
    --disable-decode-cuda-graph --disable-prefill-cuda-graph \
    --moe-runner-backend triton --moe-a2a-backend none
```

For a single eight-GPU node and a 262144-token context, use standard decoding with the
Cookbook memory fraction and the BF16 GEMM setting from the launch script.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 TP_SIZE=8 PORT=30000 \
  bash examples/vlm/ling32_flash/serve.sh \
    --context-length 262144 --mem-fraction-static 0.85
```

Set `LING32_TEST_256K=1` for the additional full-window retrieval test.

From the same node, use the AReaL Python environment to send a request. Pass `--prompt`
to change the question. The server stays running after the request.

```bash
python -m examples.vlm.ling32_flash.request \
  --model-path "$MODEL_PATH" --address 127.0.0.1:30000
```

Pass `--image /path/to/input.png --prompt "What is shown in the image?"` to send an
image through the same AReaL client. To run the text and visual regression tests against
the live service, use:

```bash
LING32_TEST_MODEL="$MODEL_PATH" LING32_TEST_ADDRESS=127.0.0.1:30000 \
  python -m pytest -v tests/test_ling32_flash_inference.py
```

## BF16 routing and log-probability comparison

Convert the released FP8 checkpoint once. Each shard must fit in the host memory
available to the conversion process. The final pass verifies the output shards and
writes their index and model configuration.

```bash
python -m examples.vlm.ling32_flash.convert_fp8 "$FP8_MODEL" "$BF16_MODEL"
python -m examples.vlm.ling32_flash.convert_fp8 "$FP8_MODEL" "$BF16_MODEL" --finalize
```

Start a TP8 SGLang service with the weight precision under test and enable
`--enable-return-routed-experts`. The comparison run used `--disable-radix-cache`, an
8192-token window and one 64-token completion per prompt. Capture the trajectories on
the service node and run the BF16 actor on a separate eight-GPU node with access to the
same files.

```bash
mkdir -p "$OUT"
python -m examples.vlm.ling32_flash.measure_alignment capture \
  --address "$SERVER_URL" --model "$BF16_MODEL" --cases "$OUT/text.json"
python -m examples.vlm.ling32_flash.measure_alignment capture \
  --address "$SERVER_URL" --model "$BF16_MODEL" --cases "$OUT/geometry.json" \
  --geometry-parquet "$GEOMETRY_TRAIN_PARQUET"
python -m examples.vlm.ling32_flash.measure_alignment measure \
  --model "$BF16_MODEL" --cases "$OUT/text.json" --result "$OUT/text.alignment.json" \
  --additional-cases "$OUT/geometry.json"
```

The actor scores the exact generated token IDs. The first four decoder layers are dense.
For each of the following 68 layers the report gives the mean size of the intersection
of the two sets of eight routed experts. The logp metric is the mean absolute difference
between the natural log probabilities assigned to generated tokens.

## Earlier BF16 FSDP experiment

Use the converted BF16 checkpoint for the FSDP actor and SGLang rollout to match weight
precision. The distributed run uses three eight-GPU nodes with a data-parallel FSDP
group of 24, CPU parameter offload, BF16 compute and FP32 AdamW. Its SGLang rollout
service uses TP8 on one of those nodes. This layout runs one image trajectory per FSDP
microbatch so the model can derive image positions and start each recurrent attention
state from zero.

The actor settings for this layout are:

```yaml
backend: fsdp:d24p1t1
dtype: bfloat16
optimizer_dtype: float32
attn_impl: eager
gradient_checkpointing: true
fsdp:
  memory_efficient_load: true
  offload_params: true
  per_layer_optim_step: false
optimizer:
  type: adam
  lr: 1.0e-6
  weight_decay: 0.01
```

Collect four answers per image with `VisionRLVRWorkflow`. Keep them in a single group
when passing trajectories to the actor. Recompute log probabilities on the sampled token
IDs, place them on the same device as the rollout batch and call `compute_advantages`
followed by `ppo_update`.

For a shared-filesystem BF16 snapshot, every actor rank can call the example exporter
after the update. It writes the local FSDP rows and copies the inference-only MTP
weights from the initial BF16 checkpoint. Supply a new destination directory for each
snapshot.

```python
from examples.vlm.ling32_flash.export_fsdp import export

actor.model.reshard()
export(
    actor.model,
    source=initial_bf16_checkpoint,
    target=updated_checkpoint,
    group=actor.cpu_group,
    first_draft_layer=actor.model.config.text_config.num_hidden_layers,
)
```

## Export a Megatron distributed checkpoint to Hugging Face

Run [the CPU converter](convert_ling32_dcp_to_hf.py) on a trusted checkpoint. The
standalone script reads both native and rearranged expert layouts with PyTorch and
safetensors, without importing AReaL. PyTorch unpickles DCP metadata. Set `DCP` to the
directory containing `.metadata` and the distributed shards (typically
`payloads/default` in an AReaL checkpoint generation). Set `BASE` to the matching local
HF model directory with its safetensors index, shards, tokenizer, processor, and model
code. Choose a new directory for `OUT`.

```bash
args=(--dcp_path "$DCP" --hf_config_path "$BASE" --output_path "$OUT"
      --num_workers 4 --fp8 --mtp_from_hf)
python examples/vlm/ling32_flash/convert_ling32_dcp_to_hf.py "${args[@]}" --dry_run
python examples/vlm/ling32_flash/convert_ling32_dcp_to_hf.py "${args[@]}"
```

The dry run checks names and shapes and estimates output size. Each worker needs RAM for
the largest DCP tensor, the output shard buffer and temporary copies. Decrease
`--num_workers` for smaller hosts. The converter writes into `OUT.incomplete` and
renames it on success. Inspect `conversion_manifest.json` for the source of MTP weights.

- By default the converter retains DCP precision. `--fp8` quantizes the matrices
  identified by the template's scales using 128 × 128 E4M3 blocks.
- DCP weights take precedence. `--mtp_from_hf` fills entirely absent MTP layers from the
  matching base. It copies FP8 weights and scales in FP8 mode and dequantizes them to
  BF16 otherwise. Omit this flag to leave missing MTP disabled, or use `--skip_mtp` to
  drop MTP even when present. The DCP must include the vision tower and projector.
- Use `--code_path` to supply missing Python modules from a compatible HF model.
