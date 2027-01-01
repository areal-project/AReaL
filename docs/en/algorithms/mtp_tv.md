# Two-Step Chained Top-K TV Distillation for MTP

## Motivation

During RL post-training (e.g., GRPO/PPO), rollout generation often dominates wall-clock
time, and Multi-Token Prediction (MTP) speculative decoding is widely used to accelerate
it. In practice, three factors limit acceptance rates when training or serving an MTP
draft head alongside RL:

1. **Verification mismatch and entropy sensitivity.** Under target-only verification
   (draft proposes $\hat{y} = \arg\max_y q(y)$, target accepts with probability
   $p(\hat{y})$), acceptance is capped by $\max_y p(y)$, which drops as the policy
   distribution flattens during RL exploration. Switching to probabilistic **rejection
   sampling** (draft proposes $\hat{y} \sim q(\cdot)$, target accepts with probability
   $\min(1, p(\hat{y})/q(\hat{y}))$) turns the expected single-step acceptance rate
   into the distributional overlap:

   $$
   A_{\mathrm{RS}} = \sum_{v \in \mathcal{V}} \min\big(p(v), q(v)\big) = 1 - d_{\mathrm{TV}}(p, q).
   $$

2. **Training objective mismatch.** Standard hard cross-entropy (or forward KL) yields
   the logit gradient $q_j - p_j$, which weights absolute errors equally across head and
   tail tokens. Under limited draft-head capacity (typically one MTP layer), uniform
   additive errors accumulate over the effective support
   $\lvert \mathcal{S}_{\mathrm{eff}}(p) \rvert \asymp e^{H(p)}$, degrading
   $d_{\mathrm{TV}}(p, q)$ as policy entropy rises. Minimizing Total Variation (TV)
   distance directly aligns the training objective with $A_{\mathrm{RS}}$.

3. **Single-step training vs. multi-step autoregressive decoding.** During inference,
   the same MTP layer drafts $k$ tokens autoregressively, feeding its own previous
   hidden state $h^{(1)}$ into step 2. Standard single-step training only feeds clean
   backbone hidden states $h^{(0)}$, leaving depth-2+ transitions untrained while
   chained acceptance rates decay multiplicatively:

   $$
   \mathbb{E}[L] = 1 + \sum_{j=1}^{k} \prod_{i=1}^{j} \alpha_i, \qquad \alpha_i = 1 - d_{\mathrm{TV}}(p_i, q_i).
   $$

This implementation adds **top-$K$ approximate TV distillation with exact
full-vocabulary (streaming-LSE) normalization**, **two-step chained BPTT**, **grouped
policy/MTP gradient clipping**, **decoupled absolute `mtp_lr`**, and a **three-stage
chunked LM-Head backward** compatible with MTP and VLM inputs.

## Algorithm and Mathematical Formulation

### Top-$K$ Approximate TV Distillation with Full-Vocabulary Normalization

Let $p$ be the detached target (policy) distribution and
$q = \mathrm{softmax}(\tilde{z})$ be the MTP draft distribution at temperature $T$,
where $\tilde{z} = z / T$. Instead of materializing full $[S, V]$ logits and
probabilities, we track the teacher's global top-$K$ candidate set
$\mathcal{K} = \operatorname{TopK}(p, K)$ (default $K = 64$) while computing **exact
full-vocabulary normalization denominators** via streaming FP32 log-sum-exp (LSE):

$$
p_k = \frac{e^{\tilde{z}^{(t)}_k}}{\sum_{v \in \mathcal{V}} e^{\tilde{z}^{(t)}_v}}, \qquad
q_k = \frac{e^{\tilde{z}^{(s)}_k}}{\sum_{v \in \mathcal{V}} e^{\tilde{z}^{(s)}_v}}, \qquad
\mathcal{L}_{\mathrm{TV}}^{(K)}(p, q) = 1 - \sum_{k \in \mathcal{K}} \min(p_k, q_k).
$$

Because $0 \le \sum_{v \notin \mathcal{K}} \min(p_v, q_v) \le \min(P_{\mathrm{tail}}, Q_{\mathrm{tail}})$
with $P_{\mathrm{tail}} = 1 - \sum_{k \in \mathcal{K}} p_k$ and
$Q_{\mathrm{tail}} = 1 - \sum_{k \in \mathcal{K}} q_k$, the top-$K$ objective tightly
bounds the full-vocabulary TV distance:

$$
d_{\mathrm{TV}}(p, q) \;\le\; \mathcal{L}_{\mathrm{TV}}^{(K)}(p, q) \;\le\; d_{\mathrm{TV}}(p, q) + \min(P_{\mathrm{tail}}, Q_{\mathrm{tail}}).
$$

Using the **full-vocabulary LSE denominator** (rather than renormalizing inside
top-$K$) prevents the draft head from hiding leaked probability mass in the tail and
retains suppression gradients over all $v \notin \mathcal{K}$.

### Analytical Logit Gradient and Straight-Through Surrogate

Differentiating $\mathcal{L}_{\mathrm{TV}}^{(K)}$ with respect to the scaled draft
logits $\tilde{z}_j$ via the softmax Jacobian
$\partial q_v / \partial \tilde{z}_j = q_v(\delta_{vj} - q_j)$ gives the exact
closed-form gradient:

$$
\frac{\partial \mathcal{L}_{\mathrm{TV}}^{(K)}}{\partial \tilde{z}_j} = q_j\big(S_K - I_j\big), \qquad
I_j = \begin{cases}
\mathbf{1}[q_j \le p_j], & j \in \mathcal{K}, \\
0, & j \notin \mathcal{K},
\end{cases} \qquad
S_K = \sum_{k \in \mathcal{K}} q_k I_k \in [0, 1].
$$

Key properties:

- **Bounded and probability-weighted:**
  $\lvert \partial \mathcal{L}_{\mathrm{TV}}^{(K)} / \partial \tilde{z}_j \rvert \le q_j \le 1$,
  prioritizing high-probability tokens while naturally ignoring negligible tail entries.
- **Exact zero row-sum:** $\sum_{j \in \mathcal{V}} q_j (S_K - I_j) = S_K - S_K = 0$.
- **Full-vocabulary tail suppression:** for every $j \notin \mathcal{K}$, $I_j = 0$,
  yielding a positive gradient $+q_j S_K$ that pushes leaked probability mass back into
  $\mathcal{K}$.

The analytical hidden-state gradient $dh = (\partial \mathcal{L}_{\mathrm{TV}}^{(K)} / \partial h)$
is computed inside `torch.no_grad()` and re-attached to the autograd graph using a
straight-through surrogate, normalized by the **microbatch-global** valid token count
$N_{1,\mathrm{global}} = \max(\sum_t m_{1,t}, 1)$ across all row chunks:

$$
\mathcal{L}_{\mathrm{MTP}} = \lambda_{\mathrm{MTP}} \cdot \Big(\mathcal{L}_{\mathrm{real}} + (\mathcal{L}_{\mathrm{comb}} - \mathrm{detach}(\mathcal{L}_{\mathrm{comb}}))\Big),
$$

where both the forward value $\mathcal{L}_{\mathrm{real}}$ and the chunk-summed
backward surrogate $\mathcal{L}_{\mathrm{comb}}$ share the same global denominator
$N_{1,\mathrm{global}}$, avoiding tail-chunk overweighting or multi-chunk scale
inflation.

### Two-Step Chained BPTT and MAL Weights

When `mtp_tv_two_step_chain=True`, the shared single-layer MTP block $f_\theta$ is
replayed for two steps on the same computation graph:

- **Pass 1:** $h^{(1)}_t = f_\theta\big(\mathrm{detach}(h^{(0)}_t),\, \mathrm{emb}(y_{t+1})\big)$,
  distilled against teacher $p(h^{(0)}_{t+1})$ under valid mask $m_{1,t}$.
- **Pass 2:** $h^{(2)}_t = f_\theta\big(h^{(1)}_t,\, \mathrm{emb}(y_{t+2})\big)$,
  where **$h^{(1)}_t$ is not detached** so depth-2 gradients flow back into Pass 1
  (single-graph BPTT), distilled against teacher $p(h^{(0)}_{t+2})$ under valid mask
  $m_{2,t}$.

Both $m_1$ and $m_2$ are built in compressed `loss_mask > 0` coordinates and enforce
packed-segment boundaries and hole-free contiguity so targets never cross sample
boundaries or skip masked tokens.

Writing the two-step normalized expected acceptance length as
$\frac{1}{2}(a_1 + m_2 a_1 a_2)$ with $a_i = 1 - \mathcal{L}_{\mathrm{TV}, i}^{(K)}$
and applying the product rule (treating $a_1, a_2$ as detached coefficients) yields the
dynamic per-token weights:

$$
w_1 = \frac{1}{2}(1 + a_2 m_2), \qquad w_2 = \frac{1}{2} a_1 m_2.
$$

Early in training or on hard positions where $a_1$ is low, $w_2$ scales down
automatically to prioritize step 1; once step 1 stabilizes, step 2 gradients ramp up
and backpropagate through $h^{(1)}$ to align autoregressive hidden states.

## Implementation Details

- **Gradient isolation** (`areal/engine/megatron_utils/mtp.py`, `mtp_tv.py`):
  MTP gradients are isolated from the policy backbone (`hidden_states.detach()` at Pass 1
  only), shared token embeddings (`_IsolatedEmbedding`), and LM-Head weights
  (`output_layer.weight.detach()`). Pass 2 preserves the gradient link through $h^{(1)}$.
- **Two-pass column-tiled streaming LSE** (`areal/engine/megatron_utils/mtp_tv.py`):
  Valid `loss_mask > 0` rows are processed in row chunks (`mtp_tv_proj_chunk_size`,
  default `512`) and internal vocabulary column tiles (`16384`), never materializing
  full $[S, V]$ logits or probability tensors.
  - *Pass 1 (`no_grad`):* computes exact full-vocab FP32 LSE and gathers global top-$K$
    candidates across TP ranks (when $\mathrm{TP} > 1$) to evaluate $\mathcal{L}_{\mathrm{TV}}^{(K)}$,
    $I_k$, and $S_K$.
  - *Pass 2 (`no_grad`):* recomputes tile probabilities $q_{\mathrm{blk}}$, applies
    $g_{\mathrm{blk}} = q_{\mathrm{blk}} S_K - \mathrm{scatter}(q_k I_k)$, scales by
    $m / (N_{1,\mathrm{global}} T)$, and accumulates directly into `dh` with
    `all_reduce(SUM)` across TP shards. When TP sequence parallelism is enabled,
    hidden states are gathered before streaming and student gathers use
    `tensor_parallel_output_grad=False` to prevent TP-world-size double-counting.
  - Diagnostics (`mtp_pos1_loss`, `mtp_pos2_loss`, `mtp_real_loss`, and optional
    `trunc_bound` / `max_abs_grad_row_sum` when `mtp_tv_diagnostics=True`) are aggregated
    across chunks and microbatches via token-weighted means and max reductions.
- **Three-stage chunked LM-Head backward** (`areal/engine/megatron_engine.py`,
  `packed_context_parallel.py`):
  AReaL's existing `lm_head_loss_chunk_size` sets `post_process=False`, which skips
  Megatron-Core's MTP block. Setting `chunked_lm_head_size > 0` (e.g., `1024`) instead
  bypasses only the main `output_layer.forward` (keeping `post_process=True`, MTP, and
  VLM paths intact), runs chunked policy LM-Head forward/backward on a detached hidden
  copy with `full_denom` normalization, and performs a single dual-root
  `torch.autograd.backward([hidden_unpad, mtp_root], [hidden_grad, mtp_grads])`.
- **Grouped gradient clipping and decoupled `mtp_lr`**
  (`areal/engine/megatron_utils/mtp_grad_clip.py`):
  - `mtp_grad_clip_mode: grouped` intercepts `optimizer.step()` (where Megatron-Core
    inlines gradient norm computation and clipping) and clips policy and MTP parameter
    groups independently so large MTP norms do not suppress policy updates.
  - Before computing each group's FP32 norm, it reuses
    `sub_opt.get_main_grads_for_grad_norm()` when live references are available, or
    filters replicated parameters via Megatron-Core's `param_is_not_shared`,
    `param_is_not_tensor_parallel_duplicate`, and expert TP rank-0 checks (keeping all
    parameters in the clip step), matching Megatron's standard clipping behavior.
  - `mtp_lr` isolates MTP weights into dedicated Megatron optimizer `param_groups`
    (via `scale_lr_cond` or `config_overrides`) and enforces the absolute learning rate
    across scheduler and optimizer steps, staying compatible with `swap_optimizer`.

## Configuration and Example Usage

Public configuration fields under `actor.megatron`:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `enable_mtp_training` | `false` | Enable isolated auxiliary MTP training (`megatron-bridge` only). |
| `chunked_lm_head_size` | `0` | Row chunk size (e.g., `1024`) for three-stage chunked policy LM-Head backward alongside MTP/VLM. Mutually exclusive with `lm_head_loss_chunk_size`. |
| `mtp_loss_scaling_factor` | `0.1` | Weight $\lambda_{\mathrm{MTP}}$ of the auxiliary MTP loss. |
| `mtp_loss_type` | `"hard_ce"` | MTP objective: `"hard_ce"` or `"tv"` (top-$K$ approximate TV with full-vocab LSE normalization). |
| `mtp_tv_two_step_chain` | `false` | Enable two-step chained BPTT replay with MAL dynamic weights $w_1, w_2$. |
| `mtp_tv_topk` | `64` | Number of global teacher top-$K$ tokens tracked per position. |
| `mtp_tv_proj_chunk_size` | `512` | Row chunk size for streaming teacher/student LM-Head projections. |
| `mtp_tv_diagnostics` | `false` | Emit extra TV diagnostics (`trunc_bound`, `max_abs_grad_row_sum`). |
| `mtp_grad_clip_mode` | `"global"` | `"global"` (shared norm) or `"grouped"` (independent policy/MTP norm clipping). |
| `mtp_lr` | `null` | Optional absolute learning rate for MTP `param_groups` (decoupled from `actor.optimizer.lr`). |

Example recipe (`examples/vlm_npu/qwen3_5_2b_geometry3k_grpo_mtp_tv.yaml`, defaulting to
`mtp_lr: 1.0e-5`, `actor.optimizer.lr: 5.0e-7`, `gradient_clipping: 1.0`,
`lm_head_loss_chunk_size: 0`, `chunked_lm_head_size: 1024`, vLLM `method: mtp`,
`num_speculative_tokens: 4`, `draft_sample_method: probabilistic`):

```bash
python3 examples/vlm/geometry3k_grpo.py \
    --config examples/vlm_npu/qwen3_5_2b_geometry3k_grpo_mtp_tv.yaml
```

*(Override `actor.megatron.mtp_lr` directly on the CLI to sweep MTP learning rates.)*

## Empirical Results

Evaluated on **Qwen3.5-2B Geometry3K GRPO** (4× Ascend NPU: 2 vLLM rollout + 2
Megatron actor `d1p1t2`, speculative decoding $k = 4$, `draft_sample_method: probabilistic`,
$T = 1.0$, `ppo_n_minibatches: 1`, `mtp_loss_scaling_factor: 0.1`,
`mtp_grad_clip_mode: grouped`). Here `acc4` is the mean per-position acceptance rate
over 4 draft positions, `MAL = 1 + 4 * acc4` is the mean accepted length including the
bonus token, and $\alpha_2 = p_2 / p_1$ is the conditional step-2 acceptance rate.

| Setting | Step Window | `policyH` | `MAL` | `acc4` | `TV` | `p1` | `p2` | $\alpha_2 = p_2/p_1$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen MTP (baseline) | 51–100 | 0.466–0.480 | 3.048–3.095 | 51.2–52.4% | — | 0.806–0.813 | 0.579–0.593 | 0.719–0.729 |
| Two-step TV (`mtp_lr=5e-6`) | 191–197 | 0.455 | 3.200 | 55.00% | 0.1331 | 0.8243 | 0.6224 | 0.755 |
| Two-step TV (`mtp_lr=1e-5`) | 141–150 | 0.456 | 3.234 | 55.86% | 0.1339 | 0.8279 | 0.6336 | 0.765 |
| Two-step TV (`mtp_lr=3e-5`) | 161–170 | 0.456 | 3.286 | 57.15% | 0.1260 | 0.8431 | 0.6529 | 0.774 |
| Two-step TV (`mtp_lr=1e-5`) | 81–90 | 0.411 | 3.292 | 57.29% | 0.1215 | 0.8395 | 0.6463 | 0.770 |
| Two-step TV (`mtp_lr=3e-5`) | 191–200 | 0.410 | **3.395** | **59.86%** | **0.1153** | **0.8545** | **0.6770** | **0.792** |

Key observations:

- **Strict monotonic scaling with `mtp_lr` at matched entropy:** across matched
  `policyH` buckets (`0.456`, `0.435`, and `0.410`), two-step TV consistently satisfies
  `3e-5 > 1e-5 > 5e-6`. With `ppo_n_minibatches=1`, 200 RL iterations execute only 200
  Adam steps, so `5e-6` accumulates too little total parameter displacement.
- **Smooth default vs. peak throughput:** `mtp_lr=3e-5` exhibits a brief initial dip
  (steps 1–10 `MAL = 2.926`) before Adam second moments stabilize around step 30–40,
  then climbs to `MAL = 3.395` (`acc4 = 59.86%`) by step 200. `mtp_lr=1.0e-5` avoids
  the early dip (steps 1–10 `MAL = 3.065`) while still delivering strong gains over
  frozen MTP, and is set as the default in the example recipe.

## References

- Qwen Team, *Breaking Entropy Bounds: Accelerating RL Training via MTP with Rejection Sampling*, [arXiv:2606.12370](https://arxiv.org/abs/2606.12370).
- Y. Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.
