# Composable actor losses

`actor.losses` defines named token objectives with independent support, reduction, and
coefficients. An empty mapping preserves the existing PPO/PRM/MOPD objective. A nonempty
mapping replaces that implicit objective: include a policy term when policy optimization
is desired.

```yaml
actor:
  loss_aggregation: token_mean
  losses:
    policy:
      implementation: policy
      reduction: prompt_mean
    exploration:
      implementation: entropy
      coefficient: 0.01
  megatron:
    entropy_requires_grad: true
```

The built-ins are `policy` (PPO, SAPO, CISPO, or FIPO using the actor defaults),
`entropy` (negative entropy), `mopd` (multi-teacher distillation), and `reference_kl`
(reference policy penalty). Entropy must be differentiable. For Megatron enable
`entropy_requires_grad` and use a compatible LM-head configuration. Loss plugins are
resolved once on each actor worker.

(reference-kl)=

## Reference KL

To regularize a named policy, configure `ref`, set `kl_ctl: 0.0`, and leave
`use_kl_loss` off. An active `reference_kl` term requests reference scoring.

```yaml
actor:
  kl_ctl: 0.0
  losses:
    policy:
      implementation: policy
    reference_kl:
      implementation: reference_kl
      coefficient: 0.001
```

The term uses its own `coefficient` and inherits `kl_loss_type`, `kl_loss_clip`, and
`rejection_sampling` from the actor. Override inherited values in the term's `kwargs`.
The k3 estimator clamps the log-ratio and supports an optional output cap. The k2
estimator uses the full log-ratio.

With `use_decoupled_loss: false`, RL and joint MOPD ignore an inherited `action: mask`,
even with `recompute_logprob: true`. Pure MOPD can still filter tokens with
`recompute_logprob: true`. SAPO and score centering skip inherited masks. Explicitly
requesting an unavailable mask in `kwargs` raises an error. `action: clamp` and
`rejection_sampling: null` both keep all eligible KL tokens.

Under `ppo_actor/update/`, the example logs the following metrics.

- `reference_kl/loss/avg` is the weighted contribution to the actor loss.
- `reference_kl/explicit_kl_loss/avg` averages KL over retained tokens.
- `reference_kl/explicit_kl_clip_ratio/avg` is the fraction of retained tokens whose k3
  penalty exceeds `kl_loss_clip`. It excludes the internal log-ratio clamp.

The prefix follows the term name. Disabled or zero-coefficient terms emit no metrics.

## Configuration and precedence

Each term accepts `implementation`, `enabled`, `coefficient`, `reduction`, `mask_key`,
and `kwargs`. Coefficients must be finite and nonnegative. Disabled or zero-coefficient
terms are not imported or evaluated; at least one term must be active. `kwargs` must be
JSON-serializable and cannot override runtime arguments.

An omitted `reduction` inherits `actor.loss_aggregation`. Explicit built-in kwargs
override actor defaults, except settings that control actor preprocessing
(`prox_logp_method` and `use_decoupled_loss`), which must agree with the actor.

For a FIPO policy, set `use_fipo_loss: true` on the actor or in the term's `kwargs`. The
term inherits `actor.fipo` field by field. For example, `fipo: {clip_range: null}`
disables influence clipping and keeps the actor's half-life. Omit `fipo` to inherit all
fields. The settings must be a mapping if supplied.

`mask_key` defaults to `loss_mask`. It selects a binary token-shaped batch tensor,
intersected with `loss_mask` before optimizer splitting. The resulting support fixes
normalization; subsequent rejection filtering changes only the numerator. Zero reward
does not imply absent support. Custom masks must already use prediction (next-token
label) positions, matching the post-advantage `loss_mask`; they are not shifted
automatically. Use batch fields separate from model inputs for custom masks and
advantages. Raw rollout `turn_ids` are shifted separately.

## Reductions

| Reduction     | Objective                                                                               |
| ------------- | --------------------------------------------------------------------------------------- |
| `token_mean`  | Mean over supported tokens.                                                             |
| `seq_mean`    | Mean of supported-token means over active responses.                                    |
| `constant`    | Token sum divided by active responses times `actor.loss_aggregation_divisor`.           |
| `turn_mean`   | Mean of supported-token means over active turns.                                        |
| `prompt_mean` | Equal active-prompt weighting, with equal supported-token weighting within each prompt. |

Each loss uses its own support and denominator. A globally empty named term contributes
a differentiable zero. `turn_mean` requires raw token-aligned `turn_ids`; the actor
shifts them to prediction positions. Turn weights and turn starts are prepared before
packing or microbatch splitting. IDs may repeat across responses but must be nonnegative
and nondecreasing on supported tokens within a response, and smaller than its padded
sequence length.

`prompt_mean` preserves the existing response-level optimizer schedule. A prompt may
span optimizer steps. For `K` realized steps and `G` globally active prompt groups for a
term, each step uses the full-update coefficients scaled by `K/G`. At fixed parameters,
averaging step contributions recovers the full-update objective. This does not imply
that sequential parameter updates equal one large optimizer update. Fully masked groups
do not contribute to `G`.

The engine receives one summed numerator and one normalizer per name. The coefficient
multiplies the numerator exactly once. All ranks and microbatches retain the same name
schema, including empty terms and transport-only ranks.

## Custom token losses

Use an importable dotted callable with explicit keyword-only runtime arguments:

```python
import torch


def custom_loss(*, outputs, batch, mask, scale=1.0):
    return torch.where(mask, -scale * outputs["entropy"], 0.0)
```

`outputs` includes differentiable `logprobs`, `entropy`, and available vocabulary
statistics. `batch` includes prepared advantages and the current policy version. Both
mappings are read-only; do not mutate their tensors. Return a differentiable
floating-point tensor with the same shape and device as `mask`. Values on support must
be finite. Do not reduce the result or renormalize after numerator filtering. The
callback may receive padded or packed tensors and must handle both layouts.

## Compatibility and limits

- The unnamed objective and its diagnostics retain their existing behavior.
- Named terms report their own weighted loss means. Named policy terms also report
  clipping, importance-weight, KL, and rejection statistics; the complete legacy
  proximal-approximation diagnostic set is not reproduced for each named term.
- Named MOPD uses immutable `mopd_behavior_logprobs`, not recomputed PPO logprobs. Its
  coefficient determines its objective weight. A term inherits the cap from
  `mopd.loss.importance_ratio_cap` and can override it with its `importance_ratio_cap`
  kwarg. `mopd.loss` still controls whether teacher targets and RL advantages are
  prepared; it does not add a second implicit loss or override named coefficients.
  Enable teacher targets when using a named MOPD term. A policy term cannot be combined
  with pure-distillation preprocessing.
- With `actor.use_score_centering: true`, built-in `policy` terms use the same
  score-centered REINFORCE objective as the unnamed policy. Each term still applies its
  own support, reduction, and coefficient. Use the actor's `rejection_sampling` settings
  so the sampled score and the shared correction use the same weights. The existing
  score-centering restrictions on backends and distillation still apply. Entropy is
  diagnostic only in score centering, so active entropy terms are unsupported.
- Legacy single-teacher `teacher_logp` and forward-dependent M2PO selection are
  unsupported with explicit named losses; their unnamed paths remain available.
- Tree-packed training supports only `token_mean` terms. FIPO also requires sequence
  boundaries, which tree-packed batches lack.
- Separate process-reward loss routing, efficiency presets, and turn-reward ingestion
  are outside this interface. Existing PRM advantage shaping remains available through
  the advantage pipeline.
