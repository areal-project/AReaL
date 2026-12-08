# Rollout Efficiency Rewards

Select the SWE example's efficiency outcome plugin to reward low-cost successful
rollouts relative to other successes for the same prompt. The outcome stage runs before
reward bias, scaling, clipping and group centering. Loss reduction and GAE keep their
own settings.

```yaml
actor:
  loss_aggregation: token_mean
  reward_norm:
    mean_level: group
    std_level: null
    group_size: 8
  advantage:
    outcome_reward_shaping:
      implementation: examples.swe.efficiency.efficiency_outcome
      kwargs:
        metric: response_tokens
        formula: rational
        reward_composition: reward_weighted
        success_threshold: 0.98
        strength: 0.5
```

`response_tokens` counts retained tokens on the original rollout mask. It includes
retained thinking and tool-call generation and excludes prompt tokens, tool results,
and discarded retries. `turns` counts distinct supported generation turns and requires
`turn_ids`. When a logical rollout occupies several exported rows, their costs are
summed. The actual groups in the batch determine which rollouts share a reference.

## Factor and reward calculation

For a successful rollout, compute `x = log(cost / median_success_cost)`. The optional
dead zone shrinks `abs(x)` by `relative_dead_zone`, with a floor of zero. The rational
factor is `1 / (1 + strength * (exp(x) - 1))` and the power factor is
`exp(-strength * x)`. Difficulty-aware shaping scales strength by the smoothed group
success rate raised to `difficulty_exponent`. When clipping is enabled, factors stay
within `factor_min` and `factor_max`.

Success means the raw task reward is at least `success_threshold`. Failed rollouts
keep a factor of one. With the default `binary` composition, a success receives its
factor and a failure receives zero. With `reward_weighted`, the factor multiplies the
raw reward, preserving continuous and negative rewards. A group with a single success
has a successful factor of one. A group without successes keeps all factors at one.

In binary mode, the SWE Arena v1 workflow supplies a row-aligned
`reward_validation_failed` tensor so invalid responses keep a zero outcome even in a
successful episode. Other workflows can supply the same boolean tensor when they
retain response-validation failures.

Use group mean-only reward normalization with this stage. Disable
`overlong_reward_penalty` when selecting efficiency shaping. Efficiency metrics include
the success rate, factor, cost, reference cost and effective strength, with one
observation per retained logical rollout.

## Combining costs

Specify `components` under the same stage's `kwargs`:

```yaml
formula: rational
reward_composition: reward_weighted
combine: min
components:
  turns:
    weight: 0.5
  response_tokens:
    weight: 0.5
```

Each component inherits the outer factor settings and can override its formula,
strength, difficulty, dead zone or clipping. The success threshold and reward
composition apply to the whole stage. Zero-weight and disabled components are skipped.
Each active factor is raised to its weight. The default `min` selects the smallest
weighted factor, and `product` multiplies them. Apply the outer clip bounds to the
combined factor. When `components` is empty, use the single `metric` setting.

## Translating existing recipes

Move the settings from the older `actor.efficiency` block into
`actor.advantage.outcome_reward_shaping.kwargs`, omit `enabled`, and set
`implementation: examples.swe.efficiency.efficiency_outcome`. Convert
`actor.default_loss_reduction` to `actor.loss_aggregation`. For recipes that used the
turn-only presets, move their
factor settings into `kwargs`, set `metric: turns`, and select the matching settings:

| Source preset                        | `formula`  | `reward_composition` | `actor.loss_aggregation` |
| ------------------------------------ | ---------- | -------------------- | ------------------------ |
| `rational_token_mean`                | `rational` | `binary`             | `token_mean`             |
| `rational_turn_mean`                 | `rational` | `binary`             | `turn_mean`              |
| `reward_weighted_rational_turn_mean` | `rational` | `reward_weighted`    | `turn_mean`              |
| `power_turn_mean`                    | `power`    | `binary`             | `turn_mean`              |

If the source recipe explicitly selected a loss reduction, use that selection in place
of the preset's default. Turn-based GAE is independently selected by
`actor.gae_timestep_unit: turn`.
