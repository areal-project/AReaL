# Rollout Efficiency Rewards

[中文](rollout_efficiency_zh.md)

Select the SWE example's efficiency outcome plugin to reward low-cost successful
rollouts relative to other successes for the same prompt. The outcome stage runs before
reward bias, scaling, clipping and group centering. Loss reduction and GAE keep their
own settings.

Add these settings to the training config. Disabling rollout-time normalization lets the
plugin use raw task rewards before the actor centers them. Disabling the SWE
equal-reward filter keeps groups where rollouts earn the same task score and differ in
cost.

```yaml
should_accept_fn: null

gconfig:
  reward_normalization: false

actor:
  loss_aggregation: token_mean
  overlong_reward_penalty: false
  reward_norm:
    mean_level: group
    std_level: null
    group_size: ${gconfig.n_samples}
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
retained thinking and tool-call generation and excludes prompt tokens, tool results, and
discarded retries. `turns` counts distinct supported generation turns and requires
`turn_ids`. When a logical rollout occupies several exported rows, their costs are
summed. The actual groups in the batch determine which rollouts share a reference.

## Factor and reward calculation

For a successful rollout, compute `x = log(cost / median_success_cost)`. The optional
dead zone shrinks `abs(x)` by `relative_dead_zone`, with a floor of zero. The rational
factor is `1 / (1 + strength * (exp(x) - 1))` and the power factor is
`exp(-strength * x)`. Difficulty-aware shaping scales strength by the smoothed group
success rate raised to `difficulty_exponent`. When clipping is enabled, factors stay
within `factor_min` and `factor_max`.

Success means the raw task reward is at least `success_threshold`. Failed rollouts keep
a factor of one. With the default `binary` composition, a success receives its factor
and a failure receives zero. With `reward_weighted`, the factor multiplies the raw
reward, preserving continuous and negative rewards. A group with a single success has a
successful factor of one. A group without successes keeps all factors at one.

Binary mode requires a positive normal float32 threshold so zero scores remain failures.
Both SWE v1 workflows supply a row-aligned `reward_validation_failed` tensor so invalid
responses keep a zero outcome even in a successful episode. Other workflows can supply
the same boolean tensor when they retain response-validation failures.

For JSONL with `concat` export, the proxy validates each retained branch and uses the
validated terminal score as the logical rollout reference. Samples with unscored
branches are excluded from training.

Use group mean-only reward normalization with this stage. Disable
`overlong_reward_penalty` when selecting efficiency shaping. Efficiency metrics include
the success rate, factor, cost, reference cost and effective strength, with one
observation per retained logical rollout.

## Combining costs

Set `components` under the same stage's `kwargs` to shape rewards by both turn and token
costs.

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
Active factor strengths and component weights must be nonnegative and at most the
largest finite float32 value. Factor combination uses float64 arithmetic. Each active
factor is raised to its weight. The default `min` selects the smallest weighted factor,
and `product` multiplies them. Apply the outer clip bounds to the combined factor. When
`components` is empty, use the single `metric` setting.

The Qwen profile clips each component to `[0.5, 1.5]`, takes the square root of each
factor (`weight: 0.5`), and selects the smaller result. This gives a combined factor in
`[sqrt(0.5), sqrt(1.5)]`, about `[0.7071, 1.2247]`. The outer clip also uses
`[0.5, 1.5]`, which already contains that interval.
[Qwen efficiency profile](rl/qwen38_27b/train_efficiency.yaml)
