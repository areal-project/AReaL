# Rollout 效率奖励

在 `actor.advantage.outcome_reward_shaping` 中选择 SWE 示例的效率插件，可以在同一 prompt 组内奖励成本更低的成功 rollout。效率 shaping 在 reward bias、scaling、clipping 和组内中心化之前执行。Loss reduction 和 GAE 各自使用独立配置。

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

`response_tokens` 统计原始 rollout mask 内保留的响应 token，包含保留的 thinking 和 tool call 生成，排除 prompt、工具返回和已丢弃的重试。`turns` 统计有生成 token 的 turn，需要 `turn_ids`。一个逻辑 rollout 导出成多行时，合计各行成本。参考成本按 batch 中的实际 prompt 组计算。

## 因子和奖励

成功 rollout 先计算 `x = log(cost / median_success_cost)`。启用 dead zone 时，将 `abs(x)` 减去 `relative_dead_zone` 并限制为非负。Rational 因子为 `1 / (1 + strength * (exp(x) - 1))`，power 因子为 `exp(-strength * x)`。启用难度调节时，强度乘以平滑成功率的 `difficulty_exponent` 次方。启用 clipping 时，因子限制在 `factor_min` 到 `factor_max` 之间。

原始任务奖励达到 `success_threshold` 即为成功。失败样本的因子保持为一。默认 `binary` 模式下成功样本使用因子作为奖励，失败样本奖励为零。`reward_weighted` 将原始奖励乘以因子，保留连续和负奖励。单成功组的成功样本因子为一，无成功组的所有因子均为一。

使用 `binary` 时，SWE Arena v1 workflow 会传入与奖励行对齐的 `reward_validation_failed` 布尔 tensor，使成功 episode 中的无效响应仍保留零奖励。其他保留校验失败响应的 workflow 也可以提供该字段。

这个阶段要求只按组做均值中心化，同时关闭 `overlong_reward_penalty`。效率指标包括成功率、因子、成本、参考成本与有效强度，每个保留的逻辑 rollout 对应一次观测。

## 多指标组合

在同一个阶段的 `kwargs` 下设置 `components`：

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

组件继承外层因子参数，可覆盖公式、强度、难度、dead zone 和 clipping。成功阈值与奖励形式由整个阶段共享。未启用或权重为零的组件跳过成本统计。每个启用的因子按其权重取幂，默认 `min` 取最小值，`product` 取乘积，最后使用外层 bounds 做裁剪。`components` 为空时使用单个 `metric`。

## 迁移旧配置

将旧 `actor.efficiency` 参数移入 `actor.advantage.outcome_reward_shaping.kwargs`，省略 `enabled` 并设置 `implementation: examples.swe.efficiency.efficiency_outcome`。将 `actor.default_loss_reduction` 改写为 `actor.loss_aggregation`。旧 turn-only preset 对应 `metric: turns` 和以下配置：

| 源 preset                            | `formula`  | `reward_composition` | `actor.loss_aggregation` |
| ------------------------------------ | ---------- | -------------------- | ------------------------ |
| `rational_token_mean`                | `rational` | `binary`             | `token_mean`             |
| `rational_turn_mean`                 | `rational` | `binary`             | `turn_mean`              |
| `reward_weighted_rational_turn_mean` | `rational` | `reward_weighted`    | `turn_mean`              |
| `power_turn_mean`                    | `power`    | `binary`             | `turn_mean`              |

源配置显式选择过 loss reduction 时，迁移后沿用该选择。Turn-based GAE 仍由 `actor.gae_timestep_unit: turn` 独立启用。
