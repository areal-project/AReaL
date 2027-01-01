# MTP 两步链式 Top-K 近似 TV 蒸馏

## 动机

在 RL 后训练（如 GRPO/PPO）中，Rollout 生成往往占据大部分耗时，通常依赖 MTP
投机解码加速。然而在 RL 阶段训练并使用 MTP 草稿头时存在三个核心问题：

1. **验证方式失配与熵敏感性。** 在 Target-Only 验证（草稿贪心取
   $\hat{y} = \arg\max_y q(y)$，目标以概率 $p(\hat{y})$ 接受）下，接受率被
   $\max_y p(y)$ 直接封顶，随 RL 探索导致策略分布变平而下降。切换为概率采样
   **Rejection Sampling**（草稿按 $\hat{y} \sim q(\cdot)$ 采样，目标以
   $\min(1, p(\hat{y})/q(\hat{y}))$ 接受）后，单步期望接受率等于两个分布的重叠面积：

   $$
   A_{\mathrm{RS}} = \sum_{v \in \mathcal{V}} \min\big(p(v), q(v)\big) = 1 - d_{\mathrm{TV}}(p, q).
   $$

2. **训练目标与接受率失配。** 常规 Hard-CE / Forward KL 的 logit 梯度为 $q_j - p_j$，
   对大小概率词一视同仁。在单层 MTP 容量受限时，均匀绝对误差会在有效候选词集合
   $\lvert \mathcal{S}_{\mathrm{eff}}(p) \rvert \asymp e^{H(p)}$ 上累加，导致熵升高时
   $d_{\mathrm{TV}}(p, q)$ 上升。直接最小化 TV 距离才能精确对齐 $A_{\mathrm{RS}}$。

3. **单步训练与多步自回归推理不一致。** 推理时同一层 MTP 需要连续猜 $k$ 步，从第 2 步起
   输入是自己上一步输出的隐状态 $h^{(1)}$；而传统单步训练只输入主模型干净的 $h^{(0)}$，
   既未训练 depth-2+ 转移，又受链式连乘衰减影响：

   $$
   \mathbb{E}[L] = 1 + \sum_{j=1}^{k} \prod_{i=1}^{j} \alpha_i, \qquad \alpha_i = 1 - d_{\mathrm{TV}}(p_i, q_i).
   $$

本实现引入了**带精确全词表流式 LSE 归一化的 Top-$K$ 近似 TV 蒸馏**、**两步链式
BPTT**、**Policy/MTP 分组梯度裁剪**、**独立绝对 `mtp_lr`** 以及**兼容 MTP/VLM 的三阶段
分块 LM-Head 反向**。

## 算法与数学公式

### 带精确全词表归一化的 Top-$K$ 近似 TV 蒸馏

设 $p$ 为主模型（detach）目标分布，$q = \mathrm{softmax}(\tilde{z})$ 为温度 $T$ 下的
MTP 草稿分布（$\tilde{z} = z / T$）。为避免生成完整 $[S, V]$ logits 与概率矩阵，仅追踪
Teacher 的全局 Top-$K$ 候选集 $\mathcal{K} = \operatorname{TopK}(p, K)$（默认 $K = 64$），
同时通过流式 FP32 log-sum-exp（LSE）计算**精确全词表归一化分母**：

$$
p_k = \frac{e^{\tilde{z}^{(t)}_k}}{\sum_{v \in \mathcal{V}} e^{\tilde{z}^{(t)}_v}}, \qquad
q_k = \frac{e^{\tilde{z}^{(s)}_k}}{\sum_{v \in \mathcal{V}} e^{\tilde{z}^{(s)}_v}}, \qquad
\mathcal{L}_{\mathrm{TV}}^{(K)}(p, q) = 1 - \sum_{k \in \mathcal{K}} \min(p_k, q_k).
$$

记尾部质量 $P_{\mathrm{tail}} = 1 - \sum_{k \in \mathcal{K}} p_k$、
$Q_{\mathrm{tail}} = 1 - \sum_{k \in \mathcal{K}} q_k$，截断目标与真实全词表 TV 距离满足：

$$
d_{\mathrm{TV}}(p, q) \;\le\; \mathcal{L}_{\mathrm{TV}}^{(K)}(p, q) \;\le\; d_{\mathrm{TV}}(p, q) + \min(P_{\mathrm{tail}}, Q_{\mathrm{tail}}).
$$

采用**全词表 LSE 分母**（而非在 Top-$K$ 内局部重归一化）可以防止小模型把质量漏向尾部，
并对所有 $v \notin \mathcal{K}$ 保持压制梯度。

### 解析梯度与全局归一化直通代理

对缩放后的草稿 logits $\tilde{z}_j$ 求导，代入 Softmax 雅可比
$\partial q_v / \partial \tilde{z}_j = q_v(\delta_{vj} - q_j)$，得到闭式解析梯度：

$$
\frac{\partial \mathcal{L}_{\mathrm{TV}}^{(K)}}{\partial \tilde{z}_j} = q_j\big(S_K - I_j\big), \qquad
I_j = \begin{cases}
\mathbf{1}[q_j \le p_j], & j \in \mathcal{K}, \\
0, & j \notin \mathcal{K},
\end{cases} \qquad
S_K = \sum_{k \in \mathcal{K}} q_k I_k \in [0, 1].
$$

主要性质：

- **有界且按 $q_j$ 加权**：$\lvert \partial \mathcal{L}_{\mathrm{TV}}^{(K)} / \partial \tilde{z}_j \rvert \le q_j \le 1$，优先对齐高概率词，自动忽略长尾。
- **精确零行和**：$\sum_{j \in \mathcal{V}} q_j (S_K - I_j) = S_K - S_K = 0$。
- **全词表尾部压制**：对 $j \notin \mathcal{K}$ 有 $I_j = 0$，产生 $+q_j S_K > 0$ 的梯度把泄露质量推回 $\mathcal{K}$。

隐状态梯度 $dh = \partial \mathcal{L}_{\mathrm{TV}}^{(K)} / \partial h$ 在 `torch.no_grad()`
内流式算出后，通过直通代理接回计算图，且前向 `real_scalar` 与反向 `comb` **统一除以
跨所有分块的全局有效 token 数** $N_{1,\mathrm{global}} = \max(\sum_t m_{1,t}, 1)$：

$$
\mathcal{L}_{\mathrm{MTP}} = \lambda_{\mathrm{MTP}} \cdot \Big(\mathcal{L}_{\mathrm{real}} + (\mathcal{L}_{\mathrm{comb}} - \mathrm{detach}(\mathcal{L}_{\mathrm{comb}}))\Big),
$$

避免尾块梯度异常放大和多块累加缩放偏差。

### 两步链式 BPTT 与 MAL 动态权重

开启 `mtp_tv_two_step_chain=True` 时，同一层 MTP 参数 $f_\theta$ 在单张计算图内连续重放两步：

- **Pass 1**：$h^{(1)}_t = f_\theta\big(\mathrm{detach}(h^{(0)}_t),\, \mathrm{emb}(y_{t+1})\big)$，对标 teacher $p(h^{(0)}_{t+1})$，有效掩码 $m_{1,t}$。
- **Pass 2**：$h^{(2)}_t = f_\theta\big(h^{(1)}_t,\, \mathrm{emb}(y_{t+2})\big)$，**$h^{(1)}_t$ 不做 detach**，让第 2 步梯度穿过 $h^{(1)}_t$ 回传第 1 步（单图 BPTT），对标 teacher $p(h^{(0)}_{t+2})$，有效掩码 $m_{2,t}$。

掩码 $m_1, m_2$ 在压缩后的 `loss_mask > 0` 坐标下构造，严格检查样本段边界与无空洞连续性，
防止跨样本或跳过 masked token 误对齐。

将两步归一化平均接受长度写作 $\frac{1}{2}(a_1 + m_2 a_1 a_2)$（其中
$a_i = 1 - \mathcal{L}_{\mathrm{TV}, i}^{(K)}$ 取 detach），求导即得动态位置权重：

$$
w_1 = \frac{1}{2}(1 + a_2 m_2), \qquad w_2 = \frac{1}{2} a_1 m_2.
$$

训练早期或难位置 $a_1$ 较小时，$w_2$ 自动变小以优先训稳第 1 步；第 1 步稳住后，第 2 步梯度
自动拉起并经 BPTT 反向约束 $h^{(1)}$ 的接力表征。

## 实现细节

- **梯度隔离**（`areal/engine/megatron_utils/mtp.py`、`mtp_tv.py`）：
  仅在 Pass 1 对主干输入 `hidden_states.detach()`，并通过 `_IsolatedEmbedding` 与
  `output_layer.weight.detach()` 隔绝 Embedding 和 LM-Head 梯度；Pass 2 保留 $h^{(1)}$ 计算图。
- **两趟列分块流式 LSE**（`areal/engine/megatron_utils/mtp_tv.py`）：
  对 `loss_mask > 0` 有效行按 `mtp_tv_proj_chunk_size`（默认 `512`）切行，词表按内部列块
  （`16384`）流式扫描，全程不物化完整 $[S, V]$ logits。
  - *Pass 1（`no_grad`）*：计算精确全词表 FP32 LSE，TP > 1 时跨卡聚合并选出全局 Top-$K$，算出 $\mathcal{L}_{\mathrm{TV}}^{(K)}$、$I_k$ 和 $S_K$。
  - *Pass 2（`no_grad`）*：重算分块 $q_{\mathrm{blk}}$ 与 $g_{\mathrm{blk}}$，乘以 $m / (N_{1,\mathrm{global}} T)$ 后直接累加到 `dh`，TP > 1 时做 `all_reduce(SUM)`；SP 开启时前向 gather 回全长，Student 侧使用 `tensor_parallel_output_grad=False` 避免梯度放大 `tp_world` 倍。
  - 诊断指标（`mtp_pos1_loss`、`mtp_pos2_loss`、`mtp_real_loss` 及可选的 `trunc_bound`、`max_abs_grad_row_sum`）跨 chunk 和 microbatch 按 token 加权聚合。
- **三阶段分块 LM-Head 反向**（`areal/engine/megatron_engine.py`、`packed_context_parallel.py`）：
  AReaL 原有 `lm_head_loss_chunk_size` 通过 `post_process=False` 跳过输出层，会连带跳过
  MTP 块。新增 `chunked_lm_head_size > 0`（如 `1024`）仅临时旁路主模型 `output_layer.forward`
  （保留 `post_process=True`、MTP 与 VLM），在 detach 副本上分块计算 GRPO 梯度（全局分母
  `full_denom`），最后通过单次双根 `torch.autograd.backward([hidden_unpad, mtp_root], [hidden_grad, mtp_grads])` 完成反传。
- **分组梯度裁剪与独立 `mtp_lr`**（`areal/engine/megatron_utils/mtp_grad_clip.py`）：
  - `mtp_grad_clip_mode: grouped` hook `optimizer.step()`，对 Policy 和 MTP 两组分别独立做 FP32 裁剪；
  - 算范数前优先复用 `sub_opt.get_main_grads_for_grad_norm()`，否则按 Megatron 的
    `param_is_not_shared`、`param_is_not_tensor_parallel_duplicate` 及专家 TP rank-0
    规则过滤重复参数（裁剪步骤仍覆盖全量参数），与 Megatron 原生裁剪行为一致；
  - `mtp_lr` 通过 `scale_lr_cond` 或 `config_overrides` 将 MTP 参数放进独立 `param_groups`
    并锁定绝对学习率，原生兼容 `swap_optimizer`。

## 配置与使用示例

`actor.megatron` 下的公开配置项：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `enable_mtp_training` | `false` | 开启隔离式 MTP 辅助训练（仅 `megatron-bridge`）。 |
| `chunked_lm_head_size` | `0` | 兼容 MTP/VLM 的三阶段分块 LM-Head 行块大小（如 `1024`），与 `lm_head_loss_chunk_size` 互斥。 |
| `mtp_loss_scaling_factor` | `0.1` | 辅助 MTP 损失权重 $\lambda_{\mathrm{MTP}}$。 |
| `mtp_loss_type` | `"hard_ce"` | MTP 目标：`"hard_ce"` 或 `"tv"`（全词表 LSE 归一化的 Top-$K$ 近似 TV）。 |
| `mtp_tv_two_step_chain` | `false` | 开启两步链式 BPTT 与动态 MAL 权重 $w_1, w_2$。 |
| `mtp_tv_topk` | `64` | 每个位置追踪的全局 Teacher Top-$K$ 候选数。 |
| `mtp_tv_proj_chunk_size` | `512` | 流式投影的行分块大小。 |
| `mtp_tv_diagnostics` | `false` | 输出额外诊断指标（`trunc_bound`、`max_abs_grad_row_sum`）。 |
| `mtp_grad_clip_mode` | `"global"` | `"global"`（共享范数）或 `"grouped"`（Policy 与 MTP 独立裁剪）。 |
| `mtp_lr` | `null` | 独立的 MTP 绝对学习率（与 `actor.optimizer.lr` 解耦）。 |

示例配置见 `examples/vlm_npu/qwen3_5_2b_geometry3k_grpo_mtp_tv.yaml`（默认
`mtp_lr: 1.0e-5`、`actor.optimizer.lr: 5.0e-7`、`gradient_clipping: 1.0`、
`lm_head_loss_chunk_size: 0`、`chunked_lm_head_size: 1024`，vLLM 开启 `method: mtp`、
`num_speculative_tokens: 4`、`draft_sample_method: probabilistic`）：

```bash
python3 examples/vlm/geometry3k_grpo.py \
    --config examples/vlm_npu/qwen3_5_2b_geometry3k_grpo_mtp_tv.yaml
```

## 实验结果

在 **Qwen3.5-2B Geometry3K GRPO**（4× Ascend NPU：2 卡 vLLM rollout + 2 卡 Megatron
actor `d1p1t2`，$k = 4$，probabilistic，$T = 1.0$，`ppo_n_minibatches: 1`，
`mtp_loss_scaling_factor: 0.1`，`mtp_grad_clip_mode: grouped`）上验证：

| 配置 | 步数窗口 | `policyH` | `MAL` | `acc4` | `TV` | `p1` | `p2` | $\alpha_2 = p_2/p_1$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Frozen MTP（基线） | 51–100 | 0.466–0.480 | 3.048–3.095 | 51.2–52.4% | — | 0.806–0.813 | 0.579–0.593 | 0.719–0.729 |
| Two-step TV（`mtp_lr=5e-6`） | 191–197 | 0.455 | 3.200 | 55.00% | 0.1331 | 0.8243 | 0.6224 | 0.755 |
| Two-step TV（`mtp_lr=1e-5`） | 141–150 | 0.456 | 3.234 | 55.86% | 0.1339 | 0.8279 | 0.6336 | 0.765 |
| Two-step TV（`mtp_lr=3e-5`） | 161–170 | 0.456 | 3.286 | 57.15% | 0.1260 | 0.8431 | 0.6529 | 0.774 |
| Two-step TV（`mtp_lr=1e-5`） | 81–90 | 0.411 | 3.292 | 57.29% | 0.1215 | 0.8395 | 0.6463 | 0.770 |
| Two-step TV（`mtp_lr=3e-5`） | 191–200 | 0.410 | **3.395** | **59.86%** | **0.1153** | **0.8545** | **0.6770** | **0.792** |

关键结论：

- **同熵严格单调**：在相同 `policyH`（`0.456`、`0.435`、`0.410`）下均满足
  `3e-5 > 1e-5 > 5e-6`。因为 `ppo_n_minibatches=1`，200 个 RL step 只执行 200 次
  Adam 更新，`5e-6` 累计位移偏小。
- **平滑默认 vs 最高峰值**：`3e-5` 前 10 步因无 warmup 略有下探（`MAL = 2.926`），
  30–40 步二阶矩稳定后持续反超并达到 `MAL = 3.395`（`acc4 = 59.86%`）；`1.0e-5`
  全程平滑无早期下探（1–10 步 `MAL = 3.065`），因此作为示例配置默认值。

## 参考文献

- Qwen Team, *Breaking Entropy Bounds: Accelerating RL Training via MTP with Rejection Sampling*, [arXiv:2606.12370](https://arxiv.org/abs/2606.12370).
- Y. Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023.
