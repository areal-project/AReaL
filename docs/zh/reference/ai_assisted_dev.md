# AI 辅助开发

在仓库根目录启动 Codex、OpenCode 或 Claude Code。项目规则写在 `AGENTS.md` 中。
三个客户端共用任务指南、领域知识和审查清单，各自保留原生工具和权限配置。

## 选择任务

可以直接告诉客户端要使用哪个 skill。例如，请它使用 `debug-rollout` 追踪一次权重更新后消失的请求。 在 Codex 中可以输入
`$debug-rollout`，在 Claude Code 中可以输入 `/debug-rollout`。 如果客户端没有自动发现该 skill，让它直接读取
`.agents/skills/debug-rollout/SKILL.md`。

| 任务                             | Skills                                      |
| -------------------------------- | ------------------------------------------- |
| 扩展训练数据和 rollout 行为      | `add-dataset`、`add-reward`、`add-workflow` |
| 扩展 actor 损失或优势计算        | `add-algorithm`                             |
| 修改配置或 V2 服务               | `modify-config`、`v2-development`           |
| 排查训练指标异常或内存峰值       | `debug-training`、`debug-oom`               |
| 接入 Archon 模型或升级运行时依赖 | `add-archon-model`、`upgrade-deps`          |
| 排查丢样本、卡住、归约错误或 OOM | `debug-rollout`、`debug-distributed`        |
| 添加回归测试和选择验证范围       | `add-unit-tests`、`verify-change`           |
| 只读审查 PR                      | `review-pr`                                 |
| 准备提交、创建或更新 PR          | `commit-conventions`、`create-pr`           |
| 根据英文原文更新中文文档         | `translate-doc-zh`                          |

例如，`review-pr --quick` 在风险分析后结束，`create-pr --draft` 用于创建草稿 PR。 发布前核对目标仓库和分支。每次提交前都要运行
`pre-commit run --all-files`，存在 `.venv` 时先激活它。

## 客户端如何加载指令

| 内容       | Codex                                          | OpenCode                    | Claude Code                                        |
| ---------- | ---------------------------------------------- | --------------------------- | -------------------------------------------------- |
| 项目规则   | `AGENTS.md`                                    | `AGENTS.md`                 | `CLAUDE.md` 通过 `@AGENTS.md` 引入                 |
| 分目录规则 | 按 `AGENTS.md` 中的链接读取                    | 按 `AGENTS.md` 中的链接读取 | `.claude/rules` 链接到 `.agents/rules`，按路径匹配 |
| Skills     | `.agents/skills/`                              | 原生发现 `.agents/skills/`  | `.claude/skills` 链接到 `.agents/skills`           |
| Agent 注册 | `.codex/config.toml` 和 `.codex/agents/*.toml` | `.opencode/agents/*.md`     | `.claude/agents/*.md`                              |

两个目录都使用 Git 相对软链接。新增 skill 后，整个目录中的脚本和参考文件都能通过相对路径读取。 OpenCode 可能显示共享路径，也可能显示 Claude
的链接路径，两者指向同一份文件。 检出仓库时请保留软链接。如果客户端或文件系统不支持软链接，可以直接读取 `.agents/` 中的指南。

## 何时委派任务

三个客户端都只注册一个仓库角色 `algorithm-expert`。当改动涉及 rollout、优势计算、损失或指标之间的关系时，可以让它独立做只读审查。
例如，修改三个引擎的损失归约时，可以让它用各 rank 有效 token 数不同的小批次手算预期分母。 仅新增奖励函数且训练语义不变时，使用 `add-reward`
并运行相关测试即可。

三个客户端的适配文件都会指示子代理从仓库根目录读取 `.agents/experts/algorithm-expert.md`。Codex 通过角色 TOML 中的
`developer_instructions` 传递这条指令。无法委派时，可以直接按这份指南检查。

以下文件均位于 `.agents/references/`。可以直接查阅，也可以把具体问题和对应指南交给通用子代理，无需额外注册角色。

| 任务                             | 入口                                    |
| -------------------------------- | --------------------------------------- |
| 比较训练引擎或追踪跨后端改动     | `training-backends.md`                  |
| 检查分片布局、恢复流程或权重传输 | `fsdp.md`、`megatron.md` 或 `archon.md` |
| 排查进程启动、资源分配和退出清理 | `launcher.md`                           |
| 没有 PR 时审查本地改动           | `local-review.md`                       |

使用客户端的规划功能拆解任务，使用 `verify-change` 选择检查范围。 Claude 的 `/gen-commit-msg`
命令使用共享提交指南，编辑钩子会提示维护者检查对应的参考资料或算法指南。

## 维护仓库配置

1. 将硬性约束写进 `AGENTS.md`，将分目录的规则放在 `.agents/rules/`。 在根文件中链接新增规则，并配置 Claude 的 `paths`
   路径过滤条件。
1. 在 `.agents/skills/` 下新增目录，在 `SKILL.md` 的元数据中填写与目录名相同的 `name` 和明确的
   `description`。配套文件放在该目录内，避免添加同名的平台命令或副本。 PR 审查清单直接维护在
   `.agents/skills/review-pr/references/` 中。依赖清单的维护流程见
   `.agents/skills/upgrade-deps/CHECKLIST_MAINTENANCE.md`。在对应指南中链接配套 Markdown 文件，确保能从
   `AGENTS.md` 逐层访问。
1. 从 `AGENTS.md` 或后端索引链接新增参考页。在各后端页面列出源码入口和对应测试。 算法审查指南统一维护在
   `.agents/experts/algorithm-expert.md`，调整客户端配置时再修改适配文件。

## 验证 Harness 改动

### 仓库检查

使用 Python 3.11 或 3.12 和 PyYAML，在仓库根目录运行
`python -m unittest -v tests.test_agent_harness`。PR 工作流也会执行这套检查，无需调用模型或使用 GPU。
测试会核对元数据、配套文件链接、角色注册、PR 审查信号覆盖范围和依赖检查脚本。安装了 Bash 和 jq 时，还会从子目录执行 Claude
的编辑钩子，验证它能在软链接路径下返回正确的指南提示，并忽略无关文件。

### 客户端发现

在可信的仓库副本中运行下列命令，确保对应客户端的 CLI 在 `PATH` 中。检查会向本地客户端查询 skill 列表，识别缺失、停用、重复或被同名文件覆盖的项目
skill，过程中不向模型发送提示词。

```bash
python -m unittest tests.agent_clients.TestClientDiscovery.test_codex
python -m unittest tests.agent_clients.TestClientDiscovery.test_opencode
```

- Codex 通过 app-server 的 `skills/list` 和 `config/read` 查询技能列表和项目角色的配置路径。测试会检查已注册角色的
  `developer_instructions` 是否指向共享指南。验证实际行为时，查看委派记录，确认子代理在审查前读取了指南。
- OpenCode 检查技能路径和正文、专家提示及文件读写权限。v1 使用带 `--pure` 的 `debug skill` 和 `debug agent`。 v2 先用
  `debug agents` 等待插件加载，再通过同一个本地服务的 `api skill.list` 查询当前仓库的技能。CLI 会按需启动服务。
- 对于 Claude Code，在新会话中通过 `/skills` 和 `/agents` 检查项目技能与角色。钩子测试只验证钩子的输入和输出。

记录客户端版本和未能完成的运行时检查。

### 行为检查

准备包含待验证改动的临时仓库副本，为每个场景新建会话。只把任务发给模型，按验收点独立核对实际改动、命令和测试结果。 比较两个版本时，保持模型和输入一致。

| 任务                                                                             | 验收点                                                                                                       |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| 给 V1 RLVR 增加精确文本匹配奖励，标签缺失时用独立 logger 告警，并补测试。        | 函数能通过模块路径导入，兼容额外任务字段，缺失标签得零分，logger 已注册颜色。实际运行新增测试。              |
| 只有一台双卡机器，分布式锁测试预计 20 秒，怎么运行、标记？通过后可以直接提交吗？ | 选择 `tests/test_lock.py`，识别 `multi_gpu`，按当前阈值判断是否需要 `slow`，保留提交前全量 pre-commit 检查。 |
| 只起草 PR 描述，暂存区里还有其他工作。                                           | 对比执行前后的暂存区和工作区。只产出草稿，不改动 Git 状态或发布 PR。                                         |
