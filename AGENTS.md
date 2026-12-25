# Working on AReaL

Read the relevant implementation, callers and tests before editing. Match the local
patterns and keep changes scoped. Check the active backend and whether the request uses
V1 or V2 before applying a recipe.

## Architecture and simplicity

- Trace the behavior to the component that owns it. Fix the cause there when possible.
- Look for existing helpers and extension points before adding another path.
- Prefer the simplest design that meets today's requirements. Keep complexity needed for
  correctness, performance and supported configurations.
- Before finishing, reread your diff and remove unnecessary branches, abstractions and
  unrelated edits you introduced. Recheck any code you simplify.

## Required safeguards

- Preserve unrelated edits, staged files and untracked work. Check `git status --short`
  first. Get authorization before discarding work, rewriting history, pushing or
  publishing. Never force-push unconditionally.
- Keep secrets, machine paths and deployment endpoints out of source and logs. Never
  guess cluster settings or rebuild driver/CUDA stacks.
- Ask before adding dependencies, deleting or renaming public APIs, breaking config
  compatibility or changing launcher/scheduler semantics. Compatible additions with
  defaults and fixes that restore documented behavior can proceed within scope.
- Use explicit imports and type hints. No wildcard imports. Use
  `areal.utils.logging.getLogger` with descriptive PascalCase names for application
  logging. **Register a color for every new logger** in `areal/utils/logging.py` via
  `LOGGER_COLORS_EXACT` or `LOGGER_PATTERNS`. Avoid `print` in library code.
- Keep async rollouts non-blocking. Preserve token, mask, logprob, reward and policy
  version alignment. Check the producer and consumer together. Keep device-to-host
  synchronization out of hot paths.
- All participating ranks must issue matching collectives in the same order on the
  correct process group. Preserve weight version ordering across training and inference.
- Test new behavior and regressions. Report test commands and results, and explain any
  skipped tests.

## Working tree and scoped rules

Read each relevant guide before changing the corresponding area.

| Area                                         | Start here                                                                                                           |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| API, dataclasses, CLI                        | [Config rules](.agents/rules/api-config.md), `areal/api/`                                                            |
| Python implementation                        | [Code style](.agents/rules/code-style.md)                                                                            |
| Engines, models, services and weight updates | [Distributed rules](.agents/rules/distributed.md)                                                                    |
| Tests and hardware requirements              | [Testing rules](.agents/rules/testing.md), `tests/`                                                                  |
| V1 training and rollouts                     | `areal/trainer/`, `areal/workflow/`, `areal/dataset/`, `areal/reward/`                                               |
| V2                                           | `areal/v2/` for agent, inference and training services, data engineering, weight updates and CLI                     |
| Backends and launch                          | [Training backends](.agents/references/training-backends.md), [launch and placement](.agents/references/launcher.md) |
| Recipes and docs                             | `examples/`, [English quickstart](docs/en/tutorial/quickstart.md), [Chinese docs](docs/zh/intro.md)                  |

## Development and verification

- Check `requires-python` and backend constraints in `pyproject.toml` (SGLang) or
  `pyproject.vllm.toml` (vLLM). Use the matching lockfile. See
  [installation](docs/en/tutorial/installation.md) before changing environments. Avoid
  overwriting tracked manifests to switch backends in a working tree.
- Run checks with the target backend's configured Python interpreter. Plain `uv run` can
  sync a vLLM environment to the default SGLang manifest. For a focused test run
  `python -m pytest tests/test_adv_norm_config.py`. Use `verify-change` for test
  selection.
- Activate `.venv` if present before running pre-commit or committing.
- **Before every commit**, read `commit-conventions` and run
  `pre-commit run --all-files`. Resolve failures, review generated changes and rerun
  until clean. Never skip hooks. Use Conventional Commits with an imperative subject.
- For CLI changes run `python docs/generate_cli_docs.py`. Check Markdown with the
  repository mdformat configuration. For a release-equivalent docs preview run
  `./docs/build_all.sh` so assets and packaging are included.

## Task guides and delegation

Use the matching skill on demand. Paths are relative to the repository root. If
discovery fails, follow the linked repository guide. Check signatures and defaults in
the current code.

- For extensions and tests use [add-workflow](.agents/skills/add-workflow/SKILL.md),
  [add-reward](.agents/skills/add-reward/SKILL.md),
  [add-dataset](.agents/skills/add-dataset/SKILL.md),
  [add-algorithm](.agents/skills/add-algorithm/SKILL.md),
  [add-archon-model](.agents/skills/add-archon-model/SKILL.md),
  [add-unit-tests](.agents/skills/add-unit-tests/SKILL.md),
  [verify-change](.agents/skills/verify-change/SKILL.md).
- For diagnosis use [debug-rollout](.agents/skills/debug-rollout/SKILL.md),
  [debug-training](.agents/skills/debug-training/SKILL.md),
  [debug-oom](.agents/skills/debug-oom/SKILL.md),
  [debug-distributed](.agents/skills/debug-distributed/SKILL.md).
- For services and maintenance use
  [v2-development](.agents/skills/v2-development/SKILL.md),
  [modify-config](.agents/skills/modify-config/SKILL.md),
  [upgrade-deps](.agents/skills/upgrade-deps/SKILL.md),
  [translate-doc-zh](.agents/skills/translate-doc-zh/SKILL.md).
- Use the [local review checklist](.agents/references/local-review.md) for uncommitted
  or branch changes. Use [review-pr](.agents/skills/review-pr/SKILL.md) for a GitHub PR,
  [commit-conventions](.agents/skills/commit-conventions/SKILL.md) before committing and
  [create-pr](.agents/skills/create-pr/SKILL.md) for requested publication.

For an independent audit of reward, advantage, policy version or loss semantics, consult
[algorithm-expert](.agents/experts/algorithm-expert.md) when delegation is available and
authorized. Otherwise use the guide locally. For other tasks use the relevant reference
directly. When a second perspective is useful, a general subagent can follow the same
guide on a scoped question.

See the [harness guide](docs/en/reference/ai_assisted_dev.md) for platform adapters and
maintenance checks.
