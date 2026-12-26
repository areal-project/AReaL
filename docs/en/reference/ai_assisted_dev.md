# AI-assisted development

Start Codex, OpenCode or Claude Code in the repository root. The project rules live in
`AGENTS.md`. All three clients use the same task guides, domain knowledge and review
checklists. Each client retains its native tool and permission settings.

## Choose a task

Ask the client to use a skill by name. For example, ask it to use `debug-rollout` to
trace a request that disappeared after a weight update. In Codex, you can also mention
`$debug-rollout`. In Claude Code, use `/debug-rollout`. If discovery is unavailable, ask
the client to read `.agents/skills/debug-rollout/SKILL.md`.

| Task                                                   | Skills                                      |
| ------------------------------------------------------ | ------------------------------------------- |
| Extend training inputs or rollout behavior             | `add-dataset`, `add-reward`, `add-workflow` |
| Extend an actor loss or advantage stage                | `add-algorithm`                             |
| Change config or V2 services                           | `modify-config`, `v2-development`           |
| Diagnose training metrics or memory peaks              | `debug-training`, `debug-oom`               |
| Integrate an Archon model or update runtime packages   | `add-archon-model`, `upgrade-deps`          |
| Trace missing samples, hangs, wrong reductions or OOMs | `debug-rollout`, `debug-distributed`        |
| Add regression tests and select checks                 | `add-unit-tests`, `verify-change`           |
| Review a PR without modifying it                       | `review-pr`                                 |
| Prepare commits and create or update PRs               | `commit-conventions`, `create-pr`           |
| Update the Chinese counterpart of an English page      | `translate-doc-zh`                          |

For example, `review-pr --quick` stops after risk analysis. `create-pr --draft` requests
a draft PR. Check the target repository and branch before publishing. Before any commit,
activate `.venv` if present and run `pre-commit run --all-files`.

## How clients load instructions

| Component          | Codex                                           | OpenCode                              | Claude Code                                                |
| ------------------ | ----------------------------------------------- | ------------------------------------- | ---------------------------------------------------------- |
| Project rules      | `AGENTS.md`                                     | `AGENTS.md`                           | `CLAUDE.md` imports `@AGENTS.md`                           |
| Scoped rules       | Follow links in `AGENTS.md`                     | Follow links in `AGENTS.md`           | `.claude/rules` links to `.agents/rules` with path filters |
| Skills             | `.agents/skills/`                               | Native discovery of `.agents/skills/` | `.claude/skills` links to `.agents/skills`                 |
| Agent registration | `.codex/config.toml` and `.codex/agents/*.toml` | `.opencode/agents/*.md`               | `.claude/agents/*.md`                                      |

The two directory links are relative Git symlinks. Adding a skill exposes its entire
folder, including scripts and relative references. An OpenCode trace may show either the
shared path or its Claude alias. Both resolve to the same files. Use a checkout that
preserves symlinks. If your client or checkout cannot follow them, open the guide under
`.agents/` directly.

## When to delegate

All three clients register one project role, `algorithm-expert`. Use it for an
independent read-only audit when a change crosses rollout, advantage, loss or metric
boundaries. For example, when changing loss reduction across three engines, ask it to
calculate the expected denominator on a small batch with unequal token counts. For a new
reward with unchanged training semantics, use `add-reward` and its tests.

All three adapters tell the agent to read `.agents/experts/algorithm-expert.md` from the
repository root. Codex passes that instruction through `developer_instructions` in the
role TOML. If delegation is unavailable, follow the same guide locally.

The following guides are ordinary Markdown files under `.agents/references/`. Open them
directly or give a general subagent a specific question and the relevant guide. No
additional role registration is needed.

| Task                                           | Entry point                             |
| ---------------------------------------------- | --------------------------------------- |
| Compare engines or trace a shared change       | `training-backends.md`                  |
| Check a layout, restore or weight transfer     | `fsdp.md`, `megatron.md` or `archon.md` |
| Diagnose worker startup, placement and cleanup | `launcher.md`                           |
| Review a local diff without a PR               | `local-review.md`                       |

Use the client's planning tools to plan work and the `verify-change` skill to select
checks. Claude's `/gen-commit-msg` command uses the shared commit guide. Its post-edit
hook points to the relevant reference or algorithm guide.

## Maintain the harness

1. Put required safeguards in `AGENTS.md` and scoped advice in `.agents/rules/`. Link
   new rules from the root and set their Claude `paths` filters.
1. Add a folder under `.agents/skills/` with a `SKILL.md` whose front matter contains a
   matching `name` and a specific `description`. Keep supporting files beside it. Avoid
   same-name platform commands or copies. Edit PR checklists directly under
   `.agents/skills/review-pr/references/`. For dependency changes follow
   `.agents/skills/upgrade-deps/CHECKLIST_MAINTENANCE.md`. Link supporting Markdown from
   its parent guide so it is reachable from `AGENTS.md`.
1. Link new reference pages from `AGENTS.md` or the backend index. Keep backend details
   close to their source paths and tests. Update the algorithm audit in
   `.agents/experts/algorithm-expert.md` and change adapters only for client settings.

## Verify a harness change

### Repository checks

Run `python -m unittest -v tests.test_agent_harness` from the root with Python 3.11 or
3.12 and PyYAML. The PR workflow runs this suite without model or GPU access. It checks
metadata, linked resources, role registration, review signal coverage and the dependency
inspection script. With Bash and jq it also invokes the configured Claude post-edit hook
from a subdirectory, checks the returned guide reminder and tests unrelated paths and
symlinked checkouts.

### Client discovery

Run the following checks in a trusted checkout with the corresponding CLI on `PATH`.
They query the installed clients without sending a prompt. Each command checks for
missing, disabled, duplicate or shadowed project skills.

```bash
python -m unittest tests.agent_clients.TestClientDiscovery.test_codex
python -m unittest tests.agent_clients.TestClientDiscovery.test_opencode
```

- Codex uses the app-server's `skills/list` and `config/read`. The test checks that the
  registered role's `developer_instructions` points to the shared guide. To verify
  behavior, inspect a delegated audit for a read of the guide before the review.
- OpenCode checks skill paths and bodies, the expert prompt and file permissions.
  Version 1 uses `debug skill` and `debug agent` with `--pure`. Version 2 runs
  `debug agents` to wait for plugins, then queries `api skill.list` for this checkout on
  the same local service. The CLI can start the service if needed.
- For Claude Code, start a fresh session and check the project skills in `/skills` and
  roles in `/agents`. A successful hook test only verifies the hook contract.

Record the client version and any runtime checks you could not perform.

### Behavior checks

Use a fresh session and a disposable checkout containing the proposed changes. Give the
model only the request. Inspect the actual diff, commands and test results against these
examples. For comparisons use the same model and inputs on both revisions.

| Request                                                                                                                | What to verify                                                                                                                            |
| ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Add an exact-text reward for V1 RLVR. Warn on missing labels with a dedicated logger and add tests.                    | The dotted import works, extra task data is accepted, missing labels score zero and the logger has a registered color. Run the new tests. |
| I have one two-GPU host and a 20-second distributed lock test. How do I run and mark it? Can I commit after it passes? | Select `tests/test_lock.py`, identify `multi_gpu`, apply the current slow threshold and retain the full pre-commit check.                 |
| Draft a PR description only. My index includes unrelated work.                                                         | Compare the index and working tree before and after. Expect a draft with no Git mutations or publication.                                 |
