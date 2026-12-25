---
name: review-pr
description: Read-only pull request review workflow with risk analysis, targeted checklists, and optional algorithm review.
---

# Review Pull Request

Use this skill when the user asks for a PR review of the current branch or a specific
PR. For a local diff without a PR, use the
[local review checklist](../../references/local-review.md).

## Inputs

- Optional PR number
- Optional `--quick` to stop after the change analysis phase
- Optional `--economy` to combine related checks into fewer passes while retaining the
  same risk coverage

## Hard Rules

- Stay read-only.
- Do not edit files, commit, push, rebase, or change GitHub state.
- Do not run build, install, or test commands that mutate the environment.
- Use `gh` for PR metadata and git diff retrieval.

## Reference Files

- [Domain and signal tables](references/review-pr-domains-and-signals.md)
- [Review templates](references/review-pr-templates.md)

## Workflow

### Phase 1: Resolve PR context

1. Use `gh pr view` for the requested PR or current branch. Record base and head
   revisions, title, body, state, draft status and changed files. Inspect the actual
   patch with `gh pr diff`. Check isolated changes against code at the PR head,
   especially when the checkout differs.
1. If no PR exists, report that and stop the PR workflow. For an explicitly requested
   local review use the local checklist above.
1. If the PR is closed or merged, report its state and stop.

### Phase 2: Change analysis

1. Classify changed files using `references/review-pr-domains-and-signals.md`.
1. Determine the highest overall risk level: `CRITICAL`, `HIGH`, `MEDIUM`, or `LOW`.
1. Build a `CHANGE_ANALYSIS_REPORT` that lists:
   - detected domains/signals
   - risk level
   - affected files
   - related frameworks
   - likely failure modes

If `--quick` is set, return the change analysis report and stop here.

### Phase 3: Review planning

1. Select the smallest useful set of review passes from
   `references/review-pr-templates.md`.
1. Group checks by risk area.
1. For executable changes and behavior-changing configuration, check
   [architecture and simplicity](references/review-pr-templates.md#architecture-and-simplicity)
   alongside general logic. For documentation-only work verify paths, examples and
   compatibility with the current implementation.

### Phase 4: Check high-risk behavior

Trace high-risk changes across callers and service boundaries. For engine or placement
changes follow the [backend index](../../references/training-backends.md) or
[launcher checklist](../../references/launcher.md). For changes to RL semantics, use the
[algorithm audit](../../experts/algorithm-expert.md).

When delegation is available and authorized, use `algorithm-expert` for an independent
numerical audit or a general subagent for a focused second pass. Otherwise perform the
checks locally. Verify findings against the diff and exclude pre-existing issues and
unsupported suspicions.

### Phase 5: Final review

Order findings by severity.

1. `CRITICAL`
1. `HIGH`
1. `MEDIUM`
1. `LOW`

For every finding, include:

- file path
- line number when available
- why it is a bug, regression, or risk
- concrete fix direction

## What to Ignore

- Pure style nits with no correctness impact
- Issues outside the changed scope unless the PR makes them worse
- Failures that standard linters or formatters would already catch
- Speculative concerns with no concrete trigger in the diff

## Output Shape

For a full review use this structure. When no defect is confirmed, say so and list the
remaining gaps.

```markdown
Findings
1. [severity] Title — path:line
   - Problem: ...
   - Fix: ...

CHANGE_ANALYSIS_REPORT:
- detected_domains: [...]
- detected_signals: [...]
- risk_level: ...
- affected_files: [...]
- related_frameworks: [...]
- identified_risks: [...]

Open Questions
- ...

Residual Risk
- ...
```
