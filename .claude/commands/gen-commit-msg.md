---
name: gen-commit-msg
description: Draft a Conventional Commit message from the staged diff.
argument-hint: "[--amend] [--scope <scope>]"
---

Read `.agents/skills/commit-conventions/SKILL.md`. Inspect `git diff --cached` and honor
`$ARGUMENTS`. With `--amend`, include the existing commit in the preview. Show the
proposed message and flag unrelated staged work. Commit or amend only with authorization
and after the full pre-commit checks in `AGENTS.md` pass.
