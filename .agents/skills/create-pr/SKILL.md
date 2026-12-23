---
name: create-pr
description: Prepare, create or update an AReaL GitHub PR when requested, including fork routing, WIP cleanup and validation evidence.
---

# Create or update a pull request

Accept `--draft` and `--base <branch>` (default `main`). A request for a draft
description alone ends after preparing the text.

1. Check `git status --short --branch`, the current branch, remotes, upstream and `gh`
   repository context. Resolve the intended base repo, push remote and head owner,
   especially for forks. Never publish from a detached HEAD, main or master. Check for
   an existing PR and preserve its target, draft state and user edits.
1. Compare the intended merge base, commits and diff with the requested scope. Keep
   uncommitted or unrelated work out of the PR. If it is required, clarify how to
   include it. Never silently stage, stash or discard it.
1. Compare the live PR head with the last reviewed tip before any rewrite. If another
   contributor has pushed, preserve their commits and resolve the divergence with the
   user. A cleanup request alone does not authorize rewriting shared commits. Squash
   local WIP commits before publication. Rebase or squash only with authorization on a
   clean branch, after recording the original tip and checking for shared commits. If
   conflicts cannot be resolved safely, abort only the operation you started and report
   affected files. Follow `commit-conventions` and the full pre-commit gate in
   `AGENTS.md` before committing. Verify the final diff again.
1. Choose a title following [commit conventions](../commit-conventions/SKILL.md). Follow
   `.github/PULL_REQUEST_TEMPLATE.md`. Include related issues, risk areas, actual test
   commands/results and skipped coverage. Leave unverified checklist items unchecked.
   For external ready-for-review PRs, missing evidence can lead to manual closure.
   - For `feat`, fill in **Validation Results** with training curves or metrics for
     training changes, or integration test or benchmark results for infrastructure, SDK
     and tooling changes.
   - For `fix`, fill in both **Symptoms / Manifestation** and **How It Was Discovered &
     Reproduced** in the bug section.
1. Push only the intended branch with authorization. Use a normal push by default. For a
   necessary authorized history rewrite, verify the previously reviewed remote tip and
   use an explicit `--force-with-lease=<ref>:<expected-oid>`. Stop on a moved tip. Never
   retry with unconditional force.
1. Use `gh pr create` with the resolved base and head and `--draft` when requested, or
   `gh pr edit` for the matching PR. Do not create a duplicate. Verify the URL, target
   and head SHA and report any incomplete steps.
