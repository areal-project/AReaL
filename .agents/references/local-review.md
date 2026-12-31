# Local code review

Use this checklist for a working tree or branch diff, including changes without a pull
request. Stay read-only. Use [review-pr](../skills/review-pr/SKILL.md) for a GitHub PR.
Its quick mode covers risk analysis only.

1. Establish the requested scope. Inspect staged and unstaged changes separately,
   including relevant untracked files. For a branch, check the intended merge base.
   Exclude unrelated work.
1. Trace one changed input through callers and consumers. Look for a concrete failure,
   such as a changed default, misaligned mask, blocking call in a rollout, lost cleanup
   on cancellation or a collective skipped on an empty batch. Consult the
   [backend guide](training-backends.md) for distributed changes.
1. Apply the
   [architecture and simplicity checks](../skills/review-pr/references/review-pr-templates.md#architecture-and-simplicity)
   to changed code.
1. Check that a regression test distinguishes the old and new behavior. Identify missing
   hardware or backend coverage. Use [verify-change](../skills/verify-change/SKILL.md)
   to suggest checks.
1. Report findings in severity order with file, line, trigger, impact and a minimal fix.
   Separate unresolved questions from verified defects. If there are no findings, state
   the remaining verification gaps.
