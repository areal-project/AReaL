## Description

<!-- Provide a clear and concise description of what this PR does -->

> **⚠️ Mandatory PR Requirements (External Ready-for-Review PRs) — PRs missing these
> details may be closed by maintainers:**
>
> - **✨ New feature**: You MUST provide validation results demonstrating the effect of
>   this feature — training results (e.g., reward/loss curves, evaluation metrics, logs,
>   or screenshots) when training behavior is affected, or integration test / benchmark
>   results for infrastructure, SDK, or tooling changes.
> - **🐛 Bug fix**: You MUST describe both the bug's symptoms/manifestation and how it
>   was discovered and reproduced.

## Related Issue

<!-- Link to the issue this PR addresses. PRs should be related to a well-templated issue. -->

Fixes #(issue)

## Type of Change

<!-- Select ONE that best describes this PR -->

- [ ] 🐛 Bug fix
- [ ] ✨ New feature
- [ ] 💥 Breaking change
- [ ] 📝 Documentation update
- [ ] ♻️ Refactoring
- [ ] ⚡ Performance improvement
- [ ] ✅ Test coverage improvement

## Validation Results (Required for New Features)

<!--
REQUIRED for external ready-for-review PRs if "✨ New feature" is selected or the PR
title uses a `feat:` prefix; otherwise this PR may be closed by maintainers.
- If the feature affects training behavior: include training curves/screenshots, key
  evaluation metrics, and the experiment config or command used to validate it.
- For infrastructure, SDK integration, or developer tooling features: include
  integration test outputs, end-to-end logs, or benchmark results.
Leave blank or write N/A for non-feature PRs.
-->

## Bug Manifestation & Discovery (Required for Bug Fixes)

<!--
REQUIRED for external ready-for-review PRs if "🐛 Bug fix" is selected; otherwise this
PR may be closed by maintainers. Fill in both subsections below. Leave blank or write
N/A for non-bugfix PRs.
-->

### Symptoms / Manifestation

<!-- What error, wrong behavior, or abnormal metric occurred? -->

### How It Was Discovered & Reproduced

<!-- Under what workload, setup, or scenario was this bug found, and how can it be reproduced? -->

## Checklist

<!-- Mark with 'x' what you've done -->

- [ ] I have read the
  [Contributing Guide](https://github.com/areal-project/community/blob/main/CONTRIBUTING.md)
- [ ] Pre-commit hooks pass (`pre-commit run --all-files`)
- [ ] Relevant tests pass; new tests added for new functionality
- [ ] Documentation updated (if applicable; built with `./docs/build_all.sh`)
- [ ] Branch is up to date with `main`
- [ ] Self-reviewed via `/review-pr` command
- [ ] This PR was created by a coding agent via `/create-pr`
- [ ] For New Features: validation results (training results, integration tests, or
  benchmarks) are provided; for Bug Fixes: bug manifestation and how it was discovered
  are explained
- [ ] This PR is a breaking change

**Breaking Change Details (if applicable):**

<!-- Describe what breaks and how users should migrate -->

## Additional Context

<!-- Add any other context, screenshots, logs, or explanations here -->

______________________________________________________________________

**Need help?** Check the
[Contributing Guide](https://github.com/areal-project/community/blob/main/CONTRIBUTING.md)
or ask in [GitHub Discussions](https://github.com/areal-project/AReaL/discussions)!
