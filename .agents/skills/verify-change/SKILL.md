---
name: verify-change
description: Choose and run focused AReaL checks for a diff and distinguish development checks from commit readiness.
---

# Verify a change

Inspect `git status --short`, both staged and unstaged diffs, and relevant new files.
For a branch review include committed changes since the intended merge base. Respect
read-only review requests and report proposed checks without running mutating tools.

When you have edited code, review your diff for duplicated decisions, pass-through
wrappers and options with no current use case. Could an existing helper replace a new
branch? Simplify your changes where that improves clarity and preserves validation,
compatibility, performance and collective ordering. Rerun affected tests after edits.

| Change                       | Select checks                                                                                                                             |
| ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Config or CLI                | Existing recipe parsing, defaults, invalid input, CLI doc generation and `tests/test_generate_cli_docs.py`                                |
| Workflow, reward or training | Trace the affected caller, then test token/mask alignment, reward grouping, truncation and version handling as applicable                 |
| Distributed or service       | Start with local helpers. Read the pytest wrapper's topology, backend, model and opt-in requirements before exercising the service        |
| Docs                         | Run `mdformat --check --wrap 88` on applicable changed Markdown with the pre-commit plugins. Use `./docs/build_all.sh` for a full preview |
| Agent configuration          | Run `python -m unittest tests.test_agent_harness`. For client discovery see below.                                                        |

For client discovery run `python -m unittest tests.agent_clients` with both CLIs
available, or select a client as documented in `docs/en/reference/ai_assisted_dev.md`.

Find callers and tests with `rg` using the changed symbol. Read
`.agents/rules/testing.md` and the relevant fixtures. Run a selected node with
`python -m pytest path/to/test_file.py::test_name` in the configured environment, then
widen to impacted files. Run `git diff --check` and `git diff --cached --check`. A
collection error or zero selected tests leaves that behavior unverified.

Before committing activate `.venv` if present and run `pre-commit run --all-files`.
Inspect any auto-fixes, including generated files outside the intended change. Protect
unrelated work and repeat until clean. Report commands, pass/fail and skipped coverage
with reasons. A targeted run alone cannot establish commit readiness.
