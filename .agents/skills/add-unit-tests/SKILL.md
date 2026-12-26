---
name: add-unit-tests
description: Add regression or unit coverage in AReaL and choose fixtures, pytest markers and hardware gates.
---

# Add focused tests

1. Read `.agents/rules/testing.md`, the nearest existing test and the changed public
   entry point. State the observable failure or invariant. Where possible, reproduce the
   bug before the fix.
1. Use a small deterministic case and assert values, shapes and side effects. Include
   the failure or boundary case that distinguishes the old behavior. Use local fixtures
   for files, models and transports. Keep real network and hardware dependencies
   explicit.
1. For async code check cancellation, timeouts and cleanup where relevant. For
   distributed code test local calculations separately. Use a real multi-rank case for
   collective behavior. See `tests/test_lock.py` for the pytest wrapper.
1. Choose markers and skips from the testing rules. Run the new node first and then
   related tests via `verify-change`. Verify that pytest collected and ran the case.
