---
paths:
  - "tests/**"
  - "**/test_*.py"
---

# Testing

- Read the target test, fixtures and `tests/conftest.py` before choosing a command.
  `tests/test_*.py` includes hardware and service tests. Select a file or node ID.
- Use the markers in `[tool.pytest.ini_options]` in `pyproject.toml`. Mark tests
  expected to exceed 30 seconds with `slow`. Add `ci` to a slow test when required in
  CI. See `.github/workflows/test-areal.yml` for backend and path filters.
- Distinguish `gpu`, `multi_gpu`, `sglang`, `vllm` and `integration`. Check actual
  device count, model paths, credentials, services and opt-in flags. A marker alone does
  not skip a test. Skip explicitly with an actionable reason if unavailable.
- Launch distributed cases via their pytest wrapper. For example, `tests/test_lock.py`
  invokes `tests/torchrun/run_lock.py` on a single node. Check the wrapper's topology
  before running. Keep real FSDP/DTensor internals intact and isolate pure logic for CPU
  tests.
- Prefer `test_<what>_<condition>_<expected>`, `tmp_path`, `monkeypatch` and
  `pytest.mark.asyncio` for async tests. Use `torch.testing.assert_close` with explicit
  tolerances for numerical results. Release owned resources even on failure.
