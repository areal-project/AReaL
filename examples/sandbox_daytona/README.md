# Daytona sandbox example

This example shows how to use `DaytonaRunner` from plain Python code, such as a reward
function, evaluation script, or data-prep utility.

## Install

```bash
uv sync --extra sandbox
export DAYTONA_API_KEY=your-key
```

## Run

```bash
uv run python examples/sandbox_daytona/reward_example.py
```

## Notes

- `DaytonaRunner` is the synchronous entry point for non-async user code.
- The backend uses the Daytona v2 API (`daytona>=2.20,<3`, `AsyncDaytona().v2`).
  Existing Daytona API keys work unchanged.
- Each runner instance creates one sandbox and keeps it warm across multiple `run()`
  calls. Every `run()` executes in a fresh interpreter context, so no state is shared
  between calls.
- Sandboxes are deleted on `close()` and, at the latest, when `lifetime_seconds`
  (default 3600) expires. The lifetime is wall-clock time and is not extended by
  activity, so raise it for long-lived runners.
- When Daytona has no free capacity, a new sandbox waits in a queue. `create_timeout`
  (default 60 seconds) limits the wait: a sandbox that has not started by then is
  deleted. If it never left the queue, `start()` raises `daytona.v2.QueueTimeoutError`
  and `run()` returns `exit_code=124`. The next `run()` tries again with a new sandbox.
- Without `image` or `snapshot`, sandboxes boot the Daytona platform default image
  (Debian, Python 3.12, no matplotlib). Pass a registry reference
  (`image="python:3.12"`), a `daytona.v2.ImageBuilder` (for example
  `ImageBuilder.debian_slim("3.12").pip_install("matplotlib")`), or the name or id of an
  image that you pulled, built or captured on Daytona v2 (`snapshot=...`).
- Daytona copies v0 snapshots to v2 as images, but as of December 2026 they could not be
  started there yet. Pull or build the image on v2 instead.
- The code interpreter works out of the box, including with `network_block_all=True` on
  stock images such as `python:3.12-slim`, `python:3.12`, and `python:3.12-alpine`.
- `resources` takes `daytona.v2.Resources`: `cpu` in cores (1 core = 2 vCPUs),
  `memory_mib` and `disk_mib` in MiB.
- `result.charts` holds the image outputs of a run (for example `plt.show()`) as
  `daytona.v2.InterpreterOutput` objects; `chart.png` is the base64-encoded PNG.
- Runs that exceed their timeout return `exit_code=124`.
- Pass `region=` to choose where sandboxes run.
- SDK 2.x connects to Daytona Cloud only. If you use a self-hosted Daytona or a custom
  API URL, stay on AReaL v2.1.2, which uses SDK 0.x.
