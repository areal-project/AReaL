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
- The backend uses the Daytona v2 API (`daytona>=2.13`, `AsyncDaytona().v2`). Existing
  Daytona API keys work unchanged.
- Each runner instance creates one sandbox and keeps it warm across multiple `run()`
  calls. Every `run()` executes in a fresh interpreter context, so no state is shared
  between calls.
- Sandboxes are deleted on `close()` and, at the latest, when `lifetime_seconds`
  (default 3600) expires. The lifetime is wall-clock time and is not extended by
  activity, so raise it for long-lived runners.
- Without `image` or `snapshot`, sandboxes boot the Daytona platform default image
  (Debian, Python 3.12, no matplotlib). Pass a registry reference
  (`image="python:3.12"`), a `daytona.v2.ImageBuilder` (for example
  `ImageBuilder.debian_slim("3.12").pip_install("ipykernel", "matplotlib")`), or the
  name of a registered Daytona image (`snapshot=...`; Daytona v0 snapshots are available
  as v2 images).
- The interpreter installs `ipykernel` from PyPI on its first run unless the image ships
  it. With `network_block_all=True`, use an image that includes `ipykernel`.
- `resources` takes `daytona.v2.Resources`: CPU in cores (1 core = 2 vCPUs), memory and
  disk in GiB.
- `result.charts` holds the image outputs of a run (for example `plt.show()`) as
  `daytona.v2.InterpreterOutput` objects; `chart.png` is the base64-encoded PNG.
- Runs that exceed their timeout return `exit_code=124`.
- SDK 2.x targets Daytona Cloud and has no API URL or target setting: set
  `DAYTONA_V2_API_URL` to select another endpoint and pass `region=` to choose where
  sandboxes run.
