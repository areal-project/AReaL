# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import urllib.error
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from examples.arena.rl.qwen38_27b import cleanup_arena


def _launcher_source():
    recipe = (
        Path(__file__).resolve().parents[3]
        / "examples/arena/rl/qwen38_27b/train.sbatch"
    )
    return recipe.read_text()


@pytest.mark.parametrize(
    "registration,alias,status_code",
    [
        ("Registered Arena LLM proxy: model_name={alias},", "stream-areal-owned", 200),
        (
            "Registered worker-scoped Arena session gateway: model_id={alias},",
            "stream-areal-session-0123456789abcdef",
            200,
        ),
        ("Registered Arena LLM proxy: model_name={alias},", "stream-areal-owned", 404),
        ("Registered Arena LLM proxy: model_name={alias},", "stream-areal-owned", 409),
        (
            "Registered worker-scoped Arena session gateway: model_id={alias},",
            "stream-areal-session-0123456789abcdef",
            503,
        ),
        ("Registered Arena LLM proxy: model_name={alias},", "stream-areal-owned", None),
    ],
    ids=[
        "gateway",
        "session-gateway",
        "missing-job",
        "terminal-job",
        "api-error",
        "dry-run",
    ],
)
def test_cleanup_cancels_only_recorded_models_across_streams(
    tmp_path, monkeypatch, registration, alias, status_code
):
    """Only aliases registered by this trial can select jobs in its Streams."""
    manifest = tmp_path / "arena-streams-123.json"
    manifest.write_text(json.dumps({"stream_ids": ["one", "two", "three"]}))
    log = tmp_path / "rollout.log"
    foreign_alias = "stream-areal-session-abcdef0123456789"
    log.write_text(
        registration.format(alias=alias) + "\n"
        f"Using Arena session gateway route: model_id={foreign_alias},\n"
    )
    for key, value in {
        "ARENA_CANCEL_ROLLOUT_LOG": str(log),
        "QWEN_CLEANUP_STREAMS_MANIFEST": str(manifest),
        "ARENA_OPENAPI_BASE": "https://example.invalid",
        "ARENA_OPENAPI_TOKEN": "test-placeholder",
        "EXPERIMENT_ROOT": str(tmp_path),
        "SLURM_JOB_ID": "test",
        "ARENA_CANCEL_DRY_RUN": "1" if status_code is None else "0",
    }.items():
        monkeypatch.setenv(key, value)
    seen, cancelled = set(), set()

    class Response:
        status = 200

        def __init__(self, payload):
            self.payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(self.payload).encode()

    def urlopen(request, timeout):
        parsed = urlparse(request.full_url)
        if request.method == "POST":
            cancelled.add(parsed.path.split("/")[-2])
            if status_code >= 400:
                raise urllib.error.HTTPError(
                    request.full_url, status_code, "cancel failed", {}, None
                )
            return Response({})
        stream = parsed.path.split("/")[-2]
        query = parse_qs(parsed.query)
        status = query["status"][0]
        seen.add((stream, status))
        if status != "RUNNING":
            return Response({"items": [], "total": 0})
        return Response(
            {
                "items": [
                    {
                        "job": {
                            "job_id": f"{stream}-owned",
                            "model": {"model_name": alias},
                        }
                    },
                    {
                        "job": {
                            "job_id": f"{stream}-foreign",
                            "model": {"model_name": foreign_alias},
                        }
                    },
                ],
                "total": 2,
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    assert cleanup_arena.main() == int(status_code == 503)
    assert len(seen) == 12
    audit = json.loads((tmp_path / "arena-cancel-test.json").read_text())
    assert audit["selected"] == 3
    assert audit["failed"] == (3 if status_code == 503 else 0)
    owned = {"one-owned", "two-owned", "three-owned"}
    assert {result["job_id"] for result in audit["results"]} == owned
    if status_code is None:
        assert not cancelled
        assert audit["remaining"] == 3
        assert all(result["dry_run"] for result in audit["results"])
    else:
        assert cancelled == owned
        assert {result["status"] for result in audit["results"]} == {status_code}


def test_missing_stream_refuses_cleanup(tmp_path, monkeypatch):
    manifest, log = tmp_path / "arena-streams-123.json", tmp_path / "rollout.log"
    log.write_text("model_name=stream-areal-owned\n")
    monkeypatch.setenv("ARENA_CANCEL_ROLLOUT_LOG", str(log))
    monkeypatch.setenv("QWEN_CLEANUP_STREAMS_MANIFEST", str(manifest))
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *a, **k: pytest.fail("unexpected request")
    )
    with pytest.raises(RuntimeError, match="Cannot identify"):
        cleanup_arena.main()


def test_afterany_cleans_slurm_children_when_arena_cleanup_fails(tmp_path):
    """Try each recorded Slurm child and surface both cleanup failures."""
    source = _launcher_source()
    start = source.index("cancel_arena_children()")
    end = source.index("# Slurm tools", start)
    log = tmp_path / "logs/owner/example/trial/rollout.log"
    log.parent.mkdir(parents=True)
    log.write_text("populated\n")
    result = subprocess.run(
        [
            "bash",
            "-c",
            """set -euo pipefail
QWEN_CLEANUP_ONLY=1
QWEN_EXPERIMENT_NAME=example
QWEN_ARENA_TRIAL=trial
QWEN_RUN_USER=owner
QWEN_ARENA_OUTPUT=$1
QWEN_RECIPE_DIR=/test/recipe
unset QWEN_BATCH_REPLAY_PATH
python3() {
  [[ "$*" == "/test/recipe/cleanup_arena.py" ]] || return 8
  [[ "$ARENA_CANCEL_ROLLOUT_LOG" == "$QWEN_ARENA_OUTPUT/logs/owner/example/trial/rollout.log" ]] || return 9
  return 7
}
id() { printf 'owner\n'; }
squeue() {
  [[ "$*" == "-h -u owner -n example_trial:actor,example_trial:rollout -o %i" ]] || return 8
  printf '123\n456\n'
}
scancel() {
  echo "cancel $1"
  [[ $1 != 123 ]]
}
"""
            + source[start:end],
            "afterany-test",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert result.stdout.splitlines() == ["cancel 123", "cancel 456"]
    assert "Arena status: 7, Slurm status: 1" in result.stderr
