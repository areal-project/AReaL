# SPDX-License-Identifier: Apache-2.0
"""Cancel Arena tasks registered by this Qwen trial."""

import concurrent.futures
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


# The Slurm host can use an older Python than the training image.
def _registered_models(log_path: Path) -> "set[bytes]":
    model_names = set()
    model_pattern = re.compile(rb"model_name=(stream-areal-[a-z0-9-]+)")
    session_model_pattern = re.compile(
        rb"Registered worker-scoped Arena session gateway: "
        rb"model_id=(stream-areal-session-[0-9a-f]{16}),"
    )
    with log_path.open("rb") as log_file:
        for line in log_file:
            model_names.update(model_pattern.findall(line))
            model_names.update(session_model_pattern.findall(line))
    return model_names


def _resolved_stream_ids(manifest: Path) -> "list[str]":
    try:
        stream_ids = json.loads(manifest.read_text())["stream_ids"]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuntimeError("Cannot identify this controller's Arena Streams") from exc
    if (
        not isinstance(stream_ids, list)
        or not stream_ids
        or any(not isinstance(value, str) or not value.strip() for value in stream_ids)
    ):
        raise RuntimeError("Cannot identify this controller's Arena Streams")
    return sorted(set(stream_ids))


def main() -> int:
    model_names = _registered_models(Path(os.environ["ARENA_CANCEL_ROLLOUT_LOG"]))
    if not model_names:
        print(
            "Arena child cleanup: no registered Arena models in this trial", flush=True
        )
        return 0

    stream_ids = _resolved_stream_ids(Path(os.environ["QWEN_CLEANUP_STREAMS_MANIFEST"]))
    base = os.environ["ARENA_OPENAPI_BASE"].rstrip("/")
    headers = {"Authorization": "Bearer " + os.environ["ARENA_OPENAPI_TOKEN"]}

    def request(method: str, url: str) -> "tuple[int, bytes]":
        req = urllib.request.Request(url, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=15) as response:
            return response.status, response.read()

    def list_status(target: "tuple[str, str]") -> "set[str]":
        stream, status = target
        stream_id = urllib.parse.quote(stream, safe="")
        found = set()
        offset = 0
        while True:
            query = urllib.parse.urlencode(
                {
                    "status": status,
                    "all_experiments": "true",
                    "limit": 1000,
                    "offset": offset,
                }
            )
            url = f"{base}/openapi/v1/streams/{stream_id}/tasks?{query}"
            payload = json.loads(request("GET", url)[1])
            items = payload.get("items", [])
            for item in items:
                job = item.get("job") or {}
                name = (job.get("model") or {}).get("model_name", "")
                if name.encode() in model_names:
                    found.add(job["job_id"])
            offset += len(items)
            if not items or offset >= payload.get("total", 0):
                break
        return found

    def cancel(job_id: str) -> "dict[str, str | int]":
        url = f"{base}/openapi/v1/jobs/{urllib.parse.quote(job_id, safe='')}/cancel"
        try:
            code, _ = request("POST", url)
            return {"job_id": job_id, "status": code}
        except urllib.error.HTTPError as exc:
            return {"job_id": job_id, "status": exc.code}
        except Exception as exc:
            return {"job_id": job_id, "error": type(exc).__name__}

    # Query independent states together so the TERM trap can finish in time.
    targets = (
        (stream, status)
        for stream in stream_ids
        for status in ("PENDING", "RUNNING", "AGGREGATING", "STOPPING")
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        job_ids = sorted(set().union(*pool.map(list_status, targets)))

    dry_run = os.environ.get("ARENA_CANCEL_DRY_RUN") == "1"
    audit = (
        Path(os.environ["EXPERIMENT_ROOT"])
        / f"arena-cancel-{os.environ['SLURM_JOB_ID']}.json"
    )
    if dry_run:
        results = [{"job_id": job_id, "dry_run": True} for job_id in job_ids]
        remaining = len(job_ids)
    else:
        # Preserve the exact target set even if Slurm ends the cleanup mid-flight.
        audit.write_text(json.dumps({"phase": "selected", "job_ids": job_ids}) + "\n")
        with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
            results = list(pool.map(cancel, job_ids))
        # A second full Stream scan can outlive the Slurm TERM grace period.
        # Verify remaining jobs after scancel from outside the batch job.
        remaining = None
    # A selected job can disappear (404) or finish (409) before cancellation.
    # Keep the actual cancel status in the audit, as in ArenaClient.
    failed = sum(
        "error" in result
        or (
            "status" in result
            and result["status"] not in (404, 409)
            and not 200 <= result["status"] < 300
        )
        for result in results
    )
    audit.write_text(
        json.dumps(
            {
                "selected": len(job_ids),
                "failed": failed,
                "remaining": remaining,
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Arena child cleanup: selected={len(job_ids)} failed={failed} "
        f"remaining={remaining if remaining is not None else 'unverified'} audit={audit}",
        flush=True,
    )
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
