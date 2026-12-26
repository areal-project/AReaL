# SPDX-License-Identifier: Apache-2.0

"""Pure-CPU Ray Dashboard Jobs API client and main.log reader."""

from __future__ import annotations

import os
import re
import time
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from areal_cli.config import (
    META_CHECKPOINT_DIR,
    META_CONFIG,
    META_EXPERIMENT_NAME,
    META_LOG_DIR,
    META_MAIN_LOG,
    META_MANAGED,
    META_SCRIPT,
    META_TRIAL_NAME,
    SubmitSpec,
    resolve_ray_address,
)

# ANSI escape sequence prefix stripped when checking Ray worker actor prefixes.
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# AReaL's RayScheduler spawns worker processes inside RayWorkerProcessLauncher actors.
_RAY_WORKER_LINE_RE = re.compile(r"^\s*\(RayWorkerProcessLauncher\b")

TERMINAL_STATUSES = frozenset({"SUCCEEDED", "FAILED", "STOPPED"})


class ArealCLIError(RuntimeError):
    """Base error for areal-cli operations."""


class RayConnectionError(ArealCLIError):
    """Raised when the Ray Dashboard cannot be reached."""


class RayAPIError(ArealCLIError):
    """Raised when the Ray Dashboard returns an unexpected HTTP error."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Ray Dashboard API error (HTTP {status_code}): {message}")
        self.status_code = status_code
        self.message = message


class RunNotFoundError(RayAPIError):
    """Raised when a requested Ray job ID does not exist."""


@dataclass(frozen=True)
class SubmitResult:
    """Result returned by submitting a job to Ray."""

    job_id: str
    ray_address: str
    entrypoint: str
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def log_dir(self) -> str | None:
        return self.metadata.get(META_LOG_DIR)

    @property
    def main_log(self) -> str | None:
        return self.metadata.get(META_MAIN_LOG)

    @property
    def checkpoint_dir(self) -> str | None:
        return self.metadata.get(META_CHECKPOINT_DIR)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "ray_address": self.ray_address,
            "entrypoint": self.entrypoint,
            "log_dir": self.log_dir,
            "main_log": self.main_log,
            "checkpoint_dir": self.checkpoint_dir,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class RunInfo:
    """Normalized view of a Ray Job and its AReaL metadata."""

    job_id: str
    status: str
    entrypoint: str
    message: str = ""
    start_time_ms: int | None = None
    end_time_ms: int | None = None
    job_type: str = "SUBMISSION"
    metadata: dict[str, str] = field(default_factory=dict)
    runtime_env: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_ray_dict(cls, raw: dict[str, Any]) -> RunInfo:
        job_id = str(raw.get("submission_id") or raw.get("job_id") or "")
        meta_raw = raw.get("metadata") or {}
        metadata = (
            {str(k): str(v) for k, v in meta_raw.items()}
            if isinstance(meta_raw, dict)
            else {}
        )
        runtime_env = raw.get("runtime_env") or {}
        if not isinstance(runtime_env, dict):
            runtime_env = {}
        return cls(
            job_id=job_id,
            status=str(raw.get("status") or "UNKNOWN"),
            entrypoint=str(raw.get("entrypoint") or ""),
            message=str(raw.get("message") or ""),
            start_time_ms=_as_optional_int(raw.get("start_time")),
            end_time_ms=_as_optional_int(raw.get("end_time")),
            job_type=str(raw.get("type") or "SUBMISSION"),
            metadata=metadata,
            runtime_env=runtime_env,
        )

    @property
    def is_areal_managed(self) -> bool:
        return self.metadata.get(META_MANAGED) == "true"

    @property
    def experiment_name(self) -> str | None:
        return self.metadata.get(META_EXPERIMENT_NAME)

    @property
    def trial_name(self) -> str | None:
        return self.metadata.get(META_TRIAL_NAME)

    @property
    def script(self) -> str | None:
        return self.metadata.get(META_SCRIPT)

    @property
    def config_path(self) -> str | None:
        return self.metadata.get(META_CONFIG)

    @property
    def log_dir(self) -> str | None:
        return self.metadata.get(META_LOG_DIR)

    @property
    def main_log(self) -> str | None:
        if META_MAIN_LOG in self.metadata:
            return self.metadata[META_MAIN_LOG]
        if self.log_dir:
            return f"{self.log_dir.rstrip('/')}/main.log"
        return None

    @property
    def checkpoint_dir(self) -> str | None:
        return self.metadata.get(META_CHECKPOINT_DIR)

    @property
    def start_time_iso(self) -> str | None:
        return _format_ms_iso(self.start_time_ms)

    @property
    def end_time_iso(self) -> str | None:
        return _format_ms_iso(self.end_time_ms)

    @property
    def duration_seconds(self) -> float | None:
        if not self.start_time_ms:
            return None
        end_ms = self.end_time_ms or int(time.time() * 1000)
        return max(0.0, (end_ms - self.start_time_ms) / 1000.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "status": self.status,
            "type": self.job_type,
            "entrypoint": self.entrypoint,
            "message": self.message,
            "script": self.script,
            "config_path": self.config_path,
            "experiment_name": self.experiment_name,
            "trial_name": self.trial_name,
            "log_dir": self.log_dir,
            "main_log": self.main_log,
            "checkpoint_dir": self.checkpoint_dir,
            "start_time": self.start_time_iso,
            "end_time": self.end_time_iso,
            "duration_seconds": (
                round(self.duration_seconds, 2)
                if self.duration_seconds is not None
                else None
            ),
            "metadata": dict(self.metadata),
        }


def _as_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _format_ms_iso(timestamp_ms: int | None) -> str | None:
    if not timestamp_ms:
        return None
    dt = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def is_ray_worker_line(line: str) -> bool:
    """Return True if *line* was forwarded from an AReaL Ray worker launcher actor."""
    cleaned = _ANSI_RE.sub("", line)
    return bool(_RAY_WORKER_LINE_RE.match(cleaned))


def filter_main_log_lines(lines: Iterator[str]) -> Iterator[str]:
    """Keep driver (main.log) lines by dropping RayWorkerProcessLauncher actor lines."""
    for line in lines:
        if not is_ray_worker_line(line):
            yield line


def _read_tail_bytes(
    fh: Any,
    end_pos: int,
    lines: int,
    *,
    chunk_size: int = 65536,
) -> bytes:
    if end_pos <= 0 or lines <= 0:
        return b""
    chunks: list[bytes] = []
    newline_count = 0
    pos = end_pos
    while pos > 0 and newline_count <= lines:
        read_size = min(chunk_size, pos)
        pos -= read_size
        fh.seek(pos)
        data = fh.read(read_size)
        chunks.append(data)
        newline_count += data.count(b"\n")
    return b"".join(reversed(chunks))


def read_local_log_tail(
    path: str | Path,
    lines: int = 200,
    *,
    chunk_size: int = 65536,
) -> list[str]:
    """Read the last *lines* lines of a potentially multi-GB log file in O(N) time."""
    if lines <= 0:
        return []
    file_path = Path(path)
    with file_path.open("rb") as fh:
        end_pos = fh.seek(0, os.SEEK_END)
        raw_bytes = _read_tail_bytes(fh, end_pos, lines, chunk_size=chunk_size)
        if not raw_bytes:
            return []
        text = raw_bytes.decode("utf-8", errors="replace")
        all_lines = text.splitlines()
        return all_lines[-lines:]


def follow_local_log(
    path: str | Path,
    *,
    lines: int = 200,
    poll_interval: float = 0.25,
    is_done: Callable[[], bool] | None = None,
    status_poll_interval: float = 2.0,
) -> Iterator[str]:
    """Yield the trailing *lines* from *path* and continue streaming appended lines.

    Opens the file once so no lines written between tailing and following are skipped.
    When *is_done* is provided, exits after EOF once the job reaches a terminal state.
    """
    file_path = Path(path)
    with file_path.open("rb") as fh:
        end_pos = fh.seek(0, os.SEEK_END)
        buffer = b""
        if end_pos > 0:
            if lines > 0:
                raw_bytes = _read_tail_bytes(fh, end_pos, lines)
                if raw_bytes.endswith(b"\n"):
                    complete_bytes = raw_bytes
                else:
                    last_nl = raw_bytes.rfind(b"\n")
                    if last_nl == -1:
                        complete_bytes = b""
                        buffer = raw_bytes
                    else:
                        complete_bytes = raw_bytes[: last_nl + 1]
                        buffer = raw_bytes[last_nl + 1 :]
                if complete_bytes:
                    tail_lines = complete_bytes.decode(
                        "utf-8", errors="replace"
                    ).splitlines()
                    yield from tail_lines[-lines:]
            fh.seek(end_pos)

        last_status_check = time.monotonic() - status_poll_interval
        while True:
            chunk = fh.read(65536)
            if chunk:
                buffer += chunk
                while b"\n" in buffer:
                    raw_line, buffer = buffer.split(b"\n", 1)
                    yield raw_line.decode("utf-8", errors="replace").rstrip("\r")
                continue

            if is_done is not None:
                now = time.monotonic()
                if now - last_status_check >= status_poll_interval:
                    last_status_check = now
                    if is_done():
                        final_chunk = fh.read()
                        if final_chunk:
                            buffer += final_chunk
                            while b"\n" in buffer:
                                raw_line, buffer = buffer.split(b"\n", 1)
                                yield raw_line.decode("utf-8", errors="replace").rstrip(
                                    "\r"
                                )
                        if buffer:
                            yield buffer.decode("utf-8", errors="replace").rstrip("\r")
                        return

            try:
                current_size = file_path.stat().st_size
            except FileNotFoundError:
                time.sleep(poll_interval)
                continue
            if current_size < fh.tell():
                fh.seek(0)
                buffer = b""
            time.sleep(poll_interval)


class RayJobsClient:
    """Thin HTTP/WebSocket wrapper for the Ray Dashboard Jobs API (``/api/jobs/``)."""

    def __init__(
        self,
        ray_address: str | None = None,
        *,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.ray_address = resolve_ray_address(ray_address)
        self.timeout = timeout
        self._owns_client = http_client is None
        self._http = http_client or httpx.Client(
            base_url=self.ray_address,
            timeout=timeout,
        )

    def close(self) -> None:
        if self._owns_client:
            self._http.close()

    def __enter__(self) -> RayJobsClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
    ) -> Any:
        try:
            response = self._http.request(method, path, json=json_body)
        except httpx.HTTPError as exc:
            raise RayConnectionError(
                f"Failed to connect to Ray Dashboard at {self.ray_address}: {exc}"
            ) from exc

        if response.status_code == 404:
            raise RunNotFoundError(404, _extract_error_text(response))
        if response.status_code >= 400:
            raise RayAPIError(response.status_code, _extract_error_text(response))

        if not response.content:
            return {}
        return response.json()

    def submit_job(self, spec: SubmitSpec) -> SubmitResult:
        data = self._request("POST", "/api/jobs/", json_body=spec.to_ray_payload())
        job_id = str(data.get("submission_id") or "")
        return SubmitResult(
            job_id=job_id,
            ray_address=self.ray_address,
            entrypoint=spec.entrypoint,
            metadata=dict(spec.metadata),
        )

    def list_jobs(self, *, status: str | None = None) -> list[RunInfo]:
        raw_jobs = self._request("GET", "/api/jobs/")
        if not isinstance(raw_jobs, list):
            raise RayAPIError(
                200, f"Expected list from /api/jobs/, got {type(raw_jobs)}"
            )

        runs = [
            RunInfo.from_ray_dict(item) for item in raw_jobs if isinstance(item, dict)
        ]
        if status:
            target = status.upper()
            runs = [r for r in runs if r.status.upper() == target]

        runs.sort(key=lambda r: r.start_time_ms or 0, reverse=True)
        return runs

    def get_job(self, job_id: str) -> RunInfo:
        data = self._request("GET", f"/api/jobs/{job_id}")
        if not isinstance(data, dict):
            raise RayAPIError(
                200, f"Expected dict from /api/jobs/{job_id}, got {type(data)}"
            )
        return RunInfo.from_ray_dict(data)

    def stop_job(self, job_id: str) -> RunInfo:
        self._request("POST", f"/api/jobs/{job_id}/stop")
        return self.get_job(job_id)

    def get_job_logs_http(self, job_id: str) -> str:
        data = self._request("GET", f"/api/jobs/{job_id}/logs")
        if not isinstance(data, dict):
            return ""
        return str(data.get("logs") or "")

    def stream_remote_logs(
        self,
        job_id: str,
        *,
        lines: int = 200,
        follow: bool = False,
        ws_idle_timeout: float = 0.5,
    ) -> Iterator[str]:
        """Stream job logs from Ray Dashboard, keeping only driver (main.log) lines."""
        if not follow:
            if lines <= 0:
                return
            full_text = self.get_job_logs_http(job_id)
            filtered = list(filter_main_log_lines(iter(full_text.splitlines())))
            yield from filtered[-lines:]
            return

        ws_url = _to_ws_url(self.ray_address, f"/api/jobs/{job_id}/logs/tail")
        try:
            from websockets.exceptions import ConnectionClosed, WebSocketException
            from websockets.sync.client import connect as ws_connect
        except ImportError:
            yield from self._fallback_http_logs(job_id, lines=lines, follow=True)
            return

        ring: deque[str] = deque(maxlen=max(lines, 0))
        pending = ""
        closed = False

        try:
            with ws_connect(ws_url, open_timeout=self.timeout, max_size=None) as ws:
                deadline = time.monotonic() + max(ws_idle_timeout, 0.0)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    try:
                        chunk = ws.recv(timeout=remaining)
                    except TimeoutError:
                        break
                    except ConnectionClosed:
                        closed = True
                        break

                    text = (
                        chunk.decode("utf-8", errors="replace")
                        if isinstance(chunk, bytes)
                        else str(chunk)
                    )
                    pending, complete = _split_lines(pending + text)
                    for line in filter_main_log_lines(iter(complete)):
                        ring.append(line)

                if closed and pending:
                    for line in filter_main_log_lines(iter([pending])):
                        ring.append(line)
                    pending = ""

                yield from ring
                ring.clear()

                if closed:
                    return

                while True:
                    try:
                        chunk = ws.recv()
                    except ConnectionClosed:
                        break
                    text = (
                        chunk.decode("utf-8", errors="replace")
                        if isinstance(chunk, bytes)
                        else str(chunk)
                    )
                    pending, complete = _split_lines(pending + text)
                    yield from filter_main_log_lines(iter(complete))

                if pending:
                    yield from filter_main_log_lines(iter([pending]))
        except (OSError, WebSocketException) as exc:
            status_code = getattr(getattr(exc, "response", None), "status_code", None)
            if status_code == 404:
                raise RunNotFoundError(404, f"Job {job_id!r} not found") from exc
            raise RayConnectionError(
                f"Failed to stream logs from Ray Dashboard at {ws_url}: {exc}"
            ) from exc

    def _fallback_http_logs(
        self,
        job_id: str,
        *,
        lines: int,
        follow: bool,
        poll_interval: float = 1.0,
    ) -> Iterator[str]:
        full_text = self.get_job_logs_http(job_id)
        emitted_len = len(full_text)
        pending, complete = _split_lines(full_text)

        if not follow:
            if lines <= 0:
                return
            all_lines = complete + ([pending] if pending else [])
            filtered = list(filter_main_log_lines(iter(all_lines)))
            yield from filtered[-lines:]
            return

        if lines > 0 and complete:
            filtered = list(filter_main_log_lines(iter(complete)))
            yield from filtered[-lines:]

        while True:
            time.sleep(poll_interval)
            info = self.get_job(job_id)
            updated = self.get_job_logs_http(job_id)
            if len(updated) > emitted_len:
                delta = updated[emitted_len:]
                emitted_len = len(updated)
                pending, complete = _split_lines(pending + delta)
                yield from filter_main_log_lines(iter(complete))
            if info.status.upper() in TERMINAL_STATUSES:
                if pending:
                    yield from filter_main_log_lines(iter([pending]))
                return


def _to_ws_url(http_base: str, path: str) -> str:
    if http_base.startswith("https://"):
        ws_base = "wss://" + http_base[len("https://") :]
    elif http_base.startswith("http://"):
        ws_base = "ws://" + http_base[len("http://") :]
    else:
        ws_base = f"ws://{http_base}"
    return f"{ws_base.rstrip('/')}{path}"


def _split_lines(buffer: str) -> tuple[str, list[str]]:
    if "\n" not in buffer:
        return buffer, []
    parts = buffer.split("\n")
    return parts[-1], parts[:-1]


def _extract_error_text(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            for key in ("msg", "message", "detail", "error"):
                if payload.get(key):
                    return str(payload[key])
    except ValueError:
        pass
    return response.text.strip() or response.reason_phrase
