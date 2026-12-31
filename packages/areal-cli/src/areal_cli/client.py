# SPDX-License-Identifier: Apache-2.0

"""High-level pure-CPU Python SDK for submitting and managing AReaL runs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from areal_cli.config import build_submit_spec
from areal_cli.ray_client import (
    TERMINAL_STATUSES,
    RayJobsClient,
    RunInfo,
    SubmitResult,
    follow_local_log,
    read_local_log_tail,
)


@dataclass(frozen=True)
class LogLocation:
    """Resolved log paths and selected log source for a run."""

    job_id: str
    log_dir: str | None
    main_log: str | None
    source: str  # "local" | "ray"

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "log_dir": self.log_dir,
            "main_log": self.main_log,
            "source": self.source,
        }


class ArealClient:
    """Pure-CPU client for submitting and monitoring AReaL training jobs on Ray."""

    def __init__(
        self,
        ray_address: str | None = None,
        *,
        timeout: float = 30.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._ray = RayJobsClient(
            ray_address=ray_address,
            timeout=timeout,
            http_client=http_client,
        )

    @property
    def ray_address(self) -> str:
        return self._ray.ray_address

    def close(self) -> None:
        self._ray.close()

    def __enter__(self) -> ArealClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def submit_run(
        self,
        script: str | Path,
        *,
        config: str | Path,
        overrides: list[str] | tuple[str, ...] | None = None,
        env_vars: dict[str, str] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> SubmitResult:
        """Submit an AReaL training script to the Ray cluster."""
        spec = build_submit_spec(
            script=script,
            config=config,
            overrides=overrides,
            env_vars=env_vars,
            extra_metadata=metadata,
        )
        return self._ray.submit_job(spec)

    def list_runs(self, *, status: str | None = None) -> list[RunInfo]:
        """List runs registered on the Ray cluster (newest first)."""
        return self._ray.list_jobs(status=status)

    def get_run(self, job_id: str) -> RunInfo:
        """Fetch status and AReaL metadata for a single run."""
        return self._ray.get_job(job_id)

    def stop_run(self, job_id: str) -> RunInfo:
        """Request termination of a running job and return updated status."""
        return self._ray.stop_job(job_id)

    def resolve_log_location(self, job_id: str) -> LogLocation:
        """Determine the experiment log directory, ``main.log`` path, and reading source.

        When ``main.log`` is locally accessible on shared storage (e.g. CPFS/NFS),
        selects ``source="local"`` for fast reverse-seek tailing. Otherwise falls
        back to ``source="ray"`` (Ray Dashboard stream filtered to driver output).
        """
        info = self.get_run(job_id)
        if info.main_log and Path(info.main_log).is_file():
            return LogLocation(
                job_id=job_id,
                log_dir=info.log_dir,
                main_log=info.main_log,
                source="local",
            )
        return LogLocation(
            job_id=job_id,
            log_dir=info.log_dir,
            main_log=info.main_log,
            source="ray",
        )

    def stream_logs(
        self,
        job_id: str,
        *,
        lines: int = 200,
        follow: bool = False,
    ) -> tuple[LogLocation, Iterator[str]]:
        """Resolve log paths and return an iterator over ``main.log`` lines."""
        location = self.resolve_log_location(job_id)
        if location.source == "local" and location.main_log:
            if follow:
                return location, follow_local_log(
                    location.main_log,
                    lines=lines,
                    is_done=lambda: (
                        self.get_run(job_id).status.upper() in TERMINAL_STATUSES
                    ),
                )
            return location, iter(read_local_log_tail(location.main_log, lines=lines))

        return location, self._ray.stream_remote_logs(
            job_id,
            lines=lines,
            follow=follow,
        )

    def get_logs(
        self,
        job_id: str,
        *,
        lines: int = 200,
    ) -> tuple[LogLocation, list[str]]:
        """Return resolved log paths and the last *lines* lines of ``main.log``."""
        location, stream = self.stream_logs(job_id, lines=lines, follow=False)
        return location, list(stream)
