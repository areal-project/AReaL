# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json

import httpx
import pytest
from click.testing import CliRunner

from areal.v2.cli.cli import cli


def test_train_help_contains_local_and_remote_commands() -> None:
    result = CliRunner().invoke(cli, ["train", "--help"])

    assert result.exit_code == 0, result.output
    for cmd in ("run", "submit", "list", "info", "logs", "stop"):
        assert cmd in result.output


def test_top_level_cli_forwards_ray_address_to_train_commands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from areal_cli import commands
    from areal_cli.client import ArealClient

    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/jobs/":
            return httpx.Response(
                200, json=[{"submission_id": "job_1", "status": "RUNNING"}]
            )
        return httpx.Response(404)

    def fake_client(addr: str | None) -> ArealClient:
        seen.append(addr)
        return ArealClient(
            addr,
            http_client=httpx.Client(
                base_url="http://dev-ray:8265",
                transport=httpx.MockTransport(handler),
            ),
        )

    monkeypatch.setenv("AREAL_RAY_ADDRESS", "http://prod-ray:8265")
    monkeypatch.setattr(commands, "ArealClient", fake_client)

    result = CliRunner().invoke(
        cli, ["--ray-address", "http://dev-ray:8265", "train", "list"]
    )
    assert result.exit_code == 0, result.output
    assert [r["job_id"] for r in json.loads(result.output)] == ["job_1"]
    assert seen == ["http://dev-ray:8265"]
