# SPDX-License-Identifier: Apache-2.0

"""Focused pure-CPU unit tests for areal-cli (CLI, SDK, config, Ray HTTP, main.log)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest
from areal_cli import commands
from areal_cli.cli import _has_full_areal, cli
from areal_cli.client import ArealClient
from areal_cli.config import (
    META_CHECKPOINT_DIR,
    META_FILEROOT,
    META_LOG_DIR,
    META_MAIN_LOG,
    build_entrypoint,
    build_submit_spec,
    resolve_ray_address,
)
from areal_cli.ray_client import (
    RayJobsClient,
    RunNotFoundError,
    filter_main_log_lines,
    follow_local_log,
    is_ray_worker_line,
    read_local_log_tail,
)
from click.testing import CliRunner


def _make_mock_http(handler: Any) -> httpx.Client:
    return httpx.Client(
        base_url="http://ray-head:8265",
        transport=httpx.MockTransport(handler),
    )


def test_resolve_ray_address_normalizes_and_rejects_ray_scheme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AREAL_RAY_ADDRESS", "10.0.0.1:8265/")
    assert resolve_ray_address() == "http://10.0.0.1:8265"
    assert (
        resolve_ray_address("https://ray.internal:8265/") == "https://ray.internal:8265"
    )

    with pytest.raises(ValueError, match="Ray Dashboard HTTP address"):
        resolve_ray_address("ray://10.0.0.1:10001")


def test_build_entrypoint_script_with_overrides() -> None:
    cmd = build_entrypoint(
        "examples/math/gsm8k_rl.py",
        "examples/math/gsm8k_grpo.yaml",
        ["experiment_name=exp1", "trial_name=t 1"],
    )
    assert cmd == (
        "python examples/math/gsm8k_rl.py --config examples/math/gsm8k_grpo.yaml "
        "experiment_name=exp1 'trial_name=t 1'"
    )


def test_build_submit_spec_resolves_paths_with_overrides_and_env_user(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AREAL_REMOTE_USER", "root")
    cfg = tmp_path / "exp.yaml"
    cfg.write_text(
        "\n".join(
            [
                "experiment_name: yaml_exp",
                "trial_name: yaml_trial",
                "cluster:",
                "  fileroot: /storage/experiments",
                "stats_logger:",
                "  fileroot: ${cluster.fileroot}",
            ]
        ),
        encoding="utf-8",
    )

    spec = build_submit_spec(
        script="examples/math/gsm8k_rl.py",
        config=cfg,
        overrides=["trial_name=override_t2", "+actor.lr=1e-6"],
        env_vars={"WANDB_MODE": "offline"},
    )

    assert (
        spec.metadata[META_LOG_DIR]
        == "/storage/experiments/logs/root/yaml_exp/override_t2"
    )
    assert (
        spec.metadata[META_MAIN_LOG]
        == "/storage/experiments/logs/root/yaml_exp/override_t2/main.log"
    )
    assert (
        spec.metadata[META_CHECKPOINT_DIR]
        == "/storage/experiments/checkpoints/root/yaml_exp/override_t2"
    )
    assert spec.runtime_env == {"env_vars": {"WANDB_MODE": "offline"}}


def test_filter_main_log_lines_drops_ray_worker_lines() -> None:
    lines = [
        "(AReaL) 20261201-06:45:43 RLTrainer INFO: step 10 reward=0.72",
        "\x1b[36m(RayWorkerProcessLauncher pid=26935, ip=10.225.68.67)\x1b[0m Waiting for key...",
        "(RayWorkerProcessLauncher pid=26809) sglang noise",
        "Traceback (most recent call last):",
    ]

    assert is_ray_worker_line(lines[1]) is True
    assert is_ray_worker_line(lines[0]) is False
    assert list(filter_main_log_lines(iter(lines))) == [lines[0], lines[3]]


def test_read_local_log_tail_handles_multi_chunk_file(tmp_path: Path) -> None:
    log_file = tmp_path / "main.log"
    content = "\n".join(f"line-{i:04d}" for i in range(500)) + "\n"
    log_file.write_text(content, encoding="utf-8")

    tail = read_local_log_tail(log_file, lines=5, chunk_size=128)
    assert tail == ["line-0495", "line-0496", "line-0497", "line-0498", "line-0499"]


def test_client_submit_list_info_stop_via_mock_ray_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AREAL_REMOTE_USER", "root")
    cfg = tmp_path / "grpo.yaml"
    cfg.write_text(
        "experiment_name: exp_a\ntrial_name: t1\ncluster:\n  fileroot: /mnt/exp\n",
        encoding="utf-8",
    )
    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/jobs/":
            captured_payload.update(json.loads(request.content))
            return httpx.Response(200, json={"submission_id": "raysubmit_001"})
        if request.method == "GET" and request.url.path == "/api/jobs/":
            return httpx.Response(
                200,
                json=[
                    {
                        "submission_id": "raysubmit_001",
                        "status": "RUNNING",
                        "entrypoint": captured_payload.get("entrypoint", ""),
                        "start_time": 1_700_000_000_000,
                        "metadata": captured_payload.get("metadata", {}),
                    },
                    {
                        "submission_id": "other_job",
                        "status": "SUCCEEDED",
                        "entrypoint": "python other.py",
                        "start_time": 1_699_000_000_000,
                        "metadata": {},
                    },
                ],
            )
        if (
            request.method == "POST"
            and request.url.path == "/api/jobs/raysubmit_001/stop"
        ):
            return httpx.Response(200, json={"stopped": True})
        if request.method == "GET" and request.url.path == "/api/jobs/raysubmit_001":
            return httpx.Response(
                200,
                json={
                    "submission_id": "raysubmit_001",
                    "status": "STOPPED",
                    "entrypoint": captured_payload.get("entrypoint", ""),
                    "start_time": 1_700_000_000_000,
                    "end_time": 1_700_000_060_000,
                    "metadata": captured_payload.get("metadata", {}),
                },
            )
        return httpx.Response(404, json={"msg": "not found"})

    with ArealClient(
        "http://ray-head:8265", http_client=_make_mock_http(handler)
    ) as client:
        res = client.submit_run(
            "examples/math/gsm8k_rl.py",
            config=cfg,
            overrides=["total_train_steps=10"],
        )
        assert res.job_id == "raysubmit_001"
        assert res.log_dir == "/mnt/exp/logs/root/exp_a/t1"
        assert res.checkpoint_dir == "/mnt/exp/checkpoints/root/exp_a/t1"

        running = client.list_runs(status="RUNNING")
        assert [r.job_id for r in running] == ["raysubmit_001"]

        stopped = client.stop_run("raysubmit_001")
        assert stopped.status == "STOPPED"
        assert stopped.duration_seconds == 60.0

        with pytest.raises(RunNotFoundError):
            client.get_run("missing_job")


def test_cli_submit_json_and_local_main_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AREAL_REMOTE_USER", "root")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"experiment_name: e1\ntrial_name: t1\ncluster:\n  fileroot: {tmp_path}\n",
        encoding="utf-8",
    )
    log_dir = tmp_path / "logs" / "root" / "e1" / "t1"
    log_dir.mkdir(parents=True)
    (log_dir / "main.log").write_text("step 1\nstep 2\nstep 3\n", encoding="utf-8")

    captured_meta: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/jobs/":
            body = json.loads(request.content)
            captured_meta.update(body["metadata"])
            return httpx.Response(200, json={"submission_id": "job_cli_1"})
        if request.method == "GET" and request.url.path == "/api/jobs/job_cli_1":
            return httpx.Response(
                200,
                json={
                    "submission_id": "job_cli_1",
                    "status": "RUNNING",
                    "entrypoint": f"python examples/math/gsm8k_rl.py --config {cfg}",
                    "metadata": captured_meta,
                },
            )
        return httpx.Response(404, json={"msg": "not found"})

    monkeypatch.setattr(
        commands,
        "ArealClient",
        lambda addr: ArealClient(addr, http_client=_make_mock_http(handler)),
    )
    runner = CliRunner()

    submit_res = runner.invoke(
        cli,
        [
            "train",
            "submit",
            "examples/math/gsm8k_rl.py",
            "--config",
            str(cfg),
            "total_train_steps=5",
        ],
    )
    assert submit_res.exit_code == 0, submit_res.output
    submit_data = json.loads(submit_res.output)
    assert submit_data["job_id"] == "job_cli_1"
    assert submit_data["main_log"] == str(log_dir / "main.log")

    logs_res = runner.invoke(cli, ["train", "logs", "job_cli_1", "-n", "2"])
    assert logs_res.exit_code == 0, logs_res.output
    assert str(log_dir) in logs_res.output
    assert "step 2\nstep 3\n" in logs_res.output


def test_build_submit_spec_remote_missing_config_separate_fileroots_and_bad_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AREAL_REMOTE_USER", "root")

    remote_spec = build_submit_spec(
        script="/cpfs/train.py",
        config="/cpfs/nonexistent_remote.yaml",
        overrides=["experiment_name=e1", "trial_name=t1"],
    )
    assert META_FILEROOT not in remote_spec.metadata
    assert META_LOG_DIR not in remote_spec.metadata
    assert META_MAIN_LOG not in remote_spec.metadata
    assert META_CHECKPOINT_DIR not in remote_spec.metadata

    split_cfg = tmp_path / "split.yaml"
    split_cfg.write_text(
        "\n".join(
            [
                "experiment_name: e2",
                "trial_name: t2",
                "cluster:",
                "  fileroot: /mnt/base",
                "stats_logger:",
                "  fileroot: /mnt/logs_root",
                "saver:",
                "  fileroot: /mnt/ckpt_root",
            ]
        ),
        encoding="utf-8",
    )
    split_spec = build_submit_spec(script="train.py", config=split_cfg)
    assert split_spec.metadata[META_LOG_DIR] == "/mnt/logs_root/logs/root/e2/t2"
    assert (
        split_spec.metadata[META_MAIN_LOG] == "/mnt/logs_root/logs/root/e2/t2/main.log"
    )
    assert (
        split_spec.metadata[META_CHECKPOINT_DIR]
        == "/mnt/ckpt_root/checkpoints/root/e2/t2"
    )

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("experiment_name: [unterminated\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid YAML"):
        build_submit_spec(script="train.py", config=bad_cfg)


def test_stream_remote_logs_non_follow_uses_http_directly_and_handles_zero_lines() -> (
    None
):
    requested_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_paths.append(request.url.path)
        if request.url.path == "/api/jobs/job_1/logs":
            return httpx.Response(
                200,
                json={
                    "logs": (
                        "driver-1\n"
                        "(RayWorkerProcessLauncher pid=1) noise\n"
                        "driver-2\n"
                        "driver-3\n"
                    )
                },
            )
        return httpx.Response(404)

    with RayJobsClient(
        "http://ray-head:8265", http_client=_make_mock_http(handler)
    ) as client:
        assert list(client.stream_remote_logs("job_1", lines=2, follow=False)) == [
            "driver-2",
            "driver-3",
        ]
        assert list(client.stream_remote_logs("job_1", lines=0, follow=False)) == []

    assert requested_paths == ["/api/jobs/job_1/logs"]


def test_stream_remote_logs_follow_bounded_drain_and_no_max_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connect_kwargs: dict[str, Any] = {}

    class _FakeClosed(Exception):
        pass

    class _FakeWS:
        def __init__(self) -> None:
            self._events: list[Any] = [
                "driver-1\n(RayWorkerProcessLauncher pid=1) noise\n",
                "driver-2\n",
                "driver-3\n",
                TimeoutError(),
                "driver-4\n",
            ]
            self._idx = 0

        def __enter__(self) -> _FakeWS:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def recv(self, timeout: float | None = None) -> str:
            if self._idx >= len(self._events):
                raise _FakeClosed()
            event = self._events[self._idx]
            self._idx += 1
            if isinstance(event, BaseException):
                raise event
            return event

    def fake_connect(url: str, **kwargs: Any) -> _FakeWS:
        connect_kwargs.update(kwargs)
        return _FakeWS()

    exc_mod = ModuleType("websockets.exceptions")
    exc_mod.ConnectionClosed = _FakeClosed  # type: ignore[attr-defined]
    exc_mod.WebSocketException = Exception  # type: ignore[attr-defined]
    sync_client_mod = ModuleType("websockets.sync.client")
    sync_client_mod.connect = fake_connect  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "websockets.exceptions", exc_mod)
    monkeypatch.setitem(sys.modules, "websockets.sync.client", sync_client_mod)

    with RayJobsClient("http://ray-head:8265") as client:
        out = list(
            client.stream_remote_logs(
                "job_1",
                lines=2,
                follow=True,
                ws_idle_timeout=1.0,
            )
        )

    assert connect_kwargs.get("max_size") is None
    assert out == ["driver-2", "driver-3", "driver-4"]


def test_has_full_areal_does_not_import_parent_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pkg = tmp_path / "areal"
    (fake_pkg / "v2" / "cli").mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text(
        'raise AssertionError("areal must not be imported during discovery")\n',
        encoding="utf-8",
    )
    monkeypatch.delitem(sys.modules, "areal", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))

    assert _has_full_areal() is True
    assert "areal" not in sys.modules


def test_fallback_http_logs_handles_zero_lines_and_half_line_buffering() -> None:
    poll_count = 0
    log_snapshots = [
        "driver-0\n(RayWorkerProcess",
        "driver-0\n(RayWorkerProcessLauncher pid=9) hidden\ndriver-1\n",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        if request.url.path == "/api/jobs/job_1/logs":
            idx = min(poll_count, len(log_snapshots) - 1)
            return httpx.Response(200, json={"logs": log_snapshots[idx]})
        if request.url.path == "/api/jobs/job_1":
            poll_count += 1
            return httpx.Response(
                200,
                json={"submission_id": "job_1", "status": "SUCCEEDED"},
            )
        return httpx.Response(404)

    with RayJobsClient(
        "http://ray-head:8265", http_client=_make_mock_http(handler)
    ) as client:
        assert list(client._fallback_http_logs("job_1", lines=0, follow=False)) == []
        lines = list(
            client._fallback_http_logs(
                "job_1", lines=10, follow=True, poll_interval=0.0
            )
        )

    assert lines == ["driver-0", "driver-1"]


def test_follow_local_log_keeps_partial_line_and_exits_when_done(
    tmp_path: Path,
) -> None:
    log_file = tmp_path / "main.log"
    log_file.write_text("line-1\nline-2\npart", encoding="utf-8")

    checks = 0

    def is_done() -> bool:
        nonlocal checks
        checks += 1
        if checks == 1:
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write("-3\nline-4\n")
            return False
        return True

    lines = list(
        follow_local_log(
            log_file,
            lines=1,
            poll_interval=0.0,
            is_done=is_done,
            status_poll_interval=0.0,
        )
    )
    assert lines == ["line-2", "part-3", "line-4"]


def test_cli_ray_address_precedence_and_list_info_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AREAL_RAY_ADDRESS", "http://prod-ray:8265")
    seen_addresses: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/api/jobs/":
            return httpx.Response(
                200,
                json=[{"submission_id": "job_1", "status": "RUNNING"}],
            )
        if request.method == "POST" and request.url.path == "/api/jobs/job_1/stop":
            return httpx.Response(200, json={"stopped": True})
        if request.method == "GET" and request.url.path == "/api/jobs/job_1":
            return httpx.Response(
                200,
                json={"submission_id": "job_1", "status": "STOPPED"},
            )
        return httpx.Response(404)

    def fake_client(addr: str | None) -> ArealClient:
        seen_addresses.append(addr)
        return ArealClient(addr, http_client=_make_mock_http(handler))

    monkeypatch.setattr(commands, "ArealClient", fake_client)
    runner = CliRunner()

    # Top-level --ray-address must override AREAL_RAY_ADDRESS env var.
    res_stop = runner.invoke(
        cli,
        ["--ray-address", "http://dev-ray:8265", "train", "stop", "job_1"],
    )
    assert res_stop.exit_code == 0, res_stop.output
    assert json.loads(res_stop.output)["status"] == "STOPPED"

    # Subcommand --ray-address must override top-level --ray-address.
    res_info = runner.invoke(
        cli,
        [
            "--ray-address",
            "http://dev-ray:8265",
            "train",
            "info",
            "job_1",
            "--ray-address",
            "http://sub-ray:8265",
        ],
    )
    assert res_info.exit_code == 0, res_info.output
    assert json.loads(res_info.output)["job_id"] == "job_1"

    # Without CLI --ray-address, passes None so ArealClient falls back to env var.
    res_list = runner.invoke(cli, ["train", "list"])
    assert res_list.exit_code == 0, res_list.output
    assert [r["job_id"] for r in json.loads(res_list.output)] == ["job_1"]

    assert seen_addresses == [
        "http://dev-ray:8265",
        "http://sub-ray:8265",
        None,
    ]
    # Pure-CPU CLI invocation must never eagerly import full `areal`.
    assert "areal" not in sys.modules
