# SPDX-License-Identifier: Apache-2.0

"""Reusable Click commands for ``areal train {submit,list,info,logs,stop}``."""

from __future__ import annotations

import json
from typing import Any

import click

from areal_cli.client import ArealClient, LogLocation
from areal_cli.config import DEFAULT_RAY_ADDRESS, ENV_RAY_ADDRESS, parse_env_pairs
from areal_cli.ray_client import ArealCLIError


def _resolve_ray_address(ctx: click.Context, value: str | None) -> str | None:
    if value is not None:
        return value
    obj = ctx.obj if isinstance(ctx.obj, dict) else {}
    return obj.get("ray_address")


def _emit_json(payload: Any) -> None:
    click.echo(json.dumps(payload, indent=2, ensure_ascii=False))


def _print_log_header(location: LogLocation) -> None:
    log_dir = location.log_dir or "(unknown)"
    main_log = location.main_log or "(unknown)"
    source_desc = (
        "local main.log"
        if location.source == "local"
        else "ray dashboard (driver / main.log only)"
    )
    click.echo(f"Log dir : {log_dir}", err=True)
    click.echo(f"Main log: {main_log}  [source: {source_desc}]", err=True)


def _ray_address_option(func: Any) -> Any:
    return click.option(
        "--ray-address",
        default=None,
        help=(
            f"Ray Dashboard HTTP address (env: {ENV_RAY_ADDRESS}, "
            f"default: {DEFAULT_RAY_ADDRESS})."
        ),
    )(func)


def build_submit_command() -> click.Command:
    @click.command(
        name="submit",
        help=(
            "Submit an AReaL training script to a Ray cluster.\n\n"
            "Example:\n\n"
            "  areal train submit examples/math/gsm8k_rl.py "
            "--config examples/math/gsm8k_grpo.yaml "
            "scheduler.type=ray experiment_name=e1 trial_name=t1"
        ),
        context_settings={"ignore_unknown_options": True},
    )
    @click.argument("script")
    @click.option(
        "-c",
        "--config",
        "config_path",
        required=True,
        help="Path to the experiment YAML config.",
    )
    @click.option(
        "--env",
        "env_pairs",
        multiple=True,
        help="Environment variable KEY=VALUE for runtime_env (repeatable).",
    )
    @_ray_address_option
    @click.argument("overrides", nargs=-1, type=click.UNPROCESSED)
    @click.pass_context
    def submit_cmd(
        ctx: click.Context,
        script: str,
        config_path: str,
        env_pairs: tuple[str, ...],
        ray_address: str | None,
        overrides: tuple[str, ...],
    ) -> None:
        addr = _resolve_ray_address(ctx, ray_address)
        try:
            env_vars = parse_env_pairs(env_pairs)
            with ArealClient(addr) as client:
                result = client.submit_run(
                    script,
                    config=config_path,
                    overrides=list(overrides),
                    env_vars=env_vars or None,
                )
        except (ValueError, ArealCLIError) as exc:
            raise click.ClickException(str(exc)) from exc

        _emit_json(result.to_dict())

    return submit_cmd


def build_list_command() -> click.Command:
    @click.command(name="list", help="List training jobs on the Ray cluster.")
    @click.option(
        "--status",
        default=None,
        help="Filter by Ray job status (e.g. RUNNING, SUCCEEDED, FAILED, STOPPED).",
    )
    @_ray_address_option
    @click.pass_context
    def list_cmd(
        ctx: click.Context,
        status: str | None,
        ray_address: str | None,
    ) -> None:
        addr = _resolve_ray_address(ctx, ray_address)
        try:
            with ArealClient(addr) as client:
                runs = client.list_runs(status=status)
        except (ValueError, ArealCLIError) as exc:
            raise click.ClickException(str(exc)) from exc

        _emit_json([r.to_dict() for r in runs])

    return list_cmd


def build_info_command() -> click.Command:
    @click.command(
        name="info",
        help="Show status, entrypoint, log directory, and checkpoint path for a job.",
    )
    @click.argument("job_id")
    @_ray_address_option
    @click.pass_context
    def info_cmd(
        ctx: click.Context,
        job_id: str,
        ray_address: str | None,
    ) -> None:
        addr = _resolve_ray_address(ctx, ray_address)
        try:
            with ArealClient(addr) as client:
                info = client.get_run(job_id)
        except (ValueError, ArealCLIError) as exc:
            raise click.ClickException(str(exc)) from exc

        _emit_json(info.to_dict())

    return info_cmd


def build_logs_command() -> click.Command:
    @click.command(
        name="logs",
        help="Show main.log output and log directory path for a training job.",
    )
    @click.argument("job_id")
    @click.option(
        "-n",
        "--lines",
        type=int,
        default=200,
        show_default=True,
        help="Number of trailing lines to show.",
    )
    @click.option(
        "-f",
        "--follow",
        is_flag=True,
        help="Follow appended log output in real time.",
    )
    @_ray_address_option
    @click.pass_context
    def logs_cmd(
        ctx: click.Context,
        job_id: str,
        lines: int,
        follow: bool,
        ray_address: str | None,
    ) -> None:
        addr = _resolve_ray_address(ctx, ray_address)
        try:
            with ArealClient(addr) as client:
                location, stream = client.stream_logs(
                    job_id,
                    lines=lines,
                    follow=follow,
                )
                _print_log_header(location)
                for line in stream:
                    click.echo(line)
        except KeyboardInterrupt:
            return
        except (ValueError, ArealCLIError) as exc:
            raise click.ClickException(str(exc)) from exc

    return logs_cmd


def build_stop_command() -> click.Command:
    @click.command(name="stop", help="Stop a running training job on the Ray cluster.")
    @click.argument("job_id")
    @_ray_address_option
    @click.pass_context
    def stop_cmd(
        ctx: click.Context,
        job_id: str,
        ray_address: str | None,
    ) -> None:
        addr = _resolve_ray_address(ctx, ray_address)
        try:
            with ArealClient(addr) as client:
                info = client.stop_run(job_id)
        except (ValueError, ArealCLIError) as exc:
            raise click.ClickException(str(exc)) from exc

        _emit_json(info.to_dict())

    return stop_cmd


def register_train_commands(train_group: click.Group) -> click.Group:
    """Attach remote Ray job commands onto an ``areal train`` Click group."""
    for builder in (
        build_submit_command,
        build_list_command,
        build_info_command,
        build_logs_command,
        build_stop_command,
    ):
        cmd = builder()
        if cmd.name and cmd.name not in train_group.commands:
            train_group.add_command(cmd)
    return train_group
