# SPDX-License-Identifier: Apache-2.0

"""Standalone pure-CPU entrypoint for the ``areal`` CLI."""

from __future__ import annotations

import click

from areal_cli import __version__
from areal_cli.commands import register_train_commands
from areal_cli.config import DEFAULT_RAY_ADDRESS, ENV_RAY_ADDRESS


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="AReaL CLI (pure-CPU remote client for Ray training runs).",
)
@click.version_option(__version__, prog_name="areal")
@click.option(
    "--ray-address",
    default=None,
    envvar=ENV_RAY_ADDRESS,
    help=(
        f"Ray Dashboard HTTP address (env: {ENV_RAY_ADDRESS}, "
        f"default: {DEFAULT_RAY_ADDRESS})."
    ),
)
@click.pass_context
def cli(ctx: click.Context, ray_address: str | None) -> None:
    ctx.ensure_object(dict)
    ctx.obj["ray_address"] = ray_address


@click.group(help="Submit, inspect, and manage AReaL training runs.")
def train() -> None:
    pass


register_train_commands(train)
cli.add_command(train)


def _attach_optional_in_cluster_commands() -> None:
    """Expose local ``areal train run`` / ``inf`` / ``agent`` when full ``areal`` is installed.

    Never imports ``areal`` eagerly if it is not installed in a pure-CPU environment.
    """
    try:
        from areal.v2.cli.training.commands.run import run_cmd
    except Exception:
        return

    if "run" not in train.commands:
        train.add_command(run_cmd)

    try:
        from areal.v2.cli.agent import agent
        from areal.v2.cli.inference import inf
    except Exception:
        return

    if "inf" not in cli.commands:
        cli.add_command(inf)
    if "agent" not in cli.commands:
        cli.add_command(agent)


_attach_optional_in_cluster_commands()


if __name__ == "__main__":
    cli()
