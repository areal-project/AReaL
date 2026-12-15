# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import click

from areal.v2.cli.agent import agent
from areal.v2.cli.eval import eval_cmd
from areal.v2.cli.inference import inf
from areal.v2.cli.training import train
from areal.version import __version__


@click.group(
    context_settings={"help_option_names": ["-h", "--help"]},
    help="AReaL operator CLI.",
)
@click.version_option(__version__, prog_name="areal")
@click.option(
    "--ray-address",
    default=None,
    help="Ray Dashboard HTTP address for remote `areal train` commands (env: AREAL_RAY_ADDRESS).",
)
@click.pass_context
def cli(ctx: click.Context, ray_address: str | None) -> None:
    ctx.ensure_object(dict)
    ctx.obj["ray_address"] = ray_address


cli.add_command(agent)
cli.add_command(eval_cmd)
cli.add_command(inf)
cli.add_command(train)
