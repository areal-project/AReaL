# SPDX-License-Identifier: Apache-2.0
import click

from .commands.inspect import inspect_cmd
from .commands.run import run_cmd


@click.group(help="Produce and verify data artifacts.")
def data() -> None:
    pass


data.add_command(run_cmd)
data.add_command(inspect_cmd)
