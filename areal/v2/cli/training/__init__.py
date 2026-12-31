# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from pathlib import Path

import click

from areal.v2.cli.training.commands.run import run_cmd


def _register_remote_train_commands(train_group: click.Group) -> None:
    """Attach remote Ray job commands from ``areal_cli`` when available."""
    try:
        from areal_cli.commands import register_train_commands
    except ImportError:
        local_src = (
            Path(__file__).resolve().parents[4] / "packages" / "areal-cli" / "src"
        )
        if not local_src.is_dir():
            return
        local_src_str = str(local_src)
        inserted = local_src_str not in sys.path
        if inserted:
            sys.path.insert(0, local_src_str)
        try:
            from areal_cli.commands import register_train_commands
        except ImportError:
            if inserted and local_src_str in sys.path:
                sys.path.remove(local_src_str)
            return
    register_train_commands(train_group)


@click.group(help="Run and manage AReaL training experiments.")
def train() -> None:
    pass


train.add_command(run_cmd)
_register_remote_train_commands(train)
