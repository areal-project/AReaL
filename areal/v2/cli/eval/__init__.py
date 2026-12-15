# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
from pathlib import Path

import click


def _register_eval_commands(eval_group: click.Group) -> None:
    """Attach evaluation commands from ``areal_cli`` when available."""
    try:
        from areal_cli.eval_commands import register_eval_commands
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
            from areal_cli.eval_commands import register_eval_commands
        except ImportError:
            if inserted and local_src_str in sys.path:
                sys.path.remove(local_src_str)
            return
    register_eval_commands(eval_group)


@click.group(name="eval", help="Evaluate AReaL EnvBackends against a model endpoint.")
def eval_cmd() -> None:
    pass


_register_eval_commands(eval_cmd)
