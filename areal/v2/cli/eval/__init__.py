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
        if local_src.is_dir():
            local_src_str = str(local_src)
            inserted = local_src_str not in sys.path
            if inserted:
                sys.path.insert(0, local_src_str)
            try:
                from areal_cli.eval_commands import register_eval_commands
            except ImportError:
                if inserted and local_src_str in sys.path:
                    sys.path.remove(local_src_str)
                _attach_missing_cli_stub(eval_group)
                return
        else:
            _attach_missing_cli_stub(eval_group)
            return
    register_eval_commands(eval_group)


def _attach_missing_cli_stub(eval_group: click.Group) -> None:
    @click.command(
        name="run",
        context_settings={
            "ignore_unknown_options": True,
            "allow_extra_args": True,
        },
        help="Evaluate an EnvBackend (requires the `areal-cli` package).",
    )
    def _missing_eval_run() -> None:
        raise click.ClickException(
            "`areal eval run` requires the `areal-cli` package. "
            "Install it from a checkout with `pip install ./packages/areal-cli`."
        )

    if "run" not in eval_group.commands:
        eval_group.add_command(_missing_eval_run)


@click.group(name="eval", help="Evaluate AReaL EnvBackends against a model endpoint.")
def eval_cmd() -> None:
    pass


_register_eval_commands(eval_cmd)
