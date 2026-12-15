# SPDX-License-Identifier: Apache-2.0

"""Standalone pure-CPU entrypoint for the ``areal`` CLI."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

import click

from areal_cli import __version__
from areal_cli.commands import register_train_commands
from areal_cli.config import DEFAULT_RAY_ADDRESS, ENV_RAY_ADDRESS
from areal_cli.eval_commands import register_eval_commands


def _has_full_areal() -> bool:
    """Check whether full ``areal`` is importable without importing it."""
    try:
        spec = importlib.util.find_spec("areal")
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
    if spec is None or not spec.submodule_search_locations:
        return False
    return any(
        (Path(loc) / "v2" / "cli").is_dir() for loc in spec.submodule_search_locations
    )


class _LazyGroup(click.Group):
    """Click group that lazily imports optional in-cluster ``areal`` subcommands.

    Never imports ``areal`` (or ``torch`` / ``ray``) when running pure-CPU remote
    commands such as ``areal train submit|list|info|logs|stop``.
    """

    def __init__(
        self,
        *args: Any,
        lazy_subcommands: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._lazy_subcommands: dict[str, str] = dict(lazy_subcommands or {})

    def list_commands(self, ctx: click.Context) -> list[str]:
        names = set(super().list_commands(ctx))
        if self._lazy_subcommands and _has_full_areal():
            names.update(self._lazy_subcommands)
        return sorted(names)

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        cmd = super().get_command(ctx, cmd_name)
        if cmd is not None:
            return cmd
        target = self._lazy_subcommands.get(cmd_name)
        if target is None or not _has_full_areal():
            return None
        mod_path, attr_name = target.split(":", 1)
        try:
            module = importlib.import_module(mod_path)
            loaded = getattr(module, attr_name)
        except Exception:
            return None
        if isinstance(loaded, click.Command):
            return loaded
        return None


@click.group(
    cls=_LazyGroup,
    lazy_subcommands={
        "agent": "areal.v2.cli.agent:agent",
        "inf": "areal.v2.cli.inference:inf",
    },
    context_settings={"help_option_names": ["-h", "--help"]},
    help="AReaL CLI (pure-CPU remote client for Ray training runs).",
)
@click.version_option(__version__, prog_name="areal")
@click.option(
    "--ray-address",
    default=None,
    help=(
        f"Ray Dashboard HTTP address (env: {ENV_RAY_ADDRESS}, "
        f"default: {DEFAULT_RAY_ADDRESS})."
    ),
)
@click.pass_context
def cli(ctx: click.Context, ray_address: str | None) -> None:
    ctx.ensure_object(dict)
    ctx.obj["ray_address"] = ray_address


@click.group(
    cls=_LazyGroup,
    lazy_subcommands={"run": "areal.v2.cli.training.commands.run:run_cmd"},
    help="Submit, inspect, and manage AReaL training runs.",
)
def train() -> None:
    pass


register_train_commands(train)
cli.add_command(train)


@click.group(name="eval", help="Evaluate AReaL EnvBackends against a model endpoint.")
def eval_group() -> None:
    pass


register_eval_commands(eval_group)
cli.add_command(eval_group)


if __name__ == "__main__":
    cli()
