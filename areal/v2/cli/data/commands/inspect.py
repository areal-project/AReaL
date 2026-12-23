# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import click


@click.command(
    name="inspect", help="Check content digests and show lineage and counters."
)
@click.argument(
    "snapshot_dir", type=click.Path(path_type=Path, exists=True, file_okay=False)
)
@click.option("--digest", help="Expected manifest digest from a trusted source.")
def inspect_cmd(snapshot_dir: Path, digest: str | None) -> None:
    from areal.v2.data_engineering import verify_artifact

    try:
        report = verify_artifact(snapshot_dir, digest)
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(report, indent=2))
