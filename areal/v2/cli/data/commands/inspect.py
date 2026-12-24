# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import click


@click.command(
    name="inspect",
    help="Inspect a work_dir run_summary.json or a native exported dataset.",
)
@click.argument("target", type=click.Path(path_type=Path, exists=True))
def inspect_cmd(target: Path) -> None:
    from areal.v2.data_engineering import detect_dataset_format, load_snapshot

    try:
        path = target.resolve()
        summary_file = (
            path
            if path.is_file() and path.name == "run_summary.json"
            else path / "run_summary.json"
        )
        if summary_file.is_file():
            click.echo(
                json.dumps(
                    json.loads(summary_file.read_text(encoding="utf-8")), indent=2
                )
            )
            return

        fmt = detect_dataset_format(path)
        if fmt == "harbor":
            from areal.dataset.harbor import HarborDatasetLoader

            tasks = (
                [path]
                if (path / "task.toml").is_file()
                else sorted(
                    p
                    for p in path.iterdir()
                    if p.is_dir() and HarborDatasetLoader.is_task_dir(p)
                )
            )
            info = {
                "path": str(path),
                "format": "harbor",
                "count": len(tasks),
                "tasks": [p.name for p in tasks],
            }
        else:
            snap = load_snapshot(path)
            info = {
                "path": str(path),
                "format": fmt,
                "count": len(snap.rows()),
            }
        click.echo(json.dumps(info, indent=2))
    except (OSError, TypeError, ValueError, KeyError, AttributeError) as exc:
        raise click.ClickException(str(exc)) from exc
