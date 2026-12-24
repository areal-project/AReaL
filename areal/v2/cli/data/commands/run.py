# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import click


@click.command(
    name="run", help="Run a trusted pipeline and reuse its per-request cache."
)
@click.option(
    "--config",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
)
@click.option("--work-dir", type=click.Path(path_type=Path, file_okay=False))
def run_cmd(config: Path, work_dir: Path | None) -> None:
    import yaml

    from areal.v2.data_engineering import (
        DataPipelineConfig,
        Pipeline,
        TransientInfraError,
    )

    try:
        result = Pipeline(DataPipelineConfig.from_yaml(config)).run(
            work_dir or config.with_suffix(".work")
        )
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        ImportError,
        AttributeError,
        RuntimeError,
        yaml.YAMLError,
        TransientInfraError,
    ) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        json.dumps(
            {
                "dataset_path": str(result.root),
                "format": result.format,
                "count": result.count,
                "summary_path": str(result.summary_path),
                "outputs": {
                    sid: {
                        "dataset_path": str(pub.root),
                        "format": pub.format,
                        "count": pub.count,
                    }
                    for sid, pub in result.outputs.items()
                },
                "stats": result.stats,
            }
        )
    )
