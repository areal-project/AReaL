# SPDX-License-Identifier: Apache-2.0

"""Run or inspect a data pipeline with python3 -m areal.v2.data_engineering."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> None:
    from areal.v2.cli.data import data

    args = sys.argv[1:] if argv is None else argv
    data.main(
        args=args,
        prog_name="python -m areal.v2.data_engineering",
        help_option_names=["-h", "--help"],
    )


if __name__ == "__main__":
    main()
