# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import re

import pytest

from tests.test_examples import run_example


@pytest.mark.asyncio
async def test_run_example_exits_promptly_on_subprocess_eof(tmp_path):
    script = tmp_path / "failing_example.py"
    script.write_text(
        "import sys\nprint('starting example', flush=True)\nsys.exit(1)\n",
        encoding="utf-8",
    )

    result = await asyncio.wait_for(
        run_example(str(script), "unused.yaml", timeout=30),
        timeout=5,
    )

    assert result is False


@pytest.mark.asyncio
async def test_run_example_respects_timeout_after_early_stdout_eof(tmp_path):
    script = tmp_path / "close_stdout_then_sleep.py"
    script.write_text(
        "import os, sys, time\n"
        "sys.stdout.flush()\n"
        "sys.stderr.flush()\n"
        "os.close(1)\n"
        "os.close(2)\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )

    result = await asyncio.wait_for(
        run_example(str(script), "unused.yaml", timeout=1),
        timeout=5,
    )

    assert result is False


@pytest.mark.asyncio
async def test_run_example_returns_true_on_success_pattern(tmp_path):
    script = tmp_path / "passing_example.py"
    script.write_text(
        "import time\n"
        "print('Epoch 1/1 Step 1/1 Train step 1/1 done.', flush=True)\n"
        "time.sleep(5)\n",
        encoding="utf-8",
    )

    result = await asyncio.wait_for(
        run_example(
            str(script),
            "unused.yaml",
            timeout=10,
            success_pattern=re.compile(
                r"Epoch 1/\d+ Step 1/\d+ Train step 1/\d+ done\."
            ),
        ),
        timeout=5,
    )

    assert result is True
