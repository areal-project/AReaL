# SPDX-License-Identifier: Apache-2.0

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def test_native_bundle_launches_ray_driver_from_frozen_source(tmp_path):
    launcher = (
        Path(__file__).resolve().parents[1]
        / "examples/swe/rl/qwen38_27b/arena_launch.sh"
    )
    bundle = tmp_path / "experiment bundle"
    source = bundle / "source"
    source.mkdir(parents=True)
    shutil.copyfile(launcher, bundle / "arena_launch.sh")
    log_dir = bundle / "training logs"
    (bundle / "preview.json").write_text(json.dumps({"log_dir": str(log_dir)}))
    (bundle / "native_launch.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps({'cwd': os.getcwd(), 'args': sys.argv[1:]}))\n"
    )
    image_checkout = tmp_path / "image checkout"
    image_checkout.mkdir()

    result = subprocess.run(
        ["bash", str(bundle / "arena_launch.sh"), "--label", "native run"],
        cwd=image_checkout,
        env={**os.environ, "QWEN_PYTHON": sys.executable},
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )

    assert json.loads(result.stdout) == {
        "cwd": str(source),
        "args": ["--label", "native run"],
    }
    [pod_log] = (log_dir / "pods").glob("*.log")
    assert pod_log.read_text() == result.stdout
