# SPDX-License-Identifier: Apache-2.0

"""Build local SWE-MM images and publish only Oracle-resolved dev instances."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import subprocess
import tempfile
import uuid
from importlib.metadata import version
from pathlib import Path
from typing import Any

from examples.agent_service.evaluation.swe_mm_backend import (
    _eval_script,
    _grade,
    _make_spec,
)

from areal.utils import logging

REPOS = (
    "markedjs/marked",
    "diegomura/react-pdf",
    "chartjs/Chart.js",
    "processing/p5.js",
)
LOGGER = logging.getLogger("SWEAgentOpenSandboxBackend")

_WRAP_CHROME_SCRIPT = (
    "import os, pathlib; "
    'names={"chrome","chromium","chromium-browser","google-chrome","google-chrome-stable","chrome-headless-shell","headless_shell"}; '
    "wrapped=set(); "
    '[None for dp,dirs,fns in os.walk("/") '
    'if not (dp == "/" and dirs.__setitem__(slice(None), [d for d in dirs if d not in ("proc","sys","dev")])) '
    "for fn in fns if fn in names "
    "for real in [(pathlib.Path(dp)/fn).resolve()] "
    "if str(real) not in wrapped and real.is_file() "
    'and not real.name.endswith(".real") and (real.stat().st_mode & 0o111) '
    'and real.open("rb").read(4)==b"\\x7fELF" '
    'and (real.rename(real.with_name(real.name+".real")), '
    'real.write_text("#!/bin/sh\\nexec \\""+str(real.with_name(real.name+".real"))+"\\" --no-sandbox --disable-dev-shm-usage \\"$@\\"\\n"), '
    "real.chmod(0o755), wrapped.add(str(real)))]"
)

DOCKERFILE = f"""ARG BASE
FROM ghcr.io/astral-sh/uv:latest AS uv
FROM ${{BASE}}
USER root
COPY --from=uv /uv /usr/local/bin/uv
ARG REX_VERSION
ENV UV_PYTHON_INSTALL_DIR=/opt/python PATH=/opt/rex/bin:$PATH
RUN uv venv --seed --python 3.11 --managed-python /opt/rex && \\
    uv pip install --python /opt/rex/bin/python "swe-rex==$REX_VERSION" pillow && \\
    swerex-remote --help >/dev/null && uv cache clean
RUN mkdir -p /testbed/coverage /testbed/dist && \\
    find /testbed -maxdepth 4 -not -path '*/node_modules/*' -type d -exec chmod 777 {{}} + && \\
    find /testbed -maxdepth 4 -not -path '*/.git/*' -not -path '*/node_modules/*' -type f -exec chmod a+rw {{}} + && \\
    git config --system --add safe.directory /testbed
RUN /opt/rex/bin/python -c '{_WRAP_CHROME_SCRIPT}'
WORKDIR /testbed
"""


def _screenshot(url: str) -> str:
    import httpx
    from PIL import Image, ImageOps

    with httpx.stream("GET", url, follow_redirects=True, timeout=30) as response:
        response.raise_for_status()
        data = io.BytesIO()
        for chunk in response.iter_bytes():
            if data.tell() + len(chunk) > 20 * 1024 * 1024:
                raise ValueError("Screenshot exceeds 20 MiB")
            data.write(chunk)
    with Image.open(data) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        png = io.BytesIO()
        image.save(png, format="PNG")
        return base64.b64encode(png.getvalue()).decode("ascii")


def _build_image(instance: str, rex_version: str) -> str:
    slug = instance.lower().replace("__", "_1776_")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]+", slug):
        raise ValueError("Invalid Docker image slug")
    base = f"swebench/sweb.eval.x86_64.{slug}:latest"
    image = f"swemm/{slug}:rex-{rex_version}"
    subprocess.run(["docker", "pull", base], check=True, timeout=1800)
    subprocess.run(
        [
            "docker",
            "build",
            "--build-arg",
            f"BASE={base}",
            "--build-arg",
            f"REX_VERSION={rex_version}",
            "-t",
            image,
            "-",
        ],
        input=DOCKERFILE,
        text=True,
        check=True,
        timeout=1800,
    )
    return image


def _oracle(task: dict[str, Any], patch: str, timeout: int, log_dir: Path) -> bool:
    spec = _make_spec(task)
    eval_script = _eval_script(spec, task)
    log = log_dir / f"{spec.instance_id}.log"
    name = f"swemm-oracle-{uuid.uuid4().hex}"
    image = task.get("local_image") or task["image"]
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "gold.patch").write_text(patch, encoding="utf-8")
        (work / "eval.sh").write_text(eval_script, encoding="utf-8")
        command = [
            "docker",
            "run",
            "--rm",
            "--shm-size=1g",
            "--name",
            name,
            "-v",
            f"{work}:/oracle:ro",
            "-w",
            "/testbed",
            "--entrypoint",
            "bash",
            image,
            "-c",
            "git apply /oracle/gold.patch && bash /oracle/eval.sh",
        ]
        with log.open("wb") as stream:
            try:
                subprocess.run(
                    command,
                    timeout=timeout,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "rm", "-f", name], check=False, timeout=30)
                raise
    return _grade(spec, patch, log)["resolved"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--count", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("swemm_dev16.jsonl"))
    parser.add_argument("--oracle-timeout", type=int, default=600)
    parser.add_argument(
        "--rex-version", help="Defaults to the installed swe-rex version"
    )
    args = parser.parse_args()
    if args.count < 1 or args.oracle_timeout < 1:
        parser.error("count and timeout must be positive")

    from datasets import load_dataset

    rex_version = args.rex_version or version("swe-rex")
    dataset = load_dataset("SWE-bench/SWE-bench_Multimodal", split="dev")
    log_dir = args.output.parent / "oracle-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    quota, extra = divmod(args.count, len(REPOS))
    for index, repo in enumerate(REPOS):
        remaining = quota + int(index < extra)
        for row in dataset:
            if not remaining:
                break
            if row["repo"].lower() != repo.lower():
                continue
            instance = row["instance_id"]
            try:
                assets = row["image_assets"]
                if isinstance(assets, str):
                    assets = json.loads(assets)
                raw_urls = assets.get("problem_statement") or []
                urls = [
                    u["url"] if isinstance(u, dict) else u
                    for u in raw_urls
                    if (isinstance(u, str) and u)
                    or (isinstance(u, dict) and u.get("url"))
                ]
                if not urls:
                    continue
                patch = row.pop("patch")
                row["images_b64"] = [_screenshot(url) for url in urls]
                row["local_image"] = _build_image(instance, rex_version)
                if not row.get("image"):
                    row["image"] = row["local_image"]
                if not _oracle(row, patch, args.oracle_timeout, log_dir):
                    LOGGER.warning(
                        "Oracle did not resolve %s; see %s", instance, log_dir
                    )
                    continue
            except Exception as exc:
                LOGGER.warning("Skipping %s: %s", instance, exc)
                continue
            selected.append(row)
            remaining -= 1
            LOGGER.info("Verified %s (%d/%d)", instance, len(selected), args.count)
        if remaining:
            raise RuntimeError(
                f"Missing {remaining} verified tasks for {repo}; output unchanged"
            )
    with tempfile.NamedTemporaryFile(
        mode="w", dir=args.output.parent, encoding="utf-8", delete=False
    ) as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    Path(stream.name).replace(args.output)


if __name__ == "__main__":
    main()
