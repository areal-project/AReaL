# SPDX-License-Identifier: Apache-2.0
# Generic BenchCAD 2.1 Harbor Agent Image (linux/amd64)
#
# Build from a context directory containing:
#   - upstream/sandbox/requirements.txt & sitecustomize.py (from BenchCAD-org/benchcad-2-main v2.1)
#   - inputs/<tN-caseMMM>/   (clean case inputs ONLY: zero gt/, zero case.json, zero .pdf)
#   - stage_case.sh          (from examples/camel/BenchCAD/docker/stage_case.sh)
#   - Optional: claude-linux-x64 standalone binary (otherwise Harbor installs Claude Code at runtime)
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglx-mesa0 libglvnd0 libgl1-mesa-dri \
        libegl1 libegl-mesa0 libgles2 libgbm1 \
        libx11-6 libx11-xcb1 libxext6 libxrender1 libsm6 libice6 \
        ca-certificates curl git jq procps ripgrep tar tmux gzip xz-utils \
    && rm -rf /var/lib/apt/lists/*

COPY upstream/sandbox/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt \
    && pip install --no-cache-dir --no-deps nlopt==2.11.0

COPY upstream/sandbox/sitecustomize.py /usr/local/lib/python3.12/site-packages/sitecustomize.py
COPY stage_case.sh /usr/local/bin/benchcad-stage-case
RUN chmod 0755 /usr/local/bin/benchcad-stage-case

# Clean case inputs only (no ground truth or scorer).
COPY inputs/ /opt/benchcad-inputs/

RUN mkdir -p /work /task /logs/agent /logs/verifier /logs/artifacts

WORKDIR /work
ENV PYTHONPATH=/work \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 \
    DISABLE_AUTOUPDATER=1 \
    IS_SANDBOX=1

CMD ["sleep", "infinity"]
