# SPDX-License-Identifier: Apache-2.0
# Generic BenchCAD 2.1 Harbor Separate-Verifier Image (linux/amd64)
#
# Runs completely offline (network_mode = "no-network") in Harbor's separate
# verifier container and scores /work/answer.py with the locked BenchCAD 2.1
# scorer environment in /opt/scorer.
#
# Build from a context directory containing:
#   - upstream/ (BenchCAD-org/benchcad-2-main v2.1 checkout)
#   - inputs/<tN-caseMMM>/   (clean case inputs)
#   - gt/<tN-caseMMM>/       (case.json + gt/ + input/ for offline grading)
#   - verify_harbor.py       (Harbor verifier writing /logs/verifier/reward.json)
#   - stage_case.sh          (no-op on verifier image due to .is_verifier_image marker)
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglx-mesa0 libglvnd0 libgl1-mesa-dri \
        libegl1 libegl-mesa0 libgles2 libgbm1 \
        libx11-6 libx11-xcb1 libxext6 libxrender1 libsm6 libice6 \
        ca-certificates curl procps tar gzip xz-utils \
    && rm -rf /var/lib/apt/lists/*

COPY upstream/sandbox/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt \
    && pip install --no-cache-dir --no-deps nlopt==2.11.0
COPY upstream/sandbox/sitecustomize.py /usr/local/lib/python3.12/site-packages/sitecustomize.py

# Locked BenchCAD 2.1 scorer environment.
RUN pip install --no-cache-dir uv==0.11.16
COPY upstream/pyproject.toml upstream/uv.lock /opt/scorer-src/
RUN uv venv /opt/scorer --python /usr/local/bin/python3.12 \
    && cd /opt/scorer-src \
    && UV_PROJECT_ENVIRONMENT=/opt/scorer uv sync --frozen --no-dev --no-install-project --no-cache \
        --python /usr/local/bin/python3.12 \
    && rm -rf /root/.cache/uv

COPY upstream/envs/ /opt/benchcad/scorer/envs/
COPY upstream/tools/core_score.py /opt/benchcad/scorer/tools/core_score.py
COPY upstream/own_agent/template/tests/run/ /opt/benchcad/run/
COPY verify_harbor.py /opt/benchcad/verify_harbor.py
COPY stage_case.sh /usr/local/bin/benchcad-stage-case
COPY inputs/ /opt/benchcad-inputs/
COPY gt/ /opt/benchcad-gt/

RUN chmod 0755 /opt/benchcad/verify_harbor.py /usr/local/bin/benchcad-stage-case \
    && mkdir -p /work /logs/verifier /logs/artifacts /tests \
    && printf '#!/bin/bash\nset -euo pipefail\nexec /opt/scorer/bin/python /opt/benchcad/verify_harbor.py "${BENCHCAD_CASE:?BENCHCAD_CASE is required}" /work\n' > /tests/test.sh \
    && chmod 0755 /tests/test.sh \
    && touch /opt/benchcad/.is_verifier_image

WORKDIR /work
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

CMD ["sleep", "infinity"]
