# SPDX-License-Identifier: Apache-2.0
#
# Incremental Qwen4-35B-A3B + Harbor runtime image built on top of the public
# ghcr.io/areal-project/areal-runtime:dev-sglang-v100-qwen4 base image.
#
# The base image already ships Python 3.12, PyTorch 2.14.1,
# Transformer Engine 2.21.0, FlashInfer 0.7.4, SGLang Kernel 0.4.11,
# Transformers 5.26.0, TileLang 0.1.12, and compiled C++ extensions
# (grouped_gemm, apex, DeepGEMM, DeepEP, causal-conv1d).
#
# This Dockerfile layers only the incremental Qwen4 RL updates (SGLang dev554,
# AWEX aeec8a8, MCore Bridge 1.7.2, FlashQLA be1dd8e + FLA 0.4.2, and the four
# upstream runtime patches), Harbor 0.28.0 (without disturbing pinned ML deps),
# and the current AReaL checkout.
#
# Build from the AReaL repository root:
#   docker build \
#     -f examples/camel/BenchCAD/docker/runtime.Dockerfile \
#     -t ghcr.io/areal-project/areal-runtime:dev-sglang-v100-qwen4 \
#     .
#
# Optional strict Megatron Core 0.19.0 parity override:
#   docker build \
#     --build-arg MEGATRON_CORE_VERSION=0.19.0 \
#     -f examples/camel/BenchCAD/docker/runtime.Dockerfile \
#     -t ghcr.io/areal-project/areal-runtime:dev-sglang-v100-qwen4 \
#     .

ARG BASE_IMAGE=ghcr.io/areal-project/areal-runtime:dev-sglang-v100-qwen4
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-c"]

ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG SGLANG_COMMIT=b69214f35e86050e9e7663fefb0836c2b630b323
ARG SGLANG_VERSION=1.0.1.dev554+gb69214f3
ARG AWEX_REPO=https://github.com/inclusionAI/awex.git
ARG AWEX_COMMIT=aeec8a87c2ad113fa78cfadef22f33b0a0f5224f
ARG MCORE_BRIDGE_VERSION=1.7.2
# Leave empty to keep the base image's megatron-core (0.20.1); set to "0.19.0"
# for Megatron Core 0.19.0 compatibility.
ARG MEGATRON_CORE_VERSION=""
ARG MEGATRON_BRIDGE_019_URL=https://github.com/sitabulaixizawaluduo/Megatron-Bridge/releases/download/areal-v0.6.0-exaone45-fix.2/megatron_bridge-0.6.0-py3-none-any.whl
ARG FLASHQLA_REPO=https://github.com/QwenLM/FlashQLA.git
ARG FLASHQLA_COMMIT=be1dd8e6862cfd6b9a3b86a8de3d4fe380eaacb9
ARG FLA_VERSION=0.4.2
ARG HARBOR_VERSION=0.28.0

ENV VIRTUAL_ENV=/opt/.venv
ENV PATH="${VIRTUAL_ENV}/bin:${PATH}"

COPY examples/camel/BenchCAD/docker/patches /tmp/qwen4-patches

# 1. Pin SGLang to Qwen4 dev554 (b69214f3), apply the literal <image> placeholder
#    patch, and record exact PEP 440 metadata expected by AwexSGLangPlugin.
RUN set -euo pipefail \
    && if [ ! -d /opt/sglang-src/.git ]; then \
         rm -rf /opt/sglang-src; \
         git clone --depth 1 "${SGLANG_REPO}" /opt/sglang-src; \
       fi \
    && cd /opt/sglang-src \
    && git reset --hard \
    && git clean -fd \
    && if [ "$(git rev-parse HEAD)" != "${SGLANG_COMMIT}" ]; then \
         git fetch --depth 1 origin "${SGLANG_COMMIT}"; \
         git checkout --force FETCH_HEAD; \
       fi \
    && git apply --check /tmp/qwen4-patches/sglang-b69214f3-image.patch \
    && git apply /tmp/qwen4-patches/sglang-b69214f3-image.patch \
    && SETUPTOOLS_SCM_PRETEND_VERSION="${SGLANG_VERSION}" \
       SGLANG_BUILD_RUST_EXTS=none \
       uv pip install --no-cache-dir --no-deps --no-build-isolation \
         -e /opt/sglang-src/python

# 2. Update AWEX, MCore Bridge, optional Megatron Core, FlashQLA, and FLA,
#    then apply the three site-packages runtime patches.
RUN set -euo pipefail \
    && SITE_PKG="$("${VIRTUAL_ENV}/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')" \
    && uv pip install --no-cache-dir --no-deps --force-reinstall \
         "git+${AWEX_REPO}@${AWEX_COMMIT}" \
         "mcore-bridge==${MCORE_BRIDGE_VERSION}" \
         "flash-linear-attention==${FLA_VERSION}" \
         "fla-core==${FLA_VERSION}" \
    && uv pip install --no-cache-dir --no-deps --no-build-isolation --force-reinstall \
         "git+${FLASHQLA_REPO}@${FLASHQLA_COMMIT}" \
    && if [ -n "${MEGATRON_CORE_VERSION}" ]; then \
         uv pip install --no-cache-dir --no-deps --force-reinstall \
           "megatron-core==${MEGATRON_CORE_VERSION}"; \
       fi \
    && if "${VIRTUAL_ENV}/bin/python" -c 'import importlib.metadata as m; from packaging.version import Version; exit(0 if Version(m.version("megatron-core")) < Version("0.20") and Version(m.version("megatron-bridge")) >= Version("0.7") else 1)' 2>/dev/null; then \
         uv pip install --no-cache-dir --no-deps --force-reinstall "${MEGATRON_BRIDGE_019_URL}"; \
       fi \
    && git -C "${SITE_PKG}" apply --check /tmp/qwen4-patches/awex-aeec8a8.patch \
    && git -C "${SITE_PKG}" apply /tmp/qwen4-patches/awex-aeec8a8.patch \
    && git -C "${SITE_PKG}" apply --check /tmp/qwen4-patches/mcore-bridge-1.7.2.patch \
    && git -C "${SITE_PKG}" apply /tmp/qwen4-patches/mcore-bridge-1.7.2.patch \
    && if ! grep -q "self.probs = probs.detach()" "${SITE_PKG}/megatron/core/transformer/moe/token_dispatcher.py"; then \
         git -C "${SITE_PKG}" apply --check /tmp/qwen4-patches/megatron-core-0.19.0.patch; \
         git -C "${SITE_PKG}" apply /tmp/qwen4-patches/megatron-core-0.19.0.patch; \
       fi \
    && rm -rf /tmp/qwen4-patches

# 3. Install Harbor and only its missing pure-Python dependencies without
#    upgrading or shadowing any pinned packages already installed in /opt/.venv.
RUN set -euo pipefail \
    && "${VIRTUAL_ENV}/bin/python" -c 'import importlib.metadata as m, json, pathlib; \
         snap = {p: m.version(p) for p in ("torch", "transformers", "pydantic", "fastapi", "sglang")}; \
         pathlib.Path("/tmp/base-versions.json").write_text(json.dumps(snap))' \
    && mkdir -p /tmp/harbor-stage \
    && uv pip install --no-cache-dir --target /tmp/harbor-stage "harbor==${HARBOR_VERSION}" \
    && "${VIRTUAL_ENV}/bin/python" - <<'PY'
import csv
import importlib.metadata as md
import os
import re
import shutil
import subprocess
import sysconfig
from pathlib import Path

stage = Path("/tmp/harbor-stage").resolve()
site = Path(sysconfig.get_paths()["purelib"]).resolve()

def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()

base_dists = {
    norm(d.metadata["Name"])
    for d in md.distributions(path=[str(site)])
    if d.metadata.get("Name")
}
# Re-install harbor itself via uv --no-deps below so its console entrypoint
# gets created cleanly in /opt/.venv/bin/harbor.
skip_dists = base_dists | {"harbor"}

for dist_info in sorted(stage.glob("*.dist-info")):
    meta = dist_info / "METADATA"
    name = None
    if meta.is_file():
        for line in meta.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("name:"):
                name = line.split(":", 1)[1].strip()
                break
    if not name:
        name = dist_info.name.rsplit("-", 1)[0]
    if norm(name) not in skip_dists:
        continue
    record = dist_info / "RECORD"
    if record.is_file():
        with record.open(encoding="utf-8", errors="ignore") as fh:
            for row in csv.reader(fh):
                if not row or not row[0]:
                    continue
                rel = Path(row[0])
                if rel.is_absolute() or ".." in rel.parts:
                    continue
                fp = stage / rel
                if fp.is_file() or fp.is_symlink():
                    fp.unlink(missing_ok=True)
    shutil.rmtree(dist_info, ignore_errors=True)

shutil.rmtree(stage / "bin", ignore_errors=True)

copied = 0
for src in sorted(stage.rglob("*")):
    if src.is_dir():
        continue
    rel = src.relative_to(stage)
    dst = site / rel
    if dst.exists() or dst.is_symlink():
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst, follow_symlinks=False)
    copied += 1

print(f"Merged {copied} non-overlapping Harbor dependency files into {site}")
subprocess.run(
    [
        "uv",
        "pip",
        "install",
        "--no-cache-dir",
        "--no-deps",
        "--force-reinstall",
        f"harbor=={os.environ['HARBOR_VERSION']}",
    ],
    check=True,
)
shutil.rmtree(stage, ignore_errors=True)
PY

# 4. Install the current AReaL checkout in editable mode (last for layer caching).
WORKDIR /AReaL
COPY . /AReaL
RUN uv pip install --no-cache-dir --no-deps -e /AReaL

# 5. CPU-safe build-time verification (works on non-GPU CI builders).
RUN "${VIRTUAL_ENV}/bin/python" - <<'PY'
import importlib.metadata as m
import importlib.util as u
import json
import pathlib
import py_compile
import sysconfig

from areal.utils.pkg_version import is_version_greater_or_equal as meets

site = pathlib.Path(sysconfig.get_paths()["purelib"])
before = json.loads(pathlib.Path("/tmp/base-versions.json").read_text())
for pkg, old_ver in before.items():
    cur_ver = m.version(pkg)
    assert cur_ver == old_ver, f"{pkg} changed unexpectedly: {old_ver} -> {cur_ver}"
pathlib.Path("/tmp/base-versions.json").unlink()

assert m.version("torch").startswith("2.14.1"), m.version("torch")
assert m.version("transformers") == "5.26.0", m.version("transformers")
assert m.version("sglang") == "1.0.1.dev554+gb69214f3", m.version("sglang")
assert meets("sglang", "0.5.10.post1"), m.version("sglang")
assert m.version("sglang-kernel") == "0.4.11", m.version("sglang-kernel")
assert m.version("flashinfer-python") == "0.7.4", m.version("flashinfer-python")
assert m.version("mcore-bridge") == "1.7.2", m.version("mcore-bridge")
assert m.version("flash-linear-attention") == "0.4.2", m.version("flash-linear-attention")
assert m.version("fla-core") == "0.4.2", m.version("fla-core")
assert m.version("harbor") == "0.28.0", m.version("harbor")

for mod in ("flash_qla", "tilelang", "fla", "awex", "mcore_bridge", "sglang", "harbor", "areal"):
    assert u.find_spec(mod) is not None, f"Missing module: {mod}"

# Verify all four runtime patches are present and syntactically valid.
patch_checks = [
    (site / "awex/models/qwen4_exp.py", "def _split_gate_up"),
    (site / "mcore_bridge/model/gpts/qwen4_exp.py", "QWEN4_COMPACT_QSA_ENV"),
    (site / "mcore_bridge/model/modules/gated_delta_net.py", "from flash_qla import chunk_gated_delta_rule"),
    (site / "megatron/core/transformer/moe/token_dispatcher.py", "self.probs = probs.detach()"),
    (pathlib.Path("/opt/sglang-src/python/sglang/srt/multimodal/processors/qwen_vl.py"), "def _tokens_for_prompt"),
]
for path, marker in patch_checks:
    text = path.read_text(encoding="utf-8")
    assert marker in text, f"Patch marker {marker!r} missing in {path}"
    py_compile.compile(str(path), doraise=True)

import harbor  # noqa: E402
import harbor.models.trial.config  # noqa: E402

print(
    "QWEN4 RUNTIME IMAGE OK:",
    f"torch={m.version('torch')}",
    f"te={m.version('transformer-engine')}",
    f"sglang={m.version('sglang')}",
    f"mcore-bridge={m.version('mcore-bridge')}",
    f"megatron-core={m.version('megatron-core')}",
    f"flash-qla={m.version('flash-qla')}",
    f"harbor={m.version('harbor')}",
)
PY

ENTRYPOINT []
CMD ["/bin/bash"]
