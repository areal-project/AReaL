# syntax=docker/dockerfile:1
# Build the SGLang and vLLM images from the same Dockerfile.
# VARIANT selects the matching base image and CUDA extension build.
#
# Usage:
#   docker build -t areal-runtime:dev-sglang .                          # default (sglang)
#   docker build --build-arg VARIANT=vllm -t areal-runtime:dev-vllm .    # vllm variant
ARG VARIANT=sglang

# ============================================================
# BUILDER STAGE: compile C++ extensions and install all deps
# ============================================================
# vLLM 0.33 and its torch +cu130 build need CUDA 13 to run and to compile the
# C++ extensions below, so the vLLM stages use the cu130 base image.
FROM lmsysorg/sglang:v0.5.10.post1-cu130-runtime AS vllm-builder

WORKDIR /

ENV DEBIAN_FRONTEND=noninteractive

# Build-time system dependencies (includes compilers + dev headers)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    cmake \
    ccache \
    kmod \
    libibverbs-dev \
    librdmacm-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Install pip and uv
# --force-reinstall: the cu130 base ships the uv package without its CLI binary, and a
# no-op "already satisfied" upgrade would leave `uv` missing.
RUN pip install -U pip \
    && pip install -U --force-reinstall uv \
    && uv --version

# Enable bytecode compilation
ENV UV_COMPILE_BYTECODE=1

# Copy from the cache instead of linking since it's a mounted volume
ENV UV_LINK_MODE=copy

# Ensure installed tools can be executed out of the box
ENV UV_TOOL_BIN_DIR=/usr/local/bin

# Build-time environment variables
ENV NVTE_WITH_USERBUFFERS=1
ENV NVTE_FRAMEWORK=pytorch
ENV MPI_HOME=/usr/local/mpi
ENV TORCH_CUDA_ARCH_LIST="8.0 8.9 9.0 9.0a"
ENV MAX_JOBS=32

# Set VIRTUAL_ENV so uv pip install targets the venv
ENV VIRTUAL_ENV=/opt/.venv
ENV CUDA_HOME=/usr/local/cuda

##############################################################
# Install base torch (pinned by vLLM 0.33)
##############################################################

# Create venv and install torch with CUDA support
RUN uv venv $VIRTUAL_ENV \
    && uv pip install --index-url https://download.pytorch.org/whl/cu130 \
    "torch==2.14.0+cu130" "torchaudio" "torchvision"

RUN uv pip install "setuptools>=77.0.3,<80" pybind11 nvidia-mathdx wheel

##############################################################
# Install heavy C++ dependencies
# These require only torch and rarely change.
# Moving these BEFORE uv sync prevents recompilation when
# pyproject.toml/uv.lock changes (C++ packages stay cached).
##############################################################

# torch >= 2.14 refuses to compile its headers below C++20, but grouped_gemm,
# DeepGEMM and causal-conv1d hard-code -std=c++17 in setup.py, which overrides
# torch's default. Those three steps bump the flag to -std=c++20. DeepGEMM's
# setup.py refuses a dirty git tree, so its edit is marked --assume-unchanged.

# Install grouped_gemm (for MoE models)
RUN git clone --depth 1 -b v1.1.4 --recurse-submodules --shallow-submodules \
       https://github.com/fanshiqing/grouped_gemm /grouped_gemm \
    && cd /grouped_gemm && sed -i 's/-std=c++17/-std=c++20/g' setup.py \
    && uv pip install --no-build-isolation --no-cache-dir . \
    && rm -rf /grouped_gemm

# Install apex (NVIDIA apex for mixed precision training)
RUN NVCC_APPEND_FLAGS="--threads 4" APEX_PARALLEL_BUILD=8 APEX_CPP_EXT=1 APEX_CUDA_EXT=1 \
    uv pip -v install --disable-pip-version-check --no-cache-dir --no-build-isolation \
    git+https://github.com/NVIDIA/apex.git

# Install transformer engine (for FP8 training)
# Pinned to the release in the current dev images. The moving `stable` branch (2.21)
# needs nvidia-cudnn-frontend>=1.29 at build time and an NCCL newer than the base
# images ship for its NCCL EP extension.
RUN uv pip -v install --no-build-isolation --no-cache-dir \
    git+https://github.com/NVIDIA/TransformerEngine.git@v2.14.1

# CUDA 13 moved the CCCL headers (cuda/std/*, thrust, cub) to include/cccl. nvcc adds
# that path itself, but host-compiled .cpp sources that include CUTLASS (FlashMLA,
# DeepGEMM, DeepEP) need it on the g++ include path. Prepend to any inherited
# value; ${VAR:+:...} avoids a trailing colon when it is unset, which g++ would
# read as the current directory.
ENV CPLUS_INCLUDE_PATH=/usr/local/cuda/include/cccl${CPLUS_INCLUDE_PATH:+:${CPLUS_INCLUDE_PATH}}

# FlashMLA (Multi-head Latent Attention for DeepSeek-V3)
RUN git clone https://github.com/deepseek-ai/FlashMLA.git /flash-mla \
    && cd /flash-mla && git checkout 71c7379 \
    && git submodule update --init --recursive \
    && uv pip install -v . --no-build-isolation --no-cache-dir \
    && rm -rf /flash-mla

# DeepGEMM (FP8 GEMM library for DeepSeek-V3)
RUN git clone https://github.com/deepseek-ai/DeepGEMM /DeepGEMM \
    && cd /DeepGEMM && git checkout d30fc36 \
    && git submodule update --init --recursive \
    && sed -i 's/-std=c++17/-std=c++20/g' setup.py \
    && git update-index --assume-unchanged setup.py \
    && uv pip install -v . --no-build-isolation --no-cache-dir \
    && rm -rf /DeepGEMM

# DeepEP (Expert Parallelism communication library for MoE)
# Note: TORCH_CUDA_ARCH_LIST="9.0" enables SM90 features and aggressive PTX instructions
# The NVSHMEM path is auto-detected from nvidia.nvshmem module installed above
RUN git clone https://github.com/deepseek-ai/DeepEP /DeepEP \
    && cd /DeepEP && git checkout 567632d \
    && TORCH_CUDA_ARCH_LIST="9.0 9.0a" uv pip install -v . --no-build-isolation --no-cache-dir \
    && rm -rf /DeepEP

# conv1d, required by Qwen-3.5
RUN git clone https://github.com/Dao-AILab/causal-conv1d -b v1.6.0 /causal-conv1d \
    && cd /causal-conv1d && sed -i 's/-std=c++17/-std=c++20/g' setup.py \
    && uv pip install -v . --no-build-isolation --no-cache-dir \
    && rm -rf /causal-conv1d

# flash-attn 2: download pre-built wheel, strip local version, repack & install
RUN set -ex \
    && FA_VER="2.8.3" \
    && FA_RELEASE="v0.10.0" \
    && CU_TAG="cu130" \
    && TORCH_TAG="torch2.14" \
    && PY_TAG=$(python3 -c "import sys; print(f'cp{sys.version_info.major}{sys.version_info.minor}')") \
    && LOCAL="+${CU_TAG}${TORCH_TAG}" \
    && WHL="flash_attn-${FA_VER}${LOCAL}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl" \
    && URL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/${FA_RELEASE}/${WHL}" \
    && WORK="/tmp/flash-attn-repack" \
    && mkdir -p "$WORK" \
    && curl -fSL --retry 3 -o "$WORK/$WHL" "$URL" \
    && $VIRTUAL_ENV/bin/wheel unpack "$WORK/$WHL" -d "$WORK/unpacked" \
    && SRC="$WORK/unpacked/flash_attn-${FA_VER}${LOCAL}" \
    && sed -i "s/^Version: .*/Version: ${FA_VER}/" "$SRC/flash_attn-${FA_VER}${LOCAL}.dist-info/METADATA" \
    && mv "$SRC/flash_attn-${FA_VER}${LOCAL}.dist-info" "$SRC/flash_attn-${FA_VER}.dist-info" \
    && mv "$SRC" "$WORK/unpacked/flash_attn-${FA_VER}" \
    && $VIRTUAL_ENV/bin/wheel pack "$WORK/unpacked/flash_attn-${FA_VER}" -d "$WORK" \
    && uv pip install "$WORK/flash_attn-${FA_VER}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl" --no-build-isolation \
    && rm -rf "$WORK"

# flash-attn-3: install pre-built wheel (C extension only) + Python interface from source
RUN set -ex \
    && FA3_VER="3.0.0" \
    && FA3_SRC_TAG="v2.8.3" \
    && FA3_RELEASE="v0.10.0" \
    && CU_TAG="cu130" \
    && TORCH_TAG="torch2.14" \
    && LOCAL="+${CU_TAG}${TORCH_TAG}gite2743ab" \
    && WHL="flash_attn_3-${FA3_VER}${LOCAL}-cp39-abi3-linux_x86_64.whl" \
    && URL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/${FA3_RELEASE}/${WHL}" \
    && curl -fSL --retry 3 -o "/tmp/${WHL}" "$URL" \
    && uv pip install "/tmp/${WHL}" --no-build-isolation \
    && rm -f "/tmp/${WHL}" \
    && PY_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')") \
    && SITE_PKG="$VIRTUAL_ENV/lib/python${PY_VER}/site-packages/flash_attn_3" \
    && mkdir -p "$SITE_PKG" \
    && curl -fSL --retry 3 -o "$SITE_PKG/flash_attn_interface.py" \
       "https://raw.githubusercontent.com/Dao-AILab/flash-attention/${FA3_SRC_TAG}/hopper/flash_attn_interface.py" \
    && touch "$SITE_PKG/__init__.py"

##############################################################
# Install project dependencies from pyproject.toml
# --active: target the existing $VIRTUAL_ENV instead of creating a new .venv
# --inexact: keep C++ packages (apex, flash-attn, etc.) not tracked in the lockfile
# --no-install-project: install dependencies only, not the areal package itself
##############################################################

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.vllm.toml,target=/tmp/vllm/pyproject.toml \
    --mount=type=bind,source=uv.vllm.lock,target=/tmp/vllm/uv.lock \
    uv sync --active --inexact --no-install-project --no-build-isolation \
       --extra cuda --extra sandbox --group dev --project /tmp/vllm

# Rebuild torch memory saver for CUDA 13 (the CUDA major must match the torch build).
# This has to run after uv sync: the lockfile pins torch_memory_saver, so uv sync
# replaces any earlier build with one linked against libcudart.so.12, which this
# image does not ship. Workers that preload the hook then exit with code 127.
# The version is read from what uv sync installed, so it follows the lockfile.
# Use the venv's python explicitly: plain `python` here is the base image's, whose
# site-packages holds its own copy of torch_memory_saver.
RUN TMS_VERSION="$($VIRTUAL_ENV/bin/python -c 'from importlib.metadata import version; print(version("torch_memory_saver"))')" \
    && TMS_CUDA_MAJOR=13 uv pip install --no-build-isolation --no-cache-dir --force-reinstall \
        --no-deps --no-binary torch_memory_saver "torch_memory_saver==${TMS_VERSION}" \
    && for hook in "$($VIRTUAL_ENV/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"/torch_memory_saver_hook_mode_*.so; do \
        ldd "$hook" | grep -Eq '^[[:space:]]*libcudart\.so\.13 => /' || { echo "$hook does not resolve libcudart.so.13"; exit 1; }; \
    done

# Misc fixes (apply in builder so the venv is clean when copied)
RUN uv pip uninstall pynvml
# Update setuptools to fix a wandb bug; install nvidia-ml-py to replace pynvml
RUN uv pip install --no-cache-dir -U setuptools nvidia-ml-py

# ============================================================
# RUNTIME STAGE: lean final image (no build tools, no source
# checkouts, no intermediate compilation artifacts)
# ============================================================
FROM lmsysorg/sglang:v0.5.10.post1-cu130-runtime AS vllm-final

WORKDIR /

ENV DEBIAN_FRONTEND=noninteractive

# Runtime-only system dependencies (no cmake, ccache — build tools stay in builder)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    net-tools \
    unzip \
    kmod \
    libibverbs-dev \
    librdmacm-dev \
    ibverbs-utils \
    rdmacm-utils \
    python3-pyverbs \
    opensm \
    ibutils \
    perftest \
    python3-venv \
    tmux \
    lsof \
    nvtop \
    rsync \
    dnsutils \
    vim \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Remove libcudnn9 to avoid conflicts with torch
RUN apt-get --purge remove -y --allow-change-held-packages libcudnn9* \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Install pip and uv (needed for editable install and nanobot-ai)
RUN pip install --no-cache-dir -U pip \
    && pip install --no-cache-dir -U --force-reinstall uv \
    && uv --version

WORKDIR /AReaL

# Runtime environment variables
ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
ENV UV_TOOL_BIN_DIR=/usr/local/bin
ENV NVTE_WITH_USERBUFFERS=1
ENV NVTE_FRAMEWORK=pytorch
ENV MPI_HOME=/usr/local/mpi
ENV VIRTUAL_ENV=/opt/.venv
ENV CUDA_HOME=/usr/local/cuda

# Copy the fully-built venv from builder (all C++ extensions included)
COPY --from=vllm-builder /opt/.venv /opt/.venv

##############################################################
# Install Node.js and npm-based tools
##############################################################

# Install Node.js via fnm and Claude Code
ENV FNM_DIR=/root/.fnm
ENV NODE_VERSION=24.15.0
ENV NPM_VERSION=12.0.2
ENV PATH="$FNM_DIR/aliases/default/bin:/root/.local/bin:$PATH"
RUN set -ex \
    && curl -fsSL https://fnm.vercel.app/install | bash -s -- --install-dir "$FNM_DIR" --skip-shell \
    && eval "$($FNM_DIR/fnm env --shell bash)" \
    && $FNM_DIR/fnm install $NODE_VERSION \
    && $FNM_DIR/fnm default $NODE_VERSION \
    && npm install -g "npm@$NPM_VERSION" \
    && npm install -g @openai/codex @google/gemini-cli openclaw@latest \
    && curl -fsSL https://claude.ai/install.sh | bash \
    && curl -fsSL https://opencode.ai/install | bash \
    && npm cache clean --force \
    && rm -rf /root/.cache/uv /root/.cache/pip /tmp/*

ENV PATH="/root/.cargo/bin:$PATH"
RUN curl -fsSL \
    https://github.com/zeroclaw-labs/zeroclaw/releases/latest/download/install.sh \
    | bash -s -- --skip-quickstart \
    && rm -rf /tmp/*

##############################################################
# Install AReaL from local source (last for fast iteration)
##############################################################

# Copy AReaL source code from build context (checked out by CI)
COPY . /AReaL

# Install areal package in editable mode without dependencies
# Using pip install instead of uv sync to avoid overwriting C++ packages
RUN uv pip install --no-cache-dir --no-deps -e /AReaL

# Place executables in the environment at the front of the path
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Reset entrypoint (some base images set custom entrypoints; this ensures /bin/bash)
ENTRYPOINT []
CMD ["/bin/bash"]

# Official inference stack (CUDA 13.4). Build the training extensions with
# CUDA 13.0 alongside it so nvcc matches the locked cu130 PyTorch wheels.
FROM lmsysorg/sglang:v1.0.1 AS sglang-deps
WORKDIR /

ENV AREAL_SGLANG_VENV=/opt/sglang \
    AREAL_SGLANG_CUDA_HOME=/usr/local/cuda-13.4 \
    AREAL_SGLANG_CUDA_VERSION="${CUDA_VERSION}" \
    AREAL_SGLANG_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
    AREAL_SGLANG_PYTHON=/opt/sglang/bin/areal-infer

RUN /opt/sglang/bin/python -c 'import sys, torch, transformers, sglang; \
    from importlib.metadata import version; \
    assert sys.version_info[:2] == (3, 12) and sys.prefix == "/opt/sglang"; \
    assert sglang.__version__ == "1.0.1" and transformers.__version__ == "5.19.0"; \
    assert torch.__version__ == "2.15.0+cu134" and torch.version.cuda == "13.4"; \
    assert version("sglang-kernel") == "0.4.12+cu134"; \
    assert version("flashinfer-python") == version("flashinfer-cubin") == "0.7.7"; \
    assert version("flashinfer-jit-cache-sm103a") == "0.7.7+cu134"'

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda-13.0 \
    CUDA_VERSION=13.0.3 \
    VIRTUAL_ENV=/opt/.venv \
    UV_INDEX_URL=https://pypi.org/simple \
    UV_HTTP_TIMEOUT=300 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=0
ENV PATH="${VIRTUAL_ENV}/bin:${CUDA_HOME}/bin:/usr/local/bin:${PATH}" \
    TRITON_PTXAS_PATH="${CUDA_HOME}/bin/ptxas" \
    CUDNN_HOME="${VIRTUAL_ENV}/lib/python3.12/site-packages/nvidia/cudnn"
ENV LD_LIBRARY_PATH="${CUDNN_HOME}/lib:${VIRTUAL_ENV}/lib/python3.12/site-packages/nvidia/nccl/lib:${VIRTUAL_ENV}/lib/python3.12/site-packages/nvidia/cu13/lib:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /uvx /usr/local/bin/

# Use the image's managed CPython but never install into its inference venv.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=pyproject.toml,target=/tmp/areal-sglang/pyproject.toml \
    --mount=type=bind,source=uv.lock,target=/tmp/areal-sglang/uv.lock \
    uv venv --python /opt/sglang/bin/python --clear "${VIRTUAL_ENV}" \
    && uv sync --active --locked --no-install-project \
       --extra cuda-train --extra sandbox --group dev \
       --project /tmp/areal-sglang

RUN python -c 'import sys, torch, transformers; \
    from importlib.util import find_spec; \
    assert find_spec("sglang") is None; \
    assert sys.prefix == "/opt/.venv" and transformers.__version__ == "5.12.1"; \
    assert torch.__version__ == "2.13.0+cu130" and torch.version.cuda == "13.0"'

# Add the CUDA 13 compiler for local extension builds. The inference target
# also serves as a smoke-testable image while training extensions are built.
FROM sglang-deps AS sglang-inference

# CUDA libraries and additional headers come from the installed CUDA 13 wheels.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       cuda-minimal-build-13-0=13.0.3-1 \
    && rm -rf /var/lib/apt/lists/*

ENV CPATH="/opt/.venv/lib/python3.12/site-packages/nvidia/cu13/include" \
    LIBRARY_PATH="/opt/.venv/lib/python3.12/site-packages/nvidia/cu13/lib"

RUN set -eu; \
    for library in /opt/.venv/lib/python3.12/site-packages/nvidia/cu13/lib/lib*.so.*; do \
        name="${library%%.so.*}.so"; \
        if [ ! -e "$name" ]; then ln -s "$(basename "$library")" "$name"; fi; \
    done

RUN nvcc --version | grep 'release 13.0' \
    && "${AREAL_SGLANG_CUDA_HOME}/bin/nvcc" --version | grep 'release 13.4' \
    && test -e "${AREAL_SGLANG_CUDA_HOME}/compat/libcuda.so.1"

FROM sglang-inference AS sglang-runtime

ARG MAX_JOBS=32
ARG NVCC_THREADS=4
ARG APEX_PARALLEL_BUILD=8

ENV NVTE_WITH_USERBUFFERS=1 \
    NVTE_FRAMEWORK=pytorch \
    MPI_HOME=/usr/local/mpi \
    TORCH_CUDA_ARCH_LIST="8.0 8.9 9.0 9.0a" \
    MAX_JOBS="${MAX_JOBS}" \
    UV_COMPILE_BYTECODE=0

RUN uv pip install "setuptools>=77.0.3,<80" pybind11 wheel

RUN NVCC_APPEND_FLAGS="--threads ${NVCC_THREADS}" uv pip install --no-build-isolation --no-cache-dir \
    git+https://github.com/fanshiqing/grouped_gemm@v1.1.4

RUN NVCC_APPEND_FLAGS="--threads ${NVCC_THREADS}" APEX_PARALLEL_BUILD="${APEX_PARALLEL_BUILD}" APEX_CPP_EXT=1 APEX_CUDA_EXT=1 \
    uv pip install --no-build-isolation --no-cache-dir \
    git+https://github.com/NVIDIA/apex.git

# DeepEP needs RDMA headers and a libcuda stub during compilation and linking.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       cmake ninja-build libibverbs-dev librdmacm-dev cuda-driver-dev-13-0 \
    && rm -rf /var/lib/apt/lists/* \
    && test -f /usr/include/infiniband/mlx5dv.h \
    && test -f "${CUDA_HOME}/targets/x86_64-linux/lib/stubs/libcuda.so"

# CMake's FindCUDAToolkit searches the toolkit tree for CUDA::cublas, while
# the CUDA 13 Python wheels place their libraries in the venv.
RUN set -eu; \
    for library in /opt/.venv/lib/python3.12/site-packages/nvidia/cu13/lib/lib*.so; do \
        target="${CUDA_HOME}/targets/x86_64-linux/lib/$(basename "$library")"; \
        if [ ! -e "$target" ]; then ln -s "$library" "$target"; fi; \
    done; \
    for header in /opt/.venv/lib/python3.12/site-packages/nvidia/cu13/include/*; do \
        target="${CUDA_HOME}/targets/x86_64-linux/include/$(basename "$header")"; \
        if [ ! -e "$target" ]; then ln -s "$header" "$target"; fi; \
    done

# CUDA 13 moved cuda/std, cub, and thrust under include/cccl. FlashMLA also
# includes these headers from host-compiled C++ files, so expose that directory.
# Keep nvcc's own headers before the CUDA wheel's host_runtime.h; the latter
# has a different __cudaLaunch signature. cuDNN headers come from its wheel.
ENV CPATH="${CUDA_HOME}/targets/x86_64-linux/include/cccl:${CUDA_HOME}/targets/x86_64-linux/include:/opt/.venv/lib/python3.12/site-packages/nvidia/cudnn/include"
RUN test -f "${CUDA_HOME}/targets/x86_64-linux/include/cccl/cuda/std/utility"

# NVIDIA publishes a CUDA 13 core wheel. Build only the PyTorch bindings here;
# compiling the full core from source exhausts memory on emulated builders.
RUN NVTE_WITH_NCCL_EP=0 NVTE_CUDA_ARCHS="80;89;90" \
    uv pip install --no-build-isolation --no-cache-dir \
    "transformer-engine[core_cu13,pytorch]==2.20.2"

RUN git clone https://github.com/deepseek-ai/FlashMLA.git /flash-mla \
    && cd /flash-mla \
    && git checkout 71c7379 \
    && git submodule update --init --recursive \
    && uv pip install . --no-build-isolation --no-cache-dir \
    && rm -rf /flash-mla

RUN git clone https://github.com/deepseek-ai/DeepGEMM /DeepGEMM \
    && cd /DeepGEMM \
    && git checkout d30fc36 \
    && git submodule update --init --recursive \
    && uv pip install . --no-build-isolation --no-cache-dir \
    && rm -rf /DeepGEMM

RUN git clone https://github.com/deepseek-ai/DeepEP /DeepEP \
    && cd /DeepEP \
    && git checkout 567632d \
    && LIBRARY_PATH="${CUDA_HOME}/targets/x86_64-linux/lib/stubs:${LIBRARY_PATH}" \
       TORCH_CUDA_ARCH_LIST="9.0 9.0a" uv pip install . --no-build-isolation --no-cache-dir \
    && rm -rf /DeepEP

RUN git clone https://github.com/Dao-AILab/causal-conv1d -b v1.6.0 /causal-conv1d \
    && cd /causal-conv1d \
    && uv pip install . --no-build-isolation --no-cache-dir \
    && rm -rf /causal-conv1d

# Install pre-built Flash Attention 2 and 3 wheels for Torch 2.13 / CUDA 13
# alongside flash-attn-4 from uv.lock so FA2, FA3, and FA4 all coexist cleanly.
# The v0.9.47 FA2 wheel omits flash_attn/cute, preserving flash-attn-4 intact;
# the FA3 wheel provides top-level flash_attn_interface.py plus flash_attn_3/_C,
# and we mirror flash_attn_interface.py into flash_attn_3/ for package imports.
RUN set -ex \
    && FA_RELEASE="v0.9.47" \
    && FA2_WHL="flash_attn-2.8.3+cu130torch2.13-cp312-cp312-linux_x86_64.whl" \
    && FA3_WHL="flash_attn_3-3.0.0+cu130torch2.13gite2743ab-cp39-abi3-linux_x86_64.whl" \
    && BASE_URL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/${FA_RELEASE}" \
    && curl -fSL --retry 3 -o "/tmp/${FA2_WHL}" "${BASE_URL}/${FA2_WHL}" \
    && curl -fSL --retry 3 -o "/tmp/${FA3_WHL}" "${BASE_URL}/${FA3_WHL}" \
    && uv pip install --no-deps --no-build-isolation --no-cache-dir \
       "/tmp/${FA2_WHL}" "/tmp/${FA3_WHL}" \
    && rm -f "/tmp/${FA2_WHL}" "/tmp/${FA3_WHL}" \
    && SITE_PKG="${VIRTUAL_ENV}/lib/python3.12/site-packages" \
    && cp "${SITE_PKG}/flash_attn_interface.py" "${SITE_PKG}/flash_attn_3/flash_attn_interface.py" \
    && touch "${SITE_PKG}/flash_attn_3/__init__.py" \
    && python -c 'import importlib.metadata as m, importlib.util as u; \
        assert m.version("flash-attn").startswith("2.8.3"); \
        assert m.version("flash-attn-3").startswith("3.0.0"); \
        assert m.version("flash-attn-4"); \
        dist_map = m.packages_distributions(); \
        fa_dists = {p.replace("_", "-") for p in dist_map.get("flash_attn", [])}; \
        fa3_dists = {p.replace("_", "-") for p in dist_map.get("flash_attn_interface", [])}; \
        assert {"flash-attn", "flash-attn-4"}.issubset(fa_dists), fa_dists; \
        assert "flash-attn-3" in fa3_dists, fa3_dists; \
        assert u.find_spec("flash_attn") is not None; \
        assert u.find_spec("flash_attn_2_cuda") is not None; \
        assert u.find_spec("flash_attn_3") is not None; \
        assert u.find_spec("flash_attn_interface") is not None' \
    && test -f "${SITE_PKG}/flash_attn/cute/__init__.py" \
    && test -f "${SITE_PKG}/flash_attn_3/_C.abi3.so" \
    && test -f "${SITE_PKG}/flash_attn_3/flash_attn_interface.py"

# The clean venv no longer contains the editable AReaL install from the base.
# Copy the current checkout and install it after compiling CUDA extensions so
# source edits do not invalidate the expensive compilation layers.
FROM sglang-inference AS sglang-inference-local
WORKDIR /AReaL
COPY . /AReaL
RUN uv sync --active --locked --no-editable \
    --extra cuda-train --extra sandbox --group dev \
    --project /AReaL

FROM sglang-runtime AS sglang-final
WORKDIR /AReaL

# Keep the runtime utilities provided by the original image recipe.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    libnuma1 \
    ibverbs-providers \
    net-tools \
    unzip \
    kmod \
    libibverbs-dev \
    librdmacm-dev \
    ibverbs-utils \
    rdmacm-utils \
    python3-pyverbs \
    opensm \
    ibutils \
    perftest \
    python3-venv \
    tmux \
    lsof \
    nvtop \
    rsync \
    dnsutils \
    vim \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Keep the locked Megatron environment and its Torch 2.13 extensions intact.
# The processor and RTensor transport also run inside the training workers.
RUN --mount=type=cache,target=/root/.cache/uv \
    uv --no-config pip install --python /opt/.venv/bin/python \
        "opencv-python-headless==4.10.0.84" "mooncake-transfer-engine-cuda13==0.3.13" \
    && LD_LIBRARY_PATH="${AREAL_SGLANG_CUDA_HOME}/compat:${LD_LIBRARY_PATH}" \
       python -c 'import cv2, torch; from mooncake.engine import TransferEngine; assert torch.__version__.startswith("2.13.0+cu130")'

# Restore the official toolchain for rollout subprocesses only. R580 needs
# the image's forward-compatibility libraries to JIT CUDA 13.4 PTX on B300.
COPY --chmod=755 <<'SH' /opt/sglang/bin/areal-infer
#!/bin/sh
set -eu
export VIRTUAL_ENV="$AREAL_SGLANG_VENV" CUDA_HOME="$AREAL_SGLANG_CUDA_HOME"
export CUDA_VERSION="$AREAL_SGLANG_CUDA_VERSION"
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas"
export LD_LIBRARY_PATH="$AREAL_SGLANG_LIBRARY_PATH"
export LIBRARY_PATH="$CUDA_HOME/lib64/stubs"
unset CPATH CUDNN_HOME TORCH_CUDA_ARCH_LIST
if grep -qsE '^NVRM version:.*[[:space:]]580[.]' /proc/driver/nvidia/version; then
    export LD_LIBRARY_PATH="$CUDA_HOME/compat:$LD_LIBRARY_PATH"
fi
exec "$VIRTUAL_ENV/bin/python" "$@"
SH

ENV FNM_DIR=/root/.fnm
ENV NODE_VERSION=24.15.0
ENV NPM_VERSION=12.0.2
ENV PATH="$FNM_DIR/aliases/default/bin:/root/.local/bin:$PATH"
RUN set -ex \
    && curl -fsSL https://fnm.vercel.app/install | bash -s -- --install-dir "$FNM_DIR" --skip-shell \
    && eval "$($FNM_DIR/fnm env --shell bash)" \
    && $FNM_DIR/fnm install $NODE_VERSION \
    && $FNM_DIR/fnm default $NODE_VERSION \
    && npm install -g "npm@$NPM_VERSION" \
    && npm install -g @openai/codex @google/gemini-cli openclaw@latest \
    && curl -fsSL https://claude.ai/install.sh | bash \
    && curl -fsSL https://opencode.ai/install | bash \
    && npm cache clean --force \
    && rm -rf /root/.cache/uv /root/.cache/pip /tmp/*

ENV PATH="/root/.cargo/bin:$PATH"
RUN curl -fsSL \
    https://github.com/zeroclaw-labs/zeroclaw/releases/latest/download/install.sh \
    | bash -s -- --skip-quickstart \
    && rm -rf /tmp/*

COPY . /AReaL
RUN uv pip install --no-cache-dir --no-deps -e /AReaL

# Link against the driver stub at build time only.
ENV PREPEND_LD_LIBRARY_PATH="${AREAL_SGLANG_CUDA_HOME}/compat:${CUDNN_HOME}/lib" \
    LIBRARY_PATH="${CUDA_HOME}/lib64/stubs:${LIBRARY_PATH}"
RUN test -e "${CUDA_HOME}/lib64/stubs/libcuda.so" \
    && test -e "${CUDNN_HOME}/lib/libcudnn.so.9"

# AReaL's AWEX plugin needs the remaining trainer dependencies. Resolve them
# last, after the official editable SGLang installation and its native wheels.
RUN printf '%s\n' /AReaL "${VIRTUAL_ENV}/lib/python3.12/site-packages" \
      > "${AREAL_SGLANG_VENV}/lib/python3.12/site-packages/zz-areal.pth" \
    && "${AREAL_SGLANG_PYTHON}" -c 'import cv2, sglang, torch, transformers; \
    from importlib.metadata import version; \
    assert sglang.__version__ == "1.0.1" and torch.version.cuda == "13.4"; \
    assert transformers.__version__ == "5.19.0" and version("mooncake-transfer-engine-cuda13") == "0.3.14"' \
    && python -c 'import torch; from importlib.metadata import version; \
    assert torch.version.cuda == "13.0" and version("megatron-core") == "0.19.0"; \
    assert version("transformer-engine") == "2.20.2" and version("mooncake-transfer-engine-cuda13") == "0.3.13"'

ENTRYPOINT []
CMD ["/bin/bash"]

# Keep the VARIANT build argument as the single-image selector.
FROM ${VARIANT}-final AS runtime
