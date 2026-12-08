# syntax=docker/dockerfile:1
#
# Two images from one file:
#   data  - Python 3.8 + CompilerGym 0.2.5 + LLVM 17 tools: export IR, AutoPhase features,
#           Compiler-R1 trajectories and decision-model splits (CPU only).
#   train - Python 3.12 + Unsloth + CUDA PyTorch: training/train_decision.py on the GPU.
# Build with `docker compose build`, or `docker build --target data|train .`.
#
# The NVIDIA container runtime injects the host GPU driver at `docker run --gpus all`;
# the PyTorch wheels bundle their own CUDA libraries, so the small CUDA "base" image is enough.

FROM nvidia/cuda:12.8.1-base-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python

# g++ is required: CompilerGym runs `c++` at import time, and Triton compiles kernels for Unsloth.
# libtinfo5 is required: CompilerGym's prebuilt LLVM 10 service links against libtinfo.so.5.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils git g++ make libtinfo5 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv
WORKDIR /workspace


FROM base AS data

ARG LLVM_VERSION=17.0.6
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/llvm/bin:$PATH

# LLVM 17 tools from the official release, also exposed with the -17 suffix the scripts expect.
RUN mkdir -p /opt/llvm \
    && curl -fsSL --retry 3 \
        "https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VERSION}/clang+llvm-${LLVM_VERSION}-x86_64-linux-gnu-ubuntu-22.04.tar.xz" \
       | tar -xJ -C /opt/llvm --strip-components=1 --wildcards \
            '*/bin/llvm-dis' '*/bin/llvm-as' '*/bin/opt' '*/bin/llvm-link' \
    && for tool in llvm-dis llvm-as opt llvm-link; do ln -s "$tool" "/opt/llvm/bin/$tool-17"; done \
    && llvm-dis-17 --version

# Python 3.8 (managed by uv), with the same legacy pins as scripts/setup.sh.
RUN uv python install 3.8 \
    && "$(uv python find 3.8)" -m venv /opt/venv \
    && python -m pip install --no-cache-dir "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4" \
    && python -m pip install --no-cache-dir --no-build-isolation --no-use-pep517 "gym==0.21.0"

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt pytest

# Download CompilerGym's LLVM service files at build time instead of on first use.
RUN python -c "import compiler_gym; env = compiler_gym.make('llvm-v0'); env.close()"

COPY . /workspace
CMD ["bash"]


FROM base AS train

ARG TORCH_BACKEND=cu128
ENV VIRTUAL_ENV=/opt/train-venv \
    PATH=/opt/train-venv/bin:$PATH \
    HF_HOME=/root/.cache/huggingface

# Unsloth's documented install: uv picks the PyTorch build for TORCH_BACKEND.
COPY training/requirements.txt /tmp/train-requirements.txt
RUN uv python install 3.12 \
    && uv venv --python 3.12 /opt/train-venv \
    && uv pip install --no-cache --python /opt/train-venv/bin/python \
        --torch-backend="$TORCH_BACKEND" -r /tmp/train-requirements.txt

COPY . /workspace
CMD ["bash"]
