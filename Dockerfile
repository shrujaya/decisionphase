# syntax=docker/dockerfile:1
#
# CompilerGym 0.2.5 (Python 3.8) + LLVM 17 tools + CUDA PyTorch.
# The NVIDIA container runtime injects the host GPU driver at `docker run --gpus all`;
# the PyTorch wheels bundle their own CUDA libraries, so the small CUDA "base" image is enough.
FROM nvidia/cuda:12.4.1-base-ubuntu22.04

ARG LLVM_VERSION=17.0.6
ARG PYTHON_VERSION=3.8
ARG INSTALL_TORCH=1
ARG TORCH_VERSION=2.4.1
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/llvm/bin:$PATH

# g++ is required: CompilerGym runs `c++` at import time to find the system headers.
# libtinfo5 is required: CompilerGym's prebuilt LLVM 10 service links against libtinfo.so.5.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils git g++ make libtinfo5 \
    && rm -rf /var/lib/apt/lists/*

# LLVM 17 tools from the official release, also exposed with the -17 suffix the scripts expect.
RUN mkdir -p /opt/llvm \
    && curl -fsSL --retry 3 \
        "https://github.com/llvm/llvm-project/releases/download/llvmorg-${LLVM_VERSION}/clang+llvm-${LLVM_VERSION}-x86_64-linux-gnu-ubuntu-22.04.tar.xz" \
       | tar -xJ -C /opt/llvm --strip-components=1 --wildcards \
            '*/bin/llvm-dis' '*/bin/llvm-as' '*/bin/opt' '*/bin/llvm-link' \
    && for tool in llvm-dis llvm-as opt llvm-link; do ln -s "$tool" "/opt/llvm/bin/$tool-17"; done \
    && llvm-dis-17 --version

# Python 3.8 (managed by uv), with the same legacy pins as scripts/setup.sh.
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv
RUN uv python install "$PYTHON_VERSION" \
    && "$(uv python find "$PYTHON_VERSION")" -m venv /opt/venv \
    && python -m pip install --no-cache-dir "pip<24.1" "setuptools==65.5.0" "wheel==0.38.4" \
    && python -m pip install --no-cache-dir --no-build-isolation --no-use-pep517 "gym==0.21.0"

COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt pytest

RUN if [ "$INSTALL_TORCH" = "1" ]; then \
        python -m pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX_URL"; \
    fi

# Download CompilerGym's LLVM service files at build time instead of on first use.
RUN python -c "import compiler_gym; env = compiler_gym.make('llvm-v0'); env.close()"

WORKDIR /workspace
COPY . /workspace

CMD ["bash"]
