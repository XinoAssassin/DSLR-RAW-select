# syntax=docker/dockerfile:1
# rawselect-ml image (docs/architecture.md §4): stateless CUDA inference service.
# torch / torchvision come from the cu128 index (pyproject.toml [tool.uv.sources]); cu128 is
# required for the RTX 5080 (sm_120) remote node and also covers the NAS RTX 3060 Ti (sm_86).
#
# Build context is backend/ (deploy/truenas/docker-compose.yml: build.context ../../backend).
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04

# Optional APT mirror hostname (e.g. mirrors.tuna.tsinghua.edu.cn) for hosts where
# archive.ubuntu.com drops connections. Ubuntu 24.04 stores sources in ubuntu.sources.
ARG UBUNTU_MIRROR=""

# Ubuntu 24.04 ships Python 3.12 as python3.12.
# libgomp1 / libglib2.0-0: runtime libs for the rawpy and opencv-python-headless wheels.
# curl: compose healthcheck.
RUN if [ -n "${UBUNTU_MIRROR}" ]; then \
        sed -i -E "s|https?://(archive\|security)\.ubuntu\.com|http://${UBUNTU_MIRROR}|g" \
            /etc/apt/sources.list.d/ubuntu.sources; \
    fi \
    && apt-get -o Acquire::ForceIPv4=true update \
    && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::ForceIPv4=true install -y --no-install-recommends \
        python3.12 \
        libgomp1 \
        libglib2.0-0 \
        libgl1 \
        libegl1 \
        libgles2 \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/bin/python3.12 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HF_HOME=/cache/models/hf \
    TORCH_HOME=/cache/models/torch

WORKDIR /app

# Dependencies first (cached layer), then the project itself.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra ml --no-install-project

COPY src/ ./src/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --extra ml

EXPOSE 8001

CMD ["uv", "run", "--no-sync", "rawselect", "ml-serve", "--host", "0.0.0.0", "--port", "8001"]
