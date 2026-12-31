# B3 environment (user 2026-12-16: Hibana in a container instead of the author's native host install).
# Same CUDA 13.0 toolkit as the host and as the author's DGX OS (/usr/local/cuda); uv from PyPI (version recorded at
# build); `uv sync` then installs the exact packages of Hibana's uv.lock (torch 2.13.0+cu130, flashinfer 0.6.17, ...).
FROM nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get install --yes --no-install-recommends git curl ca-certificates python3 python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --break-system-packages --no-cache-dir uv \
    && uv --version
