#!/usr/bin/env bash
# B3 setup: build the environment image, then `uv sync` the pinned Hibana fork (network only here; caches kept in
# engines/hibana/uvcache so later runs need no network). Paths inside the container match the run script.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; SRC="$HERE/../../src/hibana"; IMG=hibana-env:13.0.1
docker build -q -t "$IMG" "$HERE"
echo "== image $(docker image inspect "$IMG" --format '{{.Id}}')"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e UV_CACHE_DIR=/uvcache/cache \
  -e UV_PYTHON_INSTALL_DIR=/uvcache/python -v "$HERE/uvcache:/uvcache" -v "$SRC:/hibana" -w /hibana "$IMG" \
  bash -c 'uv --version && git config --global --add safe.directory /hibana && git rev-parse HEAD && uv sync --frozen 2>&1 | tail -5 && uv run python -c "import torch, sys; print(\"python\", sys.version.split()[0], \"torch\", torch.__version__, \"cuda\", torch.version.cuda)"'
