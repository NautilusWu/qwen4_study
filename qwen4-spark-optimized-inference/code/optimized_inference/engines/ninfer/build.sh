#!/usr/bin/env bash
# B1: build the environment image, run the minimal GPU test, then build NInfer (release + kernel tests).
# Network is used only here (apt during the image build); compile steps run with --network none.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; SRC="$HERE/../../src/ninfer"; IMG=ninfer-build:13.4.3
docker build -q -t "$IMG" -f "$HERE/Dockerfile.build" "$HERE"
echo "== image $(docker image inspect "$IMG" --format '{{.Id}}')"
echo "== gputest (nvcc 13.4, sm_121a, no network)"
docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" -v "$HERE:/w" -w /w "$IMG" \
  bash -c 'nvcc --version | tail -2 && nvcc -O2 -arch=sm_121a -o /tmp/gputest gputest.cu && /tmp/gputest'
echo "== build dgx-spark-release (no network)"
docker run --rm --gpus all --network none --user "$(id -u):$(id -g)" -v "$SRC:/src" -w /src "$IMG" \
  bash -c 'cmake --preset dgx-spark-release >/dev/null && cmake --build build/dgx-spark-release -j 16 2>&1 | tail -3'
ls -la "$SRC/build/dgx-spark-release/apps/serve/" 2>/dev/null | grep -E 'ninfer' || find "$SRC/build/dgx-spark-release" -maxdepth 3 -name 'ninfer*' -type f
