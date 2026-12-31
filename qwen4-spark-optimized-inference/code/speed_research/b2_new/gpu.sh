#!/usr/bin/env bash
# Runs a script of this folder in B2's image after installing the B2-opt recipe there, GPU, no network. ../drafter_ft is /ft, ../second_block /sb, the downloaded drafter /dmtp.
set -euo pipefail
cd "$(dirname "$0")"
for _ in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 2; done
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] || { echo "GPU busy"; exit 1; }
R=${B2OPT_RECIPE:?set B2OPT_RECIPE to a patched clone (recipes/b2-opt)}
IMAGE=$(sed -n 's/^IMAGE=//p' "$R/run.sh" | tr -d '"')
KH=$(cd "$R/files/kernels" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-12)
exec docker run --rm --name "new-offline" --gpus all --ipc=host --ulimit nofile=65536:65536 --network=none --cpuset-cpus 5-9,15-19 -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e TRITON_CACHE_DIR=/w/private/triton -e PYTHONPATH=/w:/ft:/sb -e DT_DATA= -e DT_MEMFRAC= -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v "$PWD":/w -v "$(cd ../drafter_ft && pwd)":/ft:ro \
  -v "$(cd ../second_block && pwd)":/sb:ro -v "$R/files":/recipe/files:ro -v "$R/cache/kernels/$KH":/pfk:ro \
  -v ${HF_DIR:?}/extra:/hf:ro --entrypoint bash "$IMAGE" -c 'python3 /recipe/files/apply.py >&2 && exec python3 -u "/w/$0" "$@"' "$@"
