#!/usr/bin/env bash
# Rebuild the as-run summaries and the README's numbers from the published data (this folder's data/, and the folders of Parts 1, 3 and 4 next to it) with the analysis code as run, and compare
# (no GPU, no task files; about a minute). Expected: seven lines, each ending in "all match".
set -euo pipefail
cd "$(dirname "$0")/.."
for d in qwen4-spark-fp8-engines qwen4-spark-official-baseline qwen4-spark-optimized-inference; do
  test -d "../$d" || { echo "the folder ../$d is missing: keep the parts side by side, as in the repository"; exit 1; }
done
python3 -B code/tables.py --check
