#!/usr/bin/env bash
# Rebuild the as-run summaries and the README's numbers from the published data (this folder's data/ and Part 3's data/ next to it) with the analysis code as run, and compare
# (no GPU, no task files). Expected: eight lines, each ending in "all match".
set -euo pipefail
cd "$(dirname "$0")/.."
test -f ../qwen4-spark-official-baseline/data/items.csv || { echo "Part 3's folder (../qwen4-spark-official-baseline) is missing"; exit 1; }
test -f ../qwen4-spark-fp8-engines/code/e3_quality/run_e3.py || { echo "Part 1's folder (../qwen4-spark-fp8-engines) is missing"; exit 1; }
python3 -B code/tables.py --check
