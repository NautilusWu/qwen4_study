#!/usr/bin/env bash
# Rebuild the three as-run summaries and the after-the-run numbers from the published data (this folder's data/, and
# Part 1's and Part 2's data/ next to it) with the locked analysis code, and compare (no GPU, no task files).
# Expected last lines:
#   summary_main_r2.md: all match
#   summary_a3.md: all match
#   summary_a2.md: all match
#   posthoc.json: all match
set -euo pipefail
cd "$(dirname "$0")/.."
test -f ../qwen4-spark-fp8-engines/data/e3_items.csv || { echo "Part 1's folder (../qwen4-spark-fp8-engines) is missing"; exit 1; }
test -f ../qwen4-spark-vs-qwen38/data/p2_items.csv || { echo "Part 2's folder (../qwen4-spark-vs-qwen38) is missing"; exit 1; }
python3 -B code/tables.py --check
