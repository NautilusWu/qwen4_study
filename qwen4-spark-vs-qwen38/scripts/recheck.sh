#!/usr/bin/env bash
# Recompute every table and test from the published data (this folder's data/ and Part 1's data/ next to it) and
# compare with data/ (no GPU, no task files). Expected last lines:
#   tests_preregistered.json: all match
#   reported_only.json: all match
set -euo pipefail
cd "$(dirname "$0")/.."
test -f ../qwen4-spark-fp8-engines/data/e3_items.csv || { echo "Part 1's folder (../qwen4-spark-fp8-engines) is missing"; exit 1; }
python3 -B code/tables.py --check
