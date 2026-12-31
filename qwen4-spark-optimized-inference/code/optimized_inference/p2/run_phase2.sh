#!/usr/bin/env bash
# Phase 2 (PLAN.md): checks for b0 (also writes prompt_counts.json and probe_rows.json), then b1, b2, b3.
# Before each: plan lock checks; wait until no GPU process is left and MemAvailable is back above 100 GiB.
set -u
cd "$(dirname "$0")/.."
L=${LOCKSH:?set LOCKSH to a lock-check script}
bash $L verify plan_v1.lock || exit 1
bash $L verify-prefix PLAN.locked.md PLAN.md || exit 1
idle() { for _ in $(seq 1 120); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && \
  [ "$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)" -ge 100 ] && return 0; sleep 5; done; return 1; }
for bx in b0 b1 b2 b3; do
  idle || { echo "STOP GPU not idle before $bx"; exit 1; }
  echo "$(date -Iseconds) P2 $bx"
  python3 -u p2/checks.py --bx "$bx" || echo "FAILED P2 $bx"
done
echo "PHASE2-DONE $(date -Iseconds)"
