#!/usr/bin/env bash
# R0: segments A1, B1, B2, A2, each on a fresh server; waits until no GPU process is left between segments.
set -u
cd "$(dirname "$0")"
bash ${LOCKSH:?set LOCKSH to a lock-check script} verify ../plan_v1.lock || exit 1
for seg in A1 B1 B2 A2; do
  for _ in $(seq 1 120); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 5; done
  echo "$(date -Iseconds) start $seg"
  python3 -u r0.py --seg "$seg" || echo "FAILED $seg"
done
echo "R0-DONE $(date -Iseconds)"
