#!/usr/bin/env bash
# The author's new version against B2-opt (PLAN.md): speed, then distance to the official FP8.   setsid nohup ./run_all.sh > run.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
lock() { sha256sum -c new.lock --quiet && echo "LOCK ok $(date -Is)"; }
idle() { for _ in $(seq 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ -z "$(docker ps -q)" ] && return; sleep 5; done; echo "STOP machine not idle"; exit 1; }
OURS='new+draft=ours;scale=1;cut=0.12,4:0.15;pair=0.7;topp=0.92'
lock; idle
B2OPT_GEN=3072 python3 -u run_new.py speed speed opt new "$OURS" "$OURS" new opt
python3 report_speed.py results/speed opt | tee results/speed/report.txt
for x in fp8:fp8 opt1:opt new1:new opt2:opt new2:new; do idle; python3 -u kd_run.py "${x%%:*}" "${x##*:}"; done
idle
./gpu.sh kd_an.py fp8 opt1 opt2 new1 new2 2>&1 | grep -v 'Warning\|^  \(from\|warn\)\|apply:' | tee results/kd/report.txt
./gpu.sh kd_an.py opt1 opt2 new1 2>&1 | grep -v 'Warning\|^  \(from\|warn\)\|apply:' | tee -a results/kd/report.txt
./gpu.sh kd_an.py new1 new2 2>&1 | grep -v 'Warning\|^  \(from\|warn\)\|apply:' | tee -a results/kd/report.txt
lock
echo "NEW-ALL-DONE $(date -Is)"
