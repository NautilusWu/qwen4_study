#!/usr/bin/env bash
# Second VRB-100 run of the new version (PLAN.md): the first run's script (../vrb100/run_all.sh) with its own folder, lock and names. Nothing else may run on the machine.
#   setsid nohup bash -c 'echo $$ > run.pid; exec ./run_all.sh' > run.log 2>&1 &
# SMOKE=1: the same script end to end with two public items per block, 2 blocks, short speed checks, into private/smoke/.
set -u
cd "$(dirname "$0")"
Q=$(cd "$PWD" && while [ ! -d optimized_inference ]; do cd ..; done && pwd)   # as run: a local path; this repository's code/ folder
stop() { echo "STOP $* $(date -Is)"; exit 1; }
locks() { [ -n "${SMOKE:-}" ] && return 0
  sha256sum -c vrb100_s2.lock --quiet && sha256sum -c first_run.sha256 --quiet && (cd ../vrb100 && sha256sum -c vrb100.lock --quiet && sha256sum -c refs.sha256 --quiet) && (cd .. && sha256sum -c new.lock --quiet) && (cd $Q/b2_opt && sha256sum -c b2opt.lock --quiet) && \
  (cd $Q/optimized_inference && sha256sum -c plan_v2b.lock --quiet) && echo "LOCK ok $(date -Is)"; }
weights() { (cd ../vrb100 && sha256sum -c weights.sha256 --quiet) || return 1                # 18.5 GB; dropped from the page cache again
  (cd ../vrb100 && while read -r _ f; do dd if="$f" iflag=nocache count=0 status=none; done < weights.sha256); echo "WEIGHTS ok $(date -Is)"; }
idle() { for _ in $(seq 1 240); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ -z "$(docker ps -q)" ] && \
  [ "$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)" -ge 100 ] && return 0; sleep 5; done; return 1; }
env_() { { date -Is; DISPLAY=:1 xset q | grep -E 'Monitor is|Standby|DPMS is'; DISPLAY=:1 xrandr | grep -c disconnected
  nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw --format=csv,noheader; uname -r; cat /proc/sys/vm/compaction_proactiveness; uptime; } >> "$1/env.txt" 2>&1; }
check() { # $1 = before|after: plain B2 on the public contexts of 2026-12-23; is a step as long as Phase 3's fit says?
  idle || stop "GPU not idle before the $1 check"
  (cd $Q/b2_opt && B2OPT_GEN=${GEN:-1024} python3 -u bench/run_b2opt.py speed "$RUN-$1" b2) || { echo "FAILED check $1"; return 1; }
  (cd $Q/b2_opt && python3 bench/baseline_reconcile.py "$OUT/check_$1.json" "results/$RUN-$1") > /dev/null && python3 -c "
import json; r = json.load(open('$OUT/check_$1.json'))['speed_run_b2']; a, b = r['step_weighted_ms'], r['phase3_fit_predicts_ms']
print(f'CHECK $1: B2 {a:.3f} ms per step, Phase 3 fit {b:.3f}, ratio {a / b:.4f}, {r[\"steps\"]} steps')"; }
if [ -n "${SMOKE:-}" ]; then R=private/smoke/private/p3; RUN=vrb100s2-smoke; GEN=64; BLOCKS=(Q1 Q2); export VRB_SMOKE=1
else R=private/p3; RUN=vrb100s2; BLOCKS=(Q1 Q2 Q3 Q4); fi
mkdir -p "$R"; OUT=$PWD/$R
locks || stop "lock check failed"
weights || stop "weight files differ"
env_ "$R"
check before || stop "B2 check failed"
for q in "${BLOCKS[@]}"; do
  locks || stop "lock check failed before $q"
  idle || stop "GPU not idle before $q"
  echo "$(date -Is) start $q"
  python3 -u run_vrb.py "$q" || echo "FAILED $q"
  s=$(python3 -c "import json; print(json.load(open('$R/b2_$q/segment.json')).get('stopped'))" 2>/dev/null || echo "no segment.json")
  [ "$s" = None ] || stop "after $q: $s"
done
echo "VRB-DONE $(date -Is)"
check after
env_ "$R"
locks || echo "LOCK CHANGED during the run"
weights || echo "WEIGHTS CHANGED during the run"
./score.sh "$R"
echo "ALL-DONE $(date -Is)"
