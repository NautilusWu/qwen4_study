#!/usr/bin/env bash
# Addendum A3 smoke test (before locking; public prompts only; see ADDENDUM.md "冒烟测试"; approved by the user
# 2026-12-14). Waits for Flash Next revision 2 (addendum_fn/run_fn_r2.sh) to end and the GPU to be free, then runs
# smoke_q4.py once. Prints SMOKE-DONE PASS|PROBLEMS.
#   nohup setsid addendum_q4/run_smoke_q4.sh > addendum_q4/smoke_q4/run_smoke.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
E=$(pwd)
A=$E/addendum_q4
O=$A/smoke_q4
LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$O"
echo $$ > "$O/run_smoke.pid"
echo "start $(date -Is)"

alive() {   # pid $1 still running and its command line contains $2 (guards against pid reuse)
  kill -0 "$1" 2>/dev/null && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -q "$2"
}

gpu_free() {   # same rule as run_all.sh
  local free=0
  until [ $free -ge 3 ]; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && \
       ! docker ps --format '{{.Names}}' | grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"; then
      free=$((free + 1)); else free=0; fi
    sleep 60
  done
  echo "GPU free since $(date -d '-3 min' +%T)"
}

PF=$(cat "$E/private/run1_fn_r2/run_fn_r2.pid")
echo "waiting for Flash Next revision 2 ($PF)"
while alive "$PF" run_fn_r2.sh; do sleep 300; done
grep -q '^ADDENDUM-R2-DONE' "$E/private/run1_fn_r2/run_fn_r2.log" && echo "A1 rev 2 ended $(date -Is)" \
  || echo "A1 rev 2 ended without ADDENDUM-R2-DONE $(date -Is) (recorded)"
bash "$LOCKSH" verify "$E/baseline.lock" > /dev/null && echo "baseline lock ok" || echo "baseline lock MISMATCH (recorded)"
mkdir -p ${SB_CACHE_DIR:?set SB_CACHE_DIR}/q4/{vllm,flashinfer,triton,b12x}
gpu_free
echo "display: $(DISPLAY=:1 xrandr --listmonitors 2>/dev/null | head -n 1) | $(DISPLAY=:1 xset q 2>/dev/null | grep -o 'Monitor is [A-Za-z]*')"
python3 -u "$A/smoke_q4.py" --out "$O" 2>&1 | tee "$O/smoke.log" | grep -E '^(server ready|START FAILED|CHECK|SMOKE)'
echo "end $(date -Is)"
