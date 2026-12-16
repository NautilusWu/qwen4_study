#!/usr/bin/env bash
# Addendum A3 (see ADDENDUM.md): Qwen4-35B-A3B-FP8 in the Spark baseline. Runs only after the smoke test passed:
# stage 0 (s0_q4.py: locked s0.py main(), ladder as 27B/Inkling) -> client count (make_s0_q4_final.py, user's choice b) -> VRB-100 (locked
# run_vrb.py) -> scores -> summary with the locked analyze_vrb.py via analyze_q4.py. Prints A3-DONE at the end.
#   nohup setsid addendum_q4/run_q4.sh > private/run3_q4/run_q4.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
E=$(pwd)
A=$E/addendum_q4
V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
R=$E/private/run3_q4
C=$E/private/run3_combined
S=$E/s0/results_q4
LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R" "$S"; chmod 700 "$E/private" "$R"
echo $$ > "$R/run_q4.pid"
echo "start $(date -Is)"
bash "$LOCKSH" verify "$A/q4.lock" || { echo "LOCK MISMATCH (A3)"; exit 1; }
bash "$LOCKSH" verify-prefix "$A/ADDENDUM.locked.md" "$A/ADDENDUM.md" || { echo "ADDENDUM PREFIX MISMATCH"; exit 1; }
bash "$LOCKSH" verify "$E/baseline.lock" || { echo "LOCK MISMATCH (baseline)"; exit 1; }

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

watch_port() {   # same as run_all.sh
  ( echo "start $(date '+%F %T') runner=$1"
    while kill -0 "$1" 2>/dev/null; do
      ss -tnp 2>/dev/null | awk '$5 ~ /:8120$/' | grep -v "pid=$1," | sed "s/^/$(date '+%F %T') /"
      sleep 5
    done
    echo "end $(date '+%F %T')" ) >> "$2" 2>&1 &
}

# 0. the smoke test (run_smoke_q4.sh) must have ended with SMOKE-DONE PASS
PS=$(cat "$A/smoke_q4/run_smoke.pid")
echo "waiting for the smoke test ($PS)"
while alive "$PS" run_smoke_q4.sh; do sleep 300; done
grep -q '^SMOKE-DONE PASS' "$A/smoke_q4/run_smoke.log" || { echo "SMOKE TEST NOT PASSED: A3 not run"; echo "A3-DONE $(date -Is)"; exit 1; }
echo "smoke test passed: $(grep '^SMOKE-DONE' "$A/smoke_q4/run_smoke.log")"

# 1. stage 0
gpu_free
echo "stage 0 q4 $(date -Is)"
python3 -u "$A/s0_q4.py" --out "$S/q4" > "$S/q4.log" 2>&1 || echo "FAILED s0 q4 (see q4.log)"
grep -E '^(S0-DONE|START FAILED|CHECK ERROR|SCAN chosen)' "$S/q4.log"

# 2. client count (user's choice b): min(scan choice, floor(KV tokens / 65,536))
if [ -f "$S/q4/s0.json" ]; then
  python3 "$A/make_s0_q4_final.py" "$S/q4" "$S/q4/s0_final.json" \
    || { echo "FAILED client count (no KV size): VRB not run"; echo "A3-DONE $(date -Is)"; exit 1; }
else
  echo "no s0.json for q4: VRB not run"; echo "A3-DONE $(date -Is)"; exit 1
fi

# 3. VRB-100 (locked run_vrb.py; it skips if stage 0 did not pass)
gpu_free
echo "vrb q4 $(date -Is)"
mkdir -p "$R/q4"; chmod 700 "$R/q4"
python3 -u "$E/vrb/run_vrb.py" --model q4 --s0 "$S/q4/s0_final.json" --out "$R/q4" > "$R/q4.log" 2>&1 &
PY=$!
watch_port $PY "$R/q4/conn_watch.log"
wait $PY || echo "FAILED vrb q4 (see q4.log)"
grep -E '^(SKIP|server ready|BLOCK-DONE|START FAILED|VRB-DONE)' "$R/q4.log"
echo "other clients on 8120 (q4): $(grep -c -v -E '^(start|end) ' "$R/q4/conn_watch.log" 2>/dev/null) lines"
for s in public dev holdout; do
  [ -f "$R/q4/preds_$s.jsonl" ] || continue
  (cd "$V" && python3 bench.py score --split "$s" --predictions "$R/q4/preds_$s.jsonl" --details) \
    > "$R/q4/score_$s.json" 2> "$R/q4/score_$s.err" || echo "FAILED score q4 $s"
done

# 4. combined summary: Inkling and 27B from the main run, Flash Next from A1 revision 2, Qwen4 from A3
mkdir -p "$C"; chmod 700 "$C"
ln -sfn ../run1/inkling "$C/inkling"
ln -sfn ../run1/q27 "$C/q27"
ln -sfn ../run1_fn_r2/fn "$C/fn"
ln -sfn ../run3_q4/q4 "$C/q4"
python3 "$A/analyze_q4.py" "$C" > "$C/summary.md" 2> "$C/analyze.err" || echo "FAILED analyze (see analyze.err)"

# 5. scheduler statistics of the Qwen4 block (report-only; same script as addendum A2)
for d in "$R/q4/block" "$R/q4/block_retry"; do
  [ -d "$d" ] && python3 "$E/addendum_conc/sched_stats.py" "$d" >> "$R/q4_sched_stats.txt" 2>&1
done
bash "$LOCKSH" verify "$E/baseline.lock" && echo "baseline lock ok after the run" || echo "LOCK MISMATCH (baseline) after the run"
bash "$LOCKSH" verify "$A/q4.lock" && echo "A3 lock ok after the run" || echo "LOCK MISMATCH (A3) after the run"
echo "A3-DONE $(date -Is)"
