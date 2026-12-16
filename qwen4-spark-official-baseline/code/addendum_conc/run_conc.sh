#!/usr/bin/env bash
# Addendum A2 (see ADDENDUM.md): Qwen3.8-27B VRB-100 again with 12 clients instead of 32, after the main pipeline
# (run_all.sh) and addendum A1 (addendum_fn/run_fn.sh) have both ended. Then bench.py scoring and the A2 summary.
#   nohup setsid ./run_conc.sh > ../private/run2_conc/run_conc.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
A=$(pwd)
E=$(dirname "$A")
V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
R=$E/private/run2_conc
LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R"; chmod 700 "$E/private" "$R"
echo $$ > "$R/run_conc.pid"
echo "start $(date -Is)"
bash "$LOCKSH" verify "$A/conc.lock" || { echo "LOCK MISMATCH"; exit 1; }
bash "$LOCKSH" verify-prefix "$A/ADDENDUM.locked.md" "$A/ADDENDUM.md" || { echo "ADDENDUM PREFIX MISMATCH"; exit 1; }

alive() {   # pid $1 still running and its command line contains $2 (guards against pid reuse)
  kill -0 "$1" 2>/dev/null && tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null | grep -q "$2"
}

gpu_free() {   # same rule as run_all.sh: 3 minutes in a row with no compute process and no other model or TTS server
  local free=0
  until [ $free -ge 3 ]; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && \
       ! docker ps --format '{{.Names}}' | grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"; then
      free=$((free + 1)); else free=0; fi
    sleep 60
  done
  echo "GPU free since $(date -d '-3 min' +%T)"
}

watch_port() {   # passive: other clients on port 8120 while process $1 runs (same as run_all.sh)
  ( echo "start $(date '+%F %T') runner=$1"
    while kill -0 "$1" 2>/dev/null; do
      ss -tnp 2>/dev/null | awk '$5 ~ /:8120$/' | grep -v "pid=$1," | sed "s/^/$(date '+%F %T') /"
      sleep 5
    done
    echo "end $(date '+%F %T')" ) >> "$2" 2>&1 &
}

# 1. wait until the main pipeline and addendum A1 have both ended
PA=$(cat "$E/private/run1/run_all.pid")
PF=$(cat "$E/private/run1_fn_sec/run_fn.pid")
echo "waiting for run_all ($PA) and run_fn ($PF)"
while alive "$PA" run_all.sh || alive "$PF" run_fn.sh; do sleep 300; done
echo "both ended $(date -Is)"
if ! grep -q '^ALL-DONE' "$E/private/run1/run_all.log"; then
  echo "main pipeline ended without ALL-DONE: A2 not run"; echo "CONC-DONE $(date -Is)"; exit 1
fi
grep -q '^ADDENDUM-DONE' "$E/private/run1_fn_sec/run_fn_rev1.log" && echo "A1 ended with ADDENDUM-DONE" \
  || echo "A1 ended without ADDENDUM-DONE (recorded; A2 still runs)"
bash "$LOCKSH" verify "$A/conc.lock" || { echo "LOCK MISMATCH"; exit 1; }
bash "$LOCKSH" verify "$E/baseline.lock" || { echo "BASELINE LOCK MISMATCH"; exit 1; }

# 2. 27B, 12 clients; everything else as in the main run (locked run_vrb.py, same config, order, seeds, warm-up)
gpu_free
echo "vrb q27 c12 $(date -Is)"
mkdir -p "$R/q27"; chmod 700 "$R/q27"
python3 -u "$E/vrb/run_vrb.py" --model q27 --s0 "$A/s0_q27_c12.json" --out "$R/q27" > "$R/q27.log" 2>&1 &
PY=$!
watch_port $PY "$R/q27/conn_watch.log"
wait $PY || echo "FAILED vrb q27 c12 (see q27.log)"
grep -E '^(SKIP|BLOCK-DONE|START FAILED|VRB-DONE)' "$R/q27.log"
echo "other clients on 8120: $(grep -c -v -E '^(start|end) ' "$R/q27/conn_watch.log" 2>/dev/null) lines"
for s in public dev holdout; do
  [ -f "$R/q27/preds_$s.jsonl" ] || continue
  (cd "$V" && python3 bench.py score --split "$s" --predictions "$R/q27/preds_$s.jsonl" --details) \
    > "$R/q27/score_$s.json" 2> "$R/q27/score_$s.err" || echo "FAILED score q27 c12 $s"
done

# 3. summary
python3 "$A/analyze_conc.py" > "$R/summary.md" 2> "$R/analyze.err" || echo "FAILED analyze (see analyze.err)"
bash "$LOCKSH" verify "$A/conc.lock" && echo "lock ok after the run" || echo "LOCK MISMATCH after the run"
echo "CONC-DONE $(date -Is)"
