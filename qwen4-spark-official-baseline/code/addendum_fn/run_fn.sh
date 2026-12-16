#!/usr/bin/env bash
# Addendum A1, revision 1 (see ADDENDUM.md): Flash Next with a custom seccomp profile (Docker 29.6.2 default +
# io_uring), after the main run_all.sh.
#   nohup setsid addendum_fn/run_fn.sh > private/run1_fn_sec/run_fn.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
E=$(pwd)
A=$E/addendum_fn
V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
R=$E/private/run1_fn_sec
C=$E/private/run1_combined
S=$E/s0/results_fn_sec
LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R" "$S"; chmod 700 "$E/private" "$R"
echo $$ > "$R/run_fn.pid"
echo "start $(date -Is)"
bash "$LOCKSH" verify "$A/addendum.lock" || { echo "LOCK MISMATCH (addendum)"; exit 1; }
bash "$LOCKSH" verify-prefix "$A/ADDENDUM.locked.md" "$A/ADDENDUM.md" || { echo "ADDENDUM PREFIX MISMATCH"; exit 1; }

# 0. wait for the main pipeline to end with ALL-DONE
P=$(cat "$E/private/run1/run_all.pid")
while kill -0 "$P" 2>/dev/null; do sleep 300; done
grep -q '^ALL-DONE' "$E/private/run1/run_all.log" || { echo "main pipeline ended without ALL-DONE: addendum not run"; exit 1; }
echo "main pipeline done $(date -Is)"
bash "$LOCKSH" verify "$E/baseline.lock" || { echo "LOCK MISMATCH (baseline)"; exit 1; }
bash "$LOCKSH" verify "$A/addendum.lock" || { echo "LOCK MISMATCH (addendum)"; exit 1; }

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

# 1. stage 0 (locked s0.py, ladder = the two custom-seccomp configs), after the seccomp check
gpu_free
echo "seccomp check $(date -Is)"
python3 "$A/seccomp/check_profile.py" --profile "$A/seccomp/docker-29.6.2-default-plus-io_uring.json" \
  --out "$S/seccomp_check.json" > "$S/seccomp_check.log" 2>&1
cat "$S/seccomp_check.log"
grep -q '^SECCOMP-CHECK PASS' "$S/seccomp_check.log" || { echo "SECCOMP CHECK FAILED: Flash Next not run"; echo "ADDENDUM-DONE $(date -Is)"; exit 1; }
echo "stage 0 fn (seccomp) $(date -Is)"
python3 -u "$A/s0_fn_sec.py" --model fn --out "$S/fn" > "$S/fn.log" 2>&1 || echo "FAILED s0 fn (see fn.log)"
grep -E '^(S0-DONE|START FAILED|CHECK ERROR|SCAN chosen)' "$S/fn.log"

# 2. VRB-100 (locked run_vrb.py; it skips if stage 0 did not pass)
if [ -f "$S/fn/s0.json" ]; then
  gpu_free
  echo "vrb fn $(date -Is)"
  mkdir -p "$R/fn"; chmod 700 "$R/fn"
  python3 -u "$E/vrb/run_vrb.py" --model fn --s0 "$S/fn/s0.json" --out "$R/fn" > "$R/fn.log" 2>&1 &
  PY=$!
  watch_port $PY "$R/fn/conn_watch.log"
  wait $PY || echo "FAILED vrb fn (see fn.log)"
  grep -E '^(SKIP|BLOCK-DONE|START FAILED|VRB-DONE)' "$R/fn.log"
  echo "other clients on 8120 (fn): $(grep -c -v -E '^(start|end) ' "$R/fn/conn_watch.log" 2>/dev/null) lines"
  for s in public dev holdout; do
    [ -f "$R/fn/preds_$s.jsonl" ] || continue
    (cd "$V" && python3 bench.py score --split "$s" --predictions "$R/fn/preds_$s.jsonl" --details) \
      > "$R/fn/score_$s.json" 2> "$R/fn/score_$s.err" || echo "FAILED score fn $s"
  done
else
  echo "no s0.json for fn"
fi

# 3. combined summary: Inkling and 27B from the main run, Flash Next from this addendum (locked analyze_vrb.py)
mkdir -p "$C"; chmod 700 "$C"
ln -sfn ../run1/inkling "$C/inkling"
ln -sfn ../run1/q27 "$C/q27"
ln -sfn ../run1_fn_sec/fn "$C/fn"
python3 "$E/vrb/analyze_vrb.py" "$C" > "$C/summary.md" 2> "$C/analyze.err" || echo "FAILED analyze (see analyze.err)"
bash "$LOCKSH" verify "$E/baseline.lock" && echo "baseline lock ok after the run" || echo "LOCK MISMATCH (baseline) after the run"
bash "$LOCKSH" verify "$A/addendum.lock" && echo "addendum lock ok after the run" || echo "LOCK MISMATCH (addendum) after the run"
echo "ADDENDUM-DONE $(date -Is)"
