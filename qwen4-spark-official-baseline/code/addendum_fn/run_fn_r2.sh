#!/usr/bin/env bash
# Addendum A1, revision 2 (see ADDENDUM.md): Flash Next with the revision-1 seccomp profile and
# --gpu-memory-utilization 0.7 (12 GiB memory guard unchanged), after A2 (addendum_conc/run_conc.sh) has ended.
# The community image is pinned to the one used on 2026-12-11 and 2026-12-13 (no pull).
#   nohup setsid addendum_fn/run_fn_r2.sh > private/run1_fn_r2/run_fn_r2.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
E=$(pwd)
A=$E/addendum_fn
V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
R=$E/private/run1_fn_r2
C=$E/private/run1_combined_r2
S=$E/s0/results_fn_r2
IMG=eugr/spark-vllm-b12x:latest
IMG_ID=sha256:c34501ebfa793ce49408a72e559e70b765fd1e28e1f6012370a744635340cc02
LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R" "$S"; chmod 700 "$E/private" "$R"
echo $$ > "$R/run_fn_r2.pid"
echo "start $(date -Is)"
bash "$LOCKSH" verify "$A/addendum.lock" || { echo "LOCK MISMATCH (addendum)"; exit 1; }
bash "$LOCKSH" verify-prefix "$A/ADDENDUM.locked.md" "$A/ADDENDUM.md" || { echo "ADDENDUM PREFIX MISMATCH"; exit 1; }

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

# 0. wait for A2 to end (its result does not matter here; only recorded)
PC=$(cat "$E/private/run2_conc/run_conc.pid")
echo "waiting for A2 run_conc ($PC)"
while alive "$PC" run_conc.sh; do sleep 300; done
grep -q '^CONC-DONE' "$E/private/run2_conc/run_conc.log" && echo "A2 ended with CONC-DONE $(date -Is)" \
  || echo "A2 ended without CONC-DONE $(date -Is) (recorded; revision 2 still runs)"
bash "$LOCKSH" verify "$E/baseline.lock" || { echo "LOCK MISMATCH (baseline)"; exit 1; }
bash "$LOCKSH" verify "$A/addendum.lock" || { echo "LOCK MISMATCH (addendum)"; exit 1; }
GOT=$(docker image inspect -f '{{.Id}}' "$IMG" 2>/dev/null)
[ "$GOT" = "$IMG_ID" ] || { echo "IMAGE MISMATCH: $IMG is '$GOT', not $IMG_ID: Flash Next not run"; echo "ADDENDUM-R2-DONE $(date -Is)"; exit 1; }
echo "image ok: $IMG = $IMG_ID"

# 1. seccomp check (same pass rule as revision 1), then stage 0 (locked s0.py, ladder = the two 0.7 configs)
gpu_free
echo "seccomp check $(date -Is)"
python3 "$A/seccomp/check_profile.py" --profile "$A/seccomp/docker-29.6.2-default-plus-io_uring.json" \
  --out "$S/seccomp_check.json" > "$S/seccomp_check.log" 2>&1
cat "$S/seccomp_check.log"
grep -q '^SECCOMP-CHECK PASS' "$S/seccomp_check.log" || { echo "SECCOMP CHECK FAILED: Flash Next not run"; echo "ADDENDUM-R2-DONE $(date -Is)"; exit 1; }
echo "stage 0 fn (rev 2, gpu-memory-utilization 0.7) $(date -Is)"
python3 -u "$A/s0_fn_r2.py" --model fn --out "$S/fn" > "$S/fn.log" 2>&1 || echo "FAILED s0 fn (see fn.log)"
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

# 3. combined summary: Inkling and 27B from the main run, Flash Next from revision 2 (locked analyze_vrb.py)
mkdir -p "$C"; chmod 700 "$C"
ln -sfn ../run1/inkling "$C/inkling"
ln -sfn ../run1/q27 "$C/q27"
ln -sfn ../run1_fn_r2/fn "$C/fn"
python3 "$E/vrb/analyze_vrb.py" "$C" > "$C/summary.md" 2> "$C/analyze.err" || echo "FAILED analyze (see analyze.err)"

# 4. scheduler statistics of the Flash Next block (report-only; same script as addendum A2)
for d in "$R/fn/block" "$R/fn/block_retry"; do
  [ -d "$d" ] && python3 "$E/addendum_conc/sched_stats.py" "$d" >> "$R/fn_sched_stats.txt" 2>&1
done
bash "$LOCKSH" verify "$E/baseline.lock" && echo "baseline lock ok after the run" || echo "LOCK MISMATCH (baseline) after the run"
bash "$LOCKSH" verify "$A/addendum.lock" && echo "addendum lock ok after the run" || echo "LOCK MISMATCH (addendum) after the run"
echo "ADDENDUM-R2-DONE $(date -Is)"
