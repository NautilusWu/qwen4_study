#!/usr/bin/env bash
# Spark baseline (see PLAN.md): stage 0 for Inkling, 27B, Flash Next (after its download), then VRB-100 for every model
# that passed, in the order Inkling, Flash Next, 27B; then bench.py scoring and the summary.
#   nohup setsid ./run_all.sh > private/run1/run_all.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
E=$(pwd)
V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}   # as run: a local path
R=$E/private/run1
S=$E/s0/results
LOCKSH=${LOCKSH:?set LOCKSH to a lock-check script}   # as run: the path of our lock-check script
FN_DONE=$E/downloads/Qwen3.8-Flash-Next-FP4-Local-b9ce18a6.done
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$R" "$S"; chmod 700 "$E/private" "$R"
echo $$ > "$R/run_all.pid"
echo "start $(date -Is)"
bash "$LOCKSH" verify "$E/baseline.lock" || { echo "LOCK MISMATCH"; exit 1; }
bash "$LOCKSH" verify-prefix "$E/PLAN.locked.md" "$E/PLAN.md" || { echo "PLAN PREFIX MISMATCH"; exit 1; }

gpu_free() {   # 3 minutes in a row with no compute process and no other model or TTS server
  local free=0
  until [ $free -ge 3 ]; do
    if [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && \
       ! docker ps --format '{{.Names}}' | grep -q -E "^(${BLOCKERS_RE:-q4-bench-server|sb-server})$"; then
      free=$((free + 1)); else free=0; fi
    sleep 60
  done
  echo "GPU free since $(date -d '-3 min' +%T)"
}

watch_port() {   # passive: other clients on port 8120 while process $1 runs
  ( echo "start $(date '+%F %T') runner=$1"
    while kill -0 "$1" 2>/dev/null; do
      ss -tnp 2>/dev/null | awk '$5 ~ /:8120$/' | grep -v "pid=$1," | sed "s/^/$(date '+%F %T') /"
      sleep 5
    done
    echo "end $(date '+%F %T')" ) >> "$2" 2>&1 &
}

# 1. stage 0
for m in inkling q27 fn; do
  if [ $m = fn ]; then
    until [ -f "$FN_DONE" ] || grep -q -E '^(ALL-DONE|SOME-FAILED)' "$E/downloads/download.log"; do sleep 60; done
    if [ ! -f "$FN_DONE" ]; then
      echo "fn download failed: stage 0 not run"
      echo '{"model": "fn", "pass": false, "attempts": [], "why": "download failed"}' > "$S/fn_s0_skipped.json"
      mkdir -p "$S/fn"; cp "$S/fn_s0_skipped.json" "$S/fn/s0.json"
      continue
    fi
  fi
  gpu_free
  echo "stage 0 $m $(date -Is)"
  python3 -u "$E/s0/s0.py" --model $m --out "$S/$m" > "$S/$m.log" 2>&1 || echo "FAILED s0 $m (see $m.log)"
  grep -E '^(S0-DONE|START FAILED|CHECK ERROR|SCAN chosen)' "$S/$m.log"
done

# 2. VRB-100
for m in inkling fn q27; do
  [ -f "$S/$m/s0.json" ] || { echo "no s0.json for $m"; continue; }
  gpu_free
  echo "vrb $m $(date -Is)"
  mkdir -p "$R/$m"; chmod 700 "$R/$m"
  python3 -u "$E/vrb/run_vrb.py" --model $m --s0 "$S/$m/s0.json" --out "$R/$m" > "$R/$m.log" 2>&1 &
  PY=$!
  watch_port $PY "$R/$m/conn_watch.log"
  wait $PY || echo "FAILED vrb $m (see $m.log)"
  grep -E '^(SKIP|BLOCK-DONE|START FAILED|VRB-DONE|predictions)' "$R/$m.log"
  echo "other clients on 8120 ($m): $(grep -c -v -E '^(start|end) ' "$R/$m/conn_watch.log" 2>/dev/null) lines"
  for s in public dev holdout; do
    [ -f "$R/$m/preds_$s.jsonl" ] || continue
    (cd "$V" && python3 bench.py score --split "$s" --predictions "$R/$m/preds_$s.jsonl" --details) \
      > "$R/$m/score_$s.json" 2> "$R/$m/score_$s.err" || echo "FAILED score $m $s"
  done
done

# 3. summary
python3 "$E/vrb/analyze_vrb.py" "$R" > "$R/summary.md" 2> "$R/analyze.err" || echo "FAILED analyze (see analyze.err)"
bash "$LOCKSH" verify "$E/baseline.lock" && echo "lock ok after the run" || echo "LOCK MISMATCH after the run"
echo "ALL-DONE $(date -Is)"
