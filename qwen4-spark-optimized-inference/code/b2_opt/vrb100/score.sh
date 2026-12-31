#!/usr/bin/env bash
# Scores B2-opt's replies like Phase 3 (optimized_inference/p3/score_p4.sh: VRB's bench.py, strict format), then analyze.py.   score.sh [root]
set -u
cd "$(dirname "$0")"
V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}
R=$(realpath "${1:-private/p3}"); C=$R/combined/b2
mkdir -p "$C"; chmod 700 "$R/combined" "$C"
for s in public dev holdout; do
  cat "$R"/b2_Q[1-4]/preds_$s.jsonl > "$C/preds_$s.jsonl"
  echo "$s: $(wc -l < "$C/preds_$s.jsonl") predictions"
  (cd "$V" && python3 bench.py score --split "$s" --predictions "$C/preds_$s.jsonl" --details) > "$C/score_$s.json" 2> "$C/score_$s.err" || echo "FAILED score $s"
done
[ -n "${NO_ANALYSIS:-}" ] || python3 analyze.py "$R" b2 > /dev/null || echo "FAILED analyze"
echo "SCORE-DONE $(date -Is)"
