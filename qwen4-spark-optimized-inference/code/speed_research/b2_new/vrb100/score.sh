#!/usr/bin/env bash
# Scores the replies like Phase 3 (optimized_inference/p3/score_p4.sh: VRB's bench.py, strict format; a resumed block is merged the same way), then analyze.py.   score.sh [root]
set -u
cd "$(dirname "$0")"
V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}; M=$PWD/../../../optimized_inference/p3/merge_resume.py
R=$(realpath "${1:-private/p3}"); C=$R/combined/b2
mkdir -p "$C"; chmod 700 "$R/combined" "$C"
for s in public dev holdout; do
  for q in Q1 Q2 Q3 Q4; do
    if [ -f "$R/b2_${q}r/segment.json" ]; then python3 "$M" "$R/b2_$q" "$s"; elif [ -f "$R/b2_$q/preds_$s.jsonl" ]; then cat "$R/b2_$q/preds_$s.jsonl"; fi
  done > "$C/preds_$s.jsonl"
  echo "$s: $(wc -l < "$C/preds_$s.jsonl") predictions"
  (cd "$V" && python3 bench.py score --split "$s" --predictions "$C/preds_$s.jsonl" --details) > "$C/score_$s.json" 2> "$C/score_$s.err" || echo "FAILED score $s"
done
python3 analyze.py "$R" b2 > /dev/null || echo "FAILED analyze"
echo "SCORE-DONE $(date -Is)"
