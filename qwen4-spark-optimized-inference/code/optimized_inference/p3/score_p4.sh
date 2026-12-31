#!/usr/bin/env bash
# After Phase 3 (PLAN.md): per config, join the four blocks' predictions into private/p3/combined/<bx>/preds_<split>.jsonl,
# score each split with VRB's bench.py score --details (Part 3's grader: strict format, the last line must be
# FINAL: <JSON> and match exactly), then write the summary with analyze_p4.py. Ids, counts and numbers only.
set -u
cd "$(dirname "$0")/.."
V=${VRB_DIR:?set VRB_DIR to the VRB-100 v1.0.0 folder}
R=${1:-$(pwd)/private/p3}   # optional root (tests)
C=$R/combined
mkdir -p "$C"; chmod 700 "$C"
for bx in b0 b1 b2 b3; do
  mkdir -p "$C/$bx"; chmod 700 "$C/$bx"
  for s in public dev holdout; do
    : > "$C/$bx/preds_$s.jsonl"
    for q in Q1 Q2 Q3 Q4; do
      if [ -f "$R/${bx}_${q}r/segment.json" ]; then  # v2b: a stopped block continued in <bx>_<q>r (merge_resume.py)
        python3 p3/merge_resume.py "$R/${bx}_$q" "$s" >> "$C/$bx/preds_$s.jsonl" || echo "FAILED merge $bx $q $s"
      else
        [ -f "$R/${bx}_$q/preds_$s.jsonl" ] && cat "$R/${bx}_$q/preds_$s.jsonl" >> "$C/$bx/preds_$s.jsonl"
      fi
    done
    echo "$bx $s: $(wc -l < "$C/$bx/preds_$s.jsonl") predictions"
    (cd "$V" && python3 bench.py score --split "$s" --predictions "$C/$bx/preds_$s.jsonl" --details) \
      > "$C/$bx/score_$s.json" 2> "$C/$bx/score_$s.err" || echo "FAILED score $bx $s"
  done
done
python3 p3/analyze_p4.py "$R" > "$C/summary.md" 2> "$C/analyze.err" || echo "FAILED analyze (see analyze.err)"
echo "SCORE-DONE $(date -Iseconds)"
