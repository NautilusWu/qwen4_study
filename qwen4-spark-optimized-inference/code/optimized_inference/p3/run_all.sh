#!/usr/bin/env bash
# Phase 3 (PLAN.md): the 16 segments of the Latin square, row by row (Q1's four segments, then Q2's, ...).
# Before each segment: v2b lock check, wait until no GPU process is left and MemAvailable is back above 100 GiB.
# A segment that stops (retry failed, second guard trip, HTTP 4xx, egress check failed, crash) stops Phase 3.
# v2b (PLAN.md, 2026-12-19, the user chose option A): B2 Q2 stopped on VRB-P038; it continues from that item in
# private/p3/b2_Q2r (run_p4.py --resume-from). That is the only approved resume; any other stopped segment stops here.
set -u
cd "$(dirname "$0")/.."
L=${LOCKSH:?set LOCKSH to a lock-check script}
LOCK=plan_v2b.lock
ORDER=(Q1:b0 Q1:b1 Q1:b3 Q1:b2  Q2:b1 Q2:b2 Q2:b0 Q2:b3  Q3:b2 Q3:b3 Q3:b1 Q3:b0  Q4:b3 Q4:b0 Q4:b2 Q4:b1)
RESUME=(Q2:b2:VRB-P038)
idle() { for _ in $(seq 1 240); do
  [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && \
  [ "$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)" -ge 100 ] && return 0; sleep 5; done; return 1; }
stopped_of() { python3 -c "import json;print(json.load(open('private/p3/$1/segment.json')).get('stopped'))" 2>/dev/null || echo "no segment.json"; }
for seg in "${ORDER[@]}"; do
  blk=${seg%%:*}; bx=${seg##*:}; d=${bx}_${blk}
  bash $L verify $LOCK >/dev/null || { echo "STOP lock check failed before $bx $blk"; exit 1; }
  if [ -f "private/p3/$d/segment.json" ]; then
    st=$(stopped_of "$d")
    if [ "$st" = "None" ]; then echo "skip $bx $blk (done)"; continue; fi
    from=""; for r in "${RESUME[@]}"; do [ "${r%:*}" = "$blk:$bx" ] && from=${r##*:}; done
    [ -n "$from" ] || { echo "STOP $bx $blk stopped earlier ($st), no approved resume"; exit 1; }
    if [ -f "private/p3/${d}r/segment.json" ]; then
      st=$(stopped_of "${d}r")
      if [ "$st" = "None" ]; then echo "skip $bx $blk (done, resumed)"; continue; fi
      echo "STOP $bx $blk: the resume stopped earlier ($st)"; exit 1
    fi
    idle || { echo "STOP GPU not idle before $bx $blk resume"; exit 1; }
    echo "$(date -Iseconds) start $bx $blk resume from $from"
    python3 -u p3/run_p4.py --bx "$bx" --block "$blk" --resume-from "$from" || echo "FAILED $bx $blk resume"
    st=$(stopped_of "${d}r")
    if [ "$st" != "None" ]; then echo "STOP after $bx $blk resume: $st"; exit 1; fi
    continue
  fi
  idle || { echo "STOP GPU not idle before $bx $blk"; exit 1; }
  echo "$(date -Iseconds) start $bx $blk"
  python3 -u p3/run_p4.py --bx "$bx" --block "$blk" || echo "FAILED $bx $blk"
  stopped=$(stopped_of "$d")
  if [ "$stopped" != "None" ]; then echo "STOP after $bx $blk: $stopped"; exit 1; fi
done
echo "PHASE3-DONE $(date -Iseconds)"
