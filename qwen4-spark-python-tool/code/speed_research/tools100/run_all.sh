#!/usr/bin/env bash
# The whole run of PLAN.md. A block that stops ends the run; nothing is skipped.
cd "$(dirname "$0")"
echo $$ > run.pid
L=${LOCKSH:?set LOCKSH to a lock-check script}
[ -n "$TOOLS_SMOKE" ] || { bash $L verify tools100.lock > /dev/null && echo "LOCK ok $(date -Is)"; } || { echo "STOP lock"; exit 1; }
(cd ../../b2_opt && sha256sum -c --quiet b2opt.lock) && echo "B2-opt files ok" || { echo "STOP b2opt.lock"; exit 1; }
for q in ${BLOCKS:-Q1 Q2 Q3 Q4} score; do
  echo "$(date -Is) start $q"
  python3 -u run_tools.py $q || { echo "STOP $q $(date -Is)"; docker rm -f p4-b2 p4-pybox > /dev/null 2>&1; exit 1; }
done
[ -n "$TOOLS_SMOKE" ] || { python3 analyze.py > results/summary.txt && echo "ANALYSED"; bash $L verify tools100.lock > /dev/null && echo "LOCK ok $(date -Is)" || echo "LOCK CHANGED"; }
echo "ALL-DONE $(date -Is)"
