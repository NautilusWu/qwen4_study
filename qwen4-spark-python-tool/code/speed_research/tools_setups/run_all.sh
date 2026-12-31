#!/usr/bin/env bash
# The whole run of PLAN.md: the new version, then the official FP8. A block that stops ends its setup; the other setup still runs. Nothing else may run on the machine.
#   setsid nohup bash -c 'echo $$ > run.pid; exec ./run_all.sh' > run.log 2>&1 &
# TOOLS_SMOKE=1 BLOCKS=Q1: the same script end to end with two public problems per block, other seeds and folders.
cd "$(dirname "$0")"
Q=${STUDY_ROOT:?set STUDY_ROOT to the folder with optimized_inference/, b2_opt/ and speed_research/}
R=results; P=private; [ -z "${TOOLS_SMOKE:-}" ] || { R=results_smoke; P=private_smoke; }
locks() { { [ -n "${TOOLS_SMOKE:-}" ] || sha256sum -c setups.lock --quiet; } && (cd ../tools100 && grep -v '  PLAN.md$' tools100.lock | sha256sum -c --quiet -) && (cd ../b2_new && sha256sum -c new.lock --quiet) && \
  (cd $Q/b2_opt && sha256sum -c b2opt.lock --quiet) && (cd $Q/optimized_inference && sha256sum -c plan_v2b.lock --quiet) && echo "LOCK ok $(date -Is)"; }
weights() { (cd ../b2_new/vrb100 && sha256sum -c weights.sha256 --quiet) || return 1                              # the author's files, 18.5 GB; dropped from the page cache again
  (cd ../b2_new/vrb100 && while read -r _ f; do dd if="$f" iflag=nocache count=0 status=none; done < weights.sha256); echo "WEIGHTS ok $(date -Is)"; }
env_() { { date -Is; DISPLAY=:1 xset q | grep -E 'Monitor is|Standby|DPMS is'; DISPLAY=:1 xrandr | grep -c disconnected
  nvidia-smi --query-gpu=driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw --format=csv,noheader; uname -r; docker image inspect -f '{{.Id}}' qwen38-study:0.1.0; uptime; } >> $R/env.txt 2>&1; }
mkdir -p $R $P; chmod 700 $P
locks || { echo "STOP lock"; exit 1; }
weights || { echo "STOP weights"; exit 1; }
env_
for s in ${SETUPS:-new fp8}; do
  for q in ${BLOCKS:-Q1 Q2 Q3 Q4} score; do
    echo "$(date -Is) start $s $q"
    python3 -u run_setups.py $s $q && continue
    echo "STOP $s $q $(date -Is)"
    docker logs p4-b2 > $P/${s}_${q}_failed.log 2>&1; docker rm -f p4-b2 p4-pybox > /dev/null 2>&1
    continue 2
  done
done
env_
[ -n "${TOOLS_SMOKE:-}" ] || { python3 analyze_setups.py > $R/summary.txt 2>&1 && echo "ANALYSED"; }
locks || echo "LOCK CHANGED"
weights || echo "WEIGHTS CHANGED"
echo "ALL-DONE $(date -Is)"
