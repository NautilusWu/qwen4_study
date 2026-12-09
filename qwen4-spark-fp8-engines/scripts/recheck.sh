#!/usr/bin/env bash
# Recompute every table and test from the published data and compare with data/ (no GPU, no task files needed).
# Then check the VRB scorer on the public keys (all 40 must score as correct). Expected last lines:
#   tests_preregistered.json: all match
#   reported_only.json: all match
#   positive control: 40/40
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -B code/tables.py --check
python3 -B - <<'PY'
import json, sys
sys.path.insert(0, 'code/e3_quality')
import score_vrb
keys = [json.loads(l) for l in open('tasks/vrb100_public/keys.jsonl')]
rows = score_vrb.score([{'id': k['id'], 'response': 'FINAL: ' + json.dumps(k['answer'])} for k in keys])
print(f"positive control: {sum(r['status'] == 'correct' for r in rows)}/{len(rows)}")
PY
