"""Addendum A2 (see ADDENDUM.md): stage-0 file for the 27B re-run with 12 clients.

Copies the main run's s0/results/q27/s0.json and changes only "concurrency" (32 -> 12); adds an "addendum" note.
run_vrb.py reads only "pass", "config" and "concurrency" from this file.
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 's0' / 'results' / 'q27' / 's0.json'
OUT = HERE / 's0_q27_c12.json'
CLIENTS = 12

src = json.loads(SRC.read_text())
assert src['pass'] is True and src['concurrency'] == 32 and src['config'] == 'q27_bf16_vllm_l1', 'unexpected source'
new = dict(src)
new['concurrency'] = CLIENTS
new['addendum'] = 'A2: concurrency 32 -> 12 (KV-aware); everything else copied from s0/results/q27/s0.json'
changed = {k for k in set(src) | set(new) if src.get(k) != new.get(k)}
assert changed == {'concurrency', 'addendum'}, changed
OUT.write_text(json.dumps(new, indent=1) + '\n')
print(OUT.name, hashlib.sha256(OUT.read_bytes()).hexdigest()[:12],
      'source', hashlib.sha256(SRC.read_bytes()).hexdigest()[:12], 'changed', sorted(changed))
