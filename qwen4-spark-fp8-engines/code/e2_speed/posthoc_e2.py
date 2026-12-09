"""P1-E2 post-hoc checks, written AFTER seeing the results (report only, not part of the locked plan).

  python3 posthoc_e2.py <E2b results dir>

Why: some tool-call responses had no streamed thinking; the tool parser sent the whole call in 1-2 chunks, so
(completion_tokens - 1) / (t_last - t_first) is undefined (1 chunk) or absurd (2 chunks microseconds apart).
Here a request's speed counts only if it arrived in >= 3 chunks with text; otherwise it is treated as missing.
1. Main ranking recomputed with that rule (per-prompt median over passes, geomean, ratio_ci as in analyze_e2.py).
2. Same, dropping the tool prompts T05 and T08 for every engine.
3. S4 per-stream speed with that rule.
4. Per pass: S1 speed with that rule, S1 output tokens, S1 wall time (sum of request times).
"""
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'harness'))
from analyze import gmean, ratio_ci  # noqa: E402

root = Path(sys.argv[1])
run = json.loads((root / 'e2b_run.json').read_text())
names = {'V': 'vLLM', 'S': 'SGLang', 'R': 'reference'}


def valid(r):
    return r['gen_tok_s'] and (r['n_chunks'] or 0) >= 3


rows = defaultdict(list)
for b in run['blocks']:
    for l in (root / b['dir'] / 'requests.jsonl').read_text().splitlines():
        r = json.loads(l)
        rows[b['engine']].append({**r, 'block': b['dir']})


def pp(k, drop=()):
    by = defaultdict(list)
    for r in rows[k]:
        if r['section'] == 'S1' and valid(r) and r['id'] not in drop:
            by[r['id']].append(r['gen_tok_s'])
    return {i: statistics.median(v) for i, v in by.items()}


for title, drop in (('1. only requests with >= 3 chunks', ()), ('2. also without T05 and T08', ('T05', 'T08'))):
    p = {k: pp(k, drop) for k in 'VSR'}
    print(f'### {title}\n')
    print('| engine | prompts | gen tok/s |\n|---|---|---|')
    for k in 'VSR':
        print(f'| {names[k]} | {len(p[k])} | {gmean(p[k].values()):.2f} |')
    print('\n| comparison | ratio | 95% interval | prompts | point >= 1.05 and low > 1.00 |\n|---|---|---|---|---|')
    for a, b in (('S', 'V'), ('V', 'R'), ('S', 'R')):
        pt, lo, hi, n = ratio_ci(p[a], p[b])
        print(f'| {names[a]} / {names[b]} | {pt:.3f} | {lo:.3f}-{hi:.3f} | {n} | {"yes" if pt >= 1.05 and lo > 1 else "no"} |')
    print()

print('### 3. S4 per-stream gen tok/s, only requests with >= 3 chunks\n')
print('| engine | clients | requests | valid | per-stream gen tok/s (geomean) |\n|---|---|---|---|---|')
for k in 'VSR':
    for c in (2, 4):
        s = [r for r in rows[k] if r['section'] == f'S4c{c}']
        if s:
            v = [r['gen_tok_s'] for r in s if valid(r)]
            print(f'| {names[k]} | {c} | {len(s)} | {len(v)} | {gmean(v):.1f} |')

print('\n### 4. Per pass (S1)\n')
print('| block | valid / requests | gen tok/s (geomean, valid) | output tokens | wall time s (sum of requests) |')
print('|---|---|---|---|---|')
for b in run['blocks']:
    s = [r for r in rows[b['engine']] if r['block'] == b['dir'] and r['section'] == 'S1']
    if s:
        v = [r['gen_tok_s'] for r in s if valid(r)]
        print(f'| {b["dir"]} | {len(v)}/{len(s)} | {gmean(v):.1f} | {sum(r["completion_tokens"] or 0 for r in s):,} | '
              f'{sum(r["t_end"] or 0 for r in s):,.0f} |')
