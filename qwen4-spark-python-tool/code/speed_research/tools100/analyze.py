"""The rules of PLAN.md on the finished run. `--pilot` = a dry run on the pilot's 40 public problems. Prints ids, counts and times only."""
import json
import random
import statistics as st
import sys
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = Path(__import__('os').environ.get('STUDY_ROOT', 'STUDY_ROOT_not_set'))
PILOT = '--pilot' in sys.argv
TRAINED = {f'VRB-P{k:03d}' for k in (1, 2, 4, 5, 9, 11, 12, 13, 16, 17, 18, 21, 22, 25, 26, 27, 29, 33, 34, 35, 37)}   # the drafter was trained on these: correct counts and tokens only, no times


def without(root):
    ok = {x['id']: x['status'] for sp in ('public', 'dev', 'holdout') for x in json.loads((root / f'combined/b2/score_{sp}.json').read_text())['items']}
    o = {r['id']: {'ok': ok[r['id']] == 'correct', 'out': r['completion_tokens'], 'wall': r['t_end'], 'full': r['finish'] == 'length'}
         for q in sorted(root.glob('b2_Q*')) for r in map(json.loads, open(q / 'requests.jsonl')) if r['section'] == 'vrb' and not r['error']}
    assert len(o) == 100
    return o


if PILOT:
    P = HERE.parent / 'pipeline_2026-12-27/results/tools_vrb40'
    rows, status = [json.loads(l) for l in open(P / 'items.jsonl')], json.loads((P / 'status.json').read_text())
else:
    rows, status = [json.loads(l) for f in sorted((HERE / 'results').glob('Q?.jsonl')) for l in open(f)], json.loads((HERE / 'results/status.json').read_text())
T = {x['id']: {'ok': status[x['id']] == 'correct', 'out': x['out'], 'wall': x['wall_s'], 'full': x['finish'] == 'length' or x['turns'][-1]['calls'] > 0} for x in rows}   # a dialog that ends on a call has no answer either
A, B = without(Q / 'optimized_inference/private/p3'), without(Q / 'b2_opt/vrb100/private/p3')
ids = sorted(T)
assert len(ids) == (40 if PILOT else 100)


def boot(f, s, n=10000):
    rng, v = random.Random(20261228), []
    for _ in range(n):
        x = f([rng.choice(s) for _ in s])
        if x is not None:
            v.append(x)
    v.sort()
    return f(s), v[int(.025 * len(v))], v[int(.975 * len(v))]


right = lambda s: sum(T[i]['ok'] for i in s) - sum(A[i]['ok'] + B[i]['ok'] for i in s) / 2
rate = lambda s: 100 * right(s) / len(s)
tokens = lambda s: ((sum(A[i]['out'] + B[i]['out'] for i in s) / sum(A[i]['ok'] + B[i]['ok'] for i in s)) / (sum(T[i]['out'] for i in s) / sum(T[i]['ok'] for i in s))
                    if any(T[i]['ok'] for i in s) and any(A[i]['ok'] or B[i]['ok'] for i in s) else None)
minutes = lambda s: ((sum(B[i]['wall'] for i in s) / sum(B[i]['ok'] for i in s)) / (sum(T[i]['wall'] for i in s) / sum(T[i]['ok'] for i in s))
                     if any(T[i]['ok'] for i in s) and any(B[i]['ok'] for i in s) else None)
clean = [i for i in ids if i not in TRAINED]
for name, s in (('all', ids), ('public', [i for i in ids if '-P' in i]), ('private', [i for i in ids if '-P' not in i])):
    if s:
        print(f'{name} {len(s)}: tool {sum(T[i]["ok"] for i in s)}, B2 {sum(A[i]["ok"] for i in s)}, B2-opt {sum(B[i]["ok"] for i in s)};  difference %+.1f points (%+.1f to %+.1f);  tokens per correct saved %.2fx (%.2f-%.2f)' % (*boot(rate, s), *boot(tokens, s)))
m = boot(minutes, clean)
print(f'time, {len(clean)} problems the drafter was not trained on: tool {sum(T[i]["ok"] for i in clean)} right in {sum(T[i]["wall"] for i in clean) / 3600:.2f} h = {sum(T[i]["wall"] for i in clean) / 60 / sum(T[i]["ok"] for i in clean):.2f} min per correct, median {st.median(T[i]["wall"] for i in clean):.0f} s;'
      f' B2-opt {sum(B[i]["ok"] for i in clean)} right in {sum(B[i]["wall"] for i in clean) / 3600:.2f} h = {sum(B[i]["wall"] for i in clean) / 60 / sum(B[i]["ok"] for i in clean):.2f}, median {st.median(B[i]["wall"] for i in clean):.0f} s;  %.2fx (%.2f-%.2f)' % m)
d = boot(rate, ids)
print('RULE 1 (more correct):', 'confirmed' if d[1] > 0 else 'fewer correct, do not use' if d[2] < 0 else 'not confirmed')
print('RULE 2 (less time per correct):', 'confirmed' if m[1] > 1 else 'not confirmed')
for name, r in (('B2', A), ('B2-opt', B)):
    a, b = sum(T[i]['ok'] and not r[i]['ok'] for i in ids), sum(r[i]['ok'] and not T[i]['ok'] for i in ids)
    print(f'only the tool {a}, only {name} {b}, McNemar p {min(1, 2 * sum(comb(a + b, k) for k in range(min(a, b) + 1)) / 2 ** (a + b)):.5f}')
print('ended without an answer (window full, or the limit of 200 rounds):', sum(T[i]['full'] for i in ids), 'against', sum(A[i]['full'] for i in ids), 'and', sum(B[i]['full'] for i in ids))
w = sum(T[i]['wall'] for i in clean)
print('shares of the time (same problems): writing %.1f%%, scripts %.1f%%, waiting for the first token %.1f%%' % tuple(100 * sum(x[k] for x in rows if x['id'] in clean) / w for k in ('gen_s', 'tool_s', 'wait_s')))
print('calls', sum(x['calls'] for x in rows), 'median', st.median(x['calls'] for x in rows), 'without a call', sum(not x['calls'] for x in rows), 'scripts that failed', sum(x['tool_failed'] for x in rows),
      'calls read again', sum(x.get('calls_reread', 0) for x in rows), 'server failures', [x['id'] for x in rows if x.get('server_failed')])
for c in sorted({x['category'] for x in rows}):
    s = [x['id'] for x in rows if x['category'] == c]
    print(f'   {c:20s} n {len(s):2d}  tool {sum(T[i]["ok"] for i in s):2d}  B2 {sum(A[i]["ok"] for i in s):2d}  B2-opt {sum(B[i]["ok"] for i in s):2d}   tokens {sum(T[i]["out"] for i in s) / (sum(A[i]["out"] + B[i]["out"] for i in s) / 2):.2f} of those without')
