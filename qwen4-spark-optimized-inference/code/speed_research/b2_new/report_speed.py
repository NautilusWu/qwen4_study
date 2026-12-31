"""Speed of the arms of run_new.py speed.   python3 report_speed.py results/<name> [<base arm>]      unit = item (its contexts and starts pooled), mean log ratio, t interval"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

T95 = {13: 2.160, 12: 2.179, 11: 2.201, 10: 2.228, 9: 2.262}
D, base = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else 'opt'
R = [json.loads(x) for f in sorted(D.glob('*/requests.jsonl')) for x in open(f)]
for r in R:
    r['t'], r['n'] = r['total_s'] - r['ttft_s'], r['tokens'] - r['first']
arms = list(dict.fromkeys(r['arm'] for r in R))


def solve(X, y, w):
    k = len(X[0])
    A = [[sum(q * r[i] * r[j] for r, q in zip(X, w)) for j in range(k)] + [sum(q * r[i] * v for r, v, q in zip(X, y, w))] for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda j: abs(A[j][i])); A[i], A[p] = A[p], A[i]
        for j in range(k):
            if j != i:
                f = A[j][i] / A[i][i]; A[j] = [a - f * b for a, b in zip(A[j], A[i])]
    return [A[i][k] / A[i][i] for i in range(k)]


print('starts:', ', '.join(f'{f.parent.name} {len(open(f).readlines())} requests' for f in sorted(D.glob('*/requests.jsonl'))))
F = {}
for a in arms:
    q = [r for r in R if r['arm'] == a]
    n, t, s, d = (sum(r[k] for r in q) for k in ('n', 't', 'steps', 'drafts_verified'))
    F[a] = solve([(1.0, r['drafts_verified'] / r['steps'], (r['pos'] + r['tokens'] / 2) / 1e5) for r in q], [1000 * r['t'] / r['steps'] for r in q], [r['steps'] for r in q])
    c = F[a]
    print(f'{a:44s} {n} tokens, {n / t:.1f} tok/s, {1000 * t / s:.2f} ms/step, {n / s:.3f} tok/step, {d / s:.2f} drafts/step | step = {c[0]:.2f} + {c[1]:.2f} x drafts + {c[2]:.2f} x 100K tokens; '
          f'at 3.9 drafts and 54K: {c[0] + 3.9 * c[1] + 0.54 * c[2]:.2f} ms')
    by = defaultdict(lambda: [0.0, 0.0, 0.0])
    for r in q:
        by[r['start']][0] += r['n']; by[r['start']][1] += r['t']; by[r['start']][2] += r['steps']
    print('    by start:', ', '.join(f'{v[0] / v[1]:.1f} tok/s {1000 * v[1] / v[2]:.2f} ms/step {v[0] / v[2]:.3f} tok/step' for v in by.values()))


def items(a):
    o = defaultdict(lambda: [0.0, 0.0, 0.0])
    for r in R:
        if r['arm'] == a:
            for i, k in enumerate(('n', 't', 'steps')):
                o[r['item']][i] += r[k]
    return o


B = items(base)
for a in arms:
    if a == base:
        continue
    A = items(a)
    for nm, f in (('tok/s', lambda x: x[0] / x[1]), ('steps per second', lambda x: x[2] / x[1]), ('tokens per step', lambda x: x[0] / x[2])):
        x = [math.log(f(A[i]) / f(B[i])) for i in B]
        m = sum(x) / len(x); h = T95[len(x) - 1] * (sum((v - m) ** 2 for v in x) / (len(x) - 1) / len(x)) ** .5
        print(f'{a} / {base}, {nm}: x{math.exp(m):.4f} ({math.exp(m - h):.4f}-{math.exp(m + h):.4f}), higher in {sum(v > 0 for v in x)}/{len(x)} items')
