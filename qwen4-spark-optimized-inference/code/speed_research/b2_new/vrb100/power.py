"""What the accuracy lines of PLAN.md can see (no GPU, no task text). Per item, the chance of a right answer is estimated from the five runs of this model without a
confirmed loss (official FP8 twice, B1, B2, B2-opt: a beta prior fitted to their mean score and mean disagreement, then updated with the item's five results); a true
change is a common shift of the log-odds. Then one new run is drawn 20,000 times.   python3 power.py"""
import importlib.util
import math
import random
from itertools import combinations
from pathlib import Path
from statistics import mean, pstdev

sp = importlib.util.spec_from_file_location('vrb_new', Path(__file__).resolve().parent / 'analyze.py')       # by path: another module here is called analyze too
A = importlib.util.module_from_spec(sp)
sp.loader.exec_module(A)
OPT, P4, PASS, STOP, ap, av = A.OPT, A.P4, A.PASS, A.STOP, A.ap, A.av

rng = random.Random(2026)
S = [av.scores(d)[0] for d in (ap.A3_Q4, *(P4 / 'private/p3/combined' / b for b in ('b0', 'b1', 'b2')), OPT / 'private/p3/combined/b2')]
ids = sorted(S[0])
X = [[int(s[i] == 'correct') for i in ids] for s in S]
k = [sum(x[j] for x in X) for j in range(100)]
dis = mean(sum(a != b for a, b in zip(x, y)) for x, y in combinations(X, 2)) / 100
m = mean(map(sum, X)) / 100
s = m * (1 - m) / (m * (1 - m) - dis / 2) - 1
print(f'scores {[sum(x) for x in X]}, two runs disagree on {100 * dis:.1f} items on average, beta({m * s:.3f}, {(1 - m) * s:.3f})')
N = 20000
LO = [[math.log(p / (1 - p)) for p in (min(max(rng.betavariate(m * s + v, (1 - m) * s + 5 - v), 1e-9), 1 - 1e-9) for v in k)] for _ in range(N)]
sig = lambda x: 1 / (1 + math.exp(-x))
sub = LO[:500]
base = mean(sig(x) for r in sub for x in r)
print(f'expected score of one more run without any change: {100 * mean(sig(x) for r in LO for x in r):.1f}')
for drop in (0, 3, 5, 8, 10, 12, 15):
    lo, hi = -8.0, 0.0
    for _ in range(30 if drop else 0):
        c = (lo + hi) / 2
        lo, hi = (lo, c) if mean(sig(x + c) for r in sub for x in r) - base > -drop / 100 else (c, hi)
    T = [sum(rng.random() < sig(x + (hi if drop else 0)) for x in r) for r in LO]
    print(f'true change -{drop}: mean {mean(T):.1f}, SD {pstdev(T):.2f}; <= {STOP}: {100 * mean(t <= STOP for t in T):.1f}%, between: {100 * mean(STOP < t < PASS for t in T):.1f}%, >= {PASS}: {100 * mean(t >= PASS for t in T):.1f}%')
