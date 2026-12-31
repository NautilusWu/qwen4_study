"""What the lines of PLAN.md can see (no GPU, no task text). Accuracy: the model of ../vrb100/power.py (five runs without a confirmed loss), one more run drawn 20,000 times; both
runs together are 55 + that run. Filled windows: binomial.   python3 power.py"""
import contextlib
import importlib.util
import io
import math
from pathlib import Path
from statistics import mean

sp = importlib.util.spec_from_file_location('power1', Path(__file__).resolve().parent.parent / 'vrb100/power.py')
W = importlib.util.module_from_spec(sp)
with contextlib.redirect_stdout(io.StringIO()):
    sp.loader.exec_module(W)
sp = importlib.util.spec_from_file_location('vrb_s2', Path(__file__).resolve().parent / 'analyze.py')       # by path: another module is called analyze too
Z = importlib.util.module_from_spec(sp)
sp.loader.exec_module(Z)
CLEAR, FILL, PASS, exact_low2, tail = Z.CLEAR, Z.FILL, Z.PASS, Z.exact_low2, Z.tail
FIRST, sig, rng = 55, W.sig, W.rng
for drop in (0, 3, 5, 8, 10, 12, 15):
    lo, hi = -8.0, 0.0
    for _ in range(30 if drop else 0):
        c = (lo + hi) / 2
        lo, hi = (lo, c) if mean(sig(x + c) for r in W.sub for x in r) - W.base > -drop / 100 else (c, hi)
    s = hi if drop else 0
    T = [sum(rng.random() < sig(x + s) for x in r) for r in W.LO]
    two = [a + sum(rng.random() < sig(x + s) for x in r) for a, r in zip(T, W.LO)]
    print(f'true change -{drop}: second run >= {PASS - FIRST} (both >= {PASS} given the first run): {100 * mean(t + FIRST >= PASS for t in T):.1f}%   two fresh runs >= {PASS}: {100 * mean(t >= PASS for t in two):.1f}%')
for r in (0.015, 0.03, 0.04, 0.06, 0.09, 0.12):
    print(f'true rate {100 * r:.1f}%: >= {FILL} filled {100 * tail(FILL, 100, r):.1f}%, {CLEAR + 1}-{FILL - 1} {100 * (tail(CLEAR + 1, 100, r) - tail(FILL, 100, r)):.1f}%, <= {CLEAR} {100 * (1 - tail(CLEAR + 1, 100, r)):.1f}%')
print('p of the second run alone against 3/200:', {k: round(tail(k, k + 3, 1 / 3), 3) for k in range(3, 10)})
import random  # noqa: E402
g = random.Random(5)                                         # exact_low2 against dealing the results by hand
new, ref = [[int(g.random() < 0.5) for _ in range(100)] for _ in range(2)], [[int(g.random() < 0.6) for _ in range(100)] for _ in range(2)]
obs, sim = sum(map(sum, new)), 0
for _ in range(20000):
    z = 0
    for i in range(100):
        v = [new[0][i], new[1][i], ref[0][i], ref[1][i]]
        g.shuffle(v)
        z += v[0] + v[1]
    sim += z <= obs
print(f'check of the exact test: {exact_low2(new, ref):.4f}, by simulation {sim / 20000:.4f}')
