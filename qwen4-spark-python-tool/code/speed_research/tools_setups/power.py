"""What the rules of PLAN.md can see. Uses only runs that were finished before the plan (B2-opt's pilot and run with the tool, the official setup's two runs without)."""
import random
import statistics as st
from math import comb, exp, log
from analyze_setups import HERE, fp8_a, fp8_b, ids, opt, public, with_tool

rng = random.Random(1)
P = HERE.parent / 'pipeline_2026-12-27/results/tools_vrb40'
pil = with_tool([P / 'items.jsonl'], P / 'status.json')
d = [log(pil[i]['wall'] / opt[i]['wall']) for i in public]
print(f'one problem, B2-opt twice: the time differs by a factor of {exp(st.stdev(d)):.2f} (one standard deviation, 40 problems)')
for x in (1.0, 1.1, 1.2, 1.25, 1.3, 1.5):
    hit = 0
    for _ in range(20000):
        v = [log(x) + rng.choice(d) * rng.choice((-1, 1)) for _ in range(79)]
        hit += st.mean(v) - 1.99 * st.stdev(v) / 79 ** .5 > 0
    print(f'   new version truly {x:.2f}x faster on the usual problem: confirmed in {100 * hit / 20000:.0f}% of runs')
low = lambda n, q, k: sum(comb(n, j) * q ** j * (1 - q) ** (n - j) for j in range(k + 1))                  # P(at most k)
print('correct >= 92:', ', '.join(f'true {100 * p:.0f}% -> {100 * low(100, 1 - p, 8):.0f}%' for p in (.98, .96, .94, .92, .90, .88, .85, .80)))
print('at most 3 without an answer:', ', '.join(f'true {100 * p:.1f}% -> {100 * low(100, p, 3):.0f}%' for p in (.0, .01, .015, .03, .05, .075, .1)))
p0 = [(fp8_a[i]['ok'] + fp8_b[i]['ok'] + .5) / 3 for i in ids]
for gain in (0, 5, 10, 15, 20, 30):
    miss, hit = sum(1 - p for p in p0), 0
    p1 = [p + (1 - p) * gain / miss for p in p0]
    for _ in range(4000):
        v = [(rng.random() < b) - ((rng.random() < a) + (rng.random() < a)) / 2 for a, b in zip(p0, p1)]
        hit += st.mean(v) - 1.98 * st.stdev(v) / 10 > 0
    print(f'   official FP8, true gain of the tool {gain} points: confirmed in {100 * hit / 4000:.0f}% of runs')
