"""How often rule 1 confirms a gain, by the true gain in points: 100 problems, each with its own chance of being solved (from the two runs without a tool), one run with the tool. Normal interval in place of the bootstrap."""
import random
from analyze import A, B
rng = random.Random(1)
p0 = [(A[i]['ok'] + B[i]['ok'] + .5) / 3 for i in A]            # 1/6, 1/2, 5/6
for gain in (0, 5, 8, 10, 12, 15, 20, 26):
    lo, hi = -5.0, 5.0                                           # a share x of what is missing (x > 0) gives the wanted gain on average
    miss = sum(1 - p for p in p0)
    p1 = [p + (1 - p) * gain / miss for p in p0]
    hit = 0
    for _ in range(4000):
        d = [(rng.random() < b) - ((rng.random() < a) + (rng.random() < a)) / 2 for a, b in zip(p0, p1)]
        m = sum(d) / 100
        se = (sum((x - m) ** 2 for x in d) / 99 / 100) ** .5
        hit += m - 1.96 * se > 0
    print(f'true gain {gain:2d} points: confirmed in {100 * hit / 4000:.0f}% of runs')
