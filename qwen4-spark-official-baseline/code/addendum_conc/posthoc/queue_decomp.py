"""Post-hoc (2026-12-13, after the lock, before any A2 result): per-stream decode speed of one VRB block, split by
running count, context per stream and whether vLLM had a queue (numbers only).

  python3 queue_decomp.py <block dir>
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

PAT = re.compile(r'(\d\d-\d\d \d\d:\d\d:\d\d).*?Avg generation (?:tput|throughput): ([\d.]+) toks?(?:ens)?/s, '
                 r'(?:Reqs )?Running: (\d+)(?: reqs)?, Waiting: (\d+).*?GPU KV cache (?:used|usage): ([\d.]+)%')
C = 594925
cell = defaultdict(list)
for line in (Path(sys.argv[1]) / 'server.log').read_text(errors='replace').splitlines():
    m = PAT.search(line)
    if not m:
        continue
    g, r, w, k = float(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5))
    if r == 0 or g == 0:
        continue
    ctx = k / 100 * C / r
    rb = '1-3' if r <= 3 else '4-7' if r <= 7 else '8-11' if r <= 11 else '12-15' if r <= 15 else '16+'
    cb = '<20k' if ctx < 20e3 else '20-40k' if ctx < 40e3 else '40-60k' if ctx < 60e3 else '60-100k' if ctx < 100e3 else '100k+'
    cell[(rb, cb, 'queue' if w > 0 else 'no queue')].append(g / r)
print('running | ctx per stream | queue | lines | median per-stream tok/s')
for key in sorted(cell):
    if len(cell[key]) >= 20:
        print(f'{key[0]:6s} | {key[1]:8s} | {key[2]:9s} | {len(cell[key]):5d} | {statistics.median(cell[key]):5.2f}')
