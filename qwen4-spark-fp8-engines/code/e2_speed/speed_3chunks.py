"""Generation speed of a block's requests, counting only requests with at least 3 streamed chunks.

  python3 code/e2_speed/speed_3chunks.py results/speed_S [--section S1]

Written for this repository. harness/analyze.py summary (as run) averages every request, so a tool-call reply that
arrives in 1-2 chunks (no streamed thinking) gives a meaningless speed and can inflate the tool category and the
geometric mean (E2's measurement problem). This prints the geometric mean over requests with >= 3 chunks, overall and
per category, as in the README's corrected numbers. Reads <dir>/requests.jsonl only.
"""
import argparse
import json
import math
from pathlib import Path

CATS = ['code', 'math', 'writing', 'chinese', 'tool']


def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--section', default='S1')
    a = ap.parse_args()
    rows = [r for r in map(json.loads, (Path(a.dir) / 'requests.jsonl').read_text().splitlines())
            if r['section'] == a.section]
    ok = [r for r in rows if r['gen_tok_s'] and (r['n_chunks'] or 0) >= 3]
    left = sorted(f'{r["id"]} ({r["n_chunks"]} chunks)' for r in rows if r not in ok)
    g = gmean([r['gen_tok_s'] for r in ok])
    print(f'{a.section}: {len(ok)}/{len(rows)} requests with >= 3 chunks; generation speed (geomean) '
          f'{g:.1f} tok/s' if g else f'{a.section}: no request with >= 3 chunks')
    if left:
        print('left out: ' + ', '.join(left))
    per = {c: gmean([r['gen_tok_s'] for r in ok if r.get('category') == c]) for c in CATS}
    print('by category: ' + ', '.join(f'{c} {v:.1f}' for c, v in per.items() if v))


if __name__ == '__main__':
    main()
