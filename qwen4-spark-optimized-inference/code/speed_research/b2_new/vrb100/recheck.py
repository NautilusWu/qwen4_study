"""The main numbers of analyze.py once more with separate code (no shared functions; reads the raw records). Ids and numbers only.   python3 recheck.py [root]"""
import glob
import json
import math
import sys

Q = str(__import__('pathlib').Path(__file__).resolve().parents[3]) + '/'
R = {'new': sys.argv[1] if len(sys.argv) > 1 else Q + 'speed_research/b2_new/vrb100/private/p3', 'opt': Q + 'b2_opt/vrb100/private/p3', 'b2': Q + 'optimized_inference/private/p3'}
SEEN = set('001 002 004 005 009 011 012 013 016 017 018 021 022 025 026 027 029 033 034 035 037'.split())
rate, right, toks, secs = {}, {}, {}, {}
for k, root in R.items():
    last = {}
    for f in sorted(glob.glob(root + '/b2_Q[1-4]/requests.jsonl')) + sorted(glob.glob(root + '/b2_Q[1-4]r/requests.jsonl')):
        for line in open(f):
            r = json.loads(line)
            if r['section'] == 'vrb':
                last[r['id']] = r
    assert len(last) == 100, (k, len(last))
    toks[k] = {i: r['completion_tokens'] for i, r in last.items()}
    secs[k] = {i: r['t_last'] - r['t_first'] for i, r in last.items()}
    rate[k] = {i: (toks[k][i] - 1) / secs[k][i] for i in last}
    right[k] = {}
    for s in ('public', 'dev', 'holdout'):
        for x in json.load(open(f'{root}/combined/b2/score_{s}.json'))['items']:
            right[k][x['id']] = x['status'] == 'correct'
    assert set(right[k]) == set(last)
ids = [i for i in rate['new'] if not (i.startswith('VRB-P') and i[5:] in SEEN)]
assert len(ids) == 79
for base in ('opt', 'b2'):
    x = sorted(math.log(rate['new'][i]) - math.log(rate[base][i]) for i in ids)
    mu = sum(x) / 79
    se = math.sqrt(sum((v - mu) ** 2 for v in x) / 78 / 79)
    print(f'new / {base}, 79 items: {math.exp(mu):.4f} ({math.exp(mu - 1.9908 * se):.4f}-{math.exp(mu + 1.9908 * se):.4f}), faster in {sum(v > 0 for v in x)}')
print('tokens per second over the 79 items:', {k: round(sum(toks[k][i] for i in ids) / sum(secs[k][i] for i in ids), 1) for k in R})
print('correct of 100:', {k: sum(v.values()) for k, v in right.items()})
# chance of a score this low or lower if each item's three results were dealt at random: 200,000 deals
import random
g = random.Random(7)
it = sorted(right['new'])
tot = {i: right['new'][i] + right['opt'][i] + right['b2'][i] for i in it}
have = sum(right['new'].values())
low = sum(sum(g.random() < tot[i] / 3 for i in it if 0 < tot[i] < 3) + sum(tot[i] == 3 for i in it) <= have for _ in range(200000)) / 200000
print(f'exact test by simulation: {low:.4f}')
