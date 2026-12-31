"""D: the 40 public problems with a Python tool against the recorded runs without it. Prints ids, counts and times only."""
import json
import random
import re
import statistics as st
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
Q = Path(__import__('os').environ.get('STUDY_ROOT', 'STUDY_ROOT_not_set'))
RUNS = {'B2': Q / 'optimized_inference/private/p3', 'B2-opt': Q / 'b2_opt/vrb100/private/p3', 'new': Q / 'speed_research/b2_new/vrb100/private/p3', 'new_s2': Q / 'speed_research/b2_new/vrb100_s2/private/p3'}
TRAINED = {f'VRB-P{k:03d}' for k in (1, 2, 4, 5, 9, 11, 12, 13, 16, 17, 18, 21, 22, 25, 26, 27, 29, 33, 34, 35, 37)}


def load(root, cfg='b2'):
    ok = {x['id']: x['status'] for x in json.loads((root / f'combined/{cfg}/score_public.json').read_text())['items']}
    out = {}
    for q in sorted(root.glob(f'{cfg}_Q*')):
        for line in open(q / 'requests.jsonl'):
            r = json.loads(line)
            if r['section'] == 'vrb' and r['id'] in ok and not r['error']:        # B2's VRB-P038 broke off with the engine twice and was run again (block Q2r), as in the formal analysis
                assert r['id'] not in out, (q, r['id'])
                out[r['id']] = {'ok': ok[r['id']] == 'correct', 'status': ok[r['id']], 'out': r['completion_tokens'], 'wall': r['t_end'], 'finish': r['finish']}
    return out


tool = {x['id']: x for x in map(json.loads, open(HERE / 'results/tools_vrb40/items.jsonl'))}
status = json.loads((HERE / 'results/tools_vrb40/status.json').read_text())
T = {i: {'ok': status[i] == 'correct', 'status': status[i], 'out': x['out'], 'wall': x['wall_s'], 'finish': x['finish']} for i, x in tool.items()}
ref = {k: load(v) for k, v in RUNS.items()}
ids = sorted(T)
assert len(ids) == 40 and all(set(r) == set(ids) for r in ref.values()), {k: len(r) for k, r in ref.items()}


def mc(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(0, min(a, b) + 1)) / 2 ** n) if n else 1.0


def line(name, r, sub):
    n, c, t, w = len(sub), sum(r[i]['ok'] for i in sub), sum(r[i]['out'] for i in sub), sum(r[i]['wall'] for i in sub)
    print(f'{name:8s} {c:2d}/{n}  tokens {t:>9,}  per correct {t / c:>9,.0f}  hours {w / 3600:5.2f}  min per correct {w / 60 / c:6.2f}  median s {st.median(r[i]["wall"] for i in sub):6.1f}  filled {sum(r[i]["finish"] == "length" for i in sub)}')
    return c, t, w


print('--- all 40'); base = {k: line(k, r, ids) for k, r in ref.items()}; tc, tt, tw = line('tool', T, ids)
rc, rt = (base['B2'][0] + base['B2-opt'][0]) / 2, (base['B2'][1] + base['B2-opt'][1]) / 2
print(f'reference (mean of B2 and B2-opt): {rc} correct, {rt / rc:,.0f} tokens per correct;  pooled {(base["B2"][1] + base["B2-opt"][1]) / (base["B2"][0] + base["B2-opt"][0]):,.0f}')
print(f'RULE: correct {tc} >= 25: {tc >= 25};  tokens per correct {tt / tc:,.0f}, saving {rt / rc / (tt / tc):.2f}x >= 1.3: {rt / rc / (tt / tc) >= 1.3}')
sub = [i for i in ids if i not in TRAINED]
print('--- 19 problems the drafter was not trained on'); assert len(sub) == 19
b19 = {k: line(k, r, sub) for k, r in ref.items()}; t19 = line('tool', T, sub)
for k in ref:
    print(f'   time per correct against {k}: {b19[k][2] / b19[k][0] / (t19[2] / t19[0]):.2f}x;  time in total {b19[k][2] / t19[2]:.2f}x')
print('--- paired')
for k, r in ref.items():
    a = [i for i in ids if T[i]['ok'] and not r[i]['ok']]; b = [i for i in ids if r[i]['ok'] and not T[i]['ok']]
    print(f'{k:8s} only tool {len(a)}, only {k} {len(b)} {[x[4:] for x in b]}  McNemar p {mc(len(a), len(b)):.5f}')
both = [i for i in ids if all(r[i]['ok'] for r in ref.values())]; none = [i for i in ids if not any(r[i]['ok'] for r in ref.values())]
print('solved by all four runs without a tool:', len(both), 'with the tool', sum(T[i]['ok'] for i in both)); print('solved by none of the four:', len(none), 'with the tool', sum(T[i]['ok'] for i in none))
rng = random.Random(20261227); R = []; D = []
for _ in range(10000):
    s = [rng.choice(ids) for _ in ids]
    c1 = sum(T[i]['ok'] for i in s); c0 = sum(ref['B2'][i]['ok'] + ref['B2-opt'][i]['ok'] for i in s) / 2
    if c1 and c0:
        R.append((sum(ref['B2'][i]['out'] + ref['B2-opt'][i]['out'] for i in s) / 2 / c0) / (sum(T[i]['out'] for i in s) / c1)); D.append((c1 - c0) / 40)
R.sort(); D.sort(); q = lambda v, p: v[int(p * len(v))]
print(f'bootstrap over problems: tokens per correct saved {rt / rc / (tt / tc):.2f}x ({q(R, .025):.2f}-{q(R, .975):.2f});  accuracy {100 * (tc - rc) / 40:+.1f} points ({100 * q(D, .025):+.1f} to {100 * q(D, .975):+.1f})')
print('--- by category (tool | B2 | B2-opt | new | new_s2)')
for cat in sorted({x['category'] for x in tool.values()}):
    s = [i for i in ids if tool[i]['category'] == cat]
    print(f'{cat:20s} n {len(s)}  ', ' | '.join(str(sum(r[i]['ok'] for i in s)) for r in (T, *ref.values())), f'  tokens {sum(T[i]["out"] for i in s):,} against {sum(ref["B2"][i]["out"] + ref["B2-opt"][i]["out"] for i in s) // 2:,}')
print('--- where the time goes with the tool'); w = sum(x['wall_s'] for x in tool.values())
for k in ('gen_s', 'tool_s', 'wait_s'):
    v = sum(x[k] for x in tool.values()); print(f'{k:7s} {v:8.1f} s  {100 * v / w:5.1f}%')
print(f'wall {w:.0f} s = {w / 3600:.2f} h; calls {sum(x["calls"] for x in tool.values())}, median {st.median(x["calls"] for x in tool.values())}, no call {[i[4:] for i in ids if not tool[i]["calls"]]}; failed calls {sum(x["tool_failed"] for x in tool.values())}; more than 120 s of tools {[i[4:] for i in ids if tool[i]["tool_s"] > 100]}')
top = sorted(ids, key=lambda i: -T[i]['wall'])[:4]; print('longest four:', [(i[4:], round(T[i]['wall']), T[i]['out'], T[i]['status'], T[i]['finish']) for i in top], f'share of time {100 * sum(T[i]["wall"] for i in top) / w:.0f}%')
print('not correct:', [(i[4:], T[i]['status'], T[i]['out'], T[i]['finish'], tool[i]['calls'], {k: r[i]['status'] for k, r in ref.items()}) for i in ids if not T[i]['ok']])
turns = [t for x in tool.values() for t in x['turns']]; later = [t for x in tool.values() for t in x['turns'][1:]]
print(f'turns {len(turns)}; prompt tokens of later turns {sum(t["prompt"] for t in later):,}, cached {sum(t["cached"] for t in later):,} ({100 * sum(t["cached"] for t in later) / sum(t["prompt"] for t in later):.1f}%)')
print('--- what the scripts used (dialogs, public problems): counts of scripts with a pattern')
pat = {'open(': r'\bopen\(', 'os/glob/pathlib': r'\b(os\.|glob|pathlib|listdir|walk\()', 'network': r'\b(socket|urllib|requests|http\.client)\b', 'subprocess': r'subprocess|os\.system', 'pip': r'\bpip\b', 'itertools': 'itertools', 'sympy': 'sympy', 'numpy': 'numpy', 'networkx': 'networkx'}
cnt, n = {k: 0 for k in pat}, 0
for d in map(json.loads, open(HERE / 'private/tools_vrb40/dialogs.jsonl')):
    for m in d['messages']:
        for c in m.get('tool_calls') or []:
            n += 1
            for k, p in pat.items():
                cnt[k] += bool(re.search(p, c['function']['arguments']))
print(n, 'scripts', cnt)
for i in ('VRB-P007', 'VRB-P034'):
    d = next(x for x in map(json.loads, open(HERE / 'private/tools_vrb40/dialogs.jsonl')) if x['id'] == i); m = d['messages'][-1]
    print(i, 'last message', m['role'], 'answer chars', len(m['content']), 'has FINAL:', 'FINAL:' in m['content'], 'thinking chars', len(m.get('reasoning_content') or ''), 'FINAL: in thinking', 'FINAL:' in (m.get('reasoning_content') or ''), 'tool markup in answer/thinking', '<tool_call>' in m['content'] or '<function' in m['content'], '<tool_call>' in (m.get('reasoning_content') or '') or '<function' in (m.get('reasoning_content') or ''))
