"""After the run, for understanding only (no result changes): answers in a wrong format, calls that could not be read, scripts that failed. Prints ids, counts and labels only."""
import json, re, sys, tempfile
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'tools100'), str(HERE)]
import analyze_setups as A
import run_tools as rt
p, ids = rt.p, A.ids
Q = A.Q


def score(ans):
    with tempfile.TemporaryDirectory() as t:
        return p.score(Path(t), ans)


T = {'B2-opt': (A.T100, HERE.parent / 'tools100/private'), 'new': (HERE / 'results/new', HERE / 'private/new'), 'fp8': (HERE / 'results/fp8', HERE / 'private/fp8')}
print('--- with the tool')
for s, (root, priv) in T.items():
    st = json.loads((root / 'status.json').read_text())
    D = {d['id']: d for f in sorted(priv.glob('Q*/dialogs.jsonl')) for d in map(json.loads, open(f))}
    rows = {r['id']: r for f in sorted(root.glob('Q?.jsonl')) for r in map(json.loads, open(f))}
    last = {i: d['messages'][-1]['content'] for i, d in D.items()}
    tag = [i for i in ids if '</think>' in last[i]]
    cut = score({i: (D[i]['split'], last[i].split('</think>')[-1].strip()) for i in ids})
    print(s, 'answers with a second </think>', {i: st[i] for i in tag}, '| scored on the text after it', {i: cut[i] for i in tag}, '| correct', sum(v == 'correct' for v in st.values()), '->', sum(v == 'correct' for v in cut.values()), '| no FINAL line', [i for i in ids if 'FINAL:' not in last[i]])
    # failed scripts by problem and by kind
    bad, kind, by = Counter(), Counter(), Counter()
    for i, d in D.items():
        z = [y for t in rows[i]['turns'] for y in t['tool']]
        res = [m['content'] for m in d['messages'] if m['role'] == 'tool']
        assert len(z) == len(res)
        for y, r in zip(z, res):
            by[i] += 1
            if y['rc'] != 0:
                bad[i] += 1
                e = re.findall(r'^(\w*(?:Error|Exception|Interrupt|Exit|Iteration))\b', r, re.M)
                kind[{124: 'stopped at 120 s', 137: 'out of memory', -1: 'unknown tool', -2: 'call not readable'}.get(y['rc'], e[-1] if e else 'other')] += 1
    n = sum(by.values())
    print('   scripts', n, 'failed', sum(bad.values()), 'on', len(bad), 'problems; most', bad.most_common(5), '| without the problem with most:', f'{sum(bad.values()) - bad.most_common(1)[0][1]}/{n - by[bad.most_common(1)[0][0]]}')
    print('   kinds', dict(kind.most_common()))
    T[s] = bad, by, st
    for i in ids:
        for k, t in enumerate(rows[i]['turns']):
            for y in t['tool']:
                if y['rc'] in (-1, -2):
                    print('   not readable', i, f'round {k + 1} of {len(rows[i]["turns"])}', 'rc', y['rc'], 'finish', t['finish'], '->', st[i])
print('--- without the tool')
for name, files in (('B2', sorted(A.P4.glob('b2_Q*/requests.jsonl'))), ('B2-opt', sorted((Q / 'b2_opt/vrb100/private/p3').glob('b2_Q*/requests.jsonl'))), ('new 1', sorted((A.NEW / 'vrb100/private/p3').glob('b2_Q*/requests.jsonl'))),
                    ('new 2', sorted((A.NEW / 'vrb100_s2/private/p3').glob('b2_Q*/requests.jsonl'))), ('official Part 4', A.FP8_LOGS), ('official Part 3', [A.P3 / 'block/requests.jsonl'])):
    R = [r for f in files for r in map(json.loads, open(f)) if r['section'] == 'vrb' and not r['error']]
    print(name, len(R), 'answers with a second </think>:', [r['id'] for r in R if '</think>' in (r['answer'] or '')], '| no FINAL line although it stopped', [r['id'] for r in R if 'FINAL:' not in (r['answer'] or '') and r['finish'] == 'stop'])
print('--- failed scripts, problem by problem')
import math
for x, y in (('new', 'B2-opt'), ('fp8', 'B2-opt'), ('new', 'fp8')):
    a, b = T[x][0], T[y][0]
    m, n = sum(a[i] > 0 and not b[i] for i in ids), sum(b[i] > 0 and not a[i] for i in ids)
    q = min(1, 2 * sum(math.comb(m + n, k) for k in range(min(m, n) + 1)) / 2 ** (m + n))
    print(f'{x} : {y}  problems with a failed script {sum(a[i] > 0 for i in ids)} : {sum(b[i] > 0 for i in ids)}, only there {m} : {n}, p {q:.4f}; scripts {sum(a.values())}/{sum(T[x][1].values())} : {sum(b.values())}/{sum(T[y][1].values())}')
for s in T:
    bad, by, st = T[s]
    w = [i for i in ids if bad[i]]
    print(s, 'correct with a failed script', sum(st[i] == 'correct' for i in w), 'of', len(w), '| without', sum(st[i] == 'correct' for i in ids if not bad[i]), 'of', 100 - len(w))
