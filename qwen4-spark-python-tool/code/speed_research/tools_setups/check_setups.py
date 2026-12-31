"""Checks of the finished run (not part of the locked analysis). Prints ids, counts, labels and times only."""
import csv
import json
import random
import re
import statistics as st
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'tools100'), str(HERE)]
import analyze_setups as A  # noqa: E402
import run_tools as rt  # noqa: E402
p, ids = rt.p, A.ids
PAT = {'open()': r'\bopen\s*\(', 'os/subprocess/shutil/glob/pathlib': r'^\s*(?:import|from)\s+(?:os|subprocess|shutil|glob|pathlib)\b',
       'network modules': r'^\s*(?:import|from)\s+(?:socket|urllib|requests|http|ssl|ftplib|asyncio)\b', 'eval/exec/__import__': r'\b(?:eval|exec|__import__)\s*\(',
       'names of the benchmark or a grader': r'(?i)vrb|bench\.py|grader|answer_key|expected'}


def scored(ans):
    with tempfile.TemporaryDirectory() as t:
        return p.score(Path(t), ans)


def main(s):
    root, priv = (HERE / 'results' / s, HERE / 'private' / s) if s != 'B2-opt' else (A.T100, HERE.parent / 'tools100/private')
    files = sorted(root.glob('Q?.jsonl'))
    a = A.with_tool(files, root / 'status.json')
    status = json.loads((root / 'status.json').read_text())
    D = {d['id']: d for f in sorted(priv.glob('Q*/dialogs.jsonl')) for d in map(json.loads, open(f))}
    assert sorted(D) == ids == sorted(a)
    print(f'\n===== {s}: correct {sum(a[i]["ok"] for i in ids)}')
    # 1. numbers again from the raw files, without the analysis' functions
    rows = [json.loads(l) for f in files for l in open(f)]
    n, wall, out = sum(status[r['id']] == 'correct' for r in rows), sum(r['wall_s'] for r in rows), sum(r['out'] for r in rows)
    c = [r for r in rows if r['id'] not in A.TRAINED]
    print(f'raw: {len(rows)} rows, {n} correct, tokens per correct {out / n:.0f}; {len(c)} problems not trained on: {sum(status[r["id"]] == "correct" for r in c)} correct, {sum(r["wall_s"] for r in c) / 60 / sum(status[r["id"]] == "correct" for r in c):.2f} min per correct; whole set {wall / 3600:.2f} h')
    print('order and blocks as in B2-opt\'s run:', [r['id'] for r in rows] == [json.loads(l)['id'] for f in sorted(A.T100.glob('Q?.jsonl')) for l in open(f)], '| finish', dict(Counter(r['finish'] for r in rows)), '| last round has a call', sum(r['turns'][-1]['calls'] > 0 for r in rows))
    # 2. the scorer: same again, and the answers of other problems must fail
    ans = {i: (d['split'], d['messages'][-1]['content'] if d['messages'][-1]['role'] == 'assistant' else '') for i, d in D.items()}
    again = scored(ans)
    rng, moved = random.Random(5), {}
    for sp in ('public', 'dev', 'holdout'):
        k = [i for i in ans if ans[i][0] == sp]
        for x, y in zip(k, k[7 % len(k):] + k[:7 % len(k)]):
            moved[x] = (sp, ans[y][1])
    neg = scored(moved)
    print('scored again: same', again == status, '| answers of other problems accepted:', sum(v == 'correct' for v in neg.values()), 'of', len(neg))
    print('last message from the assistant', sum(d['messages'][-1]['role'] == 'assistant' for d in D.values()), '| FINAL lines', dict(Counter(len(re.findall(r'^FINAL:', x, re.M)) for _, x in ans.values())), '| empty', [i for i, (_, x) in ans.items() if not x.strip()])
    for i in ids:
        if status[i] == 'invalid':
            x, m = ans[i][1], D[i]['messages'][-1]
            print('   invalid', i, {'characters': len(x), 'FINAL lines': len(re.findall(r'^FINAL:', x, re.M)), 'FINAL anywhere': x.count('FINAL'), 'after FINAL': len(x.split('FINAL:')[-1].strip()) if 'FINAL:' in x else None, 'JSON': js(x), 'thinking characters': len(m.get('reasoning_content') or ''), 'rounds': len(a[i]['row']['turns']), 'out': a[i]['out']})
    # 3. the scripts
    S = []
    for i, d in D.items():
        for m in d['messages']:
            for z in m.get('tool_calls') or []:
                try:
                    S.append((i, json.loads(z['function']['arguments'])['code']))
                except (ValueError, KeyError, TypeError):
                    S.append((i, ''))
    print('scripts', len(S), 'empty or broken', sum(not x.strip() for _, x in S))
    for k, q in PAT.items():
        h = [i for i, x in S if re.search(q, x, re.M)]
        print(f'   {k}: {len(h)}', sorted(set(h))[:12])
    print('   modules', Counter(m for _, x in S for m in set(re.findall(r'^\s*(?:import|from)\s+(\w+)', x, re.M))).most_common(12))
    # 4. how the scripts ended, where their time went
    Z = [(r['id'], z) for r in rows for t in r['turns'] for z in t['tool']]
    rc = Counter(z['rc'] for _, z in Z)
    late = [(i, z['s']) for i, z in Z if z['rc'] == 124]
    print('return codes', dict(rc), '| stopped at 120 s:', len(late), 'on', len({i for i, _ in late}), 'problems', dict(Counter(i for i, _ in late).most_common(12)), f'= {sum(x for _, x in late) / 60:.1f} of {sum(z["s"] for _, z in Z) / 60:.1f} min of scripts')
    print('   of the late ones not trained on:', sum(i not in A.TRAINED for i, _ in late), f'{sum(x for i, x in late if i not in A.TRAINED) / 60:.1f} min', '| problems with a late script that are correct', sum(a[i]['ok'] for i in {i for i, _ in late}), 'of', len({i for i, _ in late}))
    top = sorted(rows, key=lambda r: -r['tool_s'])[:6]
    print('   most script time', [(r['id'], round(r['tool_s']), round(r['wall_s']), status[r['id']]) for r in top])
    # 5. calls that came back as plain text
    logs = [f for d in sorted(root.glob('Q*_server*')) for f in d.glob('server*.log')]
    text = [f.read_text(errors='replace') for f in logs]
    print('logs', len(logs), '| "unified parser failed"', sum(t.count('unified parser failed') for t in text), '| read back', {r['id']: (r['calls_reread'], status[r['id']]) for r in rows if r['calls_reread']}, '| tracebacks', sum(t.count('Traceback') for t in text), '| HTTP 4xx/5xx', sum(len(re.findall(r'" (?:4|5)\d\d ', t)) for t in text))
    # 6. the machine
    for d in sorted(root.glob('Q*_server*')):
        f = d / 'monitor.csv'
        if f.exists():
            M = list(csv.DictReader(open(f)))
            v = lambda k: [float(m[k]) for m in M if m.get(k) not in (None, '')]
            print('  ', d.name, 'least memory %.1f GiB' % min(v('mem_avail_gib')) if v('mem_avail_gib') else '', 'highest temperature', max(v('temp_c')) if v('temp_c') else '', 'median clock', st.median(v('sm_mhz')) if v('sm_mhz') else '', 'monitor', dict(Counter(m['dpms'] for m in M if m.get('dpms'))))
    # 7. length: longest problems
    print('longest', [(r['id'], r['out'], round(r['wall_s'] / 60, 1), len(r['turns']), status[r['id']]) for r in sorted(rows, key=lambda r: -r['out'])[:5]], '| largest context', max(t['prompt'] + t['out'] for r in rows for t in r['turns']))
    return a


def js(x):
    if 'FINAL:' not in x:
        return None
    try:
        return type(json.loads(x.split('FINAL:')[-1].strip())).__name__
    except ValueError as e:
        return f'not JSON: {e.msg}'


R = {s: main(s) for s in ('B2-opt', 'new', 'fp8')}
print('\n===== together')
wrong = {s: {i for i in ids if not a[i]['ok']} for s, a in R.items()}
print('wrong in all three', sorted(set.intersection(*wrong.values())))
print('wrong in two', {i: [s for s in R if i in wrong[s]] for i in ids if sum(i in w for w in wrong.values()) == 2})
print('wrong in one', {s: sorted(i for i in w if sum(i in v for v in wrong.values()) == 1) for s, w in wrong.items()})
