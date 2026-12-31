"""Checks of the finished run (not part of the locked analysis). Prints ids, counts and times only."""
import json, re, sys, tempfile, random, statistics as st
from collections import Counter
from pathlib import Path
sys.argv = ['check_run.py']
from analyze import A, B, T, TRAINED, rows, status, ids
D = {d['id']: d for f in sorted(Path('private').glob('Q*/dialogs.jsonl')) for d in map(json.loads, open(f))}
assert len(D) == 100
# 1. what the scripts did
S = []
for i, d in D.items():
    for m in d['messages']:
        for c in m.get('tool_calls') or []:
            try:
                S.append((i, json.loads(c['function']['arguments'])['code']))
            except (ValueError, KeyError):
                S.append((i, ''))
pat = {'open()': r'\bopen\s*\(', 'os/subprocess/shutil/glob/pathlib': r'^\s*(?:import|from)\s+(?:os|subprocess|shutil|glob|pathlib)\b', 'network modules': r'^\s*(?:import|from)\s+(?:socket|urllib|requests|http|ssl|ftplib|asyncio)\b',
       'eval/exec/__import__': r'\b(?:eval|exec|__import__)\s*\(', 'names of the benchmark or a grader': r'(?i)vrb|bench\.py|grader|answer_key|expected'}
print('scripts', len(S), 'empty', sum(not c.strip() for _, c in S), 'problems with a script', len({i for i, _ in S}))
for k, p in pat.items():
    h = [i for i, c in S if re.search(p, c, re.M)]
    print(f'   {k}: {len(h)} scripts', sorted(set(h))[:12])
print('   modules:', Counter(m for _, c in S for m in set(re.findall(r'^\s*(?:import|from)\s+(\w+)', c, re.M))).most_common(14))
# 2. the scorer: the same answers given to other problems must fail
import run_tools as rt
p = rt.p
ans = {i: (d['split'], d['messages'][-1]['content']) for i, d in D.items()}
print('last message from the assistant:', sum(d['messages'][-1]['role'] == 'assistant' for d in D.values()), 'with one FINAL line:', sum(len(re.findall(r'^FINAL:', a, re.M)) == 1 for _, a in ans.values()))
with tempfile.TemporaryDirectory() as t:
    again = p.score(Path(t), ans)
print('scored again:', sum(v == 'correct' for v in again.values()), 'same as before:', again == status)
rng, moved = random.Random(5), {}
for sp in ('public', 'dev', 'holdout'):
    k = [i for i in ans if ans[i][0] == sp]
    n = len(k); s = 7 % n
    for a, b in zip(k, k[s:] + k[:s]):
        moved[a] = (sp, ans[b][1])
with tempfile.TemporaryDirectory() as t:
    neg = p.score(Path(t), moved)
print('negative control, answers of other problems:', sum(v == 'correct' for v in neg.values()), 'of', len(neg), 'accepted', [i for i, v in neg.items() if v == 'correct'])
# 3. wrong ones, and where the runs disagree
print('wrong with the tool:', [(i, T[i]['out'], round(T[i]['wall'])) for i in ids if not T[i]['ok']])
print('right only without: B2', [i for i in ids if A[i]['ok'] and not T[i]['ok']], 'B2-opt', [i for i in ids if B[i]['ok'] and not T[i]['ok']])
print('solved by neither run without a tool:', sum(not A[i]['ok'] and not B[i]['ok'] for i in ids), '-> with the tool', sum(T[i]['ok'] for i in ids if not A[i]['ok'] and not B[i]['ok']))
print('solved by both:', sum(A[i]['ok'] and B[i]['ok'] for i in ids), '-> with the tool', sum(T[i]['ok'] for i in ids if A[i]['ok'] and B[i]['ok']))
pil = json.load(open('../pipeline_2026-12-27/results/tools_vrb40/status.json'))
pub = [i for i in ids if '-P' in i]
print('public, pilot / now:', sum(pil[i] == 'correct' for i in pub), sum(T[i]['ok'] for i in pub), 'changed:', [(i, pil[i], status[i]) for i in pub if (pil[i] == 'correct') != T[i]['ok']])
r = next(x for x in rows if x['calls_reread'])
print('call read from plain text:', r['id'], status[r['id']], 'rounds', len(r['turns']))
