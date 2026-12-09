"""Compare the greedy repeat control with day 0: python3 analyze_repeat.py <engine>  -> results/<engine>/summary.md"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import analyze_day0 as a  # noqa: E402
sys.path.insert(0, str(a.HARNESS))
import checks  # noqa: E402

C_IDS = ['C03', 'C04', 'M03', 'M04', 'W03', 'W04', 'Z03', 'Z04', 'T03', 'T04']


def sec(path, name):
    return {r['id']: r for r in a.jsonl(path) if r['section'] == name}


def compare(x, y):
    same, rows = 0, []
    for i in C_IDS:
        if i not in x or i not in y:
            rows.append(f'{i} missing')
            continue
        u, v = a.text_of(x[i]), a.text_of(y[i])
        k = next((n for n, (p, q) in enumerate(zip(u, v)) if p != q), min(len(u), len(v)))
        same += u == v
        rows.append(f'{i} {"=" if u == v else f"differs@{k}"}')
    return same, rows


def main(eng):
    R = HERE / 'results' / eng
    D0 = HERE.parent / 'results' / eng
    short = {r['id']: r for r in a.jsonl(a.P1 / 'prompts' / 'short' / 'prompts.jsonl')}
    d0_off = sec(D0 / 'B_level1' / 'requests.jsonl', 'c-off')
    d0_on = sec(D0 / 'A_level1' / 'requests.jsonl', 'c-on')
    off1, off2 = (sec(R / 'B' / 'requests.jsonl', f'c-off-{k}') for k in (1, 2))
    on1, on2 = (sec(R / 'A' / 'requests.jsonl', f'c-on-{k}') for k in (1, 2))
    res = json.loads((R / 'repeat.json').read_text())
    L = [f'# P1-E1-day0 repeat control: {eng}\n', f'- servers: {json.dumps(res)}']
    pairs = [('1. MTP off: new server pass 1 vs day-0 c-off (fresh server each)', off1, d0_off),
             ('2. MTP off: pass 1 vs pass 2 on the same server', off1, off2),
             ('3. MTP on: new server pass 1 vs day-0 c-on', on1, d0_on),
             ('4. MTP on: pass 1 vs pass 2 on the same server', on1, on2),
             ('5. MTP on vs off, this run (pass 1 each)', on1, off1)]
    for name, x, y in pairs:
        s, rows = compare(x, y)
        L.append(f'\n**{name}:** {s}/10 identical. ' + '; '.join(rows))
    L.append('\n**Checker passes:**')
    for name, x in (('day-0 c-off', d0_off), ('day-0 c-on', d0_on), ('off pass 1', off1), ('off pass 2', off2),
                    ('on pass 1', on1), ('on pass 2', on2)):
        ok = [i for i in C_IDS if i in x and checks.check(short[i], x[i])[0]]
        L.append(f'- {name}: {len(ok)}/{len(x)} (failed: {[i for i in C_IDS if i in x and i not in ok]})')
    errs = [f'{r["section"]}:{r["id"]}' for p in (R / 'A' / 'requests.jsonl', R / 'B' / 'requests.jsonl')
            for r in a.jsonl(p) if r['error'] or r['cancelled']]
    caps = [f'{r["section"]}:{r["id"]}' for p in (R / 'A' / 'requests.jsonl', R / 'B' / 'requests.jsonl')
            for r in a.jsonl(p) if r['finish'] == 'length']
    L.append(f'\n- request errors/timeouts: {len(errs)} {errs}; cap hits: {len(caps)} {caps}')
    text = '\n'.join(L) + '\n'
    (R / 'summary.md').write_text(text)
    print(text)


if __name__ == '__main__':
    main(sys.argv[1])
