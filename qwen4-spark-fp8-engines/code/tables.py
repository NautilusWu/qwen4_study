"""Recompute every number and test of Part 1 from data/ (no GPU, no task files; Python 3.10+, standard library).

  python3 code/tables.py           # print the tables
  python3 code/tables.py --check   # also compare with data/tests_preregistered.json and data/reported_only.json

The locked statistics are recomputed the way the locked analyses computed them (code/e2_speed/analyze_e2.py with
code/harness/analyze.py, code/e3_quality/analyze_e3.py): same order of items, same seeds, so the bootstrap intervals
match to the last bit. Loop-detector flags and the zlib ratios of capped replies need the reply text, which is not
published for the private items; they are read from data/e3_items.csv as recorded.
"""
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
CATS2 = ['code', 'math', 'writing', 'chinese', 'tool']
SPLITS = ['public', 'dev', 'holdout']
CATS3 = ['math', 'logic', 'algorithm', 'novel_rules', 'error_insufficiency']
DIFF = ['hard', 'very_hard', 'expert', 'extreme']
B, SEED = 10000, 2026


def read(name):
    def conv(v):
        if v == '':
            return None
        if v in ('true', 'false'):
            return v == 'true'
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v
    with open(DATA / name, newline='') as fh:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(fh)]


# --- the locked statistics (copied from code/harness/analyze.py and code/e3_quality/analyze_e3.py) ----------------
def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def per_prompt(rows):
    by = defaultdict(list)
    for r in rows:
        if r['gen_tok_s']:
            by[r['id']].append(r['gen_tok_s'])
    return {k: statistics.median(v) for k, v in by.items()}


def ratio_ci(a, b, n=10000, seed=2026):
    keys = sorted(set(a) & set(b))
    logs = [math.log(a[k] / b[k]) for k in keys]
    point = math.exp(sum(logs) / len(logs))
    rng = random.Random(seed)
    boots = sorted(math.exp(sum(rng.choice(logs) for _ in logs) / len(logs)) for _ in range(n))
    return point, boots[int(0.025 * n)], boots[int(0.975 * n) - 1], len(keys)


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# --- E2 ------------------------------------------------------------------------------------------------------------
def e2a(req):
    sel = json.loads((DATA / 'e2a_selection.json').read_text())
    out = {}
    for k in 'VS':
        rows = sel[k]['step1'] + ([sel[k]['step2']] if sel[k]['step2'] else [])
        res = []
        for r in rows:
            sub = [x for x in req if x['phase'] == 'e2a' and x['block'] == r['config']]
            tune = [x for x in sub if x['section'] == 'tune']
            probe = [x['prefill_tok_s'] for x in sub if x['section'] == 'probe-prefill' and x['prefill_tok_s']]
            score = gmean([x['gen_tok_s'] for x in tune]) if tune else None
            res.append({'config': r['config'], 'score': score,
                        'prefill_median': statistics.median(probe) if probe else None,
                        'checks': [sum(bool(x['check_ok']) for x in tune), len(tune)] if tune else None,
                        'cap_hits': sum(x['finish'] == 'length' for x in tune), 'proposals': r['proposals'],
                        'eligible': not r['not_eligible'] and r['started'] and score is not None})
        step1 = [x for x in res if x['config'] in {r['config'] for r in sel[k]['step1']} and x['eligible']]
        best = max(x['score'] for x in step1)
        tied = [x for x in step1 if x['score'] >= 0.98 * best]
        pick = min(tied, key=lambda x: (x['proposals'], -x['score']))
        final = pick['config']
        if sel[k]['step2']:
            r2 = next(x for x in res if x['config'] == sel[k]['step2']['config'])
            if r2['eligible'] and (r2['score'] >= 1.02 * pick['score'] or (
                    r2['score'] >= 0.98 * pick['score'] and r2['prefill_median'] >= 1.05 * pick['prefill_median'])):
                final = r2['config']
        out[k] = {'settings': res, 'step1_tied': sorted(x['config'] for x in tied), 'step1_pick': pick['config'],
                  'final': final}
    return out


def e2b(req):
    s1 = {k: [r for r in req if r['phase'] == 'e2b' and r['engine'] == k and r['section'] == 'S1'] for k in 'VSR'}
    res = {}
    for label, keep in (('main', lambda r: True), ('posthoc_3chunks', lambda r: (r['n_chunks'] or 0) >= 3)):
        pp = {k: per_prompt([r for r in v if keep(r)]) for k, v in s1.items()}
        d = {'scores': {k: gmean(pp[k].values()) for k in pp}, 'n_prompts': {k: len(pp[k]) for k in pp},
             'ratios': {}}
        for a, b in (('V', 'S'), ('S', 'V'), ('V', 'R'), ('S', 'R')):
            pt, lo, hi, n = ratio_ci(pp[a], pp[b])
            d['ratios'][f'{a}/{b}'] = {'point': pt, 'lo': lo, 'hi': hi, 'n': n, 'faster': pt >= 1.05 and lo > 1.00}
        d['first'] = 'S' if d['ratios']['S/V']['faster'] else 'V' if d['ratios']['V/S']['faster'] else None
        if label == 'main':
            cat = {r['id']: r['category'] for v in s1.values() for r in v}
            d['by_category'] = {k: {c: gmean([v for i, v in pp[k].items() if cat[i] == c]) for c in CATS2}
                                for k in pp}
        res[label] = d
    return res


def e2_report(req, blocks):
    eb = [r for r in req if r['phase'] == 'e2b']
    s3 = {}
    for k in 'VSR':
        for n in ('8k', '32k', '128k'):
            sub = [r for r in eb if r['engine'] == k and r['section'] == 'S3' and r['id'].endswith('-' + n)]
            pf = [r['prefill_tok_s'] for r in sub if r['prefill_tok_s']]
            tf = [r['t_first'] for r in sub if r['t_first'] is not None]
            s3[f'{k} {n}'] = {'requests': len(sub), 'prefill_median': statistics.median(pf),
                              'ttft_median': statistics.median(tf), 'gen_gmean': gmean([r['gen_tok_s'] for r in sub]),
                              'cap_hits': sum(r['finish'] == 'length' for r in sub)}
    s4 = {}
    for b in blocks:
        if b['phase'] != 'e2b':
            continue
        for x in json.loads(b['s4_runs_json']):
            c = x['concurrency']
            sub = [r for r in eb if r['block'] == b['block'] and r['section'] == f'S4c{c}']
            toks = sum(r['completion_tokens'] or 0 for r in sub)
            valid = [r['gen_tok_s'] for r in sub if r['gen_tok_s'] and (r['n_chunks'] or 0) >= 3]
            s4[f'{b["engine"]} c{c}'] = {'requests': len(sub), 'tokens': toks, 'makespan_s': x['makespan_s'],
                                         'total_tok_s': toks / x['makespan_s'],
                                         'per_stream_3chunks': gmean(valid),
                                         'tok_per_j': toks / x['energy_j'] if x.get('energy_j') else None}
    per_block = {}
    for b in blocks:
        if b['phase'] != 'e2b':
            continue
        sub = [r for r in eb if r['block'] == b['block'] and r['section'] == 'S1']
        if not sub:
            continue
        per_block[b['block']] = {
            'gen_gmean_3chunks': gmean([r['gen_tok_s'] for r in sub if r['gen_tok_s'] and (r['n_chunks'] or 0) >= 3]),
            'tokens': sum(r['completion_tokens'] or 0 for r in sub), 'checks': sum(bool(r['check_ok']) for r in sub),
            'accept_S1': json.loads(b['accept_json']).get('S1'), 'startup_s': b['startup_s'],
            'mem_after_load_gib': b['mem_after_load_gib']}
    return {'s3': s3, 's4': s4, 'blocks_s1': per_block}


# --- E3 ------------------------------------------------------------------------------------------------------------
def e3(items, ref, blocks3):
    by = {k: {r['id']: r for r in items if r['engine'] == k} for k in 'VS'}
    ids = sorted(by['V'])
    ok = {k: {i: by[k][i]['status'] == 'correct' for i in ids} for k in 'VS'}
    tm = {k: {i: by[k][i]['t_end'] or 0 for i in ids} for k in 'VS'}
    C = {k: sum(ok[k].values()) for k in 'VS'}
    T = {k: sum(tm[k].values()) for k in 'VS'}
    tpc = {k: T[k] / C[k] / 60 for k in 'VS'}
    b = sum(ok['V'][i] and not ok['S'][i] for i in ids)
    c = sum(ok['S'][i] and not ok['V'][i] for i in ids)
    rng = random.Random(SEED)
    diffs, ratios = [], []
    n = len(ids)
    for _ in range(B):
        smp = [ids[rng.randrange(n)] for _ in range(n)]
        cv, cs = sum(ok['V'][i] for i in smp), sum(ok['S'][i] for i in smp)
        diffs.append((cs - cv) / n)
        if cv and cs:
            ratios.append((sum(tm['V'][i] for i in smp) / cv) / (sum(tm['S'][i] for i in smp) / cs))
    m = {'correct': C, 'total_s': T, 'min_per_correct': tpc, 'only_V': b, 'only_S': c,
         'both': sum(ok['V'][i] and ok['S'][i] for i in ids), 'mcnemar_p': mcnemar_p(b, c),
         'diff_S_minus_V': (C['S'] - C['V']) / n, 'diff_lo': pct(diffs, 0.025), 'diff_hi': pct(diffs, 0.975),
         'ratio_V_over_S': tpc['V'] / tpc['S'], 'ratio_lo': pct(ratios, 0.025), 'ratio_hi': pct(ratios, 0.975),
         'skipped': B - len(ratios)}
    m['S_faster'] = m['ratio_V_over_S'] >= 1.05 and m['ratio_lo'] > 1.00
    m['V_faster'] = 1 / m['ratio_V_over_S'] >= 1.05 and 1 / m['ratio_hi'] > 1.00
    fast = 'S' if m['S_faster'] else 'V' if m['V_faster'] else None
    more = None if m['mcnemar_p'] >= 0.05 else ('V' if b > c else 'S')
    m['recommendation'] = (more if fast and more and more != fast else fast) or more or 'tie'
    m['only_V_ids'] = sorted(i for i in ids if ok['V'][i] and not ok['S'][i])
    m['only_S_ids'] = sorted(i for i in ids if ok['S'][i] and not ok['V'][i])

    refok = {r['id']: r['status'] == 'correct' for r in ref}
    meta = {i: by['V'][i] for i in ids}
    groups = {}
    for name, sel in ([(s, lambda i, s=s: meta[i]['split'] == s) for s in SPLITS]
                      + [(x, lambda i, x=x: meta[i]['category'] == x) for x in CATS3]
                      + [(d, lambda i, d=d: meta[i]['difficulty'] == d) for d in DIFF] + [('all', lambda i: True)]):
        g = [i for i in ids if sel(i)]
        groups[name] = {'n': len(g), 'V': sum(ok['V'][i] for i in g), 'S': sum(ok['S'][i] for i in g),
                        'ref_27b': sum(refok[i] for i in g)}
    rep = {'groups': groups}
    for k in 'VS':
        rs = by[k]
        caps = sorted(i for i in ids if rs[i]['finish'] == 'length')
        z = [rs[i]['zlib_tail8000'] for i in caps]
        tok = {i: rs[i]['completion_tokens'] or 0 for i in ids}
        bl = [x for x in blocks3 if x['engine'] == k and x['started']]
        mk = sum(x['makespan_s'] for x in bl)
        en = sum(x['energy_j'] or 0 for x in bl)
        rep[k] = {
            'status': dict(sorted(Counter(rs[i]['status'] for i in ids).items())),
            'finish': dict(sorted(Counter(rs[i]['finish'] for i in ids).items())),
            'cap_hits': len(caps), 'cap_ids': caps,
            'timeouts': sum(rs[i]['cancelled'] for i in ids),
            'server_errors': sum(rs[i]['error'] and not rs[i]['cancelled'] for i in ids),
            'invalid_without_cap': sorted(i for i in ids if rs[i]['status'] == 'invalid' and i not in caps
                                          and not rs[i]['cancelled']),
            'loops_on_caps': sorted(i for i in caps if rs[i]['loop_fired']),
            'zlib_min': min(z), 'zlib_median': statistics.median(z), 'zlib_max': max(z),
            'tokens_total': sum(tok.values()),
            'tokens_median_correct': statistics.median([tok[i] for i in ids if ok[k][i]]),
            'tokens_median_not_correct': statistics.median([tok[i] for i in ids if not ok[k][i]]),
            'tokens_per_correct': sum(tok.values()) / C[k],
            'item_s_median': statistics.median(tm[k].values()), 'item_s_max': max(tm[k].values()),
            'makespan_h_sum': mk / 3600, 'makespan_min_per_correct': mk / 60 / C[k],
            'energy_kj_per_correct': en / 1000 / C[k],
            'gen_per_stream_3chunks': gmean([rs[i]['gen_tok_s'] for i in ids
                                             if rs[i]['gen_tok_s'] and (rs[i]['n_chunks'] or 0) >= 3]),
            'accept_per_block': {x['block']: x['accept_after'] for x in bl}}
    tv, ts = rep['V']['tokens_total'], rep['S']['tokens_total']
    capV, capS = set(rep['V']['cap_ids']), set(rep['S']['cap_ids'])
    refcap = {r['id'] for r in ref if r['finish'] == 'length'}
    d1, d2 = len(capV - capS), len(capS - capV)
    rep['posthoc'] = {'item_time_ratio_V_over_S': T['V'] / T['S'], 'tokens_ratio_V_over_S': tv / ts,
                      'per_token_time_ratio_V_over_S': (T['V'] / tv) / (T['S'] / ts),
                      'correct_ratio_V_over_S': C['V'] / C['S'],
                      'caps_both': len(capV & capS), 'caps_V_only': d1, 'caps_S_only': d2,
                      'caps_discordant_binomial_p': mcnemar_p(d1, d2),
                      'ref_27b_caps': len(refcap), 'ref_caps_also_V': len(refcap & capV),
                      'ref_caps_also_S': len(refcap & capS), 'caps_V_or_S': len(capV | capS)}
    return m, rep


def compute():
    req, blocks = read('e2_requests.csv'), read('e2_blocks.csv')
    items, ref, blocks3 = read('e3_items.csv'), read('e3_reference_27b_items.csv'), read('e3_blocks.csv')
    sel, e2 = e2a(req), e2b(req)
    m3, r3 = e3(items, ref, blocks3)
    tests = {'e2_main': {k: e2['main'][k] for k in ('scores', 'n_prompts', 'ratios', 'first')}, 'e3_main': m3}
    reported = {'e2a': sel, 'e2_by_category': e2['main']['by_category'], 'e2_posthoc_3chunks': e2['posthoc_3chunks'],
                **e2_report(req, blocks), 'e3': r3}
    return tests, reported


def show(tests, rep):
    e2, m = tests['e2_main'], tests['e3_main']
    nm = {'V': 'vLLM + MTP 1', 'S': 'SGLang + DFlash2', 'R': 'reference (Qwen3.8-27B, TensorFold 0.6.0)'}
    print('## E2 main ranking (single stream, 30 test prompts x 3 passes)\n')
    for k in 'VSR':
        print(f'- {nm[k]}: {e2["scores"][k]:.2f} tok/s ({e2["n_prompts"][k]} prompts)')
    for key, r in e2['ratios'].items():
        print(f'- {key}: {r["point"]:.3f} (95% {r["lo"]:.3f}-{r["hi"]:.3f}, {r["n"]} prompts) faster: {r["faster"]}')
    print(f'- first by the locked rule: {nm[e2["first"]] if e2["first"] else "tie"}\n')
    print('## E3 (VRB-100, 4 clients)\n')
    for k in 'VS':
        lo, hi = wilson(m['correct'][k], 100)
        print(f'- {nm[k]}: {m["correct"][k]}/100 (Wilson {lo:.0%}-{hi:.0%}), {m["total_s"][k] / 3600:.2f} h of item '
              f'time, {m["min_per_correct"][k]:.2f} min per correct answer, cap hits {rep["e3"][k]["cap_hits"]}')
    print(f'- only vLLM {m["only_V"]}, only SGLang {m["only_S"]}: McNemar p = {m["mcnemar_p"]:.4f}; SGLang - vLLM '
          f'{m["diff_S_minus_V"] * 100:+.1f} points (95% {m["diff_lo"] * 100:+.1f} to {m["diff_hi"] * 100:+.1f})')
    print(f'- time per correct answer vLLM / SGLang {m["ratio_V_over_S"]:.3f} (95% {m["ratio_lo"]:.3f}-'
          f'{m["ratio_hi"]:.3f}); recommendation by the locked rule: {m["recommendation"]}')
    print('\n| group | vLLM | SGLang | Qwen3.8-27B (greedy) |\n|---|---|---|---|')
    for g, v in rep['e3']['groups'].items():
        print(f'| {g} | {v["V"]}/{v["n"]} | {v["S"]}/{v["n"]} | {v["ref_27b"]}/{v["n"]} |')


def same(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        bad = [] if a.keys() == b.keys() else [f'{path}: keys differ']
        for k in a.keys() & b.keys():
            bad += same(a[k], b[k], f'{path}.{k}')
        return bad
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f'{path}: lengths differ']
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in same(u, v, f'{path}[{i}]')]
    return [] if a == b else [f'{path}: {a!r} != {b!r}']


def main():
    tests, rep = compute()
    tests, rep = json.loads(json.dumps(tests)), json.loads(json.dumps(rep))   # same key types as the stored files
    if '--check' not in sys.argv:
        show(tests, rep)
        return
    bad = 0
    for name, got in (('tests_preregistered.json', tests), ('reported_only.json', rep)):
        diff = same(got, json.loads((DATA / name).read_text()))
        bad += len(diff)
        for d in diff[:20]:
            print('MISMATCH', name, d)
        print(f'{name}: ' + ('all match' if not diff else f'{len(diff)} differences'))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
