"""Recompute every number and test of Part 2 from the published data (no GPU, no task files; Python 3.10+, stdlib).

  python3 code/tables.py           # print the main tables
  python3 code/tables.py --check   # also compare with data/tests_preregistered.json and data/reported_only.json

Rows: Q = Qwen3.8-27B and F = Qwen3.8-Flash-Next (this part, data/p2_items.csv); V and S = Qwen4-35B-A3B on vLLM
and SGLang, and G = the Qwen3.8-27B greedy reference run (all three from Part 1, read from
../qwen4-spark-fp8-engines/data/). The locked statistics are computed the way the locked analysis
(code/analyze_p2e1.py) computed them: items in sorted id order, a fresh generator with seed 2026 for each pair, so
the bootstrap intervals match to the last bit. Loop-detector flags, zlib ratios and the two answer-format flags need
the reply text, which is not published for the private items; they are read from data/p2_items.csv as recorded.
"""
import csv
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'
P1DATA = ROOT.parent / 'qwen4-spark-fp8-engines' / 'data'
SPLITS = ['public', 'dev', 'holdout']
CATS = ['math', 'logic', 'algorithm', 'novel_rules', 'error_insufficiency']
DIFF = ['hard', 'very_hard', 'expert', 'extreme']
B, SEED = 10000, 2026
NAMES = {'Q': 'Qwen3.8-27B (TF 0.6.0, DFlash2, default thinking)', 'F': 'Qwen3.8-Flash-Next (TF 0.6.0, MTP, low effort)',
         'V': 'Qwen4-35B-A3B, vLLM + MTP 1 (Part 1 E3)', 'S': 'Qwen4-35B-A3B, SGLang + DFlash2 (Part 1 E3)',
         'G': 'Qwen3.8-27B greedy (Part 1 reference run)'}
PAIRS = [('Q', 'V'), ('Q', 'S'), ('F', 'V'), ('F', 'S')]
BINS = [16384, 32768, 49152, 65537]


def read(path):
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
    if not path.exists():
        raise SystemExit(f'missing {path}: this part reads Part 1\'s data from ../qwen4-spark-fp8-engines/data/')
    with open(path, newline='') as fh:
        return [{k: conv(v) for k, v in r.items()} for r in csv.DictReader(fh)]


# --- the locked statistics (as in code/analyze_p2e1.py and Part 1's code/e3_quality/analyze_e3.py) -------------------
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


def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def load():
    p2 = read(DATA / 'p2_items.csv')
    p1 = read(P1DATA / 'e3_items.csv')
    ref = read(P1DATA / 'e3_reference_27b_items.csv')
    by = {k: {r['id']: r for r in p2 if r['engine'] == k} for k in 'QF'}
    by.update({k: {r['id']: r for r in p1 if r['engine'] == k} for k in 'VS'})
    by['G'] = {r['id']: r for r in ref}
    blocks = {k: [b for b in read(DATA / 'p2_blocks.csv') if b['engine'] == k] for k in 'QF'}
    blocks.update({k: [b for b in read(P1DATA / 'e3_blocks.csv') if b['engine'] == k] for k in 'VS'})
    return by, blocks


def kind(r):
    """How a reply ended (report only): correct, cap, timeout, empty (stopped with no reply text), wrong, invalid."""
    if r['status'] == 'correct':
        return 'correct'
    if r['finish'] == 'length':
        return 'cap'
    if r.get('cancelled'):
        return 'timeout'
    if r.get('answer_empty'):
        return 'empty'
    return r['status']


def compute():
    by, blocks = load()
    ids = sorted(by['Q'])
    assert all(sorted(by[k]) == ids for k in 'QFVSG') and len(ids) == 100
    ok = {k: {i: by[k][i]['status'] == 'correct' for i in ids} for k in 'QFVSG'}
    tm = {k: {i: by[k][i]['t_end'] or 0 for i in ids} for k in 'QFVSG'}
    C = {k: sum(ok[k].values()) for k in 'QFVSG'}
    T = {k: sum(tm[k].values()) for k in 'QFVSG'}
    n = len(ids)

    # --- locked tests ---
    rows = {}
    for k in 'QFVS':
        cnt = Counter(by[k][i]['status'] for i in ids)
        lo, hi = wilson(C[k], n)
        rows[k] = {'correct': C[k], 'wrong': cnt['wrong'], 'invalid': cnt['invalid'], 'missing': 0,
                   'wilson_lo': lo, 'wilson_hi': hi, 'total_s': T[k], 'min_per_correct': T[k] / C[k] / 60}
    pairs = []
    for x, y in PAIRS:
        b = sum(ok[x][i] and not ok[y][i] for i in ids)
        c = sum(ok[y][i] and not ok[x][i] for i in ids)
        rng = random.Random(SEED)
        diffs, ratios = [], []
        for _ in range(B):
            smp = [ids[rng.randrange(n)] for _ in range(n)]
            cx, cy = sum(ok[x][i] for i in smp), sum(ok[y][i] for i in smp)
            diffs.append((cx - cy) / n)
            if cx and cy:
                ratios.append((sum(tm[x][i] for i in smp) / cx) / (sum(tm[y][i] for i in smp) / cy))
        r = (T[x] / C[x]) / (T[y] / C[y])
        pairs.append({'pair': f'{x}-{y}', 'only_x': b, 'only_y': c, 'p': mcnemar_p(b, c), 'diff': (C[x] - C[y]) / n,
                      'd_lo': pct(diffs, 0.025), 'd_hi': pct(diffs, 0.975), 'r': r, 'r_lo': pct(ratios, 0.025),
                      'r_hi': pct(ratios, 0.975), 'skipped': B - len(ratios)})
    for p, adj in zip(pairs, holm([p['p'] for p in pairs])):
        x, y = p['pair'].split('-')
        p['p_holm'] = adj
        p['accuracy_differs'] = adj < 0.05
        fx = p['r'] <= 1 / 1.05 and p['r_hi'] < 1.00
        fy = p['r'] >= 1.05 and p['r_lo'] > 1.00
        p['faster'] = x if fx else y if fy else 'neither'
    tests = {'rows': rows, 'pairs': pairs}

    # --- report only ---
    rep = {'other_pairs': {}}
    for x, y in (('F', 'Q'), ('Q', 'G'), ('V', 'S')):
        b = sum(ok[x][i] and not ok[y][i] for i in ids)
        c = sum(ok[y][i] and not ok[x][i] for i in ids)
        rep['other_pairs'][f'{x}-{y}'] = {'only_x': b, 'only_y': c, 'p': mcnemar_p(b, c), 'diff': (C[x] - C[y]) / n}
    solved = {i: [k for k in 'QFVS' if ok[k][i]] for i in ids}
    rep['coverage'] = {
        'qwen38_any': sum(ok['Q'][i] or ok['F'][i] for i in ids), 'qwen4_any': sum(ok['V'][i] or ok['S'][i] for i in ids),
        'any_of_four': sum(bool(solved[i]) for i in ids), 'none': sum(not solved[i] for i in ids),
        'only_qwen38_ids': sorted(i for i in ids if (ok['Q'][i] or ok['F'][i]) and not (ok['V'][i] or ok['S'][i])),
        'only_qwen4_ids': sorted(i for i in ids if (ok['V'][i] or ok['S'][i]) and not (ok['Q'][i] or ok['F'][i]))}
    meta = by['Q']
    groups = {}
    for name, sel in ([(s, lambda i, s=s: meta[i]['split'] == s) for s in SPLITS]
                      + [(c, lambda i, c=c: meta[i]['category'] == c) for c in CATS]
                      + [(d, lambda i, d=d: meta[i]['difficulty'] == d) for d in DIFF] + [('all', lambda i: True)]):
        g = [i for i in ids if sel(i)]
        groups[name] = {'n': len(g), **{k: sum(ok[k][i] for i in g) for k in 'QFVSG'}}
    rep['groups'] = groups
    rep['endings'] = {}
    for k in 'QF':
        rs = by[k]
        caps = sorted(i for i in ids if rs[i]['finish'] == 'length')
        tos = sorted(i for i in ids if rs[i]['cancelled'])
        z = [rs[i]['zlib_tail8000'] for i in caps if rs[i]['zlib_tail8000'] is not None]
        rep['endings'][k] = {
            'finish': dict(sorted(Counter(rs[i]['finish'] for i in ids).items())), 'cap_hits': len(caps),
            'timeouts': tos, 'server_errors': sorted(i for i in ids if rs[i]['error'] and not rs[i]['cancelled']),
            'invalid_without_cap_or_timeout': sorted(i for i in ids if rs[i]['status'] == 'invalid'
                                                     and i not in caps and i not in tos),
            'loops_on_caps': sorted(i for i in caps if rs[i]['loop_fired']),
            'zlib_min': min(z), 'zlib_median': statistics.median(z), 'zlib_max': max(z)}
    rep['cap_hits_other_rows'] = {k: sum(by[k][i]['finish'] == 'length' for i in ids) for k in 'VSG'}
    rep['effort'] = {}
    for k in 'QFVS':
        rs = by[k]
        tok = {i: rs[i]['completion_tokens'] or 0 for i in ids}
        bl = [b for b in blocks[k] if b['started']]
        mk = sum(b['makespan_s'] for b in bl)
        en = sum(b['energy_j'] or 0 for b in bl)
        rep['effort'][k] = {
            'tokens_total': sum(tok.values()),
            'tokens_median_correct': statistics.median([tok[i] for i in ids if ok[k][i]]),
            'tokens_median_not_correct': statistics.median([tok[i] for i in ids if not ok[k][i]]),
            'tokens_per_correct': sum(tok.values()) / C[k], 'item_s_median': statistics.median(tm[k].values()),
            'item_s_max': max(tm[k].values()), 'makespan_h_sum': mk / 3600, 'makespan_min_per_correct': mk / 60 / C[k],
            'energy_kj_per_correct': en / 1000 / C[k],
            'gen_per_stream_3chunks': gmean([rs[i]['gen_tok_s'] for i in ids
                                             if rs[i]['gen_tok_s'] and (rs[i]['n_chunks'] or 0) >= 3])}
    rep['blocks'] = [{x: b[x] for x in ('block', 'config', 'started', 'startup_s', 'mem_after_load_gib', 'items',
                                        'makespan_s', 'mean_power_w', 'min_mem_gib', 'cap_hits', 'timeouts',
                                        'server_errors', 'guard_fired', 'displays', 'display_checks',
                                        'probe_wave_tokens', 'probe_ok')} for k in 'QF' for b in blocks[k]]

    # --- after the run (not in the locked plan): how the misses ended ---
    kinds = {k: {i: kind(by[k][i]) for i in ids} for k in 'QFVS'}
    emp = [i for i in ids if kinds['F'][i] == 'empty']
    et = sorted(by['F'][i]['completion_tokens'] for i in emp)
    fin = [i for i in ids if by['F'][i]['status'] == 'invalid' and kinds['F'][i] == 'invalid']
    unsolved = [i for i in ids if not solved[i]]
    budget = ('cap', 'empty', 'timeout')
    qonly = [i for i in ids if ok['Q'][i] and not ok['F'][i]]
    rep['after_the_run'] = {
        'kinds': {k: dict(sorted(Counter(kinds[k].values()).items())) for k in 'QFVS'},
        'F_empty': {'n': len(emp), 'tokens_min': et[0], 'tokens_median': statistics.median(et), 'tokens_max': et[-1],
                    'solved_by_Q': sum(ok['Q'][i] for i in emp)},
        'F_invalid_with_text': {'n': len(fin), 'last_line_final': sum(bool(by['F'][i]['last_line_final']) for i in fin),
                                'no_final_last_line': sum(not by['F'][i]['last_line_final'] for i in fin)},
        'F_answered_over_38579_tokens': sum(1 for i in ids if kinds['F'][i] in ('correct', 'wrong', 'invalid')
                                             and by['F'][i]['completion_tokens'] >= 38579),
        'unsolved_by_all': len(unsolved),
        'unsolved_all_four_out_of_budget': sum(all(kinds[k][i] in budget for k in 'QFVS') for i in unsolved),
        'unsolved_at_least_one_out_of_budget': sum(any(kinds[k][i] in budget for k in 'QFVS') for i in unsolved),
        'unsolved_all_four_answered_wrong': sum(all(kinds[k][i] in ('wrong', 'invalid') for k in 'QFVS')
                                                for i in unsolved),
        'correct_by_output_tokens': {k: [sum(1 for i in ids if ok[k][i] and lo <= by[k][i]['completion_tokens'] < hi)
                                         for lo, hi in zip([0] + BINS[:-1], BINS)] for k in 'QFVS'},
        'F_on_items_only_Q_solved': dict(sorted(Counter(kinds['F'][i] for i in qonly).items())),
        'F_tokens_median_correct': statistics.median([by['F'][i]['completion_tokens'] for i in ids if ok['F'][i]]),
        'Q_tokens_median_correct': statistics.median([by['Q'][i]['completion_tokens'] for i in ids if ok['Q'][i]])}
    return tests, rep


def show(tests, rep):
    print('## Main tests (locked)\n')
    print('| row | correct | Wilson 95% | wrong | invalid | item time h | min per correct |\n|---|---|---|---|---|---|---|')
    for k, r in tests['rows'].items():
        print(f'| {NAMES[k]} | {r["correct"]}/100 | {r["wilson_lo"]:.0%}-{r["wilson_hi"]:.0%} | {r["wrong"]} | '
              f'{r["invalid"]} | {r["total_s"] / 3600:.2f} | {r["min_per_correct"]:.2f} |')
    print('\n| pair | only first | only second | McNemar p | Holm p | difference, points (95%) | time ratio (95%) | '
          'differs | faster |\n|---|---|---|---|---|---|---|---|---|')
    for p in tests['pairs']:
        print(f'| {p["pair"]} | {p["only_x"]} | {p["only_y"]} | {p["p"]:.4f} | {p["p_holm"]:.4f} | '
              f'{p["diff"] * 100:+.1f} ({p["d_lo"] * 100:+.1f} to {p["d_hi"] * 100:+.1f}) | {p["r"]:.3f} '
              f'({p["r_lo"]:.3f}-{p["r_hi"]:.3f}) | {"yes" if p["accuracy_differs"] else "no"} | {p["faster"]} |')
    a = rep['after_the_run']
    print(f'\nAfter the run: of {a["unsolved_by_all"]} problems no row solved, {a["unsolved_all_four_out_of_budget"]} '
          f'ran out of budget in all four rows; Flash Next ended {a["F_empty"]["n"]} replies with no text.')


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
