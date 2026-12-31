"""Analysis fixed in PLAN.md.  python3 bench/analyze.py speed|replay results/<name> [out.json]
Per request: ms per step = (last token - first token) / steps; tokens per step = tokens after the first chunk / steps; steps, verified and accepted
drafts are the engine's own counters. Ratios are B2-opt / B2 (step time: B2 / B2-opt, so that above 1 is better everywhere).

speed   different texts: log ratio per context (mean of its requests in each arm), averaged over contexts; standard error from the spread
        of the requests within each context and arm (Welch), 95% interval by Student t.
replay  same text in both arms: paired log ratio per text, 95% interval by Student t."""
import json
import math
import statistics as st
import sys
from pathlib import Path

METRICS = ('tok_s', 'tok_s_total', 'ms_per_step', 'ms_per_step_same_drafts', 'tokens_per_step', 'drafts_per_step', 'draft_acceptance')
MS_PER_DRAFT = 1.10                     # Phase 3 fit (bench/baseline_reconcile.py), only for the "same drafts" column


def t95(df):
    """Two-sided 95% quantile of Student t (Cornish-Fisher expansion; error < 0.002 for df >= 5)."""
    z = 1.959964
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2) + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3)


def one(r):
    dt, n = r['total_s'] - r['ttft_s'], r['tokens'] - r['first']
    ms, dr = 1000 * dt / r['steps'], r['drafts_verified'] / r['steps']
    return {'tok_s': n / dt, 'tok_s_total': r['tokens'] / r['total_s'], 'ms_per_step': ms, 'ms_per_step_same_drafts': ms - MS_PER_DRAFT * (dr - 4),
            'tokens_per_step': n / r['steps'], 'drafts_per_step': dr, 'draft_acceptance': r['drafts_accepted'] / r['drafts_verified']}


def totals(rs):
    s = lambda f: sum(f(r) for r in rs)
    dt, n, steps = s(lambda r: r['total_s'] - r['ttft_s']), s(lambda r: r['tokens'] - r['first']), s(lambda r: r['steps'])
    return {'requests': len(rs), 'tokens': s(lambda r: r['tokens']), 'steps': steps, 'decode_s': round(dt, 1), 'tok_s': n / dt, 'tok_s_total': s(lambda r: r['tokens']) / s(lambda r: r['total_s']),
            'ms_per_step': 1000 * dt / steps, 'tokens_per_step': n / steps, 'drafts_per_step': s(lambda r: r['drafts_verified']) / steps,
            'draft_acceptance': s(lambda r: r['drafts_accepted']) / s(lambda r: r['drafts_verified'])}


def effect(b2, opt, metric, paired):
    """Geometric mean ratio over contexts (or texts) with its 95% interval."""
    key = lambda r: (r['class'], r['item'], r['pos']) + ((r['seed'],) if paired else ())
    A, B = {}, {}
    for d, rs in ((A, b2), (B, opt)):
        for r in rs:
            d.setdefault(key(r), []).append(math.log(one(r)[metric]))
    ks = sorted(A)
    assert ks == sorted(B)
    sign = -1 if metric.startswith('ms') else 1
    d = [sign * (st.mean(B[k]) - st.mean(A[k])) for k in ks]
    if paired:
        se, df = st.stdev(d) / math.sqrt(len(d)), len(d) - 1
    else:
        v = [(st.variance(x) / len(x), len(x) - 1) for k in ks for x in (A[k], B[k])]
        tot = sum(a for a, _ in v)
        se, df = math.sqrt(tot) / len(ks), tot ** 2 / sum(a ** 2 / f for a, f in v)
    m, h = st.mean(d), t95(df) * se
    return {'ratio': math.exp(m), 'ci95': [math.exp(m - h), math.exp(m + h)], 'units': len(ks), 'df': round(df, 1)}


def main():
    what, d = sys.argv[1], Path(sys.argv[2])
    runs = {p.parent.name: [json.loads(x) for x in open(p)] for p in sorted(d.glob('*/requests.jsonl'))}
    arm = lambda a: [r for v in runs.values() for r in v if r['arm'] == a]
    b2, opt = arm('b2'), arm('opt')
    paired = what == 'replay'
    out = {'what': what, 'by_start': {n: totals(v) for n, v in runs.items()}, 'by_class': {}}
    if paired:
        out['text_as_recorded'] = {n: f'{sum(r["same_as_recorded"] for r in v)}/{len(v)}' for n, v in runs.items()}
    out['finish'] = {a: {f: sum(r['finish'] == f for r in rs) for f in {r['finish'] for r in rs}} for a, rs in (('b2', b2), ('opt', opt))}
    for cl in ('all', 'short', 'medium', 'long'):
        a, b = ([r for r in rs if cl in ('all', r['class'])] for rs in (b2, opt))
        if not a:
            continue
        out['by_class'][cl] = {'b2': totals(a), 'b2_opt': totals(b), 'effect': {m: effect(a, b, m, paired) for m in METRICS}}
    for cl, v in out['by_class'].items():
        print(f'== {cl}')
        for n in ('b2', 'b2_opt'):
            t = v[n]
            print(f'  {n:6s} {t["requests"]:3d} requests {t["tokens"]:7d} tokens | {t["tok_s"]:.1f} tok/s, with the wait for the first token {t["tok_s_total"]:.1f} | {t["ms_per_step"]:.2f} ms/step | '
                  f'{t["tokens_per_step"]:.3f} tokens/step | {t["drafts_per_step"]:.2f} drafts/step, {t["draft_acceptance"]:.1%} accepted')
        for m, e in v['effect'].items():
            print(f'    {m:24s} {e["ratio"]:.4f} [{e["ci95"][0]:.4f}, {e["ci95"][1]:.4f}]')
    print('starts:', {n: f'{t["tok_s"]:.1f} tok/s, {t["ms_per_step"]:.2f} ms/step, {t["tokens_per_step"]:.3f} tokens/step' for n, t in out['by_start'].items()})
    if paired:
        print('text as recorded', out['text_as_recorded'])
    if len(sys.argv) > 3:
        json.dump(out, open(sys.argv[3], 'w'), indent=1)


main()
