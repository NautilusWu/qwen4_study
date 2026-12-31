"""Added after seeing the results (report only).
1. Speed of the new version against every other run, with and without the items where either of the two filled the window.
2. Tokens and drafts per step by position in the reply, B2-opt against the new version (server log, ~10 s windows), without items either run filled.
3. Where the hours went: share of the new version's tokens and seconds in replies that filled the window; had they begun their answer?
Prints ids, counts and numbers only.   python3 posthoc_steps.py"""
import json
from datetime import datetime, timezone

import posthoc_text as pt

A, ap, N = pt.A, pt.ap, pt.N
EDGES = [(0, 3072), (3072, 8192), (8192, 32768), (32768, 65536), (65536, 131072), (131072, 262144)]


def windows(best):
    """(steps, tokens per step, drafts per step, tokens written so far, id) of every ~10 s window inside one scored reply; same filter as A.windows"""
    wins, R = {}, []
    for d, r in best.values():
        wins.setdefault(d, []).append((r['t_sent_wall'] + r['t_first'], r['t_sent_wall'] + r['t_end'], r['completion_tokens'], r['id']))
    for d, ws in wins.items():
        for f in sorted(d.glob('server*.log')):
            prev = None
            for raw in open(f, errors='replace'):
                m = N.spec_p4.LINE.search(N.spec_p4.ANSI.sub('', raw)) if 'SpecDecoding' in raw else None
                if not m:
                    continue
                t = datetime(2026, *map(int, m.groups()[:5]), tzinfo=timezone.utc).timestamp()
                dt, prev = (t - prev if prev else None), t
                w = next((w for w in ws if dt and w[0] < t - dt - 1 and t + 1 < w[1]), None)
                mal, acc, dra = float(m.group(6)), int(m.group(7)), int(m.group(8))
                if w and 9 <= dt <= 11 and mal > 1.02:
                    n = acc / (mal - 1)
                    R.append((n, mal, dra / n, w[2] * (t - dt / 2 - w[0]) / (w[1] - w[0]), w[3]))
    return R


def main():
    ids = sorted(r['id'] for r in ap.run_e3.load_rows())
    p3 = pt.P4 / 'private/p3'
    D = {'new': ap.load(pt.HERE / 'private/p3', 'b2'), 'opt': ap.load(N.OPT / 'private/p3', 'b2'), **{b: ap.load(p3, b) for b in ('b0', 'b1', 'b2', 'b3')}}
    X = {k: A.items(v, ids) for k, v in D.items()}
    full = {k: {i for i in ids if v['final'][i]['finish'] == 'length'} for k, v in D.items()}
    fresh = [i for i in ids if i not in A.TRAINED]
    A.T975.update({k: 1.99 for k in range(60, 99) if k not in A.T975})
    out = {}
    print('new version / other run: geometric mean of the per-item tok/s ratios (95% t), pooled tok/s')
    for k in ('b0', 'b1', 'b3', 'b2', 'opt'):
        for name, s in (('79 untrained items', fresh), ('without filled', [i for i in fresh if i not in full['new'] | full[k]])):
            g = A.geo(X['new'], X[k], s, 'tok_s')
            q = {z: sum(X[z][i]['tokens'] for i in s) / sum(X[z][i]['gen_s'] for i in s) for z in ('new', k)}
            out[f'{k} {name}'] = {**g, 'pooled_new': q['new'], 'pooled_other': q[k]}
            print(f"  {k:4s} {name:20s} n {len(s)}: {g['ratio']:.3f} ({g['lo']:.3f}-{g['hi']:.3f}), faster in {g['faster']}   pooled {q['new']:.1f} against {q[k]:.1f}")

    both = full['new'] | full['opt']
    print('\ntokens per step / drafts per step by tokens written so far (step-weighted; 79 untrained items, minus those either run filled)')
    W = {}
    for k, root in (('opt', N.OPT / 'private/p3'), ('new', pt.HERE / 'private/p3')):
        best = {i: (root / r['_dir'], r) for i, r in D[k]['final'].items()}
        W[k] = [r for r in windows(best) if r[4] in fresh]
    for a, b in EDGES:
        row = []
        for k in ('opt', 'new'):
            r = [x for x in W[k] if a <= x[3] < b and x[4] not in both]
            S = sum(x[0] for x in r)
            row.append((sum(x[0] * x[1] for x in r) / S, sum(x[0] * x[2] for x in r) / S, len({x[4] for x in r})) if S else (0, 0, 0))
        (t0, d0, n0), (t1, d1, n1) = row
        out[f'steps {a}-{b}'] = row
        print(f'  {a:6d}-{b:6d}: B2-opt {t0:.3f} / {d0:.2f} ({n0} items)   new {t1:.3f} / {d1:.2f} ({n1} items)   tokens per step x{t1 / t0 if t0 else 0:.3f}')

    f = sorted(full['new'])
    T, G = sum(X['new'][i]['tokens'] for i in ids), sum(X['new'][i]['gen_s'] for i in ids)
    t, g = sum(X['new'][i]['tokens'] for i in f), sum(X['new'][i]['gen_s'] for i in f)
    begun = sum(bool((D['new']['final'][i].get('answer') or '').strip()) for i in f)
    out['filled share'] = {'items': len(f), 'tokens': t / T, 'hours': g / 3600, 'hours_all': G / 3600, 'answer_begun': begun}
    print(f'\nfilled replies: {len(f)} of 100, {100 * t / T:.0f}% of the tokens, {g / 3600:.2f} of {G / 3600:.2f} generation hours, {t / g:.1f} tok/s (others {(T - t) / (G - g):.1f}); answer begun in {begun} of {len(f)}')
    for k in ('b2', 'opt', 'b0'):
        F = full[k]
        print(f"  {k}: {len(F)} filled, {sum(X[k][i]['gen_s'] for i in F) / 3600:.2f} of {sum(X[k][i]['gen_s'] for i in ids) / 3600:.2f} h")
    (pt.HERE / 'private/p3/combined/posthoc_steps.json').write_text(json.dumps(out, indent=1, default=list))


if __name__ == '__main__':
    main()
