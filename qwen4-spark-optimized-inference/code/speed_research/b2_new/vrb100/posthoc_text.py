"""Added after seeing the results (report only): why did the new version fill the window 9 times (B2-opt 1, B2 2), and how much of its tok/s comes from its text?
For every run of the same model on VRB-100 (official FP8 twice: a3 = Part 3 with 22 at once, b0 = one at a time; b1 NInfer, b2, opt = B2-opt, b3 Hibana, new):
  - replies that ran to the window's end (finish = length), their ids, how repetitive their text is
  - repetition of a reply: share of word positions whose last 12 words+marks already occurred earlier in the same reply (0 = never, 1 = pure loop)
  - speed new / B2-opt without items where either run filled the window, and tokens per step against repetition
Prints ids, counts and numbers only, never text.   python3 posthoc_text.py"""
import importlib.util
import json
import math
import re
import statistics as stt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sp = importlib.util.spec_from_file_location('vrb_new', HERE / 'analyze.py')
N = importlib.util.module_from_spec(sp)
sp.loader.exec_module(N)
A, ap, av, P4 = N.A, N.ap, N.av, N.P4
WORD, K = re.compile(r'\w+|[^\w\s]'), 12


def last_records(path):
    o = {}
    for line in open(path):
        r = json.loads(line)
        if r.get('section') == 'vrb':
            o[r['id']] = r
    return o


def repeats(text):
    """-> (words, share of repeated 12-grams overall, in the last fifth)"""
    w = WORD.findall(text)
    seen, hit = set(), []
    for i in range(K, len(w) + 1):
        g = hash(tuple(w[i - K:i]))
        hit.append(g in seen)
        seen.add(g)
    if len(hit) < 50:
        return len(w), 0.0, 0.0
    t = hit[-max(1, len(hit) // 5):]
    return len(w), sum(hit) / len(hit), sum(t) / len(t)


def binom_tail(k, n, p):
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def main():
    ids = sorted(r['id'] for r in ap.run_e3.load_rows())
    p3 = P4 / 'private/p3'
    D = {'new': ap.load(HERE / 'private/p3', 'b2'), 'opt': ap.load(N.OPT / 'private/p3', 'b2'), **{b: ap.load(p3, b) for b in ('b2', 'b0', 'b1', 'b3')}}
    F = {k: v['final'] for k, v in D.items()}
    S = {k: v['status'] for k, v in D.items()}
    F['a3'], S['a3'] = last_records(ap.A3_Q4 / 'block' / 'requests.jsonl'), av.scores(ap.A3_Q4)[0]
    order = ('a3', 'b0', 'b1', 'b2', 'opt', 'b3', 'new')
    out = {}
    R = {k: {i: repeats((F[k][i].get('reasoning') or '') + '\n' + (F[k][i].get('answer') or '')) for i in ids} for k in order}

    print('run   filled  of those right  replies > 128K  tokens total  12-gram repeats: mean  median  filled replies (whole / last fifth)')
    full = {}
    for k in order:
        assert len(F[k]) == 100
        f = full[k] = [i for i in ids if F[k][i]['finish'] == 'length']
        r = [R[k][i][1] for i in ids]
        out[k] = {'filled': f, 'filled_right': sum(S[k][i] == 'correct' for i in f), 'over_128k': sum(F[k][i]['completion_tokens'] > 131072 for i in ids),
                  'tokens': sum(F[k][i]['completion_tokens'] for i in ids), 'repeat_mean': stt.mean(r), 'repeat_median': stt.median(r),
                  'repeat_filled': {i: [round(R[k][i][1], 3), round(R[k][i][2], 3)] for i in f}}
        print(f"{k:4s}  {len(f):3d}     {out[k]['filled_right']:3d}             {out[k]['over_128k']:3d}             {out[k]['tokens'] / 1e6:.2f} M        {stt.mean(r):.3f}   {stt.median(r):.3f}   "
              + '  '.join(f'{i[4:]} {R[k][i][1]:.2f}/{R[k][i][2]:.2f}' for i in f))

    print('\nitems the new version filled: what the other runs did there (tokens in K, * = filled, + = right)')
    for i in full['new']:
        print(f'  {i}: ' + '  '.join(f"{k} {F[k][i]['completion_tokens'] / 1000:.0f}{'*' if i in full[k] else ''}{'+' if S[k][i] == 'correct' else ''}" for k in order))

    n = len(full['new'])
    for name, ref in (('B2 + B2-opt', ('b2', 'opt')), ('official FP8 twice', ('a3', 'b0')), ('all five without a confirmed loss', ('a3', 'b0', 'b1', 'b2', 'opt'))):
        t = n + sum(len(full[k]) for k in ref)
        q = binom_tail(n, t, 1 / (len(ref) + 1))
        out[f'filled vs {name}'] = {'new': n, 'ref_total': t - n, 'ref_runs': len(ref), 'p_one_sided': q}
        print(f'filled: new {n}/100 against {name} {t - n}/{100 * len(ref)}: chance of this many or more if equal {q:.4f}')

    X = {k: A.items(D[k], ids) for k in ('new', 'opt', 'b2')}
    fresh = [i for i in ids if i not in A.TRAINED]
    A.T975.update({k: 1.99 for k in range(60, 99) if k not in A.T975})
    A.T975.update({k: 2.0 for k in range(40, 60) if k not in A.T975})
    A.T975.update({k: 2.05 for k in range(20, 40) if k not in A.T975})
    print('\nspeed new / B2-opt (geometric mean over items, 95% t interval)')
    clean = [i for i in fresh if i not in full['new'] and i not in full['opt']]
    calm = [i for i in clean if max(R['new'][i][1], R['opt'][i][1]) < 0.10]
    for name, s in (('79 untrained items', fresh), ('without items where either run filled the window', clean), ('of those, both replies with < 10% repeats', calm)):
        g = {m: A.geo(X['new'], X['opt'], s, m, m == 'ms_step') for m in ('tok_s', 'ms_step', 'tok_step')}
        out[f'speed {name}'] = g
        print(f'  {name} ({len(s)}): ' + '  '.join(f"{m} {v['ratio']:.3f} ({v['lo']:.3f}-{v['hi']:.3f})" for m, v in g.items()))
        q = {k: sum(X[k][i]['tokens'] for i in s) / sum(X[k][i]['gen_s'] for i in s) for k in ('new', 'opt', 'b2')}
        print('    tokens / seconds: ' + '  '.join(f'{k} {v:.1f}' for k, v in q.items()))
        out[f'pooled {name}'] = q

    print('\ntokens per step against repetition: log(tokens per step) = a + b * share of repeats, over the 79 items of each run')
    fit = {}
    for k in ('new', 'opt', 'b2'):
        x, y = [R[k][i][1] for i in fresh], [math.log(X[k][i]['tok_step']) for i in fresh]
        mx, my = stt.mean(x), stt.mean(y)
        b = sum((u - mx) * (v - my) for u, v in zip(x, y)) / sum((u - mx) ** 2 for u in x)
        fit[k] = (my - b * mx, b)
        r = b * stt.pstdev(x) / stt.pstdev(y)
        print(f'  {k:4s} a {my - b * mx:.3f}  b {b:.3f}  r {r:.2f}  mean share {mx:.3f}  mean tokens per step (geo) {math.exp(my):.3f}')
    # pooled slope with one level per run: the level difference = tokens per step at equal repetition
    pts = [(R[k][i][1], math.log(X[k][i]['tok_step']), k == 'new') for k in ('new', 'opt') for i in fresh]
    c = A.wls([(1.0, u, float(z)) for u, _, z in pts], [v for _, v, _ in pts], [1.0] * len(pts))
    out['tok_step at equal repetition, new/opt'] = math.exp(c[2])
    print(f'  one slope for both runs: at equal repetition the new version makes {math.exp(c[2]):.3f} times the tokens per step of B2-opt')
    (HERE / 'private/p3/combined/posthoc_text.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
