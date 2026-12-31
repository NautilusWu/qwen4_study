"""Analysis for dist_test/PLAN.md. Runs offline in a container with tiktoken and numpy:

  docker run --rm --network=none -u $(id -u):$(id -g) -e HOME=/tmp -e TIKTOKEN_CACHE_DIR=/tmp/tk \
      -v <dist_test>:/d -v <hub>:/hub:ro --entrypoint python3 ngc-vllm:26.09-pinned -I /d/analyze_dist.py /d /hub/<snapshot>

Categories: each continuation text re-tokenized with the official BPE (tiktoken.model + tokenization_qwen4.py's
pattern, encode_ordinary); positions 1..16, a missing position = END (-1). Per (prompt, position) cell a 2xK chi-square
homogeneity statistic, categories with a combined count < 10 pooled into OTHER, cells with one category skipped;
G = sum over cells; permutation test with 2,000 label shuffles within prompt (whole continuations, seed 2026).
C1 S1 vs S0a, C2 S2 vs S0a, C3 S1c1 vs S1 (P1, P3; S1's first 800 seeds per prompt): Holm at 0.05.
Controls: positive S0t vs S0a (P1-P4), negative S0b vs S0a. Secondary (reported only): the same on server token ids.
Writes results/summary.md and results/stats.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import tiktoken
from tiktoken.load import load_tiktoken_bpe

PAT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
       r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
       r"|\p{N}"
       r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
       r"|\s*[\r\n]+"
       r"|\s+(?!\S)"
       r"|\s+")
T = 16
N_PERM = 2000
MIN_COUNT = 10
ALL = ['P1', 'P2', 'P3', 'P4', 'P5']
COMPARISONS = [  # name, A, B, prompts, limit on B's index i (None = all), locked?
    ('C1 S1 vs S0a (new MTP vs off)', 'S1', 'S0a', ALL, None, True),
    ('C2 S2 vs S0a (old MTP vs off)', 'S2', 'S0a', ALL, None, True),
    ('C3 S1c1 vs S1 (1 vs 32 streams, new MTP)', 'S1c1', 'S1', ['P1', 'P3'], 800, True),
    ('positive control S0t vs S0a (temperature 0.9 vs 1.0)', 'S0t', 'S0a', ['P1', 'P2', 'P3', 'P4'], None, False),
    ('negative control S0b vs S0a (same setting, second batch)', 'S0b', 'S0a', ALL, None, False),
]


def load(d, batch):
    p = d / 'results' / batch / 'samples.jsonl'
    return [json.loads(l) for l in open(p)] if p.exists() else None


def seqs(recs, pid, enc, use_ids, limit=None):
    out = []
    for r in recs:
        if r['pid'] != pid or r.get('error'):
            continue
        if limit is not None and (r['seed'] % 10_000) >= limit:
            continue
        ids = (r.get('token_ids') or []) if use_ids else enc.encode_ordinary(r.get('text') or '')
        row = list(ids[:T]) + [-1] * max(0, T - len(ids))
        out.append(row)
    return np.array(out, dtype=np.int64).reshape(-1, T)


def cell_codes(a, b):
    """Pooled category codes for one cell (columns of A and B); None if fewer than 2 categories remain."""
    both = np.concatenate([a, b])
    vals, inv, cnt = np.unique(both, return_inverse=True, return_counts=True)
    keep = cnt >= MIN_COUNT
    code_of = np.where(keep, np.cumsum(keep) - 1, keep.sum())   # pooled OTHER gets the last code
    k = int(keep.sum()) + int((~keep).any())
    if k < 2:
        return None, 0
    return code_of[inv], k


def chi2(codes, labels, k):
    ca = np.bincount(codes[labels == 0], minlength=k).astype(float)
    cb = np.bincount(codes[labels == 1], minlength=k).astype(float)
    tot = ca + cb
    na, nb = ca.sum(), cb.sum()
    ea, eb = tot * na / (na + nb), tot * nb / (na + nb)
    m = tot > 0
    return float((((ca - ea) ** 2) / ea)[m].sum() + (((cb - eb) ** 2) / eb)[m].sum())


def tv(codes, labels, k):
    ca = np.bincount(codes[labels == 0], minlength=k) / max(1, (labels == 0).sum())
    cb = np.bincount(codes[labels == 1], minlength=k) / max(1, (labels == 1).sum())
    return 0.5 * float(np.abs(ca - cb).sum())


def compare(d, enc, a_name, b_name, prompts, limit, use_ids, rng):
    A, B = load(d, a_name), load(d, b_name)
    if A is None or B is None:
        return None
    cells, per_prompt = [], []
    for pid in prompts:
        sa, sb = seqs(A, pid, enc, use_ids), seqs(B, pid, enc, use_ids, limit)
        if len(sa) == 0 or len(sb) == 0:
            continue
        labels = np.concatenate([np.zeros(len(sa), int), np.ones(len(sb), int)])
        pc = []
        for t in range(T):
            codes, k = cell_codes(sa[:, t], sb[:, t])
            if codes is not None:
                pc.append((t, codes, k))
        per_prompt.append((pid, labels, pc, len(sa), len(sb)))
    g_obs = sum(chi2(c, lab, k) for _, lab, pc, _, _ in per_prompt for _, c, k in pc)
    tv_obs = [tv(c, lab, k) for _, lab, pc, _, _ in per_prompt for _, c, k in pc]
    g_null, tv_null = [], []
    for it in range(N_PERM):
        g, tvs = 0.0, []
        for _, lab, pc, _, _ in per_prompt:
            pl = rng.permutation(lab)
            for _, c, k in pc:
                g += chi2(c, pl, k)
                if it < 200:
                    tvs.append(tv(c, pl, k))
        g_null.append(g)
        if tvs:
            tv_null.append(float(np.mean(tvs)))
    g_null = np.array(g_null)
    p = (1 + int((g_null >= g_obs).sum())) / (1 + N_PERM)
    return {'prompts': [x[0] for x in per_prompt], 'n': {x[0]: [x[3], x[4]] for x in per_prompt},
            'cells': sum(len(x[2]) for x in per_prompt), 'G': round(g_obs, 2),
            'G_null_mean': round(float(g_null.mean()), 2), 'G_null_q95': round(float(np.quantile(g_null, 0.95)), 2),
            'p': round(p, 4), 'mean_TV': round(float(np.mean(tv_obs)), 4) if tv_obs else None,
            'mean_TV_null': round(float(np.mean(tv_null)), 4) if tv_null else None,
            'max_TV': round(float(np.max(tv_obs)), 4) if tv_obs else None}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    d, snap = Path(sys.argv[1]), Path(sys.argv[2])
    enc = tiktoken.Encoding(name='qwen4', pat_str=PAT, mergeable_ranks=load_tiktoken_bpe(str(snap / 'tiktoken.model')),
                            special_tokens={})
    run = json.loads((d / 'results' / 'run.json').read_text())
    stats = {'primary': {}, 'secondary_token_ids': {}}
    for use_ids, key in ((False, 'primary'), (True, 'secondary_token_ids')):
        if use_ids and not all(b.get('with_token_ids') for b in run['batches']):
            stats[key] = 'server token ids not available for every batch'
            continue
        rng = np.random.default_rng(2026)
        for name, a, b, prompts, limit, _ in COMPARISONS:
            stats[key][name] = compare(d, enc, a, b, prompts, limit, use_ids, rng)
    locked = [c[0] for c in COMPARISONS if c[5] and stats['primary'].get(c[0])]
    for name, h in zip(locked, holm([stats['primary'][n]['p'] for n in locked])):
        stats['primary'][name]['holm_p'] = round(h, 4)
    (d / 'results' / 'stats.json').write_text(json.dumps(stats, indent=1))
    L = ['# Distribution test (dist_test/PLAN.md)\n', '## Batches\n',
         '| batch | server | requests | errors | tok/s | conc. | temp. | spec lines | accepted / drafted |',
         '|---|---|---|---|---|---|---|---|---|']
    for b in run['batches']:
        acc = f"{b['accepted']} / {b['drafted']}" + (f" ({b['accepted'] / b['drafted']:.3f})" if b['drafted'] else '')
        L.append(f"| {b['batch']} | {b['server']} | {b['requests']} | {b['errors']} | {b['tok_s']} | {b['concurrency']} | "
                 f"{b['temperature']} | {b['spec_lines']} | {acc} |")
    for key in ('primary', 'secondary_token_ids'):
        L.append(f'\n## {key} (re-tokenized text)\n' if key == 'primary' else f'\n## {key} (reported only)\n')
        if isinstance(stats[key], str):
            L.append(stats[key])
            continue
        L += ['| comparison | prompts | cells | G | G null mean | G null 95% | p | Holm p | mean TV | mean TV null | max TV |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for name, s in stats[key].items():
            if not s:
                L.append(f'| {name} | missing data | | | | | | | | | |')
                continue
            L.append(f"| {name} | {','.join(s['prompts'])} | {s['cells']} | {s['G']} | {s['G_null_mean']} | "
                     f"{s['G_null_q95']} | {s['p']} | {s.get('holm_p', '-')} | {s['mean_TV']} | {s['mean_TV_null']} | "
                     f"{s['max_TV']} |")
    (d / 'results' / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
