"""P2-E1 summary (see PLAN.md). Prints Markdown: ids, counts and times only, never task or answer text.

  python3 analyze_p2e1.py <P2-E1 results dir>   (needs score_<Q|F>_<split>.json from `bench.py score --details`)

Rows: Q = Qwen3.8-27B (this run), F = Qwen3.8-Flash-Next low effort (this run), V and S = Qwen4-35B-A3B on vLLM and
SGLang (Part 1 E3, read from its results), G = Qwen3.8-27B greedy (the 12-05 difficulty run; report only).
Main tests (locked in PLAN.md), the four pairs Q-V, Q-S, F-V, F-S, paired by item over the 100 items:
- accuracy: exact two-sided McNemar test; Holm over the four p values; "the two differ" if the Holm-adjusted p < 0.05.
  Difference (Qwen3.8 - Qwen4) with a 95% interval from 10,000 paired bootstrap resamples of items (seed 2026,
  a fresh generator per pair, items in sorted id order: the procedure of E3);
- time per correct answer (sum of per-item times / correct), ratio Qwen3.8 / Qwen4 with a 95% interval from the same
  resamples, with E3's rule ("faster": slower / faster >= 1.05 and the interval's bound beyond 1.00). Reported with
  the caveat that the rows ran in different sessions on different engines.
Report only: everything else.
"""
import csv
import json
import os
import math
import random
import statistics
import sys
import zlib
from collections import Counter
from pathlib import Path

E3 = Path(os.environ.get('E3_DIR', 'E3_DIR_not_set'))   # results folder of Part 1's E3 run
REF = Path(os.environ.get('REF_DIR', 'REF_DIR_not_set'))   # results of the Qwen3.8-27B greedy VRB-100 run
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
import analyze_e3 as a3  # noqa: E402  (locked E3 analysis: mcnemar_p, pct, wilson, loop_fired, gmean)

SPLITS, CATS, DIFF = a3.SPLITS, a3.CATS, a3.DIFF
B, SEED = 10000, 2026
NAMES = {'Q': 'Qwen3.8-27B (TF 0.6.0, DFlash2, default thinking)', 'F': 'Qwen3.8-Flash-Next (TF 0.6.0, MTP, low effort)',
         'V': 'Qwen4-35B-A3B, vLLM + MTP 1 (Part 1 E3)', 'S': 'Qwen4-35B-A3B, SGLang + DFlash2 (Part 1 E3)',
         'G': 'Qwen3.8-27B greedy (12-05 difficulty run)'}
PAIRS = [('Q', 'V'), ('Q', 'S'), ('F', 'V'), ('F', 'S')]


def scores(root, k):
    st, meta = {}, {}
    for s in SPLITS:
        p = root / (f'score_{k}_{s}.json' if k else f'score_{s}.json')
        if p.exists():
            for it in json.loads(p.read_text())['items']:
                st[it['id']] = it['status']
                meta[it['id']] = {'split': s, 'category': it['category'], 'difficulty': it['difficulty']}
    return st, meta


def requests(root, run_file, k):
    out, blocks = {}, []
    if run_file is None:                                   # difficulty run: one folder
        for l in (root / 'requests.jsonl').read_text().splitlines():
            r = json.loads(l)
            if r.get('section') == 'vrb':
                out[r['id']] = r
        return out, blocks
    run = json.loads((root / run_file).read_text())
    for b in run['blocks']:
        if b['engine'] != k:
            continue
        d = root / b['dir']
        info = json.loads((d / 'block.json').read_text()) if (d / 'block.json').exists() else {}
        if (d / 'requests.jsonl').exists():
            for l in (d / 'requests.jsonl').read_text().splitlines():
                r = json.loads(l)
                if r['section'] == 'vrb':
                    out[r['id']] = r
        blocks.append({**b, 'info': info, 'path': d})
    return out, blocks


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def main(root):
    root = Path(root)
    st, req, blk, meta = {}, {}, {}, {}
    for k in 'QF':
        st[k], m = scores(root, k)
        meta.update(m)
        req[k], blk[k] = requests(root, 'e1_run.json', k)
    for k in 'VS':
        st[k], m = scores(E3, k)
        meta.update(m)
        req[k], blk[k] = requests(E3, 'e3_run.json', k)
    st['G'], _ = scores(REF, None)
    req['G'], blk['G'] = requests(REF, None, 'G')
    ids = sorted(meta)
    L = []
    p = L.append
    p('# P2-E1 results: Qwen3.8-27B and Flash Next on VRB-100, against Qwen4 (Part 1 E3)\n')
    run = json.loads((root / 'e1_run.json').read_text())
    p(f'- this run: configs {run["configs"]}; max tokens {run["max_tokens"]}; limit {run["limit_s"]} s; clients '
      f'{run["clients"]}; stopped: {run.get("stopped")}')
    p(f'- items scored: ' + ', '.join(f'{k} {len(st[k])}' for k in 'QFVSG') + '\n')
    complete = len(ids) == 100 and all(len(st[k]) == 100 for k in 'QFVS')
    if not complete:
        p('**Incomplete: the main tests need all 100 items scored for Q, F, V and S.**\n')
    ok = {k: {i: st[k].get(i) == 'correct' for i in ids} for k in 'QFVSG'}
    tm = {k: {i: (req[k][i]['t_end'] or 0) if i in req[k] else 0 for i in ids} for k in 'QFVSG'}
    C = {k: sum(ok[k].values()) for k in 'QFVSG'}
    T = {k: sum(tm[k].values()) for k in 'QFVSG'}

    p('## Main tests (locked)\n')
    p('| row | correct | Wilson 95% | wrong | invalid | missing | total item time h | min per correct answer |')
    p('|---|---|---|---|---|---|---|---|')
    for k in 'QFVS':
        cnt = Counter(st[k].get(i, 'missing') for i in ids)
        lo, hi = a3.wilson(C[k], len(ids))
        tpc = f'{T[k] / C[k] / 60:.2f}' if C[k] else '-'
        p(f'| {NAMES[k]} | {C[k]}/{len(ids)} | {lo:.0%}-{hi:.0%} | {cnt["wrong"]} | {cnt["invalid"]} | '
          f'{cnt["missing"]} | {T[k] / 3600:.2f} | {tpc} |')
    res = []
    n = len(ids)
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
        r_pt = (T[x] / C[x]) / (T[y] / C[y]) if C[x] and C[y] else None
        res.append({'pair': (x, y), 'only_x': b, 'only_y': c, 'p': a3.mcnemar_p(b, c), 'diff': (C[x] - C[y]) / n,
                    'd_lo': a3.pct(diffs, 0.025), 'd_hi': a3.pct(diffs, 0.975), 'r': r_pt,
                    'r_lo': a3.pct(ratios, 0.025) if ratios else None, 'r_hi': a3.pct(ratios, 0.975) if ratios else None,
                    'skipped': B - len(ratios)})
    for r, adj in zip(res, holm([r['p'] for r in res])):
        r['p_holm'] = adj
    p('\n| pair (Qwen3.8 vs Qwen4) | only Qwen3.8 right | only Qwen4 right | McNemar p | Holm p | accuracy difference '
      '(points, 95%) | time per correct, Qwen3.8 / Qwen4 (95%) | accuracy differs (Holm p < 0.05) | faster per correct '
      'answer (E3 rule; different sessions) |')
    p('|---|---|---|---|---|---|---|---|---|')
    for r in res:
        x, y = r['pair']
        if r['r']:
            fx = r['r'] <= 1 / 1.05 and r['r_hi'] < 1.00
            fy = r['r'] >= 1.05 and r['r_lo'] > 1.00
            fast = x if fx else y if fy else 'neither'
            rt = f'{r["r"]:.3f} ({r["r_lo"]:.3f}-{r["r_hi"]:.3f})'
        else:
            fast, rt = '-', '-'
        p(f'| {x} vs {y} | {r["only_x"]} | {r["only_y"]} | {r["p"]:.4f} | {r["p_holm"]:.4f} | {r["diff"] * 100:+.1f} '
          f'({r["d_lo"] * 100:+.1f} to {r["d_hi"] * 100:+.1f}) | {rt} | {"yes" if r["p_holm"] < 0.05 else "no"} | '
          f'{fast} |')
    p('\nQ = ' + NAMES['Q'] + '; F = ' + NAMES['F'] + '; V = ' + NAMES['V'] + '; S = ' + NAMES['S'] + '.\n')

    # --- report only ---
    p('## Report only\n')
    p('### Other pairs (no correction)\n')
    p('| pair | only first right | only second right | McNemar p | accuracy difference (points) |')
    p('|---|---|---|---|---|')
    for x, y in (('F', 'Q'), ('Q', 'G'), ('V', 'S')):
        b = sum(ok[x][i] and not ok[y][i] for i in ids)
        c = sum(ok[y][i] and not ok[x][i] for i in ids)
        p(f'| {x} vs {y} | {b} | {c} | {a3.mcnemar_p(b, c):.4f} | {(C[x] - C[y]) / n * 100:+.1f} |')
    anyq = sum(ok['Q'][i] or ok['F'][i] for i in ids)
    any4 = sum(ok['V'][i] or ok['S'][i] for i in ids)
    allr = sum(any(ok[k][i] for k in 'QFVS') for i in ids)
    p(f'\n- solved by at least one Qwen3.8 row (Q or F): {anyq}/100; by at least one Qwen4 row (V or S): {any4}/100; '
      f'by any of the four: {allr}/100; by none: {100 - allr}/100')
    p(f'- only Qwen3.8 solved (Q or F, neither V nor S): '
      f'{sorted(i for i in ids if (ok["Q"][i] or ok["F"][i]) and not (ok["V"][i] or ok["S"][i]))}')
    p(f'- only Qwen4 solved (V or S, neither Q nor F): '
      f'{sorted(i for i in ids if (ok["V"][i] or ok["S"][i]) and not (ok["Q"][i] or ok["F"][i]))}\n')

    p('### Correct by split, category, design difficulty\n')
    p('| group | Q | F | V | S | G (27B greedy) |')
    p('|---|---|---|---|---|---|')

    def row(name, sel):
        g = [i for i in ids if sel(i)]
        p(f'| {name} | ' + ' | '.join(f'{sum(ok[k][i] for i in g)}/{len(g)}' for k in 'QFVSG') + ' |')
    for s in SPLITS:
        row(s, lambda i, s=s: meta[i]['split'] == s)
    for c in CATS:
        row(c, lambda i, c=c: meta[i]['category'] == c)
    for d in DIFF:
        row(d, lambda i, d=d: meta[i]['difficulty'] == d)
    row('all', lambda i: True)

    p('\n### Answers, caps, time limits, loops (this run)\n')
    p('| row | finish reasons | cap hits | timeouts | server errors | invalid without cap/timeout | loop detector fired '
      'on cap hits | zlib ratio of capped tails (min / median / max) |')
    p('|---|---|---|---|---|---|---|---|')
    for k in 'QF':
        rs = req[k]
        fin = Counter(r['finish'] for r in rs.values())
        caps = sorted(i for i, r in rs.items() if r['finish'] == 'length')
        tos = sorted(i for i, r in rs.items() if r['cancelled'])
        errs = sorted(i for i, r in rs.items() if r['error'] and not r['cancelled'])
        inv = sorted(i for i in ids if st[k].get(i) == 'invalid' and i not in caps and i not in tos)
        loops = sorted(i for i in caps if a3.loop_fired(rs[i].get('reasoning') or ''))
        z = []
        for i in caps:
            t = ((rs[i].get('reasoning') or '') + (rs[i].get('answer') or ''))[-8000:].encode()
            if t:
                z.append(len(zlib.compress(t, 9)) / len(t))
        zs = f'{min(z):.2f} / {statistics.median(z):.2f} / {max(z):.2f}' if z else '-'
        p(f'| {k} | {dict(fin)} | {len(caps)} | {len(tos)} {tos} | {len(errs)} {errs} | {len(inv)} {inv} | '
          f'{len(loops)} {loops} | {zs} |')
    p('\nCap hits of the other rows: ' + ', '.join(
        f'{k} {sum(1 for r in req[k].values() if r.get("finish") == "length")}' for k in 'VSG') + '\n')

    p('### Tokens, time, energy, speed\n')
    p('| row | output tokens total | median (correct / not correct) | tokens per correct | median item time s | '
      'max item time s | block makespan h (sum) | makespan min per correct | energy kJ per correct | per-stream gen '
      'tok/s (geomean, >= 3 chunks) |')
    p('|---|---|---|---|---|---|---|---|---|---|')
    for k in 'QFVS':
        rs = req[k]
        tok = {i: rs[i]['completion_tokens'] or 0 for i in rs}
        tc = [tok[i] for i in rs if ok[k].get(i)]
        tn = [tok[i] for i in rs if not ok[k].get(i)]
        bl = [x for x in blk[k] if x['started'] and x['info'].get('run')]
        mk = sum(x['info']['run']['makespan_s'] for x in bl)
        en = sum(x['info']['run']['energy_j'] or 0 for x in bl)
        g = a3.gmean([r['gen_tok_s'] for r in rs.values() if r['gen_tok_s'] and (r['n_chunks'] or 0) >= 3])
        secs = [r['t_end'] or 0 for r in rs.values()]
        p(f'| {k} | {sum(tok.values()):,} | {statistics.median(tc) if tc else 0:,.0f} / '
          f'{statistics.median(tn) if tn else 0:,.0f} | {sum(tok.values()) / C[k] if C[k] else 0:,.0f} | '
          f'{statistics.median(secs):,.0f} | {max(secs):,.0f} | {mk / 3600:.2f} | '
          f'{mk / 60 / C[k] if C[k] else 0:.2f} | {en / 1000 / C[k] if C[k] else 0:.1f} | {g:.1f} |')

    p('\n### Blocks (this run)\n')
    p('| block | config | started | startup s | MemAvailable after load GiB | probe (Flash Next) | items | makespan h | '
      'mean power W | min MemAvailable GiB | cap hits | timeouts | server errors | guard | display |')
    p('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for k in 'QF':
        for x in blk[k]:
            info = x['info']
            runi = info.get('run') or {}
            mon = x['path'] / 'monitor.csv'
            disp = sorted({(m['monitors'], m['dpms']) for m in csv.DictReader(open(mon)) if m['kind'] == 'display'}) \
                if mon.exists() else []
            pr = info.get('probe')
            prs = f'wave {pr["wave_prompt_tokens"]}, ok {pr["ok"]}' if pr else '-'
            p(f'| {x["dir"]} | {x["config"]} | {x["started"]} | {(info.get("server") or {}).get("startup_s", "-")} | '
              f'{info.get("mem_after_load_gib", "-")} | {prs} | {info.get("n_items_done")} | '
              f'{runi.get("makespan_s", 0) / 3600:.2f} | {runi.get("mean_power_w") or 0:.1f} | '
              f'{runi.get("min_mem_gib") or 0:.1f} | {info.get("n_cap_hits")} | {info.get("n_timeouts")} | '
              f'{info.get("n_server_errors")} | {info.get("guard_fired")} | {disp} |')
    print('\n'.join(L) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
