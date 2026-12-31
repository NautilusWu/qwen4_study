"""Part 4 Phase 3 summary (PLAN.md, "分析"). Ids, counts and numbers only, never task or reply text.

  python3 analyze_p4.py <private/p3>  > <private/p3>/combined/summary.md      (score_p4.sh runs it)

Needs <p3>/<bx>_<Q1..Q4>/ from run_p4.py and <p3>/combined/<bx>/score_<split>.json from score_p4.sh.

Locked (PLAN.md):
- per config correct xx/100 with Wilson 95%;
- B1, B2, B3 vs B0: exact two-sided McNemar, Holm over the three;
- one set of paired bootstrap resamples (20,000, seed 2026, ids sorted) for the 95% intervals of the accuracy
  difference (points) and of E = M(B0) / M(Bx), where M = sum of formal item times in minutes / correct (wrong items'
  time counts; formal time includes a retry's failed attempt, restart and warm-up), recomputed in every resample;
- the user's screening table, by point estimate and interval.
Report-only: times, tok/s, tokens, speed by position, failure codes and loop tags, GPU energy, retries, groups,
Phase 2 v probes, B0 vs Part 3 A3. Official-tokenizer recounts and speculative-decoding metrics are separate steps.

v2b (PLAN.md, 2026-12-19, the user chose option A): a block whose segment stopped and was continued in <bx>_<q>r
(run_p4.py --resume-from) is read from both directories. Primary: the item the segment stopped on counts with its
rerun in the resume. Sensitivity line (reported next to the locked table): the stopped segment's failed attempts and
restart on that item are added to its time, as the retry rule counts a retry, with the same resamples.
"""
import json
import math
import random
import statistics
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/vrb'))
import analyze_vrb as av  # noqa: E402  (Part 3, locked: scores, failure_code, holm, f, med)
a3 = av.a3  # Part 1 analyze_e3, locked: wilson, mcnemar_p, loop_fired, SPLITS
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality'))
import run_e3  # noqa: E402  (Part 1, locked: load_rows)

HERE = Path(__file__).resolve().parent
CONFIGS = [('b0', 'B0 vLLM nightly, official FP8 + MTP 3'), ('b1', 'B1 NInfer (DFlash2)'),
           ('b2', 'B2 Alssndr0 vLLM (NVFP4 + DFlash2)'), ('b3', 'B3 Hibana fast (3-bit experts)')]
COMPARE = ['b1', 'b2', 'b3']
BLOCKS = ['Q1', 'Q2', 'Q3', 'Q4']
B, SEED = 20000, 2026
A3_Q4 = Path(__import__('os').environ.get('A3_DIR', 'A3_DIR_not_set'))
POS_STARTS = [4096, 16384, 65536, 131072, 204800]
LEN_BINS = [(0, 16384), (16384, 65536), (65536, 131072), (131072, 10 ** 9)]
LABELS = {'priority': '优先进入下一阶段 (priority)', 'candidate': '候补 (candidate)',
          'keep': '保留，进一步验证质量 (keep, check quality)', 'no': '暂不优先 (not prioritised)'}


def screen(d_points, e, e_lo):
    """The user's table: accuracy change in points, efficiency E and its 95% lower bound."""
    if e < 1.10 or d_points < -5:
        return LABELS['no']
    if d_points < -2:
        return LABELS['keep']
    return LABELS['priority'] if e_lo > 1 else LABELS['candidate']


def load(p3, bx):
    """One config. v2b: the resume's records come after the stopped segment's, so 'final' is the rerun (primary);
    'extra' = seconds of the stopped segment's failed attempts plus restart per resumed item (sensitivity)."""
    segs, formal, recs, extra, resumes = [], {}, {}, {}, []
    for q in BLOCKS:
        d = p3 / f'{bx}_{q}'
        if not (d / 'segment.json').exists():
            continue
        rd = d.with_name(d.name + 'r')
        part = []
        for dd in [d] + ([rd] if (rd / 'segment.json').exists() else []):
            seg = json.loads((dd / 'segment.json').read_text())
            segs.append(seg)
            part.append(seg)
            formal.update(seg.get('formal_s', {}))
            if (dd / 'requests.jsonl').exists():
                for line in (dd / 'requests.jsonl').read_text().splitlines():
                    r = json.loads(line)
                    if r['section'] == 'vrb':
                        r['_dir'] = dd.name
                        recs.setdefault(r['id'], []).append(r)
        if len(part) == 2:
            a, b = part
            first = b['items'][0]
            assert b.get('resume_of') == d.name and not set(b['items']) & set(a.get('formal_s', {}))
            failed = [r for r in recs.get(first, []) if r['_dir'] == d.name]
            restart_s = sum(x['restart_s'] for x in a['restarts'] if x['id'] == first)
            extra[first] = sum(r['t_end'] for r in failed) + restart_s
            resumes.append({'block': q, 'item': first, 'stopped': a['stopped'], 'before': a['items_done'],
                            'failed': [(r['t_end'], r.get('completion_tokens'), r.get('finish'), bool(r.get('error')))
                                       for r in failed], 'restart_s': restart_s, 'added_s': extra[first],
                            'rerun_first_ok': any(r['_dir'] == rd.name and r.get('attempt') == 1 and not r.get('error')
                                                  and r.get('finish') is not None and r.get('http_status') in (None, 200)
                                                  for r in recs.get(first, [])),
                            'resume_done': b['items_done'], 'resume_items': len(b['items']),
                            'resume_stopped': b['stopped'], 'resume_boot_s': (b.get('boot') or {}).get('boot_and_warm_s')})
    st, meta = av.scores(p3 / 'combined' / bx)
    return {'segs': segs, 'formal': formal, 'attempts': recs, 'final': {i: rs[-1] for i, rs in recs.items()},
            'status': st, 'meta': meta, 'extra': extra, 'resumes': resumes}


def pctl(xs):
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def interp(tl, n):
    for (t0, n0), (t1, n1) in zip(tl, tl[1:]):
        if n0 <= n <= n1 and n1 > n0:
            return t0 + (t1 - t0) * (n - n0) / (n1 - n0)
    return None


def token_timeline(r):
    """[seconds, tokens]: the engine's per-chunk usage if it sent it, else the character timeline scaled to the
    reply's completion tokens (approximate; marked)."""
    tl = r.get('timeline') or []
    if len(tl) >= 3:
        return tl, False
    ct, n = r.get('char_timeline') or [], r.get('completion_tokens')
    if len(ct) < 3 or not n or not (ct[-1][1] + ct[-1][2]):
        return [], False
    k = n / (ct[-1][1] + ct[-1][2])
    return [[t, (a + b) * k] for t, a, b in ct], True


def main(p3):
    p3 = Path(p3)
    rows = run_e3.load_rows()
    ids = sorted(r['id'] for r in rows)
    assert len(ids) == 100
    D = {bx: load(p3, bx) for bx, _ in CONFIGS}
    names = dict(CONFIGS)
    L = ['# Part 4, Phase 3: VRB-100 at concurrency 1, xhigh, no output cap\n']
    p = L.append
    full = [bx for bx in D if len(D[bx]['formal']) == 100 and len(D[bx]['status']) == 100]
    for bx in D:
        if bx not in full:
            p(f'- **{names[bx]}: incomplete** ({len(D[bx]["formal"])}/100 timed, {len(D[bx]["status"])}/100 scored): '
              f'left out of the locked tests')
    corr = {bx: {i: D[bx]['status'].get(i) == 'correct' for i in ids} for bx in full}
    mins = {bx: {i: D[bx]['formal'][i] / 60 for i in ids} for bx in full}

    p('\n## Accuracy and minutes per correct answer (locked)\n')
    p('| config | correct | Wilson 95% | public /40 | dev /20 | holdout /40 | formal time h | min per correct (M) |')
    p('|---|---|---|---|---|---|---|---|')
    M = {}
    for bx in full:
        k = sum(corr[bx].values())
        lo, hi = a3.wilson(k, 100)
        bys = {s: sum(1 for i in ids if corr[bx][i] and D[bx]['meta'].get(i, {}).get('split') == s) for s in a3.SPLITS}
        tot = sum(mins[bx].values())
        M[bx] = tot / k if k else math.inf
        p(f'| {names[bx]} | **{k}/100** | {100 * lo:.0f}–{100 * hi:.0f}% | {bys["public"]} | {bys["dev"]} | '
          f'{bys["holdout"]} | {tot / 60:.2f} | {M[bx]:.2f} |')

    cmp_ = [bx for bx in COMPARE if bx in full and 'b0' in full]
    if cmp_:
        rng = random.Random(SEED)
        n = len(ids)
        samples = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]
        c0, m0 = [corr['b0'][i] for i in ids], [mins['b0'][i] for i in ids]
        res, ps = [], []
        for bx in cmp_:
            ca, ma = [corr[bx][i] for i in ids], [mins[bx][i] for i in ids]
            x = sum(1 for j in range(n) if ca[j] and not c0[j])
            y = sum(1 for j in range(n) if c0[j] and not ca[j])
            ds, es = [], []
            for s in samples:
                ka, k0 = sum(ca[j] for j in s), sum(c0[j] for j in s)
                ta, t0 = sum(ma[j] for j in s), sum(m0[j] for j in s)
                ds.append(100 * (ka - k0) / n)
                es.append(t0 * ka / (k0 * ta) if k0 and ta else (math.inf if ka else 0.0))
            d = 100 * (sum(ca) - sum(c0)) / n
            e = M['b0'] / M[bx] if M[bx] not in (0, math.inf) else 0.0
            pv = a3.mcnemar_p(x, y)
            ps.append(pv)
            res.append((bx, x, y, pv, d, pctl(ds), e, pctl(es)))
        p('\n## B1, B2, B3 vs B0 (locked: exact McNemar, Holm over the three; bootstrap 20,000, seed 2026)\n')
        p('| config | only Bx / only B0 | p | Holm p | accuracy change, points (95%) | E = M(B0)/M(Bx) (95%) | '
          'screening |')
        p('|---|---|---|---|---|---|---|')
        for (bx, x, y, pv, d, (dlo, dhi), e, (elo, ehi)), ph in zip(res, av.holm(ps)):
            p(f'| {names[bx]} | {x} / {y} | {pv:.4f} | {ph:.4f} | {d:+.0f} ({dlo:+.0f}, {dhi:+.0f}) | '
              f'{e:.2f}× ({elo:.2f}, {ehi:.2f}) | {screen(d, e, elo)} |')
        p('\nScreening is not a proof of "no quality loss"; a single run per config (PLAN.md).')

        ext = {bx for bx in full if D[bx]['extra']}
        if ext:
            mv = {bx: {i: mins[bx][i] + D[bx]['extra'].get(i, 0) / 60 for i in ids} for bx in full}
            kk = {bx: sum(corr[bx].values()) for bx in full}
            Mv = {bx: sum(mv[bx].values()) / kk[bx] if kk[bx] else math.inf for bx in full}
            m0v = [mv['b0'][i] for i in ids]
            p('\n## Sensitivity (v2b, PLAN.md 2026-12-19): failed attempts of a stopped segment counted\n')
            p('The table above counts the item a stopped segment was resumed from with its rerun only (primary). Here '
              'the stopped segment\'s failed attempts and restart on that item are added to its time (as the retry rule '
              'counts a retry); same 20,000 resamples.\n')
            if 'b0' in ext:
                p(f'- B0 itself has added time: {sum(D["b0"]["extra"].values()) / 60:.1f} min, M(B0) = {Mv["b0"]:.2f}\n')
            p('| config | item(s) with added time | added min | M | E = M(B0)/M(Bx) (95%) | screening |')
            p('|---|---|---|---|---|---|')
            for bx in cmp_:
                if bx not in ext and 'b0' not in ext:
                    continue
                ca, mav = [corr[bx][i] for i in ids], [mv[bx][i] for i in ids]
                es = []
                for s in samples:
                    ka, k0 = sum(ca[j] for j in s), sum(c0[j] for j in s)
                    ta, t0 = sum(mav[j] for j in s), sum(m0v[j] for j in s)
                    es.append(t0 * ka / (k0 * ta) if k0 and ta else (math.inf if ka else 0.0))
                e = Mv['b0'] / Mv[bx] if Mv[bx] not in (0, math.inf) else 0.0
                elo, ehi = pctl(es)
                d = 100 * (sum(ca) - sum(c0)) / n
                p(f'| {names[bx]} | {", ".join(sorted(D[bx]["extra"])) or "–"} | '
                  f'{sum(D[bx]["extra"].values()) / 60:.1f} | {Mv[bx]:.2f} | {e:.2f}× ({elo:.2f}, {ehi:.2f}) | '
                  f'{screen(d, e, elo)} |')

    ok = [bx for bx in D if D[bx]['final']]
    p('\n## Time (reported)\n')
    p('| config | segments | wall time h | startup s (median) | boot + warm-up s (median) | restarts | '
      'first-attempt success | items with a second attempt |')
    p('|---|---|---|---|---|---|---|---|')
    for bx in ok:
        sg = D[bx]['segs']
        wall = sum(s['end_wall'] - s['start_wall'] for s in sg) / 3600
        boots = [s['boot'] for s in sg if s.get('boot')] + [r for s in sg for r in s.get('restarts', [])]
        st_s = av.med([b['startup_s'] for b in boots if b.get('startup_s') is not None])
        bw_s = av.med([b['boot_and_warm_s'] for b in boots if b.get('boot_and_warm_s') is not None])
        # v2b: a resumed item's first attempt is the failed one in the stopped segment, not the rerun
        fa = sum(s.get('first_attempt_ok', 0) for s in sg) - sum(1 for r in D[bx]['resumes']
                                                                 if r['failed'] and r['rerun_first_ok'])
        two = sum(1 for rs in D[bx]['attempts'].values() if len(rs) > 1)
        n_res = sum(1 for s in sg if s.get('resume_of'))
        p(f'| {names[bx]} | {len(sg) - n_res}/4' + (f' + {n_res} resumed' if n_res else '') +
          f' | {wall:.2f} | {av.f(st_s)} | {av.f(bw_s)} | '
          f'{sum(len(s.get("restarts", [])) for s in sg)} | {fa}/{len(D[bx]["attempts"])} | {two} |')

    res_all = [(bx, r) for bx in ok for r in D[bx]['resumes']]
    if res_all:
        p('\n## Stopped and resumed segments (v2b, PLAN.md 2026-12-19; reported)\n')
        p('Wall time, restarts, first-attempt success, items with a second attempt and GPU energy include the failed '
          'attempts; the locked formal time does not (sensitivity line above).\n')
        p('| config | block | stopped on | finished before | failed attempts (s, output tokens, finish, error) | '
          'restart s | added s | resume: done, stopped | resume boot + warm-up s | rerun: output tokens, finish, '
          'status |')
        p('|---|---|---|---|---|---|---|---|---|---|')
        for bx, r in res_all:
            fa_ = '; '.join(f'{t:.1f}, {n_}, {fi}, {er}' for t, n_, fi, er in r['failed'])
            fr = D[bx]['final'].get(r['item'], {})
            p(f'| {names[bx]} | {r["block"]} | {r["item"]} | {r["before"]} | {fa_} | {r["restart_s"]:.1f} | '
              f'{r["added_s"]:.1f} | {r["resume_done"]}/{r["resume_items"]}, {r["resume_stopped"]} | '
              f'{av.f(r["resume_boot_s"])} | {fr.get("completion_tokens")}, {fr.get("finish")}, '
              f'{D[bx]["status"].get(r["item"])} |')

    p('\n## Speed, tokens and energy (reported; tokens as the engine reports them)\n')
    p('| config | mean tok/s | output tokens / correct | median output tokens | window hits | '
      'GPU kJ / correct |')
    p('|---|---|---|---|---|---|')
    for bx in ok:
        fin = D[bx]['final'].values()
        tok = sum(r.get('completion_tokens') or 0 for r in fin)
        gen_t = sum((r['t_last'] - r['t_first']) for r in fin if r.get('t_last') and r.get('t_first'))
        k = sum(1 for i in ids if D[bx]['status'].get(i) == 'correct')
        ej = sum(r.get('energy_j_overlapping') or 0 for rs in D[bx]['attempts'].values() for r in rs)
        wh = sum(1 for r in fin if r.get('finish') == 'length')
        med_tok = av.med([r.get('completion_tokens') or 0 for r in fin])
        p(f'| {names[bx]} | {av.f(tok / gen_t if gen_t else None)} | {av.f(tok / k if k else None, 0)} | '
          f'{av.f(med_tok, 0)} | {wh} | {av.f(ej / 1000 / k if k else None, 1)} |')

    p('\n## Speed by output position (reported: tok/s over the 4,096 tokens from each start, median over the '
      'replies that got that far; * = from the character timeline scaled to the token count)\n')
    p('| config | ' + ' | '.join(f'from {s // 1024}K' for s in POS_STARTS) + ' |')
    p('|---|' + '---|' * len(POS_STARTS))
    for bx in ok:
        cells = []
        for s in POS_STARTS:
            vals, approx = [], False
            for r in D[bx]['final'].values():
                tl, ap = token_timeline(r)
                a, b = interp(tl, s), interp(tl, s + 4096)
                if a is not None and b is not None and b > a:
                    vals.append(4096 / (b - a))
                    approx |= ap
            cells.append(f'{statistics.median(vals):.1f}{"*" if approx else ""} (n={len(vals)})' if vals else '–')
        p(f'| {names[bx]} | ' + ' | '.join(cells) + ' |')

    p('\n## How the others ended (reported; Part 3 codes)\n')
    p('| config | F01 wrong | F02 window | F03 timeout | F04 empty | F05 format | F06 error | F08 loop tag (on F02) | '
      'loop detector, all replies | window hits: zlib tail ratio median |')
    p('|---|---|---|---|---|---|---|---|---|---|')
    for bx in ok:
        codes, loops, loops_all, zr = Counter(), 0, 0, []
        for i, r in D[bx]['final'].items():
            code = av.failure_code(r, D[bx]['status'].get(i))
            text = (r.get('reasoning') or '') + (r.get('answer') or '')
            loops_all += a3.loop_fired(text[-60000:], step=2048)
            if code:
                codes[code[:3]] += 1
            if code and code.startswith('F02'):
                loops += a3.loop_fired(text[-60000:], step=2048)
                t8 = text[-8000:].encode()
                zr.append(len(zlib.compress(t8)) / max(1, len(t8)))
        p(f'| {names[bx]} | ' + ' | '.join(str(codes.get(c, 0)) for c in ('F01', 'F02', 'F03', 'F04', 'F05', 'F06')) +
          f' | {loops} | {loops_all} | {av.f(av.med(zr), 3)} |')

    p('\n## Groups (reported: correct answers)\n')
    meta = next((D[bx]['meta'] for bx in ok if D[bx]['meta']), {})
    groups = [('public', lambda i: meta.get(i, {}).get('split') == 'public'),
              ('private (dev + holdout)', lambda i: meta.get(i, {}).get('split') in ('dev', 'holdout'))]
    groups += [(c, (lambda c: lambda i: meta.get(i, {}).get('category') == c)(c))
               for c in sorted({v['category'] for v in meta.values()})]
    groups += [(dd, (lambda dd: lambda i: meta.get(i, {}).get('difficulty') == dd)(dd))
               for dd in a3.DIFF if any(v['difficulty'] == dd for v in meta.values())]
    p('| group | items | ' + ' | '.join(bx.upper() for bx in ok) + ' |')
    p('|---|---|' + '---|' * len(ok))
    for g, fn in groups:
        gi = [i for i in ids if fn(i)]
        p(f'| {g} | {len(gi)} | ' + ' | '.join(str(sum(1 for i in gi if D[bx]['status'].get(i) == 'correct'))
                                             for bx in ok) + ' |')
    p('\n| config | ' + ' | '.join(f'output {a // 1024}K–{b // 1024}K' if b < 10 ** 9 else f'output ≥ {a // 1024}K'
                                    for a, b in LEN_BINS) + ' |')
    p('|---|' + '---|' * len(LEN_BINS))
    for bx in ok:
        cells = []
        for a, b in LEN_BINS:
            gi = [i for i, r in D[bx]['final'].items() if a <= (r.get('completion_tokens') or 0) < b]
            cells.append(f'{sum(1 for i in gi if D[bx]["status"].get(i) == "correct")}/{len(gi)}')
        p(f'| {names[bx]} | ' + ' | '.join(cells) + ' |')

    p('\n## Phase 2 v probes (reported: gen tok/s of the three 2,048-token runs at each prompt length)\n')
    for bx in ok:
        cj = HERE.parent / 'p2' / 'results' / bx / 'check.json'
        if cj.exists():
            v = json.loads(cj.read_text()).get('v', {})
            p(f'- {names[bx]}: ' + '; '.join(f'{k} {v[k]["gen_tok_s"]}' for k in v))

    p('\n## Same server images as in Phase 2 (reported)\n')
    for bx in ok:
        cj = HERE.parent / 'p2' / 'results' / bx / 'check.json'
        want = json.loads(cj.read_text())['a'].get('image_id') if cj.exists() else None
        seen = {json.loads(f.read_text()).get('image_id') for q in BLOCKS for sfx in ('', 'r')
                for f in (p3 / f'{bx}_{q}{sfx}').glob('server_start_*.json') if f.read_text().lstrip().startswith('{')}
        p(f'- {names[bx]}: ' + ('same' if seen == {want} else f'DIFFERENT or missing: {sorted(map(str, seen))} vs {want}'))

    p('\n## B0 here vs Part 3 A3 (reported: same main weights; c1 + new MTP here, 22 clients + old MTP there)\n')
    st_a3, _ = av.scores(A3_Q4)
    if 'b0' in corr and st_a3:
        x = sum(1 for i in ids if corr['b0'][i] and st_a3.get(i) != 'correct')
        y = sum(1 for i in ids if st_a3.get(i) == 'correct' and not corr['b0'][i])
        p(f'- B0 {sum(corr["b0"].values())}/100, Part 3 A3 {sum(v == "correct" for v in st_a3.values())}/100; '
          f'only B0 {x}, only A3 {y}')
    else:
        p('- not available')
    print('\n'.join(L))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / 'private' / 'p3')
