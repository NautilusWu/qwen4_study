"""Part 4 deep analysis (report-only; written 2026-12-21 after Phase 3, the user's items A1-A8). No locked test depends
on it. Ids, counts and numbers only, never task or reply text.

  python3 p3/deep_p4.py private/p3 > private/p3/combined/deep.md

- Main table: mean tok/s, speed over the 4,096 tokens from 4K/16K/32K/64K/128K/200K (median over replies that got
  that far; * = character timeline scaled to tokens), mean/median output tokens, tokens per correct, tokens per target
  forward, window hits, loop detector (Part 1 E3) on all replies.
- Tokens per target forward: (1) from acceptance counts (spec_p4.py: vLLM logs for B0/B2, NInfer timings for B1);
  (2) output tokens / stream chunks. (2) equals (1) within 0.1% on B0, B1 and B2 (one chunk per verification step),
  so (2) is used as the estimate for B3, whose logs have no acceptance counts (assumes Hibana also sends one chunk
  per step).
- A8 decomposition (exact): E = M(B0)/M(Bx) = speed x length x accuracy, with speed = (tokens / formal time) ratio,
  length = mean output tokens of B0 / of Bx, accuracy = correct of Bx / of B0; 95% intervals from the locked analysis's
  resampling scheme (20,000 paired resamples, seed 2026). Speed is split further into tokens per forward x forwards
  per second (generation time / chunks).
- A1 B1 vs B2, A2 Part 3 A3 vs B0, A3 lengths, A5 acceptance by draft position, A6 window hits and loops, A7 energy.
"""
import json
import math
import random
import re
import statistics
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_p4 as ap  # noqa: E402  (locked analysis: load, token_timeline, interp, CONFIGS, av, a3, run_e3)
import spec_p4  # noqa: E402  (report-only acceptance counts)

POS = [4096, 16384, 32768, 65536, 131072, 204800]
B, SEED = 20000, 2026
LINE = re.compile(r'(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\S*\s.*SpecDecoding metrics: Mean acceptance length: ([\d.]+).*?'
                  r'Accepted: (\d+) tokens, Drafted: (\d+) tokens.*?Per-position acceptance rate: ([\d., ]+)')


def pctl(xs):
    xs = sorted(xs)
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def quant(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def per_position_rates(p3, bx):
    """Acceptance rate by draft position over the scored replies' windows (as spec_p4.py). Drafts per line: B0 has a
    fixed 3 per forward (drafted / 3); B2's controller varies the length, so drafts = accepted / (mean length - 1)."""
    best = spec_p4.scored(p3, bx)
    wins = {}
    for d, r in best.values():
        wins.setdefault(d, []).append((r['t_sent_wall'], r['t_sent_wall'] + r['t_end'] + 10))
    num, den = None, 0.0
    for d, ws in wins.items():
        for f in sorted(d.glob('server*.log')):
            for raw in open(f, errors='replace'):
                if 'SpecDecoding' not in raw:
                    continue
                m = LINE.search(spec_p4.ANSI.sub('', raw))
                if not m:
                    continue
                mo, dd, hh, mi, ss = map(int, m.groups()[:5])
                t = datetime(2026, mo, dd, hh, mi, ss, tzinfo=timezone.utc).timestamp()
                if not any(a < t <= b for a, b in ws):
                    continue
                mal, acc, dra = float(m.group(6)), int(m.group(7)), int(m.group(8))
                rates = [float(x) for x in m.group(9).replace(' ', '').strip(',').split(',') if x]
                nd = dra / 3 if bx == 'b0' else (acc / (mal - 1) if mal > 1.0 else 0.0)
                if nd <= 0:
                    continue
                num = [a + r * nd for a, r in zip(num, rates)] if num else [r * nd for r in rates]
                den += nd
    return [round(x / den, 3) for x in num] if num else None


def main(p3):
    p3 = Path(p3)
    ids = sorted(r['id'] for r in ap.run_e3.load_rows())
    D = {bx: ap.load(p3, bx) for bx, _ in ap.CONFIGS}
    names = dict(ap.CONFIGS)
    bxs = [bx for bx, _ in ap.CONFIGS]
    L = ['# Part 4 deep analysis (report-only, 2026-12-21)\n']
    p = L.append
    fin = {bx: {i: D[bx]['final'][i] for i in ids} for bx in bxs}
    corr = {bx: {i: D[bx]['status'].get(i) == 'correct' for i in ids} for bx in bxs}
    tok = {bx: {i: fin[bx][i].get('completion_tokens') or 0 for i in ids} for bx in bxs}
    sec = {bx: {i: D[bx]['formal'][i] for i in ids} for bx in bxs}
    gen = {bx: sum(r['t_last'] - r['t_first'] for r in fin[bx].values() if r.get('t_last') and r.get('t_first'))
           for bx in bxs}
    chunks = {bx: sum(r.get('n_chunks') or 0 for r in fin[bx].values()) for bx in bxs}
    spec = {}
    for bx in ('b0', 'b2'):
        spec[bx] = spec_p4.vllm(p3, bx)
    spec['b1'] = spec_p4.ninfer(p3)

    # ---------------- main table ----------------
    p('## Main table\n')
    hdr = '| metric | ' + ' | '.join(bx.upper() for bx in bxs) + ' |'
    p(hdr)
    p('|---|' + '---|' * len(bxs))
    row = lambda label, vals: p(f'| {label} | ' + ' | '.join(vals) + ' |')  # noqa: E731
    tot_tok = {bx: sum(tok[bx].values()) for bx in bxs}
    k = {bx: sum(corr[bx].values()) for bx in bxs}
    row('correct /100', [str(k[bx]) for bx in bxs])
    row('mean tok/s (output tokens / generation time)', [f'{tot_tok[bx] / gen[bx]:.1f}' for bx in bxs])
    for s in POS:
        cells = []
        for bx in bxs:
            vals, approx = [], False
            for r in fin[bx].values():
                tl, a_ = ap.token_timeline(r)
                a, b = ap.interp(tl, s), ap.interp(tl, s + 4096)
                if a is not None and b is not None and b > a:
                    vals.append(4096 / (b - a))
                    approx |= a_
            cells.append(f'{statistics.median(vals):.1f}{"*" if approx else ""} (n={len(vals)})' if vals else '–')
        row(f'tok/s from {s // 1024}K', cells)
    row('mean output tokens', [f'{tot_tok[bx] / 100:,.0f}' for bx in bxs])
    row('median output tokens', [f'{statistics.median(tok[bx].values()):,.0f}' for bx in bxs])
    row('output tokens per correct', [f'{tot_tok[bx] / k[bx]:,.0f}' for bx in bxs])
    row('tokens per target forward, acceptance counts',
        [f'{spec[bx]["tokens_per_forward"]:.3f}' if bx in spec else 'n/a (no counts)' for bx in bxs])
    row('tokens per target forward, tokens / stream chunks',
        [f'{tot_tok[bx] / chunks[bx]:.3f}' + ('' if bx in spec else ' (estimate)') for bx in bxs])
    row('time per forward, ms (generation time / chunks)', [f'{1000 * gen[bx] / chunks[bx]:.1f}' for bx in bxs])
    row('window hits', [str(sum(1 for r in fin[bx].values() if r.get('finish') == 'length')) for bx in bxs])
    loops = {}
    for bx in bxs:
        loops[bx] = sum(ap.a3.loop_fired(((r.get('reasoning') or '') + (r.get('answer') or ''))[-60000:], step=2048)
                        for r in fin[bx].values())
    row('loop detector fired (all replies)', [str(loops[bx]) for bx in bxs])

    # ---------------- A8 decomposition ----------------
    p('\n## A8 Where E comes from (exact: E = speed x length x accuracy)\n')
    rng = random.Random(SEED)
    n = len(ids)
    samples = [[rng.randrange(n) for _ in range(n)] for _ in range(B)]
    arr = {bx: ([tok[bx][i] for i in ids], [sec[bx][i] for i in ids], [corr[bx][i] for i in ids]) for bx in bxs}

    def factors(bx, s):
        t0, s0, c0 = arr['b0']
        tx, sx, cx = arr[bx]
        T0, S0, C0 = sum(t0[j] for j in s), sum(s0[j] for j in s), sum(c0[j] for j in s)
        Tx, Sx, Cx = sum(tx[j] for j in s), sum(sx[j] for j in s), sum(cx[j] for j in s)
        speed = (Tx / Sx) / (T0 / S0)
        length = T0 / Tx
        acc = Cx / C0 if C0 else math.inf
        return speed, length, acc, speed * length * acc

    p('| config | speed (tokens / formal time) ratio | length factor (B0 tokens / Bx tokens) | accuracy factor '
      '(Bx correct / B0 correct) | E = product | share of ln E: speed / length / accuracy |')
    p('|---|---|---|---|---|---|')
    full = list(range(n))
    for bx in ('b1', 'b2', 'b3'):
        sp, le, ac, e = factors(bx, full)
        bs = [factors(bx, s) for s in samples]
        ci = [pctl([b_[j] for b_ in bs]) for j in range(4)]
        le_ = math.log(e)
        shares = '/'.join(f'{100 * math.log(x) / le_:.0f}%' for x in (sp, le, ac))
        p(f'| {bx.upper()} | {sp:.3f} ({ci[0][0]:.3f}, {ci[0][1]:.3f}) | {le:.3f} ({ci[1][0]:.3f}, {ci[1][1]:.3f}) | '
          f'{ac:.3f} ({ci[2][0]:.3f}, {ci[2][1]:.3f}) | {e:.3f} ({ci[3][0]:.3f}, {ci[3][1]:.3f}) | {shares} |')
    p('\nSpeed split (generation time only): tok/s = tokens per forward x forwards per second.\n')
    p('| config | tokens per forward | ms per forward | tokens/forward ratio vs B0 | forward-rate ratio vs B0 | '
      'tok/s ratio vs B0 | share of ln(tok/s ratio): tokens per forward / forward rate |')
    p('|---|---|---|---|---|---|---|')
    tpf = {bx: tot_tok[bx] / chunks[bx] for bx in bxs}
    msf = {bx: 1000 * gen[bx] / chunks[bx] for bx in bxs}
    for bx in bxs:
        r1, r2 = tpf[bx] / tpf['b0'], msf['b0'] / msf[bx]
        sh = '-' if bx == 'b0' else f'{100 * math.log(r1) / math.log(r1 * r2):.0f}% / {100 * math.log(r2) / math.log(r1 * r2):.0f}%'
        p(f'| {bx.upper()} | {tpf[bx]:.3f} | {msf[bx]:.1f} | {r1:.3f} | {r2:.3f} | {r1 * r2:.3f} | {sh} |')

    # ---------------- A1 B1 vs B2 ----------------
    p('\n## A1 B1 vs B2, paired (post hoc, reported only)\n')
    x = sum(1 for i in ids if corr['b1'][i] and not corr['b2'][i])
    y = sum(1 for i in ids if corr['b2'][i] and not corr['b1'][i])
    ds, rs = [], []
    t1, s1, c1 = arr['b1']
    t2, s2, c2 = arr['b2']
    for s in samples:
        k1, k2 = sum(c1[j] for j in s), sum(c2[j] for j in s)
        ds.append(100 * (k1 - k2) / n)
        m1 = sum(s1[j] for j in s) / k1 if k1 else math.inf
        m2 = sum(s2[j] for j in s) / k2 if k2 else math.inf
        rs.append(m2 / m1)
    m1, m2 = sum(s1) / sum(c1), sum(s2) / sum(c2)
    p(f'- Correct: B1 {sum(c1)}/100, B2 {sum(c2)}/100; only B1 {x}, only B2 {y}, both {sum(1 for i in ids if corr["b1"][i] and corr["b2"][i])}, '
      f'neither {sum(1 for i in ids if not corr["b1"][i] and not corr["b2"][i])}; exact McNemar p = {ap.a3.mcnemar_p(x, y):.4f}.')
    lo, hi = pctl(ds)
    p(f'- Accuracy B1 − B2: {100 * (sum(c1) - sum(c2)) / n:+.0f} points (95% {lo:+.0f}, {hi:+.0f}).')
    lo, hi = pctl(rs)
    p(f'- Minutes per correct: B1 {m1 / 60:.2f}, B2 {m2 / 60:.2f}; M(B2)/M(B1) = {m2 / m1:.3f} (95% {lo:.3f}, {hi:.3f}).')
    p(f'- Speed B2/B1 {(sum(t2) / gen["b2"]) / (sum(t1) / gen["b1"]):.3f} (generation time); mean tokens B2/B1 '
      f'{sum(t2) / sum(t1):.3f}; items where B2 wrote more: {sum(1 for j in range(n) if t2[j] > t1[j])}/100.')

    # ---------------- A2 A3 vs B0 ----------------
    p('\n## A2 Part 3 A3 vs B0, paired (reported only; same main weights, c22 + old MTP vs c1 + new MTP)\n')
    st_a3, _ = ap.av.scores(ap.A3_Q4)
    a3recs = {}
    for line in open(ap.A3_Q4 / 'block' / 'requests.jsonl'):
        r = json.loads(line)
        if r.get('section') == 'vrb' and not r.get('error'):
            a3recs[r['id']] = r
    ca = {i: st_a3.get(i) == 'correct' for i in ids}
    xa = sum(1 for i in ids if ca[i] and not corr['b0'][i])
    yb = sum(1 for i in ids if corr['b0'][i] and not ca[i])
    p(f'- Correct: A3 {sum(ca.values())}/100, B0 {k["b0"]}/100; only A3 {xa}, only B0 {yb}; exact McNemar p = '
      f'{ap.a3.mcnemar_p(xa, yb):.4f}.')
    la = [a3recs[i]['completion_tokens'] for i in ids]
    p(f'- Output tokens: mean A3 {sum(la) / 100:,.0f}, B0 {tot_tok["b0"] / 100:,.0f}; median A3 {statistics.median(la):,.0f}, '
      f'B0 {statistics.median(tok["b0"].values()):,.0f}; window hits A3 {sum(1 for i in ids if a3recs[i].get("finish") == "length")}, '
      f'B0 {sum(1 for r in fin["b0"].values() if r.get("finish") == "length")}.')

    # ---------------- A3 lengths ----------------
    p('\n## A3 Output length distribution (engine-reported tokens; equal to the official recount within 1%)\n')
    p('| config | mean | p10 | p25 | median | p75 | p90 | max | ≥128K | ≥200K | median, correct | median, wrong |')
    p('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for bx in bxs:
        v = list(tok[bx].values())
        cv = [tok[bx][i] for i in ids if corr[bx][i]]
        wv = [tok[bx][i] for i in ids if not corr[bx][i]]
        p(f'| {bx.upper()} | {sum(v) / 100:,.0f} | {quant(v, .1):,} | {quant(v, .25):,} | {statistics.median(v):,.0f} | '
          f'{quant(v, .75):,} | {quant(v, .9):,} | {max(v):,} | {sum(1 for t in v if t >= 131072)} | '
          f'{sum(1 for t in v if t >= 204800)} | {statistics.median(cv):,.0f} | {statistics.median(wv):,.0f} |')
    p('\nPaired with B0 (same items): items where Bx wrote more than B0, and the median per-item ratio Bx/B0.\n')
    for bx in ('b1', 'b2', 'b3'):
        more = sum(1 for i in ids if tok[bx][i] > tok['b0'][i])
        ratio = statistics.median(tok[bx][i] / tok['b0'][i] for i in ids if tok['b0'][i])
        both = [i for i in ids if corr[bx][i] and corr['b0'][i]]
        p(f'- {bx.upper()}: more on {more}/100, median ratio {ratio:.3f}; on the {len(both)} items both answered '
          f'correctly, median tokens {statistics.median(tok[bx][i] for i in both):,.0f} vs B0 '
          f'{statistics.median(tok["b0"][i] for i in both):,.0f}.')

    # ---------------- A5 acceptance ----------------
    p('\n## A5 Speculative decoding\n')
    p('| config | method | tokens per forward | drafted tokens per forward | accepted / drafted | acceptance by draft '
      'position |')
    p('|---|---|---|---|---|---|')
    for bx in bxs:
        if bx in spec:
            s_ = spec[bx]
            acc, dra = s_['accepted'], s_['drafted']
            fw = (s_.get('generated') or s_.get('predicted_n')) - acc
            pos = per_position_rates(p3, bx) if bx in ('b0', 'b2') else None
            meth = {'b0': 'MTP 3 (fixed 3 drafts)', 'b1': 'DFlash2, adaptive (window 7)',
                    'b2': 'DFlash2 7 + copy drafts, closed-source length controller'}[bx]
            p(f'| {bx.upper()} | {meth} | {s_["tokens_per_forward"]:.3f} | {dra / fw:.2f} | {acc / dra:.3f} | '
              f'{", ".join(f"{x:.3f}" for x in pos) if pos else "n/a"} |')
        else:
            p(f'| {bx.upper()} | DFlash2 12 + n-gram drafts, 3-bit experts, expert budget 20 | '
              f'{tot_tok[bx] / chunks[bx]:.3f} (chunk estimate) | n/a | n/a | n/a |')

    # ---------------- A6 window hits and loops ----------------
    p('\n## A6 Window hits and loops\n')
    for bx in bxs:
        wh = sorted(i for i, r in fin[bx].items() if r.get('finish') == 'length')
        zr = []
        for i in wh:
            t8 = ((fin[bx][i].get('reasoning') or '') + (fin[bx][i].get('answer') or ''))[-8000:].encode()
            zr.append(round(len(zlib.compress(t8)) / max(1, len(t8)), 3))
        p(f'- {bx.upper()}: window hits {len(wh)} {wh}; zlib tail ratios {zr}; loop detector on all replies {loops[bx]}.')

    # ---------------- A7 energy ----------------
    p('\n## A7 GPU energy (nvidia-smi power integrated over each request; GPU only)\n')
    p('| config | GPU energy MJ (all attempts) | kJ per correct | mean GPU power during requests W | '
      'tokens per kJ |')
    p('|---|---|---|---|---|')
    for bx in bxs:
        att = [r for rs in D[bx]['attempts'].values() for r in rs]
        ej = sum(r.get('energy_j_overlapping') or 0 for r in att)
        secs = sum(r.get('t_end') or 0 for r in att)
        p(f'| {bx.upper()} | {ej / 1e6:.2f} | {ej / 1000 / k[bx]:.1f} | {ej / secs:.1f} | {tot_tok[bx] / (ej / 1000):.1f} |')
    print('\n'.join(L))


if __name__ == '__main__':
    main(sys.argv[1])
