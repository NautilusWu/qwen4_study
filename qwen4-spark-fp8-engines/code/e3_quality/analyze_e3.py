"""P1-E3 summary (see PLAN.md). Prints Markdown: ids, counts and times only, never task or answer text.

  python3 analyze_e3.py <E3 results dir>      (needs score_<V|S>_<split>.json from `bench.py score --details`)

Main tests (locked in PLAN.md), over the 100 items, paired by item:
- accuracy: exact two-sided McNemar test on the items only one engine got right; 95% interval of the accuracy
  difference from 10,000 paired bootstrap resamples of items (seed 2026);
- time per correct answer = sum of per-item times (send -> last byte, 4 clients sharing the GPU; timed-out items
  count with their full time) / correct answers. Ratio vLLM / SGLang with a 95% interval from the same resamples.
  "X is faster per correct answer": the slower one's time / X's time >= 1.05 and the interval's lower bound > 1.00.
- recommendation: the engine that is faster per correct answer, unless it is less accurate with McNemar p < 0.05,
  then the other one. If neither is faster by the rule: the more accurate one if p < 0.05, otherwise a tie.
Report only: everything else below.
"""
import json
import math
import os
import random
import statistics
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'harness'))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'e2_speed'))
from analyze import gmean  # noqa: E402
from analyze_e2 import acceptance  # noqa: E402

sys.path.insert(0, os.environ.get('PART7_CODE', 'PART7_CODE_not_set'))   # Qwen3.8 series Part 7 code/
from loopdetect import LoopDetector  # noqa: E402

SPLITS = ['public', 'dev', 'holdout']
DIFF = ['hard', 'very_hard', 'expert', 'extreme']
CATS = ['math', 'logic', 'algorithm', 'novel_rules', 'error_insufficiency']
NAMES = {'V': 'vLLM + MTP 1', 'S': 'SGLang + DFlash2'}
REF = Path(os.environ.get('REF_DIR', 'REF_DIR_not_set'))   # results of the Qwen3.8-27B VRB-100 run
B, SEED = 10000, 2026


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def loop_fired(text, step=256):
    d = LoopDetector()
    for k in range(step, len(text) + step, step):
        if d.feed(text[:k]):
            return True
    return False


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))]


def load(root):
    run = json.loads((root / 'e3_run.json').read_text())
    status, meta = {'V': {}, 'S': {}}, {}
    for k in 'VS':
        for s in SPLITS:
            p = root / f'score_{k}_{s}.json'
            if p.exists():
                for it in json.loads(p.read_text())['items']:
                    status[k][it['id']] = it['status']
                    meta[it['id']] = {'split': s, 'category': it['category'], 'difficulty': it['difficulty']}
    reqs, blocks = {'V': {}, 'S': {}}, []
    for b in run['blocks']:
        d = root / b['dir']
        info = json.loads((d / 'block.json').read_text()) if (d / 'block.json').exists() else {}
        rows = [json.loads(l) for l in (d / 'requests.jsonl').read_text().splitlines()] \
            if (d / 'requests.jsonl').exists() else []
        for r in rows:
            if r['section'] == 'vrb':
                reqs[b['engine']][r['id']] = r
        blocks.append({**b, 'info': info, 'path': d, 'rows': rows})
    return run, status, meta, reqs, blocks


def main(root):
    root = Path(root)
    run, status, meta, reqs, blocks = load(root)
    ids = sorted(meta)
    L = []
    p = L.append
    p('# P1-E3 results: VRB-100, vLLM + MTP 1 vs SGLang + DFlash2 (4 clients, recommended sampling)\n')
    p(f'- configs {run["configs"]}; max tokens {run["max_tokens"]}; limit {run["limit_s"]} s per item; '
      f'clients {run["clients"]}; stopped: {run.get("stopped")}')
    p(f'- items scored: V {len(status["V"])}, S {len(status["S"])}; items with a request: V {len(reqs["V"])}, '
      f'S {len(reqs["S"])}\n')
    if len(ids) != 100 or any(len(status[k]) != 100 for k in 'VS'):
        p('**Incomplete: the main tests need all 100 items scored for both engines.**\n')

    ok = {k: {i: status[k].get(i) == 'correct' for i in ids} for k in 'VS'}
    tm = {k: {i: (reqs[k][i]['t_end'] or 0) if i in reqs[k] else 0 for i in ids} for k in 'VS'}
    C = {k: sum(ok[k].values()) for k in 'VS'}
    T = {k: sum(tm[k].values()) for k in 'VS'}
    tpc = {k: T[k] / C[k] / 60 if C[k] else None for k in 'VS'}

    # --- main tests ---
    b = sum(ok['V'][i] and not ok['S'][i] for i in ids)
    c = sum(ok['S'][i] and not ok['V'][i] for i in ids)
    pval = mcnemar_p(b, c)
    rng = random.Random(SEED)
    diffs, ratios, skipped = [], [], 0
    n = len(ids)
    for _ in range(B):
        smp = [ids[rng.randrange(n)] for _ in range(n)]
        cv, cs = sum(ok['V'][i] for i in smp), sum(ok['S'][i] for i in smp)
        diffs.append((cs - cv) / n)
        if cv and cs:
            ratios.append((sum(tm['V'][i] for i in smp) / cv) / (sum(tm['S'][i] for i in smp) / cs))
        else:
            skipped += 1
    r_pt = tpc['V'] / tpc['S'] if tpc['V'] and tpc['S'] else None
    r_lo, r_hi = (pct(ratios, 0.025), pct(ratios, 0.975)) if ratios else (None, None)
    d_lo, d_hi = pct(diffs, 0.025), pct(diffs, 0.975)

    p('## Main tests (locked)\n')
    p('| engine | correct | Wilson 95% | wrong | invalid | missing | total item time h | min per correct answer |')
    p('|---|---|---|---|---|---|---|---|')
    for k in 'VS':
        cnt = Counter(status[k].get(i, 'missing') for i in ids)
        lo, hi = wilson(C[k], n)
        p(f'| {NAMES[k]} | {C[k]}/{n} | {lo:.0%}-{hi:.0%} | {cnt["wrong"]} | {cnt["invalid"]} | {cnt["missing"]} | '
          f'{T[k] / 3600:.2f} | {tpc[k]:.2f} |' if tpc[k] else f'| {NAMES[k]} | {C[k]}/{n} | - | - | - | - | - | - |')
    p(f'\n- accuracy: both right {sum(ok["V"][i] and ok["S"][i] for i in ids)}, only vLLM {b}, only SGLang {c}, '
      f'neither {sum(not ok["V"][i] and not ok["S"][i] for i in ids)}; exact McNemar p = {pval:.4f}; '
      f'SGLang - vLLM = {(C["S"] - C["V"]) / n * 100:+.1f} points (95% {d_lo * 100:+.1f} to {d_hi * 100:+.1f})')
    p(f'- only vLLM right: {sorted(i for i in ids if ok["V"][i] and not ok["S"][i])}; '
      f'only SGLang right: {sorted(i for i in ids if ok["S"][i] and not ok["V"][i])}')
    if r_pt:
        p(f'- time per correct answer, vLLM / SGLang = {r_pt:.3f} (95% {r_lo:.3f}-{r_hi:.3f}; '
          f'{skipped} resamples skipped for 0 correct)')
        s_fast = r_pt >= 1.05 and r_lo > 1.00
        v_fast = (1 / r_pt) >= 1.05 and (1 / r_hi) > 1.00
        fast = 'S' if s_fast else 'V' if v_fast else None
        more_acc = None if pval >= 0.05 else ('V' if b > c else 'S')
        if fast and more_acc and more_acc != fast:
            rec = f'{NAMES[more_acc]} ({NAMES[fast]} is faster per correct answer but less accurate, p < 0.05)'
        elif fast:
            rec = NAMES[fast]
        elif more_acc:
            rec = f'{NAMES[more_acc]} (no time difference by the rule; more accurate, p < 0.05)'
        else:
            rec = 'tie (neither is faster per correct answer by the rule, no accuracy difference at p < 0.05)'
        p(f'- faster per correct answer by the rule: {NAMES[fast] if fast else "neither"}; '
          f'significantly more accurate: {NAMES[more_acc] if more_acc else "neither"}')
        p(f'- **recommendation by the locked rule: {rec}**; E2 single-stream rank: SGLang first\n')

    # --- report only ---
    p('## Report only\n')
    p('### Correct by split, category, design difficulty\n')
    p('| group | vLLM | SGLang | Qwen3.8-27B difficulty run (greedy, other model) |')
    p('|---|---|---|---|')
    ref = {}
    for s in SPLITS:
        f = REF / f'score_{s}.json'
        if f.exists():
            ref.update({it['id']: it['status'] == 'correct' for it in json.loads(f.read_text())['items']})

    def row(name, sel):
        g = [i for i in ids if sel(i)]
        rr = f'{sum(ref.get(i, False) for i in g)}/{len(g)}' if ref else '-'
        p(f'| {name} | {sum(ok["V"][i] for i in g)}/{len(g)} | {sum(ok["S"][i] for i in g)}/{len(g)} | {rr} |')
    for s in SPLITS:
        row(s, lambda i, s=s: meta[i]['split'] == s)
    for cat in CATS:
        row(cat, lambda i, cat=cat: meta[i]['category'] == cat)
    for d in DIFF:
        row(d, lambda i, d=d: meta[i]['difficulty'] == d)
    row('all', lambda i: True)

    p('\n### Answers, caps, time limits, loops\n')
    p('| engine | finish reasons | cap hits | timeouts | server errors | invalid without cap/timeout | '
      'loop detector fired on cap hits |')
    p('|---|---|---|---|---|---|---|')
    for k in 'VS':
        rs = reqs[k]
        fin = Counter(r['finish'] for r in rs.values())
        caps = sorted(i for i, r in rs.items() if r['finish'] == 'length')
        tos = sorted(i for i, r in rs.items() if r['cancelled'])
        errs = sorted(i for i, r in rs.items() if r['error'] and not r['cancelled'])
        inv = sorted(i for i in ids if status[k].get(i) == 'invalid' and i not in caps and i not in tos)
        loops = sorted(i for i in caps if loop_fired(rs[i].get('reasoning') or ''))
        p(f'| {NAMES[k]} | {dict(fin)} | {len(caps)} | {len(tos)} {tos} | {len(errs)} {errs} | {len(inv)} {inv} | '
          f'{len(loops)} {loops} |')
    for k in 'VS':
        caps = sorted(i for i, r in reqs[k].items() if r['finish'] == 'length')
        z = []
        for i in caps:
            t = ((reqs[k][i].get('reasoning') or '') + (reqs[k][i].get('answer') or ''))[-8000:].encode()
            if t:
                z.append(len(zlib.compress(t, 9)) / len(t))
        if z:
            p(f'- {NAMES[k]}: zlib ratio of the last 8,000 characters of capped replies: min {min(z):.2f}, '
              f'median {statistics.median(z):.2f}, max {max(z):.2f}')

    p('\n### Tokens, time, energy, speed\n')
    p('| engine | output tokens total | median (correct / not correct) | tokens per correct | median item time s | '
      'max item time s | block makespan h (sum) | makespan min per correct | energy kJ per correct | '
      'per-stream gen tok/s (geomean, >= 3 chunks) |')
    p('|---|---|---|---|---|---|---|---|---|---|')
    for k in 'VS':
        rs = reqs[k]
        tok = {i: rs[i]['completion_tokens'] or 0 for i in rs}
        tc = [tok[i] for i in rs if ok[k].get(i)]
        tn = [tok[i] for i in rs if not ok[k].get(i)]
        bl = [x for x in blocks if x['engine'] == k and x['started'] and x['info'].get('run')]
        mk = sum(x['info']['run']['makespan_s'] for x in bl)
        en = sum(x['info']['run']['energy_j'] or 0 for x in bl)
        g = gmean([r['gen_tok_s'] for r in rs.values() if r['gen_tok_s'] and (r['n_chunks'] or 0) >= 3])
        secs = [r['t_end'] or 0 for r in rs.values()]
        p(f'| {NAMES[k]} | {sum(tok.values()):,} | {statistics.median(tc) if tc else 0:,.0f} / '
          f'{statistics.median(tn) if tn else 0:,.0f} | {sum(tok.values()) / C[k] if C[k] else 0:,.0f} | '
          f'{statistics.median(secs):,.0f} | {max(secs):,.0f} | {mk / 3600:.2f} | '
          f'{mk / 60 / C[k] if C[k] else 0:.2f} | {en / 1000 / C[k] if C[k] else 0:.1f} | {g:.1f} |')

    p('\n### Blocks\n')
    p('| block | config | started | startup s | MemAvailable after load GiB | items | makespan h | mean power W | '
      'tokens per verify step | cap hits | timeouts | server errors | guard | display (monitors, DPMS) |')
    p('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    import csv
    for x in blocks:
        info = x['info']
        mon = x['path'] / 'monitor.csv'
        disp = sorted({(m['monitors'], m['dpms']) for m in csv.DictReader(open(mon)) if m['kind'] == 'display'}) \
            if mon.exists() else []
        acc = acceptance(x['path']).get('after')
        runi = info.get('run') or {}
        p(f'| {x["dir"]} | {x["config"]} | {x["started"]} | {(info.get("server") or {}).get("startup_s", "-")} | '
          f'{info.get("mem_after_load_gib", "-")} | {info.get("n_items_done")} | '
          f'{runi.get("makespan_s", 0) / 3600:.2f} | {runi.get("mean_power_w") or 0:.1f} | '
          f'{f"{acc:.2f}" if acc else "-"} | {info.get("n_cap_hits")} | {info.get("n_timeouts")} | '
          f'{info.get("n_server_errors")} | {info.get("guard_fired")} | {disp} |')
    text = '\n'.join(L) + '\n'
    print(text)


if __name__ == '__main__':
    main(sys.argv[1])
