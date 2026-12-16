"""Summary of the Spark baseline's VRB-100 runs (see PLAN.md). Ids, counts and numbers only, never task or reply text.

  python3 analyze_vrb.py <private run root>  > summary.md

Locked tests (PLAN.md): per model correct xx/100 with Wilson 95%; for the 3 pairs, exact two-sided McNemar with Holm,
and the paired bootstrap 95% interval of the accuracy difference (10,000 resamples, seed 2026, ids sorted).
Everything else is reported, not tested.
"""
import json
import math
import os
import random
import re
import statistics
import sys
import zlib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
import analyze_e3 as a3  # noqa: E402  (mcnemar_p, wilson, loop_fired, pct; SPLITS, CATS, DIFF)

MODELS = [('inkling', 'Inkling 2 Mini (official, vLLM + DSpark 7, effort 0.99)'),
          ('fn', 'Qwen3.8-Flash-Next (NVIDIA FP4-Local, vLLM + MTP 4, xhigh)'),
          ('q27', 'Qwen3.8-27B (official BF16, vLLM + MTP 3, xhigh)')]
PAIRS = [('inkling', 'fn'), ('inkling', 'q27'), ('fn', 'q27')]
REF = Path(os.environ.get('P2_RUN_DIR', 'P2_RUN_DIR_not_set'))   # results folder of Part 2's run
TOKEN_BUDGETS = [4096, 16384, 32768, 65536, 131072]
TIME_BUDGETS_MIN = [5, 15, 30, 60, 120, 240, 480]
POS_BINS = [(0, 16384), (16384, 65536), (65536, 131072), (131072, 10 ** 9)]
B, SEED = 10000, 2026


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def scores(d, prefix='score_'):
    st, meta = {}, {}
    for s in a3.SPLITS:
        p = d / f'{prefix}{s}.json'
        if p.exists():
            for it in json.loads(p.read_text())['items']:
                st[it['id']] = it['status']
                meta[it['id']] = {'split': s, 'category': it['category'], 'difficulty': it['difficulty']}
    return st, meta


def load(root, m):
    d = root / m
    if not (d / 'run.json').exists():
        return None
    run = json.loads((d / 'run.json').read_text())
    if run.get('skipped') or not run.get('attempts') or not run['attempts'][-1]['started']:
        return {'run': run, 'skipped': True}
    bd = d / run['attempts'][-1]['dir']
    info = json.loads((bd / 'block.json').read_text())
    recs = {}
    for l in (bd / 'requests.jsonl').read_text().splitlines():
        r = json.loads(l)
        if r['section'] == 'vrb':
            recs[r['id']] = r
    st, meta = scores(d)
    return {'run': run, 'info': info, 'recs': recs, 'status': st, 'meta': meta, 'dir': bd}


def spec_acceptance(bd):
    def read(name):
        p = bd / name
        if not p.exists():
            return {}
        vals = {}
        for line in p.read_text().splitlines():
            m = re.match(r'^(vllm:spec_decode_num_(?:accepted_tokens|draft_tokens|drafts))_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)$',
                         line)
            if m:
                vals[m.group(1)] = vals.get(m.group(1), 0.0) + float(m.group(2))
        return vals
    a, b = read('metrics_1_before.txt'), read('metrics_2_after.txt')
    dv = {k: b.get(k, 0) - a.get(k, 0) for k in b}
    acc, drf, nd = dv.get('vllm:spec_decode_num_accepted_tokens'), dv.get('vllm:spec_decode_num_draft_tokens'), \
        dv.get('vllm:spec_decode_num_drafts')
    if not drf:
        return None
    return {'acceptance_rate': acc / drf, 'tokens_per_step': 1 + acc / nd if nd else None}


def failure_code(r, status):
    if status == 'correct':
        return None
    if r.get('error'):
        return 'F06 runtime error'
    if r.get('cancelled'):
        return 'F03 timeout'
    if r.get('finish') == 'length':
        return 'F02 window exhausted'
    if not (r.get('answer') or '').strip():
        return 'F04 empty answer'
    if status == 'invalid':
        return 'F05 format error'
    if status == 'missing':
        return 'F05 format error (no FINAL line)'
    return 'F01 wrong answer'


def speeds_by_position(r):
    tl = r.get('timeline') or []
    out = {b: [] for b in POS_BINS}
    for (t0, n0), (t1, n1) in zip(tl, tl[1:]):
        if t1 > t0 and n1 > n0:
            mid = (n0 + n1) / 2
            for b in POS_BINS:
                if b[0] <= mid < b[1]:
                    out[b].append((n1 - n0) / (t1 - t0))
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def f(x, nd=1):
    return '-' if x is None else (f'{x:.{nd}f}' if isinstance(x, float) else str(x))


def boot_diff(ids, ca, cb):
    rng = random.Random(SEED)
    n, ds = len(ids), []
    for _ in range(B):
        s = [ids[rng.randrange(n)] for _ in range(n)]
        ds.append(100 * (sum(ca[i] for i in s) - sum(cb[i] for i in s)) / n)
    ds.sort()
    return ds[int(0.025 * B)], ds[int(0.975 * B) - 1]


def main(root):
    root = Path(root)
    L = ['# Spark baseline: VRB-100 on official checkpoints and official settings\n']
    p = L.append
    data = {m: load(root, m) for m, _ in MODELS}
    names = dict(MODELS)
    ok = {m: d for m, d in data.items() if d and not d.get('skipped')}
    for m, d in data.items():
        if not d or d.get('skipped'):
            p(f'- **{names[m]}: not run** ({(d or {}).get("run", {}).get("skipped", "no run.json")})')
    p('## Accuracy (locked)\n')
    p('| model | clients | correct | Wilson 95% | public /40 | dev /20 | holdout /40 | wrong | invalid | missing |')
    p('|---|---|---|---|---|---|---|---|---|---|')
    corr = {}
    for m, d in ok.items():
        st = d['status']
        c = {i: st.get(i) == 'correct' for i in d['run']['order']}
        corr[m] = c
        k = sum(c.values())
        lo, hi = a3.wilson(k, 100)
        bys = {s: sum(1 for i in c if c[i] and d['meta'].get(i, {}).get('split') == s) for s in a3.SPLITS}
        cnt = Counter(st.values())
        p(f'| {names[m]} | {d["run"]["clients"]} | **{k}/100** | {100 * lo:.0f}–{100 * hi:.0f}% | {bys["public"]} | '
          f'{bys["dev"]} | {bys["holdout"]} | {cnt.get("wrong", 0)} | {cnt.get("invalid", 0)} | {cnt.get("missing", 0)} |')
    if len(ok) >= 2:
        p('\n## Pairs (locked: exact McNemar, Holm over the pairs run; bootstrap 95% of the difference)\n')
        p('| pair | only first / only second | p | Holm p | difference, points (95%) |')
        p('|---|---|---|---|---|')
        prs = [(a, b) for a, b in PAIRS if a in corr and b in corr]
        ps, rows = [], []
        for a, b in prs:
            ids = sorted(corr[a])
            x = sum(1 for i in ids if corr[a][i] and not corr[b][i])
            y = sum(1 for i in ids if corr[b][i] and not corr[a][i])
            pv = a3.mcnemar_p(x, y)
            ps.append(pv)
            lo, hi = boot_diff(ids, corr[a], corr[b])
            rows.append((a, b, x, y, pv, 100 * (sum(corr[a].values()) - sum(corr[b].values())) / 100, lo, hi))
        for (a, b, x, y, pv, dd, lo, hi), ph in zip(rows, holm(ps)):
            p(f'| {a} vs {b} | {x} / {y} | {pv:.4f} | {ph:.4f} | {dd:+.0f} ({lo:+.0f}, {hi:+.0f}) |')

    p('\n## Time to finish the set (reported)\n')
    p('| model | set wall time h | min per correct | correct per hour | queue empty at h | tail after that h | '
      'sum of item times / correct, min | median item time min | max item time h |')
    p('|---|---|---|---|---|---|---|---|---|')
    for m, d in ok.items():
        rs = list(d['recs'].values())
        wall = d['info']['run']['makespan_s']
        k = sum(corr[m].values())
        t0 = min(r['t_sent_wall'] for r in rs)
        starts = sorted(r['t_sent_wall'] - t0 for r in rs)
        last_start = starts[-1]
        per = [r['t_end'] for r in rs]
        p(f'| {m} | {wall / 3600:.2f} | {f(wall / 60 / k, 2) if k else "undefined"} | {f(3600 * k / wall, 2)} | '
          f'{last_start / 3600:.2f} | {(wall - last_start) / 3600:.2f} | {f(sum(per) / 60 / k, 1) if k else "undefined"} | '
          f'{statistics.median(per) / 60:.1f} | {max(per) / 3600:.2f} |')

    p('\n## Tokens, speed, energy, memory (reported)\n')
    p('| model | output tokens total | median per item | thinking tokens median | aggregate tok/s | median TTFT s | '
      'median TTFO s | per-stream tok/s median | spec. acceptance | tokens/step | GPU kJ per correct | mean W | '
      'MemAvailable after load / min GiB |')
    p('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for m, d in ok.items():
        rs = list(d['recs'].values())
        wall = d['info']['run']['makespan_s']
        k = sum(corr[m].values())
        tot = sum(r['completion_tokens'] or 0 for r in rs)
        en = d['info']['run'].get('energy_j')
        sa = spec_acceptance(d['dir']) or {}
        p(f'| {m} | {tot:,} | {f(med([r["completion_tokens"] for r in rs]), 0)} | '
          f'{f(med([r.get("tokens_at_first_answer") for r in rs]), 0)} | {tot / wall:.1f} | '
          f'{f(med([r["t_first"] for r in rs]), 1)} | {f(med([r.get("t_first_answer") for r in rs]), 0)} | '
          f'{f(med([r["gen_tok_s"] for r in rs]), 1)} | {f(sa.get("acceptance_rate"), 3)} | '
          f'{f(sa.get("tokens_per_step"), 2)} | {f(en / 1000 / k, 1) if en and k else "-"} | '
          f'{f(d["info"]["run"].get("mean_power_w"), 0)} | {f(d["info"].get("mem_after_load_gib"))} / '
          f'{f(d["info"]["run"].get("min_mem_gib"))} |')
    p('\nPer-stream generation speed by position in the reply (median over 2,048-token steps, tok/s):\n')
    p('| model | ' + ' | '.join(f'{a // 1024}K–{"end" if b > 10 ** 8 else str(b // 1024) + "K"}' for a, b in POS_BINS) + ' |')
    p('|---|' + '---|' * len(POS_BINS))
    for m, d in ok.items():
        acc = {b: [] for b in POS_BINS}
        for r in d['recs'].values():
            for b, v in speeds_by_position(r).items():
                acc[b] += v
        p(f'| {m} | ' + ' | '.join(f(med(acc[b]), 1) for b in POS_BINS) + ' |')

    p('\n## Budget curves (reported; derived from this run, approximate on vLLM)\n')
    p('Correct answers whose reply used at most B tokens / finished within T minutes (at the run\'s concurrency).\n')
    p('| model | ' + ' | '.join(f'≤{b // 1024}K tok' for b in TOKEN_BUDGETS) + ' | all | ' +
      ' | '.join(f'≤{t} min' for t in TIME_BUDGETS_MIN) + ' |')
    p('|---|' + '---|' * (len(TOKEN_BUDGETS) + 1 + len(TIME_BUDGETS_MIN)))
    for m, d in ok.items():
        rs = d['recs']
        c = corr[m]
        tk = [sum(1 for i in c if c[i] and (rs[i]['completion_tokens'] or 0) <= b) for b in TOKEN_BUDGETS]
        tt = [sum(1 for i in c if c[i] and rs[i]['t_end'] <= 60 * t) for t in TIME_BUDGETS_MIN]
        p(f'| {m} | ' + ' | '.join(map(str, tk)) + f' | {sum(c.values())} | ' + ' | '.join(map(str, tt)) + ' |')

    p('\n## How the others ended (reported)\n')
    p('| model | ' + ' | '.join(['F01 wrong', 'F02 window', 'F03 timeout', 'F04 empty', 'F05 format', 'F06 error']) +
      ' | F08 loop tag (on F02) | window hits: zlib tail ratio median |')
    p('|---|---|---|---|---|---|---|---|---|')
    for m, d in ok.items():
        codes = Counter()
        loops, zr = 0, []
        for i, r in d['recs'].items():
            code = failure_code(r, d['status'].get(i))
            if code:
                codes[code[:3]] += 1
            if code and code.startswith('F02'):
                text = (r.get('reasoning') or '') + (r.get('answer') or '')
                tail = text[-60000:]
                loops += a3.loop_fired(tail, step=2048)
                t8 = text[-8000:].encode()
                zr.append(len(zlib.compress(t8)) / max(1, len(t8)))
        p(f'| {m} | ' + ' | '.join(str(codes.get(c, 0)) for c in ('F01', 'F02', 'F03', 'F04', 'F05', 'F06')) +
          f' | {loops} | {f(med(zr), 3)} |')

    p('\n## By category and difficulty (reported)\n')
    any_m = next(iter(ok.values()), None)
    if any_m:
        cats = sorted({v['category'] for v in any_m['meta'].values()})
        diffs = sorted({v['difficulty'] for v in any_m['meta'].values()})
        p('| model | ' + ' | '.join(cats) + ' | ' + ' | '.join(diffs) + ' |')
        p('|---|' + '---|' * (len(cats) + len(diffs)))
        for m, d in ok.items():
            c = corr[m]
            cc = [f'{sum(1 for i in c if c[i] and d["meta"][i]["category"] == x)}/'
                  f'{sum(1 for i in c if d["meta"][i]["category"] == x)}' for x in cats]
            dc = [f'{sum(1 for i in c if c[i] and d["meta"][i]["difficulty"] == x)}/'
                  f'{sum(1 for i in c if d["meta"][i]["difficulty"] == x)}' for x in diffs]
            p(f'| {m} | ' + ' | '.join(cc + dc) + ' |')

    p('\n## Reference: Part 2 rows (different engine, precision and budget; reported, not compared by test)\n')
    rst = {}
    for k, label in (('Q', 'Qwen3.8-27B NVFP4, TensorFold + DFlash2, cap 65,536'),
                     ('F', 'Flash Next NVFP4 (local-inference-lab), TensorFold, low effort, cap 65,536')):
        st, _ = scores(REF, f'score_{k}_')
        if st:
            rst[k] = st
            p(f'- {label}: {sum(1 for v in st.values() if v == "correct")}/100')
    for m, k in (('q27', 'Q'), ('fn', 'F')):
        if m in corr and k in rst:
            x = sum(1 for i in corr[m] if corr[m][i] and rst[k].get(i) != 'correct')
            y = sum(1 for i in corr[m] if not corr[m][i] and rst[k].get(i) == 'correct')
            p(f'- {m} here vs Part 2 {k}: only here {x}, only Part 2 {y}')

    p('\n## Runs\n')
    for m, d in data.items():
        if not d:
            continue
        run = d['run']
        p(f'- {m}: config {run.get("config")}; attempts {json.dumps(run.get("attempts"))}; problems {run.get("problems")}')
        if not d.get('skipped'):
            info = d['info']
            p(f'  server start {info.get("server", {}).get("startup_s")} s; image {info.get("server", {}).get("repo_digests")}; '
              f'guard {info.get("guard_fired")}; container at end {info.get("container_state_end")}')
    print('\n'.join(L))


if __name__ == '__main__':
    main(sys.argv[1])
