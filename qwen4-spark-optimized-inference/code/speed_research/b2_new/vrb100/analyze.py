"""VRB-100 with the new version (the B2 author's weights of 2026-12-22 + our drafter) against B2-opt, B2, B0, B1, B3 (PLAN.md). Ids, counts and numbers only,
never task or reply text.
  python3 analyze.py [root] [label]       the run's records: <root>/<label>_Q1..Q4 and <root>/combined/<label>; default private/p3 b2
Writes <root>/combined/summary_<label>.{md,json}. Tests: B2-opt's own folder as <root> (speed ratio 1 against B2-opt, 1.175 against B2), or Phase 3's folder with
label b1 or b3 (known scores)."""
import importlib.util
import json
import math
import random
import re
import statistics as stt
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPT = Path(__file__).resolve().parents[3] / 'b2_opt/vrb100'
sp = importlib.util.spec_from_file_location('vrb_b2opt', OPT / 'analyze.py')
A = importlib.util.module_from_spec(sp)
sp.loader.exec_module(A)                                     # B2-opt's locked analysis: items, geo, windows, wls, TRAINED, T975
ap, av, a3, spec_p4, P4 = A.ap, A.av, A.a3, A.spec_p4, A.P4

STOP, PASS = 49, 53                                          # correct answers: <= 49 not passed, >= 53 passed (PLAN.md)
MEASURED = (1.145, 1.118, 1.172)                             # new version + our drafter / B2-opt on 14 public items (../PLAN.md)
B, SEED = 20000, 2026
POS = [4096, 16384, 32768, 65536, 131072]
BINS = [(0, 32768), (32768, 65536), (65536, 131072), (131072, 10 ** 9)]
NAME = {'b0': 'B0 官方 FP8', 'b1': 'B1 NInfer', 'b2': 'B2', 'b3': 'B3 Hibana', 'opt': 'B2-opt', 'new': '新版 + 我们的草稿'}


def exact_low(new, ref):
    """P(the new run gets this many or fewer right) if each item's results were dealt at random among the runs. ref = list of runs, new = one run."""
    f, obs, m = [1.0], 0, len(ref) + 1
    for i, x in enumerate(new):
        t = x + sum(r[i] for r in ref)
        if 0 < t < m:
            q, obs = t / m, obs + x
            f = [(f[j] if j < len(f) else 0) * (1 - q) + (f[j - 1] if j else 0) * q for j in range(len(f) + 1)]
    return sum(f[:obs + 1])


def verdict(k):
    return '通过：作为候选进大题集的最终验证' if k >= PASS else '没通过：停，继续用 B2-opt' if k <= STOP else '分不清：报告给用户定'


def segments(best, c):
    """Per segment: windows, step-weighted deviation of the step time from the fit c, most running and most waiting requests in the server log."""
    R, o = {}, {}
    for d in sorted({d for d, _ in best.values()}):
        R[d.name] = A.windows({i: v for i, v in best.items() if v[0] == d})
        fit = lambda r: c[0] + c[1] * r[2] + c[2] * r[3] / 1e5
        q = [tuple(map(int, m.groups())) for f in sorted(d.glob('server*.log')) for m in re.finditer(r'Reqs Running: (\d+), Waiting: (\d+)', spec_p4.ANSI.sub('', f.read_text(errors='replace')))]
        o[d.name] = {'windows': len(R[d.name]), 'step_vs_fit': sum(r[0] * r[1] for r in R[d.name]) / sum(r[0] * fit(r) for r in R[d.name]) - 1,
                     'running_max': max(x for x, _ in q), 'waiting_max': max(y for _, y in q)}
    return o


def main(root, label):
    root, p3 = Path(root), P4 / 'private/p3'
    rows = ap.run_e3.load_rows()
    ids = sorted(r['id'] for r in rows)
    split = {r['id']: r['split'] for r in rows}
    fresh = [i for i in ids if i not in A.TRAINED]
    sets = [('主要：没训练过的 79 题', fresh), ('其中 60 道私有题', [i for i in fresh if split[i] != 'public']), ('其中 19 道公开题', [i for i in fresh if split[i] == 'public']),
            ('训练过的 21 题（虚高，只作对照）', sorted(A.TRAINED)), ('全部 100 题（混了训练过的）', ids)]
    assert [len(x) for _, x in sets] == [79, 60, 19, 21, 100]
    D = {'new': ap.load(root, label), 'opt': ap.load(OPT / 'private/p3', 'b2'), **{b: ap.load(p3, b) for b in ('b2', 'b0', 'b1', 'b3')}}
    for k, v in D.items():
        assert len(v['final']) == len(v['formal']) == len(v['status']) == 100, (k, len(v['final']), len(v['formal']), len(v['status']))
    X = {k: A.items(v, ids) for k, v in D.items()}
    ok = {k: [int(v['status'][i] == 'correct') for i in ids] for k, v in D.items()}
    a3run = av.scores(ap.A3_Q4)[0]
    ok['a3'] = [int(a3run[i] == 'correct') for i in ids]
    n = {k: sum(v) for k, v in ok.items()}
    assert (n['opt'], n['b2'], n['b0'], n['b1'], n['b3'], n['a3']) == (61, 54, 51, 57, 36, 62)
    L, out = ['# VRB-100：作者新版 + 我们的草稿模型\n'], {}
    p = L.append
    rng = random.Random(SEED)
    boot = lambda k: [[rng.randrange(k) for _ in range(k)] for _ in range(B)]
    f = lambda g: f'{g["ratio"]:.3f}（{g["lo"]:.3f}–{g["hi"]:.3f}）'

    p('## 准确率（主要；判定线在运行前写定）\n')
    d = [100 * (ok['new'][j] - (ok['b2'][j] + ok['opt'][j]) / 2) for j in range(100)]
    m, h = stt.mean(d), A.T975[99] * stt.stdev(d) / 10
    lo, hi = a3.wilson(n['new'], 100)
    pl = exact_low(ok['new'], [ok['b2'], ok['opt']])
    out['accuracy'] = {'correct': n['new'], 'wilson': [lo, hi], 'reference': (n['b2'] + n['opt']) / 2, 'change_points': m, 'ci': [m - h, m + h], 'exact_p_low': pl, 'verdict': verdict(n['new'])}
    p(f'- **{n["new"]}/100**（Wilson 95% {100 * lo:.0f}–{100 * hi:.0f}%）；对照是 B2 和 B2-opt 合起来的 {n["b2"] + n["opt"]}/200')
    p(f'- 判定（≥ {PASS} 通过，≤ {STOP} 没通过）：**{verdict(n["new"])}**')
    p(f'- 和对照的差：{m:+.1f} 个百分点（95% {m - h:+.1f} 到 {m + h:+.1f}）；如果其实一样准，得到这么低或更低的机会是 {pl:.3f}')
    pf = exact_low(ok['new'], [ok['a3'], ok['b0']])
    out['accuracy']['fp8'] = {'reference': (n['a3'] + n['b0']) / 2, 'exact_p_low': pf}
    p(f'- 只报告：和官方 FP8 两次运行（{n["a3"]} 和 {n["b0"]}，合起来 {n["a3"] + n["b0"]}/200）比，差 {n["new"] - (n["a3"] + n["b0"]) / 2:+.1f}，同样的机会是 {pf:.3f}\n')
    p('| 组 | 答对 | Wilson 95% | 公开 /40 | dev /20 | holdout /40 | 只有新版对 / 只有这组对 | 精确 McNemar p |')
    p('|---|---|---|---|---|---|---|---|')
    for k in ('b0', 'b1', 'b2', 'b3', 'opt', 'new'):
        lo, hi = a3.wilson(n[k], 100)
        x, y = sum(a and not b for a, b in zip(ok['new'], ok[k])), sum(b and not a for a, b in zip(ok['new'], ok[k]))
        out.setdefault('paired', {})[k] = {'only_new': x, 'only_other': y, 'p': a3.mcnemar_p(x, y)}
        p(f'| {NAME[k]} | {n[k]}/100 | {100 * lo:.0f}–{100 * hi:.0f}% | ' + ' | '.join(str(sum(ok[k][j] for j, i in enumerate(ids) if split[i] == s)) for s in ('public', 'dev', 'holdout'))
          + (f' | {x} / {y} | {a3.mcnemar_p(x, y):.3f} |' if k != 'new' else ' | – | – |'))

    for k in X:
        for i in ids:
            X[k][i]['all_tok_s'] = X[k][i]['tokens'] / X[k][i]['all_s']
    for base in ('opt', 'b2'):
        p(f'\n## 速度（新版 ÷ {NAME[base]}；逐题比值的几何平均，95% t 区间）\n')
        p('| 题 | tok/s | 变快的题 | 每步更快 | 每步 token | 含首 token 等待的 tok/s |')
        p('|---|---|---|---|---|---|')
        for name, s in sets:
            g = {k: A.geo(X['new'], X[base], s, k, k == 'ms_step') for k in ('tok_s', 'ms_step', 'tok_step', 'all_tok_s')}
            out.setdefault('speed', {}).setdefault(base, {})[f'{len(s)}'] = g
            b = '**' if len(s) == 79 else ''
            p(f'| {name} | {b}{f(g["tok_s"])}{b} | {g["tok_s"]["faster"]}/{len(s)} | {f(g["ms_step"])} | {f(g["tok_step"])} | {f(g["all_tok_s"])} |')
    m = out['speed']['opt']['79']['tok_s']
    chk = {w: {t: (lambda r: r['step_weighted_ms'] / r['phase3_fit_predicts_ms'])(json.loads(q.read_text())['speed_run_b2']) for t in ('before', 'after') for q in [d_ / f'check_{t}.json'] if q.exists()}
           for w, d_ in (('new', root), ('opt', OPT / 'private/p3'))}
    out['machine_checks'] = chk
    c = stt.mean(chk['new'].values()) / stt.mean(chk['opt'].values()) if chk['new'] else 1.0
    fix = any(abs(v - 1) > 0.01 for v in chk['new'].values())
    p(f'\n- 判定：对 B2-opt 的下界 {m["lo"]:.3f} {">" if m["lo"] > 1 else "≤"} 1 → {"确认比 B2-opt 快" if m["lo"] > 1 else "没有确认"}；14 题上量到的 {MEASURED[0]}（{MEASURED[1]}–{MEASURED[2]}）'
      f'{"在区间里 → 一致" if m["lo"] <= MEASURED[0] <= m["hi"] else "高于区间 → 整套题上没达到" if MEASURED[0] > m["hi"] else "低于区间 → 整套题上更快"}')
    p(f'- 机器检查（同一个 B2 的每步时间 ÷ 第三阶段的拟合）：这次 {", ".join(f"{v:.4f}" for v in chk["new"].values()) or "–"}；B2-opt 那次 {", ".join(f"{v:.4f}" for v in chk["opt"].values())}；'
      f'按检查修正后的比值 {m["ratio"] * c:.3f}（{m["lo"] * c:.3f}–{m["hi"] * c:.3f}）{"，**有一次超出 ±1%，主结论用修正后的**" if fix else "，都在 ±1% 以内，主结论不修正"}')
    arms = ('b0', 'b1', 'b2', 'b3', 'opt', 'new')
    p('\n| 整体 tok/s（token 之和 ÷ 生成时间之和） | ' + ' | '.join(NAME[k] for k in arms) + ' | 新版 ÷ B2-opt（95%，按题重抽样） |')
    p('|---|' + '---|' * (len(arms) + 1))
    for name, s in sets:
        v = {k: sum(X[k][i]['tokens'] for i in s) / sum(X[k][i]['gen_s'] for i in s) for k in arms}
        bs = []
        for z in boot(len(s)):
            q = [sum(X[k][s[j]][w] for j in z) for k, w in (('new', 'tokens'), ('new', 'gen_s'), ('opt', 'tokens'), ('opt', 'gen_s'))]
            bs.append(q[0] / q[1] / (q[2] / q[3]))
        lo, hi = ap.pctl(bs)
        out.setdefault('pooled', {})[f'{len(s)}'] = {**v, 'ratio': v['new'] / v['opt'], 'lo': lo, 'hi': hi}
        p(f'| {name} | ' + ' | '.join(f'{v[k]:.1f}' for k in arms) + f' | {v["new"] / v["opt"]:.3f}（{lo:.3f}–{hi:.3f}） |')

    p('\n## 每步的时间（服务日志，约 10 秒一个窗口，按步平均；固定 + 每个草稿 + 上下文）\n')
    p('| 组 | 题 | 窗口 | 毫秒/步 | 验证的草稿/步 | 固定 ms | 每个草稿 ms | 每 10 万 token ms | 折算到 3.9 个草稿、5 万 token |')
    p('|---|---|---|---|---|---|---|---|---|')
    fits = {}
    for k, r0, b in (('opt', OPT / 'private/p3', 'b2'), ('new', root, label)):
        best = spec_p4.scored(r0, b)
        if not A.windows(best):
            p(f'| {NAME[k]} | 日志里没有投机解码的统计 |')
            continue
        for name, s in sets[:1] + sets[4:]:
            z = A.steps(best, set(s))
            fits[k] = [z['fixed_ms'], z['ms_per_draft'], z['ms_per_100k']]
            z['at_3.9_50k'] = z['fixed_ms'] + 3.9 * z['ms_per_draft'] + 0.5 * z['ms_per_100k']
            out.setdefault('steps', {})[f'{k} {len(s)}'] = z
            p(f'| {NAME[k]} | {name} | {z["windows"]} | {z["ms_step"]:.2f} | {z["drafts_step"]:.2f} | {z["fixed_ms"]:.2f} | {z["ms_per_draft"]:.2f} | {z["ms_per_100k"]:.2f} | {z["at_3.9_50k"]:.2f} |')
    if 'new' in fits:
        out['segments'] = segments(spec_p4.scored(root, label), fits['new'])
        p('\n- 各段的每步时间和整体拟合差：' + '，'.join(f'{k[3:]} {100 * v["step_vs_fit"]:+.2f}%' for k, v in out['segments'].items())
          + f'；同时在跑的请求最多 {max(v["running_max"] for v in out["segments"].values())} 个，排队最多 {max(v["waiting_max"] for v in out["segments"].values())} 个')

    p('\n## 按回答位置的速度（没训练过的 79 题；从每个位置起 4,096 个 token，写到那里的回答取中位数）\n')
    p('| 组 | ' + ' | '.join(f'{x // 1024}K 起' for x in POS) + ' |')
    p('|---|' + '---|' * len(POS))
    for k in ('b0', 'b2', 'opt', 'new'):
        cells = []
        for x in POS:
            v = []
            for i in fresh:
                tl, _ = ap.token_timeline(D[k]['final'][i])
                a, b = ap.interp(tl, x), ap.interp(tl, x + 4096)
                if a is not None and b is not None and b > a:
                    v.append(4096 / (b - a))
            cells.append(f'{stt.median(v):.1f}（{len(v)}）' if v else '–')
        p(f'| {NAME[k]} | ' + ' | '.join(cells) + ' |')

    p('\n## 每答对一题的时间（只报告；含答对数和长度的运气）\n')
    p('| 组 | 正式耗时 h | 每答对一题分钟 | 新版短几倍（95%，按题重抽样） |')
    p('|---|---|---|---|')
    sm, T = boot(100), {k: [D[k]['formal'][i] for i in ids] for k in arms}
    for k in arms:
        M = sum(T[k]) / 60 / n[k]
        v = []
        for z in sm if k != 'new' else ():
            ka, kb, ta, tb = sum(ok[k][j] for j in z), sum(ok['new'][j] for j in z), sum(T[k][j] for j in z), sum(T['new'][j] for j in z)
            v.append(ta * kb / (ka * tb) if ka and tb else math.inf)
        e = (sum(T[k]) * n['new'] / (n[k] * sum(T['new'])), *ap.pctl(v)) if v else None
        out.setdefault('time', {})[k] = {'hours': sum(T[k]) / 3600, 'min_per_correct': M, 'new_shorter_by': e}
        p(f'| {NAME[k]} | {sum(T[k]) / 3600:.2f} | {M:.2f} | ' + (f'{e[0]:.2f}（{e[1]:.2f}–{e[2]:.2f}） |' if e else '– |'))

    p('\n## 回答（只报告）\n')
    lens = {f'{a}/{b}': A.geo(X[a], X[b], ids, 'tokens') for a, b in (('new', 'opt'), ('new', 'b2'), ('opt', 'b2'))}
    out['length_ratio'] = lens
    p('- 输出长度，逐题比值的几何平均：新版 ÷ B2-opt ' + f(lens['new/opt']) + '；新版 ÷ B2 ' + f(lens['new/b2']) + '；对照 B2-opt ÷ B2（同一个分布）' + f(lens['opt/b2']) + '\n')
    p('| 组 | 平均输出 token | 中位数 | 写满窗口 | 答错 F01 | 格式 F05 | 空答案 F04 | 出错 F03/F06 | 循环检测触发 | GPU kJ / 答对 | 重启 | 首次请求成功 | '
      + ' | '.join(f'写到 {a // 1024}K–{b // 1024}K' if b < 10 ** 9 else f'{a // 1024}K 以上' for a, b in BINS) + ' |')
    p('|---|' + '---|' * (11 + len(BINS)))
    for k in arms:
        fin, code, loops = D[k]['final'], Counter(), 0
        for i, r in fin.items():
            c = av.failure_code(r, D[k]['status'][i])
            code[c[:3] if c else 'ok'] += 1
            loops += a3.loop_fired(((r.get('reasoning') or '') + (r.get('answer') or ''))[-60000:], step=2048)
        tk = [r['completion_tokens'] for r in fin.values()]
        ej = sum(r.get('energy_j_overlapping') or 0 for rs in D[k]['attempts'].values() for r in rs)
        fa = sum(z.get('first_attempt_ok', 0) for z in D[k]['segs']) - sum(1 for z in D[k]['resumes'] if z['failed'] and z['rerun_first_ok'])
        full = sum(r['finish'] == 'length' for r in fin.values())
        bins = [[ok[k][j] for j, i in enumerate(ids) if a <= fin[i]['completion_tokens'] < b] for a, b in BINS]
        out.setdefault('replies', {})[k] = {'mean': stt.mean(tk), 'median': stt.median(tk), 'full_window': full, **code, 'loops': loops, 'restarts': sum(len(z['restarts']) for z in D[k]['segs']), 'first_ok': fa}
        p(f'| {NAME[k]} | {stt.mean(tk):,.0f} | {stt.median(tk):,.0f} | {full} | {code["F01"]} | {code["F05"]} | {code["F04"]} | {code["F03"] + code["F06"]} | {loops} | '
          f'{ej / 1000 / n[k]:.1f} | {sum(len(z["restarts"]) for z in D[k]["segs"])} | {fa}/100 | ' + ' | '.join(f'{sum(x)}/{len(x)}' for x in bins) + ' |')
    sg = D['new']['segs']
    low = []
    for z in sg:
        q = root / f'{label}_{z["block"]}{"r" if z.get("resume_of") else ""}' / 'monitor.csv'
        r = [x.split(',') for x in q.read_text().splitlines()]
        low += [float(x[r[0].index('mem_avail_gib')]) for x in r[1:] if x[r[0].index('mem_avail_gib')]]
    out['memory'] = {'after_load_gib': [z['boot']['mem_after_load_gib'] for z in sg], 'lowest_gib': min(low)}
    p(f'\n- 各段的启动秒数 {[z["boot"]["startup_s"] for z in sg]}，加载后可用内存 {[z["boot"]["mem_after_load_gib"] for z in sg]} GiB，最低 {min(low):.2f} GiB；断网检查 {sum(z["boot"]["egress"]["isolated"] for z in sg)}/{len(sg)} 通过')
    o = root / 'combined' if root.resolve() == (HERE / 'private/p3').resolve() else HERE / 'private/test'
    o.mkdir(parents=True, exist_ok=True)
    (o / f'summary_{label}.md').write_text('\n'.join(L) + '\n')
    (o / f'summary_{label}.json').write_text(json.dumps(out, indent=1))
    print('\n'.join(L))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / 'private/p3', sys.argv[2] if len(sys.argv) > 2 else 'b2')
