"""VRB-100 with B2-opt against Phase 3's B2, B0 and B1 (PLAN.md). Ids, counts and numbers only, never task or reply text.
  python3 analyze.py [root] [label]       B2-opt's records: <root>/<label>_Q1..Q4 and <root>/combined/<label>; default private/p3 b2
Writes <root>/combined/summary_<label>.{md,json}. Tests: Phase 3's own folder as <root> with label b2 (every ratio is 1) or b1 (known ratios)."""
import json
import math
import random
import statistics as stt
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
P4 = Path(__file__).resolve().parents[2] / 'optimized_inference'
sys.path.insert(0, str(P4 / 'p3'))
import analyze_p4 as ap  # noqa: E402  (Phase 3's locked analysis: load, token_timeline, interp, pctl, av, a3)
import spec_p4  # noqa: E402
av, a3 = ap.av, ap.a3
TRAINED = {f'VRB-P{i}' for i in '001 002 004 005 009 011 012 013 016 017 018 021 022 025 026 027 029 033 034 035 037'.split()}
T975 = {18: 2.1009, 20: 2.0860, 59: 2.0010, 78: 1.9908, 99: 1.9842}
PREDICTED, B, SEED = (1.17, 1.14, 1.20), 20000, 2026
POS = [4096, 16384, 32768, 65536, 131072]


def items(D, ids):
    """Per item: tokens per second, ms per step, tokens per step (one streamed chunk = one verify step), seconds from first to last token."""
    o = {}
    for i in ids:
        r = D['final'][i]
        n, c, t = r['completion_tokens'] - 1, r['n_chunks'] - 1, r['t_last'] - r['t_first']
        assert c >= 3
        o[i] = {'tok_s': n / t, 'ms_step': 1000 * t / c, 'tok_step': n / c, 'tokens': r['completion_tokens'], 'gen_s': t, 'all_s': r['t_end']}
    return o


def geo(new, old, ids, key, inverse=False):
    """Geometric mean of the per-item ratios new/old with a 95% t interval over the items."""
    x = [math.log(new[i][key] / old[i][key]) * (-1 if inverse else 1) for i in ids]
    m, h = stt.mean(x), T975[len(x) - 1] * stt.stdev(x) / len(x) ** .5
    return {'ratio': math.exp(m), 'lo': math.exp(m - h), 'hi': math.exp(m + h), 'n': len(x), 'faster': sum(v > 0 for v in x)}


def windows(best):
    """(steps, ms per step, verified drafts per step, context position) of every ~10 s log window inside one scored reply (as bench/baseline_reconcile.py)."""
    wins, R = {}, []
    for d, r in best.values():
        wins.setdefault(d, []).append((r['t_sent_wall'] + r['t_first'], r['t_sent_wall'] + r['t_end'], r['prompt_tokens'], r['completion_tokens'], r['id']))
    for d, ws in wins.items():
        for f in sorted(d.glob('server*.log')):
            prev = None
            for raw in open(f, errors='replace'):
                m = spec_p4.LINE.search(spec_p4.ANSI.sub('', raw)) if 'SpecDecoding' in raw else None
                if not m:
                    continue
                t = datetime(2026, *map(int, m.groups()[:5]), tzinfo=timezone.utc).timestamp()
                dt, prev = (t - prev if prev else None), t
                w = next((w for w in ws if dt and w[0] < t - dt - 1 and t + 1 < w[1]), None)
                mal, acc, dra = float(m.group(6)), int(m.group(7)), int(m.group(8))
                if w and 9 <= dt <= 11 and mal > 1.02:
                    n = acc / (mal - 1)
                    R.append((n, 1000 * dt / n, dra / n, w[2] + w[3] * (t - dt / 2 - w[0]) / (w[1] - w[0]), w[4]))
    return R


def wls(X, y, w):
    k = len(X[0])
    A = [[sum(q * r[i] * r[j] for r, q in zip(X, w)) for j in range(k)] + [sum(q * r[i] * v for r, v, q in zip(X, y, w))] for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda j: abs(A[j][i])); A[i], A[p] = A[p], A[i]
        for j in range(k):
            if j != i:
                f = A[j][i] / A[i][i]; A[j] = [a - f * b for a, b in zip(A[j], A[i])]
    return [A[i][k] / A[i][i] for i in range(k)]


def steps(best, ids):
    R = [r for r in windows(best) if r[4] in ids]
    S = sum(r[0] for r in R)
    c = wls([(1.0, r[2], r[3] / 1e5) for r in R], [r[1] for r in R], [r[0] for r in R])
    return {'windows': len(R), 'ms_step': sum(r[0] * r[1] for r in R) / S, 'drafts_step': sum(r[0] * r[2] for r in R) / S, 'fixed_ms': c[0], 'ms_per_draft': c[1], 'ms_per_100k': c[2]}


def main(root, label):
    root, p3 = Path(root), P4 / 'private/p3'
    rows = ap.run_e3.load_rows()
    ids = sorted(r['id'] for r in rows)
    split = {r['id']: r['split'] for r in rows}
    fresh = [i for i in ids if i not in TRAINED]
    sets = [('主要：没训练过的 79 题', fresh), ('其中 60 道私有题', [i for i in fresh if split[i] != 'public']), ('其中 19 道公开题', [i for i in fresh if split[i] == 'public']),
            ('训练过的 21 题（虚高，只作对照）', sorted(TRAINED)), ('全部 100 题（混了训练过的）', ids)]
    assert [len(x) for _, x in sets] == [79, 60, 19, 21, 100]
    D = {'opt': ap.load(root, label), **{b: ap.load(p3, b) for b in ('b2', 'b0', 'b1')}}
    for k, v in D.items():
        assert len(v['final']) == len(v['formal']) == len(v['status']) == 100, (k, len(v['final']), len(v['formal']), len(v['status']))
    X = {k: items(v, ids) for k, v in D.items()}
    ok = {k: {i: v['status'][i] == 'correct' for i in ids} for k, v in D.items()}
    L, out = ['# VRB-100：B2-opt 对第三阶段\n'], {}
    p = L.append
    rng = random.Random(SEED)
    boot = lambda n: [[rng.randrange(n) for _ in range(n)] for _ in range(B)]

    p('## 速度（B2-opt ÷ B2；逐题比值的几何平均，95% t 区间）\n')
    p('| 题 | tok/s | 变快的题 | 每步更快（B2 ÷ B2-opt） | 每步 token | 含首 token 等待的 tok/s |')
    p('|---|---|---|---|---|---|')
    f = lambda g: f'{g["ratio"]:.3f}（{g["lo"]:.3f}–{g["hi"]:.3f}）'
    for k in X:
        for i in ids:
            X[k][i]['all_tok_s'] = X[k][i]['tokens'] / X[k][i]['all_s']
    for name, s in sets:
        g = {k: geo(X['opt'], X['b2'], s, k, k == 'ms_step') for k in ('tok_s', 'ms_step', 'tok_step', 'all_tok_s')}
        out.setdefault('speed', {})[f'{len(s)}'] = g
        p(f'| {name} | {"**" if len(s) == 79 else ""}{f(g["tok_s"])}{"**" if len(s) == 79 else ""} | {g["tok_s"]["faster"]}/{len(s)} | {f(g["ms_step"])} | {f(g["tok_step"])} | {f(g["all_tok_s"])} |')
    m = out['speed']['79']['tok_s']
    p(f'\n- 判定：下界 {m["lo"]:.3f} {">" if m["lo"] > 1 else "≤"} 1 → {"确认比 B2 快" if m["lo"] > 1 else "没有确认"}；推算 {PREDICTED[0]}（{PREDICTED[1]}–{PREDICTED[2]}）'
      f'{"在区间里 → 和推算一致" if m["lo"] <= PREDICTED[0] <= m["hi"] else "高于区间 → 没达到推算" if PREDICTED[0] > m["hi"] else "低于区间 → 比推算快"}')
    p('\n| 整体（token 之和 ÷ 生成时间之和） | B0 | B1 | B2 | B2-opt | B2-opt ÷ B2（95%，按题重抽样） |')
    p('|---|---|---|---|---|---|')
    for name, s in sets:
        v = {k: sum(X[k][i]['tokens'] for i in s) / sum(X[k][i]['gen_s'] for i in s) for k in X}
        bs = []
        for z in boot(len(s)):
            q = [sum(X[k][s[j]][w] for j in z) for k, w in (('opt', 'tokens'), ('opt', 'gen_s'), ('b2', 'tokens'), ('b2', 'gen_s'))]
            bs.append(q[0] / q[1] / (q[2] / q[3]))
        lo, hi = ap.pctl(bs)
        out.setdefault('pooled', {})[f'{len(s)}'] = {**v, 'ratio': v['opt'] / v['b2'], 'lo': lo, 'hi': hi}
        p(f'| {name} | {v["b0"]:.1f} | {v["b1"]:.1f} | {v["b2"]:.1f} | **{v["opt"]:.1f}** | {v["opt"] / v["b2"]:.3f}（{lo:.3f}–{hi:.3f}） |')

    p('\n## 每步的时间（服务日志，约 10 秒一个窗口，按步平均；固定 + 每个草稿 + 上下文）\n')
    p('| 组 | 题 | 窗口 | 毫秒/步 | 验证的草稿/步 | 固定 ms | 每个草稿 ms | 每 10 万 token ms |')
    p('|---|---|---|---|---|---|---|---|')
    for k, r0, b in (('B2', p3, 'b2'), ('B2-opt', root, label)):
        if b in ('b0', 'b1'):
            continue
        best = spec_p4.scored(r0, b)
        for name, s in sets[:1] + sets[3:4]:
            z = steps(best, set(s))
            out.setdefault('steps', {})[f'{k} {len(s)}'] = z
            p(f'| {k} | {name} | {z["windows"]} | {z["ms_step"]:.2f} | {z["drafts_step"]:.2f} | {z["fixed_ms"]:.2f} | {z["ms_per_draft"]:.2f} | {z["ms_per_100k"]:.2f} |')

    p('\n## 按回答位置的速度（没训练过的 79 题；从每个位置起 4,096 个 token，写到那里的回答取中位数）\n')
    p('| 组 | ' + ' | '.join(f'{x // 1024}K 起' for x in POS) + ' |')
    p('|---|' + '---|' * len(POS))
    for k in ('b0', 'b2', 'opt'):
        c = []
        for x in POS:
            v = []
            for i in fresh:
                tl, _ = ap.token_timeline(D[k]['final'][i])
                a, b = ap.interp(tl, x), ap.interp(tl, x + 4096)
                if a is not None and b is not None and b > a:
                    v.append(4096 / (b - a))
            c.append(f'{stt.median(v):.1f}（{len(v)}）' if v else '–')
        p(f'| {k} | ' + ' | '.join(c) + ' |')

    p('\n## 答对数（只报告，不用来判断准确率变没变）\n')
    p('| 组 | 答对 | Wilson 95% | 公开 /40 | dev /20 | holdout /40 | 正式耗时 h | 每答对一题分钟 M |')
    p('|---|---|---|---|---|---|---|---|')
    M = {}
    for k in ('b0', 'b1', 'b2', 'opt'):
        n = sum(ok[k].values())
        lo, hi = a3.wilson(n, 100)
        h = sum(D[k]['formal'].values()) / 3600
        M[k] = 60 * h / n
        out.setdefault('score', {})[k] = {'correct': n, 'hours': h, 'M': M[k]}
        p(f'| {k} | {n}/100 | {100 * lo:.0f}–{100 * hi:.0f}% | ' + ' | '.join(str(sum(ok[k][i] for i in ids if split[i] == s)) for s in ('public', 'dev', 'holdout')) + f' | {h:.2f} | {M[k]:.2f} |')
    p('')
    for k in ('b2', 'b1', 'b0'):
        x, y = sum(ok['opt'][i] and not ok[k][i] for i in ids), sum(ok[k][i] and not ok['opt'][i] for i in ids)
        pv = a3.mcnemar_p(x, y)
        out.setdefault('paired', {})[k] = {'only_opt': x, f'only_{k}': y, 'p': pv}
        p(f'- 对 {k}：只有 B2-opt 对 {x}，只有 {k} 对 {y}，精确 McNemar p = {pv:.3f}')
    q = out['paired']['b2']
    alarm = q['p'] < 0.05 and q['only_opt'] < q['only_b2']
    p(f'- 报警线（比 B2 低，而且 p < 0.05）：{"**触发，先查原因**" if alarm else "没有触发"}')
    sm, es = boot(100), {}
    for k in ('b0', 'b1', 'b2'):
        v = []
        for z in sm:
            a, b = [[(D[w]['formal'][ids[j]], ok[w][ids[j]]) for j in z] for w in (k, 'opt')]
            ka, kb, ta, tb = sum(c for _, c in a), sum(c for _, c in b), sum(t for t, _ in a), sum(t for t, _ in b)
            v.append(ta * kb / (ka * tb) if ka and tb else math.inf)
        es[k] = (M[k] / M['opt'], *ap.pctl(v))
    out['E'] = es
    p('- 每答对一题的时间，B2-opt 比别的组短几倍（含答对数和长度的运气）：' + '；'.join(f'对 {k} {e[0]:.2f}（{e[1]:.2f}–{e[2]:.2f}）' for k, e in es.items()))

    p('\n## 回答和运行（只报告）\n')
    p('| 组 | 平均输出 token | 中位数 | 写满窗口 | 答错 F01 | 格式 F05 | 空答案 F04 | 出错 F03/F06 | 循环检测触发 | GPU kJ / 答对 | 重启 | 首次请求成功 |')
    p('|---|---|---|---|---|---|---|---|---|---|---|---|')
    for k in ('b0', 'b1', 'b2', 'opt'):
        fin, code, loops = D[k]['final'], Counter(), 0
        for i, r in fin.items():
            c = av.failure_code(r, D[k]['status'][i])
            code[c[:3] if c else 'ok'] += 1
            loops += a3.loop_fired(((r.get('reasoning') or '') + (r.get('answer') or ''))[-60000:], step=2048)
        tk = [r['completion_tokens'] for r in fin.values()]
        ej = sum(r.get('energy_j_overlapping') or 0 for rs in D[k]['attempts'].values() for r in rs)
        fa = sum(z.get('first_attempt_ok', 0) for z in D[k]['segs']) - sum(1 for z in D[k]['resumes'] if z['failed'] and z['rerun_first_ok'])
        p(f'| {k} | {stt.mean(tk):,.0f} | {stt.median(tk):,.0f} | {sum(r["finish"] == "length" for r in fin.values())} | {code["F01"]} | {code["F05"]} | {code["F04"]} | {code["F03"] + code["F06"]} | {loops} | '
          f'{ej / 1000 / out["score"][k]["correct"]:.1f} | {sum(len(z["restarts"]) for z in D[k]["segs"])} | {fa}/100 |')
    sg = D['opt']['segs']
    low = [min(float(x.split(',')[c]) for x in open(root / f'{label}_{q}' / 'monitor.csv').read().splitlines()[1:] if x.split(',')[c]) for q in ap.BLOCKS if (root / f'{label}_{q}' / 'monitor.csv').exists()
           for c in [open(root / f'{label}_{q}' / 'monitor.csv').readline().strip().split(',').index('mem_avail_gib')]]
    p(f'\n- 四段的启动秒数 {[z["boot"]["startup_s"] for z in sg]}，加载后可用内存 {[z["boot"]["mem_after_load_gib"] for z in sg]} GiB，最低 {min(low):.2f} GiB；断网检查 {sum(z["boot"]["egress"]["isolated"] for z in sg)}/{len(sg)} 通过')
    d = root / 'combined'
    (d / f'summary_{label}.md').write_text('\n'.join(L) + '\n')
    (d / f'summary_{label}.json').write_text(json.dumps(out, indent=1))
    print('\n'.join(L))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / 'private/p3', sys.argv[2] if len(sys.argv) > 2 else 'b2')
