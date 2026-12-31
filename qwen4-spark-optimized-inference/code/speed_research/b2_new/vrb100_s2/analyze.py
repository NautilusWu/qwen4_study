"""Second VRB-100 run of the new version, and both runs together (PLAN.md). Ids, counts and numbers only.   python3 analyze.py [root of the second run]
Writes <root>/combined/summary_b2.{md,json} (the first run's analysis on this run, unchanged) and summary_s2.{md,json} (the locked rules, both runs).
Test: python3 analyze.py ../../../b2_opt/vrb100/private/p3 takes B2-opt's run as "the second run" (writes to private/test)."""
import importlib.util
import json
import math
import random
import statistics as stt
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sp = importlib.util.spec_from_file_location('vrb_new', HERE.parent / 'vrb100/analyze.py')
N = importlib.util.module_from_spec(sp)
sp.loader.exec_module(N)                                     # the first run's locked analysis
A, ap, av, a3, P4, OPT, FIRST = N.A, N.ap, N.av, N.a3, N.P4, N.OPT, N.HERE / 'private/p3'
FILL, CLEAR, PASS = 6, 2, 105                                # PLAN.md: filled windows in the second run; correct answers of both runs (of 200)
B, SEED = 20000, 2026


def tail(k, n, p):
    return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def exact_low2(new, ref):
    """P(two new runs together get this many or fewer right) if each item's four results were dealt at random, two to the new version and two to the reference."""
    f, obs = [1.0], 0
    for i in range(100):
        x, t = new[0][i] + new[1][i], new[0][i] + new[1][i] + ref[0][i] + ref[1][i]
        obs += x
        q = [math.comb(t, k) * math.comb(4 - t, 2 - k) / 6 if k <= t and 2 - k <= 4 - t else 0 for k in range(3)]
        f = [sum(f[j - k] * q[k] for k in range(3) if 0 <= j - k < len(f)) for j in range(len(f) + 2)]
    return sum(f[:obs + 1])


def main(root):
    root = Path(root).resolve()
    own = root == (HERE / 'private/p3').resolve()
    N.HERE = HERE
    N.main(root, 'b2')                                       # the single-run tables
    ids = sorted(r['id'] for r in ap.run_e3.load_rows())
    fresh = [i for i in ids if i not in A.TRAINED]
    D = {'n1': ap.load(FIRST, 'b2'), 'n2': ap.load(root, 'b2'), 'opt': ap.load(OPT / 'private/p3', 'b2'), 'b2': ap.load(P4 / 'private/p3', 'b2'), 'b0': ap.load(P4 / 'private/p3', 'b0')}
    ok = {k: [int(v['status'][i] == 'correct') for i in ids] for k, v in D.items()}
    a3run = av.scores(ap.A3_Q4)[0]
    ok['a3'] = [int(a3run[i] == 'correct') for i in ids]
    full = {k: {i for i in ids if v['final'][i]['finish'] == 'length'} for k, v in D.items()}
    T = {k: [v['formal'][i] / 3600 for i in ids] for k, v in D.items()}
    X = {k: A.items(v, ids) for k, v in D.items()}
    L, out = ['# 新版的第二遍，以及两遍合起来\n'], {}
    p = L.append

    k, ref = len(full['n2']), len(full['b2'] | set()) + len(full['opt'])
    q = tail(k, k + ref, 1 / 3)
    v = '确认：比 B2 和 B2-opt 更容易写满窗口' if k >= FILL else '没有重现' if k <= CLEAR else '分不清'
    out['filled'] = {'second': sorted(full['n2']), 'first': sorted(full['n1']), 'both': sorted(full['n1'] & full['n2']), 'reference_of_200': ref, 'p_second_alone': q, 'verdict': v}
    p('## 写满窗口（主要；判定线在运行前写定）\n')
    p(f'- 第二遍 **{k}/100**；第一遍 {len(full["n1"])}/100；对照 B2 和 B2-opt 合起来 {ref}/200。只用第二遍和对照比：如果其实一样，出现这么多或更多的机会是 {q:.3f}')
    p(f'- 判定（≥ {FILL} 确认，≤ {CLEAR} 没有重现）：**{v}**')
    p(f'- 两遍都写满的题：{", ".join(i[4:] for i in sorted(full["n1"] & full["n2"])) or "没有"}；第二遍写满的题：{", ".join(i[4:] for i in sorted(full["n2"])) or "没有"}\n')

    s1, s2 = sum(ok['n1']), sum(ok['n2'])
    K = s1 + s2
    d = [100 * ((ok['n1'][j] + ok['n2'][j]) - (ok['b2'][j] + ok['opt'][j])) / 2 for j in range(100)]
    m, h = stt.mean(d), A.T975[99] * stt.stdev(d) / 10
    pl = exact_low2((ok['n1'], ok['n2']), (ok['b2'], ok['opt']))
    e = [100 * ((ok['n1'][j] + ok['n2'][j]) - (ok['a3'][j] + ok['b0'][j])) / 2 for j in range(100)]
    m0, h0 = stt.mean(e), A.T975[99] * stt.stdev(e) / 10
    v = '通过' if K >= PASS else '没通过'
    out['accuracy'] = {'first': s1, 'second': s2, 'both_of_200': K, 'reference_of_200': sum(ok['b2']) + sum(ok['opt']), 'change_points': m, 'ci': [m - h, m + h], 'exact_p_low': pl, 'verdict': v,
                       'against_fp8': {'change_points': m0, 'ci': [m0 - h0, m0 + h0], 'exact_p_low': exact_low2((ok['n1'], ok['n2']), (ok['a3'], ok['b0']))},
                       'items_that_differ_between_the_two_runs': sum(a != b for a, b in zip(ok['n1'], ok['n2']))}
    p('## 准确率（两遍合起来）\n')
    p(f'- 第二遍 **{s2}/100**，第一遍 {s1}/100，合起来 **{K}/200**；对照 B2 和 B2-opt {out["accuracy"]["reference_of_200"]}/200')
    p(f'- 判定（≥ {PASS} 通过）：**{v}**')
    p(f'- 和对照的差 {m:+.1f} 个百分点（95% {m - h:+.1f} 到 {m + h:+.1f}）；如果其实一样准，得到这么低或更低的机会是 {pl:.3f}')
    p(f'- 只报告：和官方 FP8 两次（{sum(ok["a3"]) + sum(ok["b0"])}/200）比 {m0:+.1f}（{m0 - h0:+.1f} 到 {m0 + h0:+.1f}）；新版两遍有 {out["accuracy"]["items_that_differ_between_the_two_runs"]} 题对错不同\n')

    p('## 速度（只报告；两遍先按题取平均，再对题取几何平均）\n')
    p('| 题 | 新版 ÷ B2-opt | 每步更快 | 每步 token | 第二遍 ÷ 第一遍 |')
    p('|---|---|---|---|---|')
    both = {i: {w: math.sqrt(X['n1'][i][w] * X['n2'][i][w]) for w in ('tok_s', 'ms_step', 'tok_step')} for i in ids}
    A.T975.update({n: 1.99 for n in range(60, 99) if n not in A.T975})
    f = lambda g: f'{g["ratio"]:.3f}（{g["lo"]:.3f}–{g["hi"]:.3f}）'
    clean = [i for i in fresh if not any(i in full[w] for w in ('n1', 'n2', 'opt'))]
    for name, s in (('没训练过的 79 题', fresh), ('再去掉三次里有写满的题', clean)):
        g = {w: A.geo(both, X['opt'], s, w, w == 'ms_step') for w in ('tok_s', 'ms_step', 'tok_step')}
        g['second_first'] = A.geo(X['n2'], X['n1'], s, 'tok_s')
        pool = {w: sum(X[w][i]['tokens'] for i in s) / sum(X[w][i]['gen_s'] for i in s) for w in ('n1', 'n2', 'opt', 'b2')}
        out.setdefault('speed', {})[str(len(s)) if s is fresh else 'without_filled'] = {**g, 'pooled': pool, 'n': len(s)}
        p(f'| {name}（{len(s)}） | **{f(g["tok_s"])}** | {f(g["ms_step"])} | {f(g["tok_step"])} | {f(g["second_first"])} |')
    p('')
    for name, z in out['speed'].items():
        p(f'- 整体 tok/s（{name}）：' + '，'.join(f'{n} {z["pooled"][w]:.1f}' for w, n in (('n1', '第一遍'), ('n2', '第二遍'), ('opt', 'B2-opt'), ('b2', 'B2'))))

    p('\n## 每答对一题的时间（只报告）\n')
    rng = random.Random(SEED)
    sm = [[rng.randrange(100) for _ in range(100)] for _ in range(B)]
    G = {'新版两遍': ('n1', 'n2'), 'B2-opt': ('opt',), 'B2 和 B2-opt': ('b2', 'opt'), '官方 FP8（单路那次）': ('b0',)}
    per = lambda g, z: 60 * sum(T[w][j] for w in g for j in z) / max(1, sum(ok[w][j] for w in g for j in z))
    for name, g in G.items():
        x = per(g, range(100))
        out.setdefault('minutes_per_correct', {})[name] = x
        if name == '新版两遍':
            p(f'- {name}：{x:.2f} 分钟（{sum(sum(T[w]) for w in g):.2f} 小时 ÷ {sum(sum(ok[w]) for w in g)}）')
            continue
        lo, hi = ap.pctl([per(g, z) / per(('n1', 'n2'), z) for z in sm])
        out.setdefault('new_shorter_by', {})[name] = [x / per(('n1', 'n2'), range(100)), lo, hi]
        p(f'- {name}：{x:.2f} 分钟；新版短几倍：{x / per(("n1", "n2"), range(100)):.2f}（{lo:.2f}–{hi:.2f}）')
    o = root / 'combined' if own else HERE / 'private/test'
    o.mkdir(parents=True, exist_ok=True)
    (o / 'summary_s2.md').write_text('\n'.join(L) + '\n')
    (o / 'summary_s2.json').write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print('\n'.join(L))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / 'private/p3')
