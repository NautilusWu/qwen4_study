"""Addendum A2 summary (see ADDENDUM.md): Qwen3.8-27B VRB-100 with 12 clients (private/run2_conc/q27) against the
main run's 32 clients (private/run1/q27), plus the vLLM scheduler statistics of every VRB block of the baseline
(report-only). Ids, counts and numbers only, never task or reply text.

  python3 analyze_conc.py > ../private/run2_conc/summary.md
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'vrb'))
sys.path.insert(0, str(HERE))
import analyze_vrb as av  # noqa: E402  (load(); av.a3 = analyze_e3: wilson, mcnemar_p)
import sched_stats  # noqa: E402

P = ROOT / 'private'
RUNS = [('q27_c32', P / 'run1', 'q27'), ('q27_c12', P / 'run2_conc', 'q27')]
OTHERS = [('inkling', P / 'run1', 'inkling'), ('fn', P / 'run1_fn_sec', 'fn')]
FASTER, SLOWER = 0.90, 1.10   # locked label thresholds (ADDENDUM.md)


def summary(d):
    rs = list(d['recs'].values())
    corr = {i: d['status'].get(i) == 'correct' for i in d['run']['order']}
    k = sum(corr.values())
    wall = d['info']['run']['makespan_s']
    toks = sum(r['completion_tokens'] for r in rs if isinstance(r.get('completion_tokens'), int))
    t0 = min(r['t_sent_wall'] for r in rs)
    last_start = max(r['t_sent_wall'] for r in rs) - t0
    return {'clients': d['run']['clients'], 'done': len(rs), 'errors': sum(1 for r in rs if r['error']),
            'window_hits': sum(1 for r in rs if r['finish'] == 'length'), 'correct': k, 'corr': corr,
            'wall_s': wall, 'min_per_correct': wall / 60 / k if k else None, 'tokens': toks,
            'tput': toks / wall if wall else None, 'tail_s': wall - last_start, 'sched': sched_stats.stats(d['dir'])}


def fmt(x, nd=2):
    return 'n/a' if x is None else f'{x:.{nd}f}'


def label(r_wall, r_tput):
    if r_wall <= FASTER and r_tput >= SLOWER:
        return '12 并发更快（完成时间 ≤ 0.90 倍，且吞吐 ≥ 1.10 倍）'
    if r_wall >= SLOWER and r_tput <= 1 / SLOWER:
        return '12 并发更慢（完成时间 ≥ 1.10 倍，且吞吐 ≤ 0.91 倍）'
    return '单次运行分不清（两个条件没有同时满足）'


def main():
    out = []
    p = out.append
    data = {}
    for name, root, m in RUNS + OTHERS:
        d = av.load(root, m)
        if d and not d.get('skipped'):
            data[name] = summary(d)
    p('# 补充 A2：27B 按 KV 容量定并发（12）对比主运行（32）\n')
    p('只报告。逐题配对的准确率检验只作参考（预期没有差别）。\n')
    if 'q27_c32' not in data or 'q27_c12' not in data:
        p(f'缺少运行：{sorted(set(n for n, _, _ in RUNS) - set(data))}。不做比较。')
    else:
        a, b = data['q27_c32'], data['q27_c12']
        p('| 运行 | 客户端 | 完成 | 出错 | 写满窗口 | 答对 | Wilson 95% | 墙钟 h | 每答对一题 min | 输出 token | '
          '墙钟吞吐 tok/s | 发完最后一题后的尾部 h |')
        p('|---|---|---|---|---|---|---|---|---|---|---|---|')
        for n, s in (('q27_c32', a), ('q27_c12', b)):
            lo, hi = av.a3.wilson(s['correct'], 100)
            p(f'| {n} | {s["clients"]} | {s["done"]} | {s["errors"]} | {s["window_hits"]} | {s["correct"]}/100 | '
              f'{100 * lo:.1f}–{100 * hi:.1f}% | {s["wall_s"] / 3600:.2f} | {fmt(s["min_per_correct"])} | '
              f'{s["tokens"]:,} | {fmt(s["tput"], 1)} | {s["tail_s"] / 3600:.2f} |')
        r_wall = b['wall_s'] / a['wall_s']
        r_tput = b['tput'] / a['tput']
        r_mpc = (b['min_per_correct'] / a['min_per_correct']) if a['min_per_correct'] and b['min_per_correct'] else None
        p(f'\n- 完成时间比（12 ÷ 32）：{r_wall:.3f}')
        p(f'- 墙钟吞吐比（12 ÷ 32）：{r_tput:.3f}')
        p(f'- 每答对一题时间比（12 ÷ 32）：{fmt(r_mpc, 3)}')
        p(f'- **按锁定规则：{label(r_wall, r_tput)}**')
        ids = [i for i in a['corr'] if i in b['corr']]
        x = sum(1 for i in ids if a['corr'][i] and not b['corr'][i])
        y = sum(1 for i in ids if b['corr'][i] and not a['corr'][i])
        p(f'- 准确率（参考）：只有 32 并发答对 {x} 题，只有 12 并发答对 {y} 题，精确 McNemar p = '
          f'{av.a3.mcnemar_p(x, y):.3f}（配对 {len(ids)} 题）')
    p('\n## 各次 VRB 运行的调度统计（只报告）\n')
    p('server.log 的统计行约每 10 秒一行，包含预热；重算次数、输出 token、前缀命中只算 100 题的运行窗口。\n')
    p('| 运行 | 客户端 | 平均同时生成 | 最多同时生成 | 平均排队 | 有排队的时间 % | KV ≥ 95% 的时间 % | 平均生成 tok/s | '
      '重算（抢占）次数 | 前缀命中 % |')
    p('|---|---|---|---|---|---|---|---|---|---|')
    for n in ('inkling', 'fn', 'q27_c32', 'q27_c12'):
        if n not in data:
            p(f'| {n} | 没有运行 | | | | | | | | |')
            continue
        s, c = data[n], data[n]['sched']
        p(f'| {n} | {s["clients"]} | {c.get("mean_running", "n/a")} | {c.get("max_running", "n/a")} | '
          f'{c.get("mean_waiting", "n/a")} | {c.get("pct_waiting_gt0", "n/a")} | {c.get("pct_kv_ge95", "n/a")} | '
          f'{c.get("mean_gen_tok_s_busy", "n/a")} | {c.get("num_preemptions_total_run", "n/a")} | '
          f'{c.get("prefix_hit_pct_run", "n/a")} |')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
