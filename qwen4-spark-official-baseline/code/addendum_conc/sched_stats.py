"""vLLM scheduler statistics of one VRB block (addendum A2; numbers only, no text).

  python3 sched_stats.py <block dir> [...]

From the block's server.log (the engine's ~10 s stats lines; both the Python and the Rust frontend formats; the lines
cover the whole server life, i.e. the 2 warm-up requests too) and from the Prometheus counters taken right before
and right after the 100 items (metrics_1_before.txt, metrics_2_after.txt; exactly the run window).
"""
import json
import re
import sys
from pathlib import Path

PAT = re.compile(r'(\d\d-\d\d \d\d:\d\d:\d\d).*?Avg generation (?:tput|throughput): ([\d.]+) toks?(?:ens)?/s, '
                 r'(?:Reqs )?Running: (\d+)(?: reqs)?, Waiting: (\d+).*?GPU KV cache (?:used|usage): ([\d.]+)%')
COUNTERS = ('vllm:num_preemptions_total', 'vllm:generation_tokens_total', 'vllm:prompt_tokens_total',
            'vllm:prefix_cache_queries_total', 'vllm:prefix_cache_hits_total')


def counters(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(errors='replace').splitlines():
        if line.startswith('#'):
            continue
        name = line.split('{', 1)[0].split(' ', 1)[0]
        if name in COUNTERS:
            try:
                out[name] = out.get(name, 0.0) + float(line.rsplit(' ', 1)[1])
            except ValueError:
                pass
    return out


def stats(bd):
    bd = Path(bd)
    rows = []
    log = bd / 'server.log'
    if log.exists():
        for line in log.read_text(errors='replace').splitlines():
            m = PAT.search(line)
            if m:
                t, g, r, w, k = m.groups()
                rows.append((t, float(g), int(r), int(w), float(k)))
    busy = [x for x in rows if x[2] + x[3] > 0]
    nb = len(busy)
    res = {'stats_lines': len(rows), 'busy_lines': nb}
    if nb:
        res.update({
            'mean_running': round(sum(x[2] for x in busy) / nb, 2),
            'max_running': max(x[2] for x in busy),
            'mean_waiting': round(sum(x[3] for x in busy) / nb, 2),
            'pct_waiting_gt0': round(100 * sum(1 for x in busy if x[3] > 0) / nb, 1),
            'pct_kv_ge95': round(100 * sum(1 for x in busy if x[4] >= 95) / nb, 1),
            'mean_gen_tok_s_busy': round(sum(x[1] for x in busy) / nb, 1)})
    a, b = counters(bd / 'metrics_1_before.txt'), counters(bd / 'metrics_2_after.txt')
    for name in COUNTERS:
        if name in a and name in b:
            res[name.split(':', 1)[1] + '_run'] = round(b[name] - a[name])
    q, h = res.get('prefix_cache_queries_total_run'), res.get('prefix_cache_hits_total_run')
    if q:
        res['prefix_hit_pct_run'] = round(100 * h / q, 1)
    return res


if __name__ == '__main__':
    for d in sys.argv[1:]:
        print(d, json.dumps(stats(d)))
