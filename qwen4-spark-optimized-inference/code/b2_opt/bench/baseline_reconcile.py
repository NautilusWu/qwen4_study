"""Why 23.09 ms (Phase 3) and 24.17 ms (small tests) for the same B2? Existing records only, no GPU. Numbers only.
1. Phase 3 windows (10 s of the server log inside one reply): ms per step ~ drafted rows + context position.
2. The small tests' plain runs, the same two terms, plus the two ways of averaging.
3. If given, the plain B2 starts of the finalization's speed run: does the Phase 3 fit predict them too?
  python3 baseline_reconcile.py [out.json] [results/speed]"""
import json
import statistics as stt
import sys
from datetime import datetime, timezone
from pathlib import Path

P4 = Path(__file__).resolve().parents[2] / 'optimized_inference'
SRV = Path(__file__).resolve().parents[2] / 'speed_research/ops_next/small_tests/results/srv'
sys.path.insert(0, str(P4 / 'p3'))
import spec_p4  # noqa: E402


def wls(X, y, w):
    """Weighted least squares by the normal equations."""
    k = len(X[0])
    A = [[sum(q * r[i] * r[j] for r, q in zip(X, w)) for j in range(k)] + [sum(q * r[i] * v for r, v, q in zip(X, y, w))] for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda j: abs(A[j][i]))
        A[i], A[p] = A[p], A[i]
        for j in range(k):
            if j != i:
                f = A[j][i] / A[i][i]
                A[j] = [a - f * b for a, b in zip(A[j], A[i])]
    return [A[i][k] / A[i][i] for i in range(k)]


best = spec_p4.scored(P4 / 'private/p3', 'b2')
wins = {}
for d, r in best.values():
    wins.setdefault(d, []).append((r['t_sent_wall'] + r['t_first'], r['t_sent_wall'] + r['t_end'], r['prompt_tokens'], r['completion_tokens']))
R = []                                                      # steps, ms per step, drafted, accepted, position
for d, ws in wins.items():
    for f in sorted(d.glob('server*.log')):
        prev = None
        for raw in open(f, errors='replace'):
            m = spec_p4.LINE.search(spec_p4.ANSI.sub('', raw)) if 'SpecDecoding' in raw else None
            if not m:
                continue
            mo, dd, hh, mi, ss = map(int, m.groups()[:5])
            t = datetime(2026, mo, dd, hh, mi, ss, tzinfo=timezone.utc).timestamp()
            dt, prev = (t - prev if prev else None), t
            w = next((w for w in ws if dt and w[0] < t - dt - 1 and t + 1 < w[1]), None)
            mal, acc, dra = float(m.group(6)), int(m.group(7)), int(m.group(8))
            if not w or not 9 <= dt <= 11 or mal <= 1.02:
                continue
            n = acc / (mal - 1)
            pos = w[2] + w[3] * (t - dt / 2 - w[0]) / (w[1] - w[0])      # tokens in context, linear in time within the reply
            R.append((n, 1000 * dt / n, dra / n, acc / n, pos))
S = sum(r[0] for r in R)
avg = lambda i: sum(r[0] * r[i] for r in R) / S
P3 = {'windows': len(R), 'steps': S, 'ms_per_step': avg(1), 'drafted': avg(2), 'tokens_per_step': 1 + avg(3), 'mean_position': avg(4),
      'position_p50': stt.median(r[4] for r in R), 'position_p90': stt.quantiles([r[4] for r in R], n=10)[-1]}
# chunk method on the same replies: one streamed chunk = one step
C = sum(r['n_chunks'] - 1 for _, r in best.values())
P3['ms_per_chunk_all_replies'] = 1000 * sum(r['t_last'] - r['t_first'] for _, r in best.values()) / C
P3['tokens_per_chunk_all_replies'] = sum(r['completion_tokens'] for _, r in best.values()) / C
co = wls([(1.0, r[2], r[4] / 1e5) for r in R], [r[1] for r in R], [r[0] for r in R])
f = lambda d, p: co[0] + co[1] * d + co[2] * p / 1e5
out = {'phase3': P3, 'fit': {'base_ms': co[0], 'ms_per_draft': co[1], 'ms_per_100k_tokens': co[2],
                             'residual_rms_ms': (sum(r[0] * (r[1] - f(r[2], r[4])) ** 2 for r in R) / S) ** .5}}
x = [json.loads(line) for n in ('plain-a', 'plain-b') for line in open(SRV / n / 'requests.jsonl')]
st = [v['stats']['steps'] for v in x]
sw = lambda g: sum(a * g(v) for a, v in zip(st, x)) / sum(st)
dr = lambda v: v['spec']['draft_tokens'] / v['spec']['drafts']
q = out['small_tests_plain'] = {
    'requests': len(x), 'steps': sum(st), 'mean_over_requests_ms': stt.mean(v['stats']['ms_per_step'] for v in x),
    'step_weighted_ms': sw(lambda v: v['stats']['ms_per_step']), 'drafted_step_weighted': sw(dr), 'position_step_weighted': sw(lambda v: v['pos'] + 750),
    'tokens_per_step': sw(lambda v: v['stats']['tokens_per_step']), 'phase3_fit_predicts_ms': sw(lambda v: f(dr(v), v['pos'] + 750))}
a = co[1] * (q['drafted_step_weighted'] - P3['drafted'])
b = co[2] * (q['position_step_weighted'] - P3['mean_position']) / 1e5
e = q['mean_over_requests_ms'] - q['step_weighted_ms']
out['bridge_ms'] = {'phase 3': P3['ms_per_step'], '+ more drafts per step': a, '+ longer contexts': b, '+ averaging requests equally, not steps': e,
                    '+ left over': q['mean_over_requests_ms'] - P3['ms_per_step'] - a - b - e, '= small tests': q['mean_over_requests_ms']}
if len(sys.argv) > 2:
    x = [json.loads(line) for p in sorted(Path(sys.argv[2]).glob('*-b2/requests.jsonl')) for line in open(p)]
    dt, st = (lambda r: 1000 * (r['total_s'] - r['ttft_s'])), sum(r['steps'] for r in x)
    out['speed_run_b2'] = {'requests': len(x), 'steps': st, 'step_weighted_ms': sum(map(dt, x)) / st, 'mean_over_requests_ms': stt.mean(dt(r) / r['steps'] for r in x),
                           'drafted_step_weighted': sum(r['drafts_verified'] for r in x) / st, 'position_step_weighted': sum(r['steps'] * (r['pos'] + r['tokens'] / 2) for r in x) / st,
                           'phase3_fit_predicts_ms': sum(r['steps'] * f(r['drafts_verified'] / r['steps'], r['pos'] + r['tokens'] / 2) for r in x) / st}
print(json.dumps(out, indent=1))
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
