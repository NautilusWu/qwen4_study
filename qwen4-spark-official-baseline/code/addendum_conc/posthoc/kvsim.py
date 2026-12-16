"""Offline model of vLLM V1 scheduling for the 27B VRB run (numbers only).

Requests: the 100 items of the main 27B run in E3 order, with their real prompt and output token counts.
Scheduler (vLLM V1, FCFS): running requests first (decode needs 1+3 spec tokens; chunked prefill takes the rest of
the 2,048-token step budget); if KV blocks run out, pop the LAST running request (recompute preemption: KV freed,
it goes to the FRONT of the waiting queue and must re-prefill prompt + everything generated so far); waiting
requests are admitted only in steps without preemption. KV = 594,925 tokens in 832-token blocks. Closed loop with
c clients. Step time: max(weights, prefill GEMM) + KV reads of decoding streams + prefill attention.
Constants from stage 0 of the same server: short-context scan (step 0.30 s + 6.25 ms per stream), single stream at
254k (KV read 3.4e-7 s per context token), 128k/254k prompts (prefill 0.682 ms/token + 5.46e-9 s per token-position).
"""
import json
import os
import math
import sys
from collections import deque
from pathlib import Path

B = Path(os.environ.get('Q27_RUN_DIR', 'Q27_RUN_DIR_not_set'))   # results folder of the 27B main run
run = json.loads((B / 'run.json').read_text())
recs = {}
for line in (B / 'block' / 'requests.jsonl').read_text().splitlines():
    r = json.loads(line)
    if r['section'] == 'vrb':
        recs[r['id']] = r
P = [recs[i]['prompt_tokens'] for i in run['order']]
G = [recs[i]['completion_tokens'] for i in run['order']]
BLK = 832


def blocks(n):
    return -(-int(math.ceil(n)) // BLK) * BLK


def simulate(c, C=594925, budget=2048, tau=2.908, spec=3, a=0.682e-3, b=5.46e-9, w0=0.30, w1=0.00625,
             kappa=3.4e-7, max_seqs=32, admit_full=False, ovh=0):
    N = len(P)
    gen = [0.0] * N; comp = [0.0] * N; al = [0] * N; target = [0.0] * N; dec = [False] * N
    waiting, running = deque(), []
    nxt = 0; free = C; t = 0.0; steps = 0; pre = 0; recomp = 0.0; done = 0
    tw_run = tw_kv = t_prefill_extra = 0.0

    def submit():
        nonlocal nxt
        if nxt < N:
            waiting.append(nxt); target[nxt] = P[nxt]; nxt += 1
    for _ in range(min(c, N)):
        submit()
    while done < N:
        bl = budget; preempted = False; sched = []
        pos = 0
        while pos < len(running) and bl > 0:
            i = running[pos]
            k = (1 + spec) if dec[i] else min(target[i] - comp[i], bl)
            need = blocks(comp[i] + k + (spec if dec[i] else 0)) - al[i]
            ok = True
            while need > free:
                v = running.pop()
                free += al[v]; al[v] = 0
                recomp += comp[v]; target[v] = P[v] + gen[v]; comp[v] = 0.0; dec[v] = False
                waiting.appendleft(v); pre += 1; preempted = True
                if v == i:
                    ok = False
                    break
                need = blocks(comp[i] + k + (spec if dec[i] else 0)) - al[i]
            if not ok:
                break
            free -= need; al[i] += need
            sched.append((i, k)); bl -= k; pos += 1
        if not preempted:
            while waiting and bl > 0 and len(running) < max_seqs:
                i = waiting[0]
                k = min(target[i] - comp[i], bl)
                extra = ovh * BLK if al[i] == 0 else 0
                need = blocks(comp[i] + k) - al[i] + extra
                if (blocks(target[i]) - al[i] + extra if admit_full else need) > free:
                    break
                waiting.popleft(); running.append(i)
                free -= need; al[i] += need
                sched.append((i, k)); bl -= k
        n_dec = sum(1 for i, _ in sched if dec[i])
        kv_dec = sum(comp[i] for i, _ in sched if dec[i])
        pk = sum(k for i, k in sched if not dec[i])
        patt = sum(k * (comp[i] + k / 2) for i, k in sched if not dec[i])
        dt = max(w0 + w1 * n_dec, a * (pk + (1 + spec) * n_dec)) + kappa * kv_dec + b * patt
        t_prefill_extra += dt - (w0 + w1 * n_dec + kappa * kv_dec)
        t += dt; steps += 1
        tw_run += len(running) * dt; tw_kv += (C - free) / C * dt
        for i, k in sched:
            if dec[i]:
                gen[i] += tau; comp[i] += tau
                if gen[i] >= G[i]:
                    running.remove(i); free += al[i]; al[i] = 0; done += 1; submit()
            else:
                comp[i] += k
                if comp[i] >= target[i] - 1e-9:
                    dec[i] = True
    return {'c': c, 'hours': t / 3600, 'steps': steps, 'preemptions': pre, 'recompute_Mtok': recomp / 1e6,
            'mean_running': tw_run / t, 'kv_used_pct': 100 * tw_kv / t, 'prefill_share_pct': 100 * t_prefill_extra / t}


if __name__ == '__main__':
    kw = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    for c in map(int, sys.argv[1].split(',')):
        r = simulate(c, **kw)
        print(f"c={r['c']:2d}  {r['hours']:6.2f} h  steps {r['steps']:7d}  preempt {r['preemptions']:5d}  "
              f"recompute {r['recompute_Mtok']:6.1f} M tok  running {r['mean_running']:5.2f}  KV {r['kv_used_pct']:5.1f}%  "
              f"prefill-time share {r['prefill_share_pct']:4.1f}%", flush=True)
