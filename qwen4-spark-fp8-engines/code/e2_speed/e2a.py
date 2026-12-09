"""P1-E2a for one engine (see PLAN.md): try each allowed setting once on the 10 tuning prompts, pick one by the
pre-registered rule, write <out>/selection.json.

  python3 -u e2a.py --engine vllm|sglang --out <dir>

Every setting: one block (warmup W01+T01 at 8,192; tune = the 10 tuning prompts at 32,768; probe-prefill = L-log-32k x3,
16 output tokens), repeat 1, recommended sampling, seed (id, 1), random nonce. Graded after the server has stopped.
Step 1 (both engines): speculative-decoding settings in a fixed order (off, 1, ..., 5[, DFlash2]).
Step 2 (vLLM only): the step-1 pick without --disable-flashinfer-autotune.
Rules (PLAN.md, "E2a"):
  eligible: the server started; warmup + tune had no request error or timeout; the memory guard did not fire;
            MemAvailable after load >= 8 GiB; tune checks >= 6/10 and >= (checks of the same engine's spec-off
            setting) - 3 (the second part only when spec-off itself is eligible).
  score:    geometric mean over the tune requests of the generation speed.
  step 1:   the eligible setting with the highest score; every eligible setting within 2% of it (score >= 0.98 x max)
            is tied, and among the tied ones the one with the fewest proposed tokens per step wins
            (off 0, MTP/NEXTN k = k, DFlash2 = 7).
  step 2:   autotune on is chosen if it is eligible and (score >= 1.02 x the step-1 pick's score, or
            score >= 0.98 x and median probe-prefill speed >= 1.05 x the step-1 pick's); otherwise the recipe default
            (autotune disabled) stays.
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

import e2_block

HERE = Path(__file__).resolve().parent
CONF = HERE / 'configs'
STEP1 = {'vllm': ['e2_vllm_off'] + [f'e2_vllm_mtp{k}' for k in range(1, 6)],
         'sglang': ['e2_sglang_off'] + [f'e2_sglang_nextn{k}' for k in range(1, 6)] + ['e2_sglang_dflash2']}
OFF = {'vllm': 'e2_vllm_off', 'sglang': 'e2_sglang_off'}


def load(name):
    import engines
    return engines.load(CONF / f'{name}.json')


def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def measure(name, out):
    cfg = load(name)
    started, info = e2_block.run(cfg, out / name, 1, ['warmup', 'tune', 'probe-prefill'])
    rows = []
    p = out / name / 'requests.jsonl'
    if p.exists():
        rows = [json.loads(l) for l in p.read_text().splitlines()]
    tune = [r for r in rows if r['section'] == 'tune']
    probe = [r['prefill_tok_s'] for r in rows if r['section'] == 'probe-prefill' and r['prefill_tok_s']]
    errs = sum(1 for r in rows if r['section'] in ('warmup', 'tune') and (r['error'] or r['cancelled']))
    chk = (info.get('checks') or {}).get('tune')
    return {'config': name, 'proposals': cfg['proposals'], 'started': started, 'start_error': info.get('start_error'),
            'n_tune': len(tune), 'errors': errs, 'guard': info.get('guard_fired'),
            'mem_after_load_gib': info.get('mem_after_load_gib'), 'startup_s': (info.get('server') or {}).get('startup_s'),
            'checks': chk, 'score': gmean([r['gen_tok_s'] for r in tune]),
            'prefill_median': statistics.median(probe) if probe else None,
            'cap_hits': sum(r['finish'] == 'length' for r in tune), 'skipped': info.get('skipped')}


def eligible(r, off_checks):
    why = []
    if not r['started']:
        why.append('did not start')
    else:
        if r['n_tune'] != 10:
            why.append(f'{r["n_tune"]}/10 tune requests')
        if r['errors']:
            why.append(f'{r["errors"]} request errors')
        if r['guard']:
            why.append('memory guard fired')
        if r['mem_after_load_gib'] is None or r['mem_after_load_gib'] < 8:
            why.append(f'MemAvailable after load {r["mem_after_load_gib"]} GiB < 8')
        need = 6 if off_checks is None else max(6, off_checks - 3)
        if r['checks'] is None or r['checks'][0] < need:
            why.append(f'checks {r["checks"]} < {need}')
        if r['score'] is None:
            why.append('no generation speed')
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', choices=list(STEP1), required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sel = {'engine': a.engine, 'start_wall': time.time(), 'step1': [], 'step2': None}
    fails = 0
    for name in STEP1[a.engine]:
        r = measure(name, out)
        sel['step1'].append(r)
        print(f'E2A {name}: started {r["started"]} score {r["score"]} checks {r["checks"]} errors {r["errors"]} '
              f'prefill {r["prefill_median"]}', flush=True)
        fails = fails + 1 if not r['started'] else 0
        if fails >= 2:
            print('STOP: two start failures in a row', flush=True)
            sel['stopped'] = 'two start failures in a row'
            break
    off = next((r for r in sel['step1'] if r['config'] == OFF[a.engine]), None)
    off_checks = off['checks'][0] if off and not eligible(off, None) else None
    for r in sel['step1']:
        r['not_eligible'] = eligible(r, off_checks)
    ok = [r for r in sel['step1'] if not r['not_eligible']]
    pick = None
    if ok and not sel.get('stopped'):
        best = max(r['score'] for r in ok)
        tied = [r for r in ok if r['score'] >= 0.98 * best]
        pick = min(tied, key=lambda r: (r['proposals'], -r['score']))
        sel['step1_pick'] = pick['config']
        sel['step1_tied'] = [r['config'] for r in tied]
        print(f'E2A step 1 pick: {pick["config"]} (tied: {sel["step1_tied"]})', flush=True)
    final = pick['config'] if pick else None
    if pick and a.engine == 'vllm':
        r2 = measure(pick['config'] + '_at', out)
        r2['not_eligible'] = eligible(r2, off_checks)
        sel['step2'] = r2
        on = False
        if not r2['not_eligible']:
            if r2['score'] >= 1.02 * pick['score']:
                on = True
            elif (r2['score'] >= 0.98 * pick['score'] and r2['prefill_median'] and pick['prefill_median']
                  and r2['prefill_median'] >= 1.05 * pick['prefill_median']):
                on = True
        final = r2['config'] if on else pick['config']
        print(f'E2A step 2 ({r2["config"]}): score {r2["score"]} prefill {r2["prefill_median"]} -> autotune '
              f'{"on" if on else "stays off"}', flush=True)
    sel['final'] = final
    sel['end_wall'] = time.time()
    (out / 'selection.json').write_text(json.dumps(sel, indent=1))
    print(f'E2A-DONE {a.engine} final {final}', flush=True)


if __name__ == '__main__':
    main()
