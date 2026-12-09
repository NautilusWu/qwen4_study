"""P1-E2b (see PLAN.md): 3 passes over the E2a picks of vLLM and SGLang plus the reference row.

  python3 -u e2b.py --e2a <E2a results dir> --out <dir>

Engines: V = vLLM pick (<e2a>/vllm/selection.json), S = SGLang pick, R = reference row (TensorFold 0.6.0 +
Qwen3.8-27B NVFP4 + DFlash2, --parallel 1). Block order (Latin square, each engine once in each position):
  pass 1: V S R    pass 2: S R V    pass 3: R V S
Each block: start, warmup (W01, T01; 8,192), S1 (30 test prompts, single stream, 32,768), S3 (12 long-context
prompts, 32,768); in pass 1 also S4 (30 test prompts with 2, then 4 clients, closed). The reference row cannot run
concurrent requests on its --parallel 1 server, so in pass 1 its S4 runs on a second server started right after
(ref_q27_tf060_p4.json: warmup, S4). An engine without an E2a pick is skipped. Two start failures in a row stop the run.
Seeds (id, pass); random nonce per request.
"""
import argparse
import json
import time
from pathlib import Path

import e2_block

HERE = Path(__file__).resolve().parent
CONF = HERE / 'configs'
ORDERS = {1: ['V', 'S', 'R'], 2: ['S', 'R', 'V'], 3: ['R', 'V', 'S']}


def load(name):
    import engines
    return engines.load(CONF / f'{name}.json')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e2a', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    picks = {}
    for k, eng in (('V', 'vllm'), ('S', 'sglang')):
        p = Path(a.e2a) / eng / 'selection.json'
        picks[k] = json.loads(p.read_text()).get('final') if p.exists() else None
    picks['R'] = 'ref_q27_tf060_p1'
    run = {'picks': picks, 'orders': ORDERS, 'start_wall': time.time(), 'blocks': []}
    print(f'E2B picks {picks}', flush=True)
    fails = 0
    for rep in (1, 2, 3):
        for k in ORDERS[rep]:
            name = picks[k]
            if not name:
                print(f'skip {k}: no E2a pick', flush=True)
                continue
            jobs = [(name, ['warmup', 'S1', 'S3', 'S4'] if rep == 1 and k != 'R' else ['warmup', 'S1', 'S3'])]
            if rep == 1 and k == 'R':
                jobs.append(('ref_q27_tf060_p4', ['warmup', 'S4']))
            for cname, sections in jobs:
                d = out / f'rep{rep}_{k}_{cname}'
                started, info = e2_block.run(load(cname), d, rep, sections)
                run['blocks'].append({'repeat': rep, 'engine': k, 'config': cname, 'dir': d.name, 'started': started,
                                      'errors': info.get('n_request_errors'), 'checks': info.get('checks'),
                                      'skipped': info.get('skipped'), 'start_error': info.get('start_error')})
                (out / 'e2b_run.json').write_text(json.dumps(run, indent=1))
                if not started:
                    print(f'FAILED {d.name}: {info.get("start_error")}', flush=True)
                fails = fails + 1 if not started else 0
                if fails >= 2:
                    run['stopped'] = 'two start failures in a row'
                    (out / 'e2b_run.json').write_text(json.dumps(run, indent=1))
                    print('STOP: two start failures in a row', flush=True)
                    return
    run['end_wall'] = time.time()
    (out / 'e2b_run.json').write_text(json.dumps(run, indent=1))
    print('E2B-DONE', flush=True)


if __name__ == '__main__':
    main()
