"""P1-E1-day0 addendum (see PLAN.md here): greedy repeat control for the c item.

  python3 -u repeat_ctrl.py --engine vllm|sglang|mock --out <dir>

Level-1 configs only (the level both engines used on day 0). Order per engine:
  server B (MTP off): fresh start, warmup (W01, T01; as on day 0), c pass 1, c pass 2 (greedy, cap 4,096);
  server A (MTP on):  fresh start, warmup, c pass 1, c pass 2.
Requests are byte-identical to day 0's c requests (same body, seed, no nonce).
"""
import argparse
import json
import sys
from pathlib import Path

DAY0 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(DAY0))
import e1_day0 as d  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', choices=list(d.LADDER), required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    short = {r['id']: r for r in d.jsonl(d.P1 / 'prompts' / 'short' / 'prompts.jsonl')}
    cfg_on, cfg_off = (d.engines.load(d.CONF / f'{n}.json') for n in d.LADDER[a.engine]['1'])

    def plan(tag):
        def run(blk, info):
            blk.sampling = None
            for pid in ('W01', 'T01'):
                blk.one(short[pid], 'warmup', 8192)
            for k in (1, 2):
                for p in d.C_IDS:
                    if not d.alive(blk.cfg):
                        info.setdefault('skipped', []).append(f'{tag}-{k}')
                        print(f'SERVER DOWN during {tag}-{k}', flush=True)
                        return
                    blk.sampling = d.GREEDY
                    blk.one(short[p], f'{tag}-{k}', 4096)
        return run

    result = {'engine': a.engine}
    for side, cfg, tag in (('B', cfg_off, 'c-off'), ('A', cfg_on, 'c-on')):
        ok, info, _ = d.serve(cfg, out / side, plan(tag))
        result[side] = {'config': cfg['name'], 'started': ok, 'error': info.get('start_error'),
                        'skipped': info.get('skipped')}
    (out / 'repeat.json').write_text(json.dumps(result, indent=1))
    print('REPEAT-DONE', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
