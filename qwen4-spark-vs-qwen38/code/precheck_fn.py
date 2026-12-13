"""Pre-run check of the Flash Next workaround (diagnostic, public prompts only; before the plan is locked).

  python3 -u precheck_fn.py --out <dir>

One Flash Next server (configs/fn_tf060_p4_low.json):
1. negative control: two calibration probes, then the 246/247/248/247-token wave at once on fresh slots, greedy
   (expected: TF 0.6.0's first-wave failure, "MTP context past the cache capacity"). A first try (run1) used sampled
   requests and odd-length probe numbers: the calibration assertion failed and that sampled wave did not fail;
2. the locked block's hook: prewarm, calibration, wave (expected: all succeed);
3. E3's warm-up (W01, T01) and two short public VRB items at once (VRB-P013, VRB-P009), cap 8,192, to see that
   low-effort sampled replies end with a valid FINAL line.
Prints ids, token counts, errors and statuses only.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_p2e1 as p  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
import score_vrb  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
cfg = p.engines.load(HERE / 'configs' / 'fn_tf060_p4_low.json')
short, _ = p.load_prompts()
blk = p.Block(cfg, out, 1, 'none', 1800, max_short=8192)
blk.mon = p.Monitor(out / 'monitor.csv', on_low_memory=lambda: p.engines.stop(cfg))
res = {}
try:
    p.run_e3.wait_gpu_free(60)
    res['server'] = p.engines.start(cfg, out / 'server_start.log')
    res['mem_after_load_gib'] = round(p.mem_avail_gib(), 2)
    print('server ready', res['server']['startup_s'], 's; MemAvailable', res['mem_after_load_gib'], flush=True)
    pb = p.probe_block(blk, cfg)
    c0, c1, base = p.calibrate(pb, True, 'neg-cal', 10)
    neg = p.at_once(pb, p.wave_rows(base, 20), 'neg-wave', 16)
    res['negative'] = {'cal_tokens': [c0['prompt_tokens'], c1['prompt_tokens']], 'base': base,
                       'wave_tokens': [r['prompt_tokens'] for r in neg],
                       'wave_errors': [(r['error'] or '')[:160] for r in neg]}
    print('NEGATIVE', json.dumps(res['negative']), flush=True)
    info = {}
    ok = p.prewarm_and_probe(blk, cfg, info)
    res['positive'] = info['probe']
    print('POSITIVE', json.dumps(info['probe']), flush=True)
    for pid in p.WARMUP:
        blk.one(short[pid], 'warmup', 8192)
    vrb = {r['id']: r for r in p.run_e3.load_rows()}
    items = [vrb['VRB-P013'], vrb['VRB-P009']]
    recs = p.at_once(blk, items, 'vrb-check', 8192)
    st = {r['id']: r['status'] for r in score_vrb.score([{'id': x['id'], 'response': x['answer'] or ''} for x in recs])}
    res['vrb'] = [{'id': x['id'], 'tokens': x['completion_tokens'], 'finish': x['finish'], 'error': x['error'],
                   'gen_tok_s': x['gen_tok_s'], 'status': st[x['id']]} for x in recs]
    print('VRB', json.dumps(res['vrb']), flush=True)
finally:
    res['stop'] = p.engines.stop(cfg, out / 'server.log')
    res['guard_fired'] = blk.mon.guard_fired
    blk.mon.close()
    (out / 'precheck.json').write_text(json.dumps(res, indent=1, default=str))
    print('PRECHECK-DONE', flush=True)
