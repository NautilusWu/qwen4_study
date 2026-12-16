"""VRB-100 run of the Spark baseline for one model (see PLAN.md).

  python3 -u run_vrb.py --model q27|inkling|fn --s0 <s0.json> --out <private dir>

The server config is the one that passed stage 0 (s0.json "config"); the number of clients is stage 0's chosen
concurrency. One server, E3's warm-up (W01, T01, cap 8,192, not counted), then all 100 VRB items in a closed run with
that many clients: VRB's protocol system prompt + item prompt, no nonce, E3's order (VRB order seed 7919) and seeds
seed_for(id, 1). No max_tokens (vLLM allows the rest of the 262,144-token window) and a per-request limit of 7 days
(no practical limit). A start failure is retried once after the GPU is free. Nothing is re-run after the items.
Outputs contain model text on private items: they go only under spark_baseline/private/ (mode 700).
Prints ids, counts, times and finish reasons only.
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'lib'))
sys.path.insert(0, str(ROOT.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
import sb  # noqa: E402
import run_e3  # noqa: E402  (load_rows, SPLITS, ORDER_SEED; imports the harness)
from run_e3 import engines, Monitor, mem_avail_gib, host_info, load_prompts, WARMUP  # noqa: E402

CONF = ROOT / 'configs'
LIMIT_S = 7 * 24 * 3600
MAX_WARMUP = 8192


def metrics(cfg, path):
    try:
        with urllib.request.urlopen(engines.base_url(cfg) + '/metrics', timeout=10) as r:
            path.write_bytes(r.read())
    except OSError as e:
        path.write_text(f'unavailable: {e}\n')


def alive(cfg):
    r = engines.container_running(cfg)
    return r is True or str(r).startswith('true')


def block(cfg, out, rows, clients):
    out.mkdir(parents=True, exist_ok=True)
    short, _ = load_prompts()
    info = {'config': cfg, 'items': [r['id'] for r in rows], 'clients': clients, 'max_tokens': None,
            'limit_s': LIMIT_S, 'host': host_info(), 'start_wall': time.time()}
    blk = sb.SBBlock(cfg, out, 1, 'none', LIMIT_S, max_short=None)
    blk.quiet = True
    blk.mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: engines.stop(cfg))
    started = False
    try:
        info['mem_before_gib'] = round(mem_avail_gib(), 2)
        try:
            info['server'] = engines.start(cfg, out / 'server_start.log')
        except Exception as e:  # noqa: BLE001
            info['start_error'] = f'{type(e).__name__}: {e}'[:500]
            print(f'START FAILED {cfg["name"]}: {info["start_error"][:300]}', flush=True)
            return False, info
        started = True
        info['mem_after_load_gib'] = round(mem_avail_gib(), 2)
        print(f'server ready in {info["server"]["startup_s"]} s ({cfg["name"]}), MemAvailable '
              f'{info["mem_after_load_gib"]} GiB; clients {clients}', flush=True)
        for pid in WARMUP:
            blk.one(short[pid], 'warmup', MAX_WARMUP, nonce=None)
        metrics(cfg, out / 'metrics_1_before.txt')
        t0 = time.perf_counter()
        info['run'] = blk.concurrent(rows, clients, 'vrb')
        t1 = time.perf_counter()
        info['run'].update({'seconds': round(t1 - t0, 1), 'mean_power_w': blk.mon.mean_power_w(t0, t1),
                            'min_mem_gib': blk.mon.min_mem_gib(t0, t1)})
        metrics(cfg, out / 'metrics_2_after.txt')
        info['alive_after'] = alive(cfg)
    finally:
        info['container_state_end'] = engines.container_running(cfg)
        info['guard_fired'] = blk.mon.guard_fired
        try:
            info['stop'] = engines.stop(cfg, out / 'server.log')
        except Exception as e:  # noqa: BLE001
            info['stop_error'] = str(e)
        blk.mon.close()
        info['end_wall'] = time.time()
        recs = [json.loads(l) for l in (out / 'requests.jsonl').read_text().splitlines()] \
            if (out / 'requests.jsonl').exists() else []
        vr = [r for r in recs if r['section'] == 'vrb']
        info['n_items_done'] = len(vr)
        info['n_errors'] = sum(1 for r in vr if r['error'])   # VRB items only (fix 2026-12-11, see PLAN.md "偏离")
        info['n_warmup_errors'] = sum(1 for r in recs if r['section'] == 'warmup' and r['error'])
        info['n_timeouts'] = sum(1 for r in vr if r['cancelled'])
        info['n_cap_hits'] = sum(1 for r in vr if r['finish'] == 'length')
        (out / 'block.json').write_text(json.dumps(info, indent=1, default=str))
        print(f'BLOCK-DONE {cfg["name"]} items {info["n_items_done"]} errors {info["n_errors"]} timeouts '
              f'{info["n_timeouts"]} window hits {info["n_cap_hits"]} guard {info["guard_fired"]}', flush=True)
    return started, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--s0', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    s0 = json.loads(Path(a.s0).read_text())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    if not s0.get('pass'):
        print(f'SKIP {a.model}: stage 0 did not pass', flush=True)
        (out / 'run.json').write_text(json.dumps({'model': a.model, 'skipped': 'stage 0 did not pass'}, indent=1))
        return
    rows = run_e3.load_rows()
    cfg = engines.load(CONF / f'{s0["config"]}.json')
    clients = int(s0['concurrency'])
    run = {'model': a.model, 'config': cfg['name'], 'clients': clients, 'order_seed': run_e3.ORDER_SEED,
           'order': [r['id'] for r in rows], 'attempts': []}
    for attempt in (1, 2):
        d = out / ('block' if attempt == 1 else 'block_retry')
        started, info = block(cfg, d, rows, clients)
        run['attempts'].append({'dir': d.name, 'started': started, 'start_error': info.get('start_error'),
                                'items_done': info.get('n_items_done'), 'errors': info.get('n_errors'),
                                'guard_fired': info.get('guard_fired'), 'alive_after': info.get('alive_after')})
        if started:
            break
        print('retry after the GPU is free', flush=True)
        run_e3.wait_gpu_free()
    last = run['attempts'][-1]
    if last['started']:
        split_of = {r['id']: r['split'] for r in rows}
        recs = [r for r in map(json.loads, (out / last['dir'] / 'requests.jsonl').read_text().splitlines())
                if r['section'] == 'vrb']
        files = {s: open(out / f'preds_{s}.jsonl', 'w') for s in run_e3.SPLITS}
        for r in recs:
            p = {'id': r['id'], 'response': r['answer'] or ''}
            if r.get('t_end') is not None:
                p['latency_seconds'] = r['t_end']
            if isinstance(r.get('completion_tokens'), int):
                p['completion_tokens'] = r['completion_tokens']
            files[split_of[r['id']]].write(json.dumps(p, ensure_ascii=False) + '\n')
        for f in files.values():
            f.close()
        run['predictions'] = {s: sum(1 for r in recs if split_of[r['id']] == s) for s in run_e3.SPLITS}
    run['problems'] = [k for k, v in (('start failed twice', not last['started']),
                                      ('request errors', last.get('errors')),
                                      ('memory guard fired', last.get('guard_fired')),
                                      ('container not running after the items', last.get('alive_after') is False),
                                      ('not all items done', last['started'] and last.get('items_done') != 100)) if v]
    (out / 'run.json').write_text(json.dumps(run, indent=1))
    print(f'VRB-DONE {a.model} problems {run["problems"]}', flush=True)


if __name__ == '__main__':
    main()
