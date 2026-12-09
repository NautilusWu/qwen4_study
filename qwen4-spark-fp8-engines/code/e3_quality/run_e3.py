"""P1-E3 (see PLAN.md): VRB-100 on the two E2 picks, 4 clients, Qwen4 recommended sampling.
Outputs contain model text on private items: write them only under part01_fp8_engines/private/.

  python3 -u run_e3.py --out <dir> [--config-v X.json --config-s Y.json --limit-s N --max-tokens N]   (overrides: mock test only)

Items: all 100 (public 40, private dev 20, private holdout 40), shuffled with VRB's order seed 7919 (the order of the
VRB difficulty run); group 1 = positions 1-50, group 2 = positions 51-100.
Blocks (ABBA): 1 vLLM g1, 2 SGLang g1, 3 SGLang g2, 4 vLLM g2.
Each block: start the server, warmup (W01, T01; 8,192 tokens; not counted), the 50 items with 4 clients (closed list:
each item once, the block ends when the last one ends), cap 65,536 tokens, 5,400 s per item, then stop the server
(engines.stop waits until the GPU has no compute process).
Messages = VRB protocol system prompt + item prompt, no nonce (as bench.py builds them). Sampling and reasoning effort
come from the config (temperature 1.0, top_p 0.95, top_k 20; reasoning_effort high). Seed per item = seed_for(id, 1),
the same on both engines. /metrics snapshots before and after the items (speculative-decoding acceptance).
Stop rules: a start failure -> wait until the GPU is free, retry once with the same config; a second failure stops
the run. A request with a server or connection error (not the per-item time limit), a fired memory guard, or a dead
container stops the run after that block.
Writes <out>/e3_run.json and, per engine, preds_<V|S>_<split>.jsonl in VRB's prediction format for bench.py score.
Prints ids, counts, times and finish reasons only, never task or answer text.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = Path(__file__).resolve().parent.parent / 'harness'
sys.path.insert(0, str(HARNESS))
sys.path.insert(0, str(HERE.parent / 'e2_speed'))
import engines  # noqa: E402
from e2_block import alive, metrics, oom_killed  # noqa: E402
from monitor import Monitor, mem_avail_gib  # noqa: E402
from run_block import WARMUP, Block, host_info, load_prompts  # noqa: E402

VRB = Path(os.environ.get('VRB_DIR', 'VRB_DIR_not_set'))   # the full VRB-100 v1.0.0 folder (private parts included)
SPLITS = {'public': 'public', 'dev': 'private/dev', 'holdout': 'private/holdout'}
ORDER_SEED = 7919
MAX_TOKENS, LIMIT_S, MAX_WARMUP, CLIENTS, REPEAT = 65536, 5400, 8192, 4, 1
BLOCKS = [('V', 1), ('S', 1), ('S', 2), ('V', 2)]


def load_rows():
    system = json.loads((VRB / 'protocol.json').read_text())['system_prompt']
    rows = []
    for split, d in SPLITS.items():
        for line in (VRB / d / 'questions.jsonl').read_text(encoding='utf-8').splitlines():
            q = json.loads(line)
            rows.append({'id': q['id'], 'category': q['category'], 'difficulty': q['difficulty'], 'split': split,
                         'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': q['prompt']}]})
    assert len(rows) == 100 and len({r['id'] for r in rows}) == 100, 'expected 100 unique items'
    random.Random(ORDER_SEED).shuffle(rows)
    return rows


def wait_gpu_free(seconds=180):
    """Until the GPU has had no compute process for `seconds` in a row."""
    free_since = None
    while True:
        if engines.gpu_apps():
            free_since = None
        elif free_since is None:
            free_since = time.time()
        elif time.time() - free_since >= seconds:
            return
        time.sleep(10)


def block(cfg, out, rows, max_tokens, limit_s):
    out.mkdir(parents=True, exist_ok=True)
    short, _ = load_prompts()
    info = {'config': cfg, 'items': [r['id'] for r in rows], 'max_tokens': max_tokens, 'limit_s': limit_s,
            'clients': CLIENTS, 'repeat': REPEAT, 'nonce': 'none', 'host': host_info(), 'start_wall': time.time()}
    blk = Block(cfg, out, REPEAT, 'none', limit_s, max_short=max_tokens)
    blk.mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: engines.stop(cfg))
    started = False
    try:
        info['mem_before_gib'] = round(mem_avail_gib(), 2)
        try:
            info['server'] = engines.start(cfg, out / 'server_start.log')
        except Exception as e:  # noqa: BLE001 - a start failure is a finding
            info['start_error'] = f'{type(e).__name__}: {e}'
            info['oom_killed_exit'] = None if cfg.get('external') else oom_killed(cfg)
            print(f'START FAILED {cfg["name"]}: {info["start_error"]}', flush=True)
            return False, info
        started = True
        info['mem_after_load_gib'] = round(mem_avail_gib(), 2)
        print(f'server ready in {info["server"]["startup_s"]} s ({cfg["name"]}), MemAvailable '
              f'{info["mem_after_load_gib"]} GiB', flush=True)
        for pid in WARMUP:
            blk.one(short[pid], 'warmup', MAX_WARMUP)
        metrics(cfg, out / 'metrics_1_before.txt')
        t0 = time.perf_counter()
        info['run'] = blk.concurrent(rows, CLIENTS, 'vrb')
        t1 = time.perf_counter()
        info['run'].update({'seconds': round(t1 - t0, 1), 'mean_power_w': blk.mon.mean_power_w(t0, t1),
                            'min_mem_gib': blk.mon.min_mem_gib(t0, t1)})
        metrics(cfg, out / 'metrics_2_after.txt')
        info['alive_after'] = True if cfg.get('external') else alive(cfg)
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
        info['n_server_errors'] = sum(1 for r in recs if r['error'] and not r['cancelled'])
        info['n_timeouts'] = sum(1 for r in vr if r['cancelled'])
        info['n_cap_hits'] = sum(1 for r in vr if r['finish'] == 'length')
        (out / 'block.json').write_text(json.dumps(info, indent=1, default=str))
        print(f'BLOCK-DONE {cfg["name"]} items {info["n_items_done"]} server errors {info["n_server_errors"]} '
              f'timeouts {info["n_timeouts"]} cap hits {info["n_cap_hits"]} guard {info["guard_fired"]}', flush=True)
    return started, info


def write_predictions(out, rows, run):
    split_of = {r['id']: r['split'] for r in rows}
    counts = {}
    for k in ('V', 'S'):
        recs = []
        for b in run['blocks']:
            if b['engine'] == k and b['started']:
                p = out / b['dir'] / 'requests.jsonl'
                recs += [r for r in map(json.loads, p.read_text().splitlines()) if r['section'] == 'vrb']
        files = {s: open(out / f'preds_{k}_{s}.jsonl', 'w') for s in SPLITS}
        for r in recs:
            p = {'id': r['id'], 'response': r['answer'] or ''}
            if r.get('t_end') is not None:
                p['latency_seconds'] = r['t_end']
            if isinstance(r.get('completion_tokens'), int):
                p['completion_tokens'] = r['completion_tokens']
            files[split_of[r['id']]].write(json.dumps(p, ensure_ascii=False) + '\n')
        for f in files.values():
            f.close()
        counts[k] = {s: sum(1 for r in recs if split_of[r['id']] == s) for s in SPLITS}
    print('predictions written:', counts, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--config-v', default=str(HERE / 'configs' / 'e2_vllm_mtp1.json'))
    ap.add_argument('--config-s', default=str(HERE / 'configs' / 'e2_sglang_dflash2.json'))
    ap.add_argument('--max-tokens', type=int, default=MAX_TOKENS)
    ap.add_argument('--limit-s', type=int, default=LIMIT_S)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    rows = load_rows()
    groups = {1: rows[:50], 2: rows[50:]}
    cfgs = {'V': engines.load(a.config_v), 'S': engines.load(a.config_s)}
    run = {'order_seed': ORDER_SEED, 'order': [r['id'] for r in rows], 'blocks_plan': BLOCKS,
           'configs': {k: c['name'] for k, c in cfgs.items()}, 'max_tokens': a.max_tokens, 'limit_s': a.limit_s,
           'clients': CLIENTS, 'start_wall': time.time(), 'blocks': []}
    print(f'E3 configs {run["configs"]}; max tokens {a.max_tokens}; limit {a.limit_s} s; clients {CLIENTS}', flush=True)
    for n, (k, g) in enumerate(BLOCKS, 1):
        cfg = cfgs[k]
        for attempt in (1, 2):
            d = out / (f'b{n}_{k}_g{g}' + ('' if attempt == 1 else '_retry'))
            started, info = block(cfg, d, groups[g], a.max_tokens, a.limit_s)
            run['blocks'].append({'n': n, 'engine': k, 'group': g, 'attempt': attempt, 'config': cfg['name'],
                                  'dir': d.name, 'started': started, 'start_error': info.get('start_error'),
                                  'items_done': info.get('n_items_done'), 'server_errors': info.get('n_server_errors'),
                                  'timeouts': info.get('n_timeouts'), 'cap_hits': info.get('n_cap_hits'),
                                  'guard_fired': info.get('guard_fired'), 'alive_after': info.get('alive_after')})
            (out / 'e3_run.json').write_text(json.dumps(run, indent=1))
            if started:
                break
            if attempt == 1:
                print(f'retry block {n} after the GPU is free', flush=True)
                wait_gpu_free()
        last = run['blocks'][-1]
        why = ('start failed twice' if not last['started'] else
               'server or connection errors' if last['server_errors'] else
               'memory guard fired' if last['guard_fired'] else
               'container not running after the items' if last['alive_after'] is False else
               'not all items done' if last['items_done'] != 50 else None)
        if why:
            run['stopped'] = f'block {n}: {why}'
            (out / 'e3_run.json').write_text(json.dumps(run, indent=1))
            print(f'STOP: {run["stopped"]}', flush=True)
            break
    run['end_wall'] = time.time()
    (out / 'e3_run.json').write_text(json.dumps(run, indent=1))
    write_predictions(out, rows, run)
    print('E3-DONE' if not run.get('stopped') else 'E3-STOPPED', flush=True)


if __name__ == '__main__':
    main()
