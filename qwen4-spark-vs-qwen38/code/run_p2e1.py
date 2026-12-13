"""P2-E1 (see PLAN.md): VRB-100 on Qwen3.8-27B and Qwen3.8-Flash-Next with Part 1 E3's protocol, 4 clients.
Outputs contain model text on private items: write them only to a private folder.

  python3 -u run_p2e1.py --out <dir> [--config-q X.json --config-f Y.json --limit-s N --max-tokens N]  (overrides: mock only)

Items, messages, order, groups, seeds, cap, time limit and the 4-client closed run are E3's (part01 run_e3.py:
load_rows, the same constants). Blocks (ABBA): 1 27B g1, 2 Flash Next g1, 3 Flash Next g2, 4 27B g2.
Each block = run_e3.block, plus for a config with "prewarm" (Flash Next), right after the server is ready and
before E3's warm-up:
  prewarm     the 4 public 8K long-context prompts (L-log/code/table/notes-8k) sent at once, 16 tokens each, so every
              one of the 4 slots is admitted with a prompt over 256 tokens and grows to 8,192 rows (TF 0.6.0 grows by
              8,192; a slot shrinks back to 256 only under memory pressure or after an error);
  probe-cal   two public filler prompts ('Probe 30.'/'Probe 31.' + 50 or 60 x ' zebra' + an instruction), 16 tokens
              each, one after the other: prompt tokens = base + 2 x words (asserted on the real server);
  probe-wave  4 public filler prompts of 246, 247, 248 and 247 tokens sent at once, 16 tokens each; every request must
              succeed, else the block stops before the items (stop rule) and nothing is retried.
  These requests are greedy (Part 4's D2 request, as in the 11-19/20 diagnosis). In the pre-run check the same wave did
  not fail on fresh slots either (greedy or sampled), so the wave only checks that nothing fails before the items; it
  does not show that the prewarm is needed or works. The prewarm rests on reading multi.py (grown slots are 8,192 rows).
None of these is counted. Prints ids, counts, times and finish reasons only, never task or answer text.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
P1 = Path(__file__).resolve().parent.parent.parent / 'qwen4-spark-fp8-engines' / 'code'   # as run: the local Part 1 folder (same e3_quality/ layout)
sys.path.insert(0, str(P1 / 'e3_quality'))
import run_e3  # noqa: E402  (E3 as run: load_rows, constants; imports the harness and e2_block)
from run_e3 import engines, alive, metrics, oom_killed, Monitor, mem_avail_gib, WARMUP, Block, host_info, \
    load_prompts  # noqa: E402
from run_block import seed_for  # noqa: E402

MAX_TOKENS, LIMIT_S, MAX_WARMUP, CLIENTS, REPEAT = run_e3.MAX_TOKENS, run_e3.LIMIT_S, run_e3.MAX_WARMUP, \
    run_e3.CLIENTS, run_e3.REPEAT
BLOCKS = [('Q', 1), ('F', 1), ('F', 2), ('Q', 2)]
WAVE = [246, 247, 248, 247]
INSTR = ' Reply with the single word OK.'


GREEDY = {'temperature': 0, 'top_p': 1, 'top_k': 0}   # the probes use Part 4's D2 request (greedy), as in the
                                                      # 11-19/11-20 diagnosis that reproduced the failure


def filler(k, words, pad=False):
    """Public filler prompt; k has two digits so every probe's number is the same length in tokens."""
    return {'id': f'probe-{k}', 'category': 'probe',
            'messages': [{'role': 'user', 'content': f'Probe {k}.' + ' zebra' * words + (' a' if pad else '') + INSTR}]}


def probe_block(blk, cfg):
    """A Block on the same server and requests file that sends greedy requests (probes and prewarm only)."""
    pb = Block(dict(cfg, sampling=GREEDY), blk.out, REPEAT, 'none', blk.limit_s, max_short=16)
    pb.mon = blk.mon
    return pb


def at_once(blk, rows, section, max_tokens):
    out = [None] * len(rows)

    def go(i):
        out[i] = blk.one(rows[i], section, max_tokens, nonce=None, seed=seed_for(rows[i]['id'], section))
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(rows))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def calibrate(pb, real, section, k0=10):
    c0 = pb.one(filler(k0, 50), section, 16, nonce=None, seed=1)
    c1 = pb.one(filler(k0 + 1, 60), section, 16, nonce=None, seed=1)
    if real:
        assert c1['prompt_tokens'] - c0['prompt_tokens'] == 20, 'calibration: a zebra is not 2 tokens'
    return c0, c1, (c0['prompt_tokens'] or 0) - 100


def wave_rows(base, k0):
    rows = []
    for j, L in enumerate(WAVE):
        w, pad = divmod(L - base, 2)
        rows.append(filler(k0 + j, w, bool(pad)))
    return rows


def prewarm_and_probe(blk, cfg, info):
    pb = probe_block(blk, cfg)
    _, longc = load_prompts()
    pre = at_once(pb, [longc[f'L-{k}-8k'] for k in ('log', 'code', 'table', 'notes')], 'prewarm', 16)
    c0, c1, base = calibrate(pb, not cfg.get('external'), 'probe-cal', 30)
    wave = at_once(pb, wave_rows(base, 40), 'probe-wave', 16)
    got = [r['prompt_tokens'] for r in wave]
    ok = all(not r['error'] and not r['cancelled'] for r in pre + [c0, c1] + wave)
    info['probe'] = {'prewarm_errors': sum(bool(r['error']) for r in pre), 'base': base, 'wave_targets': WAVE,
                     'wave_prompt_tokens': got, 'wave_errors': [r['error'] for r in wave], 'ok': ok,
                     'lengths_hit': got == WAVE}
    print(f'PROBE prewarm errors {info["probe"]["prewarm_errors"]}; wave prompt tokens {got} (targets {WAVE}); '
          f'ok {ok}', flush=True)
    return ok


def block(cfg, out, rows, max_tokens, limit_s):
    """run_e3.block with the prewarm hook (identical otherwise)."""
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
        if cfg.get('prewarm') and not prewarm_and_probe(blk, cfg, info):
            info['probe_failed'] = True
            return started, info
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
    for k in ('Q', 'F'):
        recs = []
        for b in run['blocks']:
            if b['engine'] == k and b['started']:
                p = out / b['dir'] / 'requests.jsonl'
                recs += [r for r in map(json.loads, p.read_text().splitlines()) if r['section'] == 'vrb']
        files = {s: open(out / f'preds_{k}_{s}.jsonl', 'w') for s in run_e3.SPLITS}
        for r in recs:
            p = {'id': r['id'], 'response': r['answer'] or ''}
            if r.get('t_end') is not None:
                p['latency_seconds'] = r['t_end']
            if isinstance(r.get('completion_tokens'), int):
                p['completion_tokens'] = r['completion_tokens']
            files[split_of[r['id']]].write(json.dumps(p, ensure_ascii=False) + '\n')
        for f in files.values():
            f.close()
        counts[k] = {s: sum(1 for r in recs if split_of[r['id']] == s) for s in run_e3.SPLITS}
    print('predictions written:', counts, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--config-q', default=str(HERE / 'configs' / 'q27_tf060_p4.json'))
    ap.add_argument('--config-f', default=str(HERE / 'configs' / 'fn_tf060_p4_low.json'))
    ap.add_argument('--max-tokens', type=int, default=MAX_TOKENS)
    ap.add_argument('--limit-s', type=int, default=LIMIT_S)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    rows = run_e3.load_rows()
    groups = {1: rows[:50], 2: rows[50:]}
    cfgs = {'Q': engines.load(a.config_q), 'F': engines.load(a.config_f)}
    run = {'order_seed': run_e3.ORDER_SEED, 'order': [r['id'] for r in rows], 'blocks_plan': BLOCKS,
           'configs': {k: c['name'] for k, c in cfgs.items()}, 'max_tokens': a.max_tokens, 'limit_s': a.limit_s,
           'clients': CLIENTS, 'start_wall': time.time(), 'blocks': []}
    print(f'P2-E1 configs {run["configs"]}; max tokens {a.max_tokens}; limit {a.limit_s} s; clients {CLIENTS}',
          flush=True)
    for n, (k, g) in enumerate(BLOCKS, 1):
        cfg = cfgs[k]
        for attempt in (1, 2):
            d = out / (f'b{n}_{k}_g{g}' + ('' if attempt == 1 else '_retry'))
            started, info = block(cfg, d, groups[g], a.max_tokens, a.limit_s)
            run['blocks'].append({'n': n, 'engine': k, 'group': g, 'attempt': attempt, 'config': cfg['name'],
                                  'dir': d.name, 'started': started, 'start_error': info.get('start_error'),
                                  'probe': info.get('probe'), 'probe_failed': info.get('probe_failed', False),
                                  'items_done': info.get('n_items_done'), 'server_errors': info.get('n_server_errors'),
                                  'timeouts': info.get('n_timeouts'), 'cap_hits': info.get('n_cap_hits'),
                                  'guard_fired': info.get('guard_fired'), 'alive_after': info.get('alive_after')})
            (out / 'e1_run.json').write_text(json.dumps(run, indent=1))
            if started:
                break
            if attempt == 1:
                print(f'retry block {n} after the GPU is free', flush=True)
                run_e3.wait_gpu_free()
        last = run['blocks'][-1]
        why = ('start failed twice' if not last['started'] else
               'probe wave failed after the prewarm' if last['probe_failed'] else
               'server or connection errors' if last['server_errors'] else
               'memory guard fired' if last['guard_fired'] else
               'container not running after the items' if last['alive_after'] is False else
               'not all items done' if last['items_done'] != 50 else None)
        if why:
            run['stopped'] = f'block {n}: {why}'
            (out / 'e1_run.json').write_text(json.dumps(run, indent=1))
            print(f'STOP: {run["stopped"]}', flush=True)
            break
    run['end_wall'] = time.time()
    (out / 'e1_run.json').write_text(json.dumps(run, indent=1))
    write_predictions(out, rows, run)
    print('P2E1-DONE' if not run.get('stopped') else 'P2E1-STOPPED', flush=True)


if __name__ == '__main__':
    main()
