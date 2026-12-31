"""R0 (Part 4 PLAN, first stage): B0 single-stream speed with the old vs the new official MTP weights.

One segment per call (order A1, B1, B2, A2; A = configs/b0_old.json @7e689cc8, B = configs/b0_new.json @96ea0a85):
fresh server -> W01 warm-up (cap 8,192, not counted) -> one closed 300 s window at 1 client on Part 1's public test
prompts without the tool prompts (Part 3 stage 0's scan rows, cap 32,768, requests cut at the deadline, tokens counted)
-> stop. Uses Part 3's locked stage-0 module (prompt set, window, monitor, 12 GiB memory guard) unchanged.
vLLM's spec-decode counters are read from /metrics right before and after the window. Public prompts only; prints
counts and times only.

  python3 -u r0.py --seg A1
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/s0'))
import s0  # noqa: E402  (Part 3, locked: s0.sb, s0.engines, s0.Monitor, s0.load_prompts, s0.s1_order, ...)

HERE = Path(__file__).resolve().parent
CONF = HERE.parent / 'configs'


def spec_counters(cfg):
    """Sum of every vllm:spec_decode* counter on the Prometheus page (labels summed)."""
    url = f"http://127.0.0.1:{cfg['port']}{cfg.get('metrics_path', '/metrics')}"
    text = urllib.request.urlopen(url, timeout=30).read().decode()
    out = {}
    for line in text.splitlines():
        if line.startswith('vllm:spec_decode'):
            name, val = line.rsplit(' ', 1)
            key = name.split('{')[0]
            out[key] = out.get(key, 0.0) + float(val)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seg', required=True, choices=['A1', 'B1', 'B2', 'A2'])
    a = ap.parse_args()
    cfg = s0.engines.load(CONF / ('b0_old.json' if a.seg[0] == 'A' else 'b0_new.json'))
    out = HERE / 'results' / a.seg
    out.mkdir(parents=True, exist_ok=False)
    short, _ = s0.load_prompts()
    info = {'seg': a.seg, 'config': cfg['name'], 'checkpoint': cfg['checkpoint'], 'host': s0.host_info(),
            'start_wall': time.time()}
    blk = s0.sb.SBBlock(cfg, out, 1, 'none', s0.LIMIT_S, max_short=32768)
    blk.mon = s0.Monitor(out / 'monitor.csv', on_low_memory=lambda: s0.engines.stop(cfg))
    try:
        info['mem_before_gib'] = round(s0.mem_avail_gib(), 2)
        info['server'] = s0.engines.start(cfg, out / 'server_start.log')
        info['mem_after_load_gib'] = round(s0.mem_avail_gib(), 2)
        print(f'R0 {a.seg} server ready in {info["server"]["startup_s"]} s, MemAvailable '
              f'{info["mem_after_load_gib"]} GiB', flush=True)
        blk.one(short['W01'], 'warmup', 8192, nonce=None)
        rows = [short[p] for p in s0.s1_order(short) if short[p]['category'] != 'tool']
        m0 = spec_counters(cfg)
        blk.quiet = True
        run = blk.window(rows, 1, 'scan1', s0.SCAN_WINDOW_S)
        blk.quiet = False
        m1 = spec_counters(cfg)
        recs = [json.loads(line) for line in open(out / 'requests.jsonl')]
        win = [r for r in recs if r['section'] == 'scan1']
        toks = sum(r['completion_tokens'] or 0 for r in win)
        delta = {k: round(m1.get(k, 0.0) - m0.get(k, 0.0), 1) for k in sorted(set(m0) | set(m1))}
        acc = delta.get('vllm:spec_decode_num_accepted_tokens_total')
        drf = delta.get('vllm:spec_decode_num_draft_tokens_total')
        nd = delta.get('vllm:spec_decode_num_drafts_total')
        info['r0'] = {'requests': len(win), 'tokens': toks, 'tok_s': round(toks / s0.SCAN_WINDOW_S, 2),
                      'errors': sum(1 for r in win if r['error']),
                      'acceptance_rate': round(acc / drf, 4) if acc is not None and drf else None,
                      'mean_accepted_per_step': round(1 + acc / nd, 3) if acc is not None and nd else None,
                      'spec_delta': delta, 'energy_j': run.get('energy_j'),
                      'min_mem_gib': blk.mon.min_mem_gib(run['t0_mono'], run['deadline_mono'])}
        r = info['r0']
        print(f'R0 {a.seg} tok/s {r["tok_s"]} requests {r["requests"]} tokens {r["tokens"]} errors {r["errors"]} '
              f'acceptance {r["acceptance_rate"]} tokens/step {r["mean_accepted_per_step"]} '
              f'min mem {r["min_mem_gib"]}', flush=True)
    finally:
        info['guard_fired'] = blk.mon.guard_fired
        try:
            info['stop'] = s0.engines.stop(cfg, out / 'server.log')
        except Exception as e:  # noqa: BLE001
            info['stop_error'] = str(e)
        blk.mon.close()
        info['end_wall'] = time.time()
        info['n_request_errors'] = blk.n_err
        (out / 'block.json').write_text(json.dumps(info, indent=1, default=str))


if __name__ == '__main__':
    main()
