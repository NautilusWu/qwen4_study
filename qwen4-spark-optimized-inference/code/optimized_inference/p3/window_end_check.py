"""v2b pre-check (PLAN.md, 2026-12-19; KB-022): with the code as locked for v2b, B2 and B3 must each run one request
to the 262,144 window end without an error, before Phase 3 continues.

Public prompt only: Phase 2's w-254k row (public documents + a public short prompt, 253,984 official tokens). The
Phase 3 request body (P4Block.body: unified sampling, xhigh, engine-dependent stream options) plus ignore_eos, seed 1,
max_tokens = 262,144 - 253,984 = 8,160, so prompt + output is exactly the window.
Pass: no error, finish = length, 8,160 output tokens, server still running afterwards.
B0 and B1 are not checked here: they already ended full-window items normally in Phase 3 (B0 on VRB-P029, B1 on
VRB-P038). Phase 2's c-w request did not reach the window end on any config (finish = stop after 341-875 tokens).
Writes counts only (no reply text) to p3/window_end/result.json, plus each server's start info and log.

  python3 -u p3/window_end_check.py
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/s0'))
import s0  # noqa: E402  (Part 3, locked: Monitor, mem_avail_gib)
sys.path.insert(0, str(ROOT / 'p2'))
import client4  # noqa: E402
import servers  # noqa: E402

OUT = ROOT / 'p3' / 'window_end'
W = servers.WINDOW
ROW = json.loads((ROOT / 'p2' / 'probe_rows.json').read_text())['w-254k']
N_PROMPT = json.loads((ROOT / 'p2' / 'prompt_counts.json').read_text())['w-254k']


def idle(timeout_s=1200):
    """No GPU process and MemAvailable >= 100 GiB (as p3/run_all.sh before a segment)."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if not servers.sh(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).stdout.strip() \
                and s0.mem_avail_gib() >= 100:
            return True
        time.sleep(5)
    return False


def check(bx):
    cfg = servers.server_cfg(bx)
    d = OUT / bx
    d.mkdir(parents=True, exist_ok=False)
    res = {'bx': bx, 'official_prompt_tokens': N_PROMPT, 'max_tokens': W - N_PROMPT}
    if not idle():
        res['stopped'] = 'GPU not idle'
        return res
    mon = s0.Monitor(d / 'monitor.csv', on_low_memory=lambda: servers.sh(['docker', 'kill', cfg['container']]))
    try:
        info = servers.start(cfg, d / 'server_start.json')
        res.update(startup_s=info['startup_s'], image_id=info['image_id'],
                   mem_after_load_gib=round(s0.mem_avail_gib(), 2))
        res['egress'] = servers.egress_check(cfg)
        if not res['egress']['isolated'] or not res['egress']['host_reaches_server']:
            raise SystemExit('egress check failed')
        blk = client4.P4Block(cfg, d, 1, 'none', 3600, max_short=32768)
        body = blk.body(ROW, W - N_PROMPT, None, 1)
        body['ignore_eos'] = True
        r = client4.send4(blk.url, body, limit_s=3600, stall_s=1800)
        res.update({k: r.get(k) for k in ('error', 'http_status', 'finish', 'prompt_tokens', 'completion_tokens',
                                          't_first', 't_end', 'gen_tok_s', 'max_gap_s')})
        res['alive_after'] = bool(servers.sh(['docker', 'ps', '-q', '-f', f'name=^{cfg["container"]}$']).stdout.strip())
    except SystemExit as e:
        res['stopped'] = str(e)
    except Exception as e:  # noqa: BLE001
        res['crash'] = f'{type(e).__name__}: {e}'[:300]
    finally:
        res['guard_fired'] = mon.guard_fired
        servers.stop(cfg, d / 'server.log')
        mon.close()
    log = (d / 'server.log').read_text(errors='replace') if (d / 'server.log').exists() else ''
    res['log_fatal_lines'] = len(re.findall(r'exceeds row capacity|EngineCore encountered a fatal error', log))
    res['pass'] = (not res.get('error') and res.get('finish') == 'length' and res.get('completion_tokens') == W - N_PROMPT
                   and res.get('alive_after') is True and not res.get('crash') and not res.get('stopped'))
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    servers.use_container_urls()
    out = []
    for bx in ('b2', 'b3'):
        out.append(check(bx))
        print(json.dumps({k: v for k, v in out[-1].items() if k != 'egress'}), flush=True)
    (OUT / 'result.json').write_text(json.dumps(out, indent=1))
    print('WINDOW-END-CHECK', 'PASS' if all(r['pass'] for r in out) else 'FAIL', flush=True)


if __name__ == '__main__':
    main()
