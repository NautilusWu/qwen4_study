"""P1-E1-day0 for one engine (see PLAN.md): can the day-0 image serve Qwen4-35B-A3B-FP8 on GB10, and what does it need.

  python3 -u e1_day0.py --engine vllm|sglang --out <dir>

Server A (MTP on, the recipe), then server B (MTP off, otherwise the same flags as the level A started with).
Fallback ladder for A (pre-registered, one extra attempt at most):
  level 1: the recipe flags;
  if level 1 does not start: level 2m (less memory: vLLM --gpu-memory-utilization 0.65, SGLang --mem-fraction-static 0.50)
  when the memory guard fired or the container was OOM-killed, otherwise level 2e (vLLM --enforce-eager,
  SGLang --disable-cuda-graph). If that fails too, the engine stops here.
On A: warmup (W01, T01; cap 8,192), b (the 5 Part 4 public examples), c-on (10 greedy prompts, cap 4,096),
d (6 tool prompts T03-T08), f (4 x 128K long-context prompts); engine metrics before and after.
On B: warmup, c-off (the same 10 greedy prompts, cap 4,096).
b, d, f use the recommended sampling (1.0 / 0.95 / 20) with seed (id, 1), cap 32,768; reasoning_effort high.
No nonce (c needs identical prompts on A and B; nothing else repeats a prompt).
All prompts are public.
"""
import argparse
import json
import subprocess
import sys
import time
import os
import urllib.request
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent.parent / 'harness'
sys.path.insert(0, str(HARNESS))
import engines  # noqa: E402
from monitor import Monitor, mem_avail_gib  # noqa: E402
from run_block import Block, host_info  # noqa: E402

P1 = HARNESS.parent.parent
EX = Path(os.environ.get('PART4_EXAMPLES', 'PART4_EXAMPLES_not_set'))
CONF = HARNESS / 'configs'
LADDER = {
    'vllm': {'1': ('q4fp8_vllm_mtp3', 'q4fp8_vllm_nomtp'), '2m': ('q4fp8_vllm_mtp3_gmu065', 'q4fp8_vllm_nomtp_gmu065'),
             '2e': ('q4fp8_vllm_mtp3_eager', 'q4fp8_vllm_nomtp_eager')},
    'sglang': {'1': ('q4fp8_sglang_nextn', 'q4fp8_sglang_nomtp'),
               '2m': ('q4fp8_sglang_nextn_mfs050', 'q4fp8_sglang_nomtp_mfs050'),
               '2e': ('q4fp8_sglang_nextn_nograph', 'q4fp8_sglang_nomtp_nograph')},
    'mock': {'1': ('mock', 'mock')},   # pipeline self-test against harness/mock_server.py only
}
GREEDY = {'temperature': 0.0, 'top_p': 1.0}
C_IDS = ['C03', 'C04', 'M03', 'M04', 'W03', 'W04', 'Z03', 'Z04', 'T03', 'T04']
D_IDS = ['T03', 'T04', 'T05', 'T06', 'T07', 'T08']
F_IDS = ['L-log-128k', 'L-code-128k', 'L-table-128k', 'L-notes-128k']


class DayBlock(Block):
    sampling = None

    def body(self, row, max_tokens, nonce, seed):
        b = super().body(row, max_tokens, nonce, seed)
        if self.sampling is not None:
            for k in ('temperature', 'top_p', 'top_k'):
                b.pop(k, None)
            b.update(self.sampling)
        return b


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding='utf-8').splitlines()]


def metrics(cfg, path):
    try:
        with urllib.request.urlopen(engines.base_url(cfg) + cfg.get('metrics_path', '/metrics'), timeout=10) as r:
            path.write_bytes(r.read())
            return True
    except OSError as e:
        path.write_text(f'unavailable: {e}\n')
        return False


def oom_killed(cfg):
    r = subprocess.run(['docker', 'inspect', '-f', '{{.State.OOMKilled}} {{.State.ExitCode}}', cfg['container']],
                       capture_output=True, text=True)
    return r.stdout.strip()


def serve(cfg, out, plan):
    """Start the server, run plan(blk) and stop it. Returns (started, info)."""
    out.mkdir(parents=True, exist_ok=True)
    info = {'config': cfg, 'host': host_info(), 'start_wall': time.time()}
    blk = DayBlock(cfg, out, 1, 'none', 2400, max_short=32768)
    blk.mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: engines.stop(cfg))
    started = False
    try:
        info['mem_before_gib'] = round(mem_avail_gib(), 2)
        try:
            info['server'] = engines.start(cfg, out / 'server_start.log')
        except Exception as e:  # noqa: BLE001 - a start failure is a day-0 finding, not a crash
            info['start_error'] = f'{type(e).__name__}: {e}'
            info['oom_killed_exit'] = oom_killed(cfg)
            print(f'START FAILED {cfg["name"]}: {info["start_error"]} (OOMKilled/exit {info["oom_killed_exit"]}, '
                  f'memory guard {blk.mon.guard_fired})', flush=True)
            return False, info, blk
        started = True
        info['mem_after_load_gib'] = round(mem_avail_gib(), 2)
        print(f'server ready in {info["server"]["startup_s"]} s ({cfg["name"]}), MemAvailable {info["mem_after_load_gib"]} GiB',
              flush=True)
        metrics(cfg, out / 'metrics_before.txt')
        plan(blk, info)
        metrics(cfg, out / 'metrics_after.txt')
        info['container_state'] = engines.container_running(cfg)
    finally:
        info['container_state_end'] = engines.container_running(cfg)
        info['guard_fired'] = blk.mon.guard_fired
        try:
            info['stop'] = engines.stop(cfg, out / 'server.log')
        except Exception as e:  # noqa: BLE001
            info['stop_error'] = str(e)
        blk.mon.close()
        info['end_wall'] = time.time()
        info['n_request_errors'] = blk.n_err
        (out / 'block.json').write_text(json.dumps(info, indent=1, default=str))
    return started, info, blk


def alive(cfg):
    r = engines.container_running(cfg)
    return r is True or str(r).startswith('true')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', choices=list(LADDER), required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    short = {r['id']: r for r in jsonl(P1 / 'prompts' / 'short' / 'prompts.jsonl')}
    longc = {r['id']: r for r in jsonl(P1 / 'prompts' / 'longctx' / 'longctx.jsonl')}
    examples = jsonl(EX / 'tasks' / 'dev.jsonl')
    ladder = LADDER[a.engine]

    def warm(blk):
        blk.sampling = None
        for pid in ('W01', 'T01'):
            blk.one(short[pid], 'warmup', 8192)

    def plan_a(blk, info):
        cfg = blk.cfg
        warm(blk)
        steps = [('b', [(r, 32768, None) for r in examples]),
                 ('c-on', [(short[p], 4096, GREEDY) for p in C_IDS]),
                 ('d', [(short[p], 32768, None) for p in D_IDS]),
                 ('f', [(longc[p], 32768, None) for p in F_IDS])]
        for section, items in steps:
            if not alive(cfg):
                info.setdefault('skipped', []).append(section)
                print(f'SERVER DOWN before {section}', flush=True)
                continue
            for row, cap, samp in items:
                blk.sampling = samp
                blk.one(row, section, cap)

    def plan_b(blk, info):
        warm(blk)
        for p in C_IDS:
            if not alive(blk.cfg):
                info.setdefault('skipped', []).append('c-off')
                print('SERVER DOWN during c-off', flush=True)
                break
            blk.sampling = GREEDY
            blk.one(short[p], 'c-off', 4096)

    result = {'engine': a.engine, 'attempts': []}
    level = '1'
    cfg_on, cfg_off = (engines.load(CONF / f'{n}.json') for n in ladder[level])
    ok, info, blk = serve(cfg_on, out / f'A_level{level}', plan_a)
    result['attempts'].append({'level': level, 'config': cfg_on['name'], 'started': ok, 'error': info.get('start_error'),
                               'guard': info.get('guard_fired'), 'oom': info.get('oom_killed_exit')})
    if not ok:
        mem = info.get('guard_fired') or (info.get('oom_killed_exit') or '').startswith('true')
        level = '2m' if mem else '2e'
        cfg_on, cfg_off = (engines.load(CONF / f'{n}.json') for n in ladder[level])
        print(f'trying fallback level {level}: {cfg_on["name"]}', flush=True)
        ok, info, blk = serve(cfg_on, out / f'A_level{level}', plan_a)
        result['attempts'].append({'level': level, 'config': cfg_on['name'], 'started': ok,
                                   'error': info.get('start_error'), 'guard': info.get('guard_fired'),
                                   'oom': info.get('oom_killed_exit')})
    result['level_used'] = level if ok else None
    if ok:
        okb, infob, _ = serve(cfg_off, out / f'B_level{level}', plan_b)
        result['b_server'] = {'config': cfg_off['name'], 'started': okb, 'error': infob.get('start_error')}
    (out / 'day0.json').write_text(json.dumps(result, indent=1))
    print('DAY0-DONE', a.engine, json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
