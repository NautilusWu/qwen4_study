"""One P1-E2 block on one server: start it, run the sections, stop it, grade the outputs (with the server stopped).

Same request path as harness/run_block.py (its Block class: streaming, Session nonce, seed (id, repeat), monitor),
plus an engine /metrics snapshot after the start and after every section (MTP / DFlash acceptance per section),
and one more section:
  probe-prefill  L-log-32k three times, each with a fresh nonce, 16 output tokens (prefill speed; E2a only)
Sections used in E2: warmup, tune, probe-prefill (E2a); warmup, S1, S3, S4 (E2b). S4 = closed mode, 2 then 4 clients
(only if the config's `parallel` >= 4). A start failure is recorded (started = False), not raised.
"""
import json
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent / 'harness'
sys.path.insert(0, str(HARNESS))
import engines  # noqa: E402
from monitor import Monitor, mem_avail_gib  # noqa: E402
from run_block import WARMUP, Block, host_info, load_prompts, s1_order, s3_order  # noqa: E402

MAX_WARMUP, MAX_SHORT, MAX_LONG, LIMIT_S = 8192, 32768, 32768, 2400


def metrics(cfg, path):
    if cfg.get('mtp_stats', 'none') == 'none':
        return False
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


def alive(cfg):
    r = engines.container_running(cfg)
    return r is True or str(r).startswith('true')


def grade(out):
    """harness/analyze.py grade (code runs in the offline sandbox); returns (ok, n) over non-probe requests."""
    r = subprocess.run([sys.executable, str(HARNESS / 'analyze.py'), 'grade', str(out)], capture_output=True, text=True)
    (out / 'grade.log').write_text(r.stdout + r.stderr)
    p = out / 'graded.jsonl'
    if not p.exists():
        return None
    g = [json.loads(l) for l in p.read_text().splitlines()]
    return g


def run(cfg, out, repeat, sections):
    out.mkdir(parents=True, exist_ok=True)
    short, longc = load_prompts()
    info = {'config': cfg, 'repeat': repeat, 'sections': sections, 'nonce': 'random', 'limit_s': LIMIT_S,
            'max_short': MAX_SHORT, 'max_long': MAX_LONG, 'max_warmup': MAX_WARMUP, 'warmup_ids': WARMUP,
            's4_mode': 'closed', 'host': host_info(), 'start_wall': time.time(), 'section_info': {}}
    blk = Block(cfg, out, repeat, 'random', LIMIT_S, MAX_SHORT, MAX_LONG)
    blk.mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: engines.stop(cfg))
    started = False
    try:
        info['mem_before_gib'] = round(mem_avail_gib(), 2)
        try:
            info['server'] = engines.start(cfg, out / 'server_start.log')
        except Exception as e:  # noqa: BLE001 - a start failure is a finding
            info['start_error'] = f'{type(e).__name__}: {e}'
            info['oom_killed_exit'] = oom_killed(cfg)
            print(f'START FAILED {cfg["name"]}: {info["start_error"]} (OOMKilled/exit {info["oom_killed_exit"]}, '
                  f'memory guard {blk.mon.guard_fired})', flush=True)
            return False, info
        started = True
        info['mem_after_load_gib'] = round(mem_avail_gib(), 2)
        print(f'server ready in {info["server"]["startup_s"]} s ({cfg["name"]}, repeat {repeat}), '
              f'MemAvailable {info["mem_after_load_gib"]} GiB', flush=True)
        metrics(cfg, out / 'metrics_0_start.txt')
        for i, s in enumerate(sections, 1):
            if not alive(cfg):
                info.setdefault('skipped', []).append(s)
                print(f'SERVER DOWN before {s}', flush=True)
                continue
            t0, w0 = time.perf_counter(), time.time()
            extra = {}
            if s == 'warmup':
                for pid in WARMUP:
                    blk.one(short[pid], 'warmup', MAX_WARMUP)
            elif s == 'tune':
                for pid in s1_order(short, split='tune'):
                    blk.one(short[pid], 'tune', MAX_SHORT)
            elif s == 'probe-prefill':
                for k in range(3):
                    blk.one(longc['L-log-32k'], 'probe-prefill', 16, extra={'probe_step': k})
            elif s == 'S1':
                for pid in s1_order(short):
                    blk.one(short[pid], 'S1', MAX_SHORT)
            elif s == 'S3':
                for pid in s3_order(longc):
                    blk.one(longc[pid], 'S3', MAX_LONG)
            elif s == 'S4':
                rows = [short[p] for p in s1_order(short)]
                extra['runs'] = [blk.concurrent(rows, c, f'S4c{c}') for c in (2, 4) if c <= cfg.get('parallel', 1)]
            else:
                raise SystemExit(f'unknown section {s}')
            t1 = time.perf_counter()
            metrics(cfg, out / f'metrics_{i}_{s}.txt')
            info['section_info'][s] = {'start_wall': w0, 'seconds': round(t1 - t0, 1),
                                       'energy_j': blk.mon.energy_j(t0, t1), 'mean_power_w': blk.mon.mean_power_w(t0, t1),
                                       'min_mem_gib': blk.mon.min_mem_gib(t0, t1), **extra}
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
        if started:
            g = grade(out)
            info['checks'] = None if g is None else {
                s: [sum(x['ok'] for x in g if x['section'] == s), sum(1 for x in g if x['section'] == s)]
                for s in sorted({x['section'] for x in g})}
        (out / 'block.json').write_text(json.dumps(info, indent=1, default=str))
        print(f'BLOCK-DONE {cfg["name"]} repeat {repeat} errors {blk.n_err} checks {info.get("checks")}', flush=True)
    return started, info
