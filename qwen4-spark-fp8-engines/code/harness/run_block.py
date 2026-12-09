"""Run one measured block on one server: start it, run the sections, stop it.

  python3 -u run_block.py --config configs/X.json --out <dir> --repeat 1 \
      --sections warmup,S1,S3,S4 [--nonce random|none] [--limit-s 2400] [--max-short 32768] [--max-long 32768] \
      [--max-warmup 8192] [--s4-mode closed|window] [--s4-window-s 1200]

Sections (prompt order is fixed):
  warmup  2 short tuning prompts (WARMUP: W01, T01), output capped at --max-warmup, not counted
  tune    the 10 tuning prompts, single stream (E2a)
  S1      the 30 test prompts, single stream, categories interleaved (C03 M03 W03 Z03 T03 C04 …)
  S3      the 12 long-context prompts, single stream, 8K ones first, then 32K, then 128K
  S4      2, then 4 concurrent clients on the 30 test prompts (S1 order).
          closed mode (default; sections S4c2, S4c4; used in E0): each prompt once, the run ends when the last one ends.
          window mode (sections S4w2, S4w4; tried in E0b, not adopted for E1/E2): for --s4-window-s seconds each client takes the next prompt
            as soon as its previous request ends, cycling through the list (cycle k > 0 uses seed (id, "<repeat>c<k>"));
            at the end of the window every request still running is cut (cut_at_deadline) and no new one starts,
            so the clients stay busy for the whole window. Then wait until the GPU is idle before the next window.
  idle    30 s with no request (idle power of the loaded server)
  probe   prefix-cache probe (L-log-32k three times: nonce A, A again, B; 16 output tokens) and
          sampling probe (T07 with one fixed nonce: seed 1, seed 1 again, seed 2; 256 output tokens)

Every request starts with a "Session nonce: <random hex>" line at the top of the system message (unless --nonce none),
so an engine cannot reuse a cached prefix between repeats. Output goes to <out>/requests.jsonl (one line per request,
with the full text: these prompts are public), <out>/monitor.csv and <out>/block.json.
"""
import argparse
import hashlib
import json
import os
import platform
import queue
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engines  # noqa: E402
import stream  # noqa: E402
from monitor import Monitor, mem_avail_gib  # noqa: E402

PROMPTS = HERE.parent.parent / 'prompts'
WARMUP = ['W01', 'T01']   # E0/E0b used C01 and W01; C01 alone took 13-14 min
MAX_WARMUP = 8192
CATS = ['code', 'math', 'writing', 'chinese', 'tool']
MAX_SHORT, MAX_LONG = 32768, 32768   # E0 used 32768 and 4096, E0b 32768 and 16384


def load_prompts(root=PROMPTS):
    short = [json.loads(l) for l in (root / 'short' / 'prompts.jsonl').read_text().splitlines()]
    longc = [json.loads(l) for l in (root / 'longctx' / 'longctx.jsonl').read_text().splitlines()]
    return {r['id']: r for r in short}, {r['id']: r for r in longc}


def s1_order(short, split='test'):
    by_cat = {c: sorted(r['id'] for r in short.values() if r['category'] == c and r['split'] == split) for c in CATS}
    n = max(len(v) for v in by_cat.values())
    return [by_cat[c][i] for i in range(n) for c in CATS if i < len(by_cat[c])]


def s3_order(longc):
    return [f'L-{k}-{n}' for n in ('8k', '32k', '128k') for k in ('log', 'code', 'table', 'notes') if f'L-{k}-{n}' in longc]


def seed_for(pid, repeat):
    return int(hashlib.sha256(f'{pid}|{repeat}'.encode()).hexdigest()[:8], 16) & 0x7fffffff


def with_nonce(messages, nonce):
    msgs = json.loads(json.dumps(messages))
    if nonce is None:
        return msgs
    line = f'Session nonce: {nonce}'
    if msgs and msgs[0]['role'] == 'system':
        msgs[0]['content'] = f'{line}\n\n{msgs[0]["content"]}'
    else:
        msgs.insert(0, {'role': 'system', 'content': line})
    return msgs


class Block:
    def __init__(self, cfg, out, repeat, nonce_mode, limit_s, max_short=MAX_SHORT, max_long=MAX_LONG):
        self.cfg, self.out, self.repeat, self.nonce_mode, self.limit_s = cfg, out, repeat, nonce_mode, limit_s
        self.max_short, self.max_long = max_short, max_long
        self.url = engines.base_url(cfg) + '/v1/chat/completions'
        self.f = open(out / 'requests.jsonl', 'a')
        self.wlock = threading.Lock()
        self.mon = None
        self.n_err = 0

    def body(self, row, max_tokens, nonce, seed):
        b = {'model': self.cfg['model'], 'messages': with_nonce(row['messages'], nonce), 'max_tokens': max_tokens,
             'stream': True, 'stream_options': {'include_usage': True}, 'seed': seed, **self.cfg['sampling'],
             **self.cfg.get('request_extra', {})}
        if row.get('tools'):
            b['tools'] = row['tools']
        return b

    def one(self, row, section, max_tokens, nonce='auto', seed=None, extra=None, deadline=None):
        if nonce == 'auto':
            nonce = None if self.nonce_mode == 'none' else secrets.token_hex(8)
        seed = seed_for(row['id'], self.repeat) if seed is None else seed
        res = stream.send(self.url, self.body(row, max_tokens, nonce, seed), limit_s=self.limit_s,
                          deadline_mono=deadline)
        t0, t1 = res['t0_mono'], res['t0_mono'] + res['t_end']
        rec = {'config': self.cfg['name'], 'repeat': self.repeat, 'section': section, 'id': row['id'],
               'category': row.get('category'), 'seed': seed, 'nonce': nonce, 'max_tokens': max_tokens, **(extra or {}),
               **res, 'energy_j': self.mon.energy_j(t0, t1) if self.mon else None,
               'power_samples': self.mon.samples(t0, t1) if self.mon else None,
               'min_mem_gib': self.mon.min_mem_gib(t0, t1) if self.mon else None}
        with self.wlock:
            self.f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            self.f.flush()
        if res['error'] or res['cancelled']:
            self.n_err += 1
        sp = f'{res["gen_tok_s"]:.1f}' if res['gen_tok_s'] else '-'
        print(f'{time.strftime("%H:%M:%S")} {section:7s} {row["id"]:13s} out={res["completion_tokens"]} '
              f'ttft={res["t_first"] if res["t_first"] is None else round(res["t_first"], 2)} gen={sp} '
              f'finish={res["finish"]} err={res["error"]} cancelled={res["cancelled"]}'
              + (' CUT-AT-DEADLINE' if res['cut_at_deadline'] else ''), flush=True)
        return rec

    def concurrent(self, rows, c, section):
        q = queue.Queue()
        for r in rows:
            q.put(r)
        t0 = time.perf_counter()
        w0 = time.time()

        def worker(k):
            while True:
                try:
                    r = q.get_nowait()
                except queue.Empty:
                    return
                self.one(r, section, self.max_short, extra={'concurrency': c, 'worker': k})

        ts = [threading.Thread(target=worker, args=(k,)) for k in range(c)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        t1 = time.perf_counter()
        return {'concurrency': c, 'start_wall': w0, 'makespan_s': round(t1 - t0, 2),
                'energy_j': self.mon.energy_j(t0, t1) if self.mon else None}

    def window(self, rows, c, section, duration_s):
        lock, state = threading.Lock(), {'i': 0}
        t0, w0 = time.perf_counter(), time.time()
        deadline = t0 + duration_s

        def worker(k):
            while time.perf_counter() < deadline:
                with lock:
                    i = state['i']
                    state['i'] += 1
                row, cycle = rows[i % len(rows)], i // len(rows)
                seed = seed_for(row['id'], self.repeat if cycle == 0 else f'{self.repeat}c{cycle}')
                self.one(row, section, self.max_short, seed=seed, deadline=deadline,
                         extra={'concurrency': c, 'worker': k, 'queue_index': i, 'cycle': cycle})

        ts = [threading.Thread(target=worker, args=(k,)) for k in range(c)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        joined = time.perf_counter() - t0
        settle_s, settled = (0.0, None) if self.cfg.get('external') else self.mon.wait_gpu_idle()
        print(f'{time.strftime("%H:%M:%S")} {section} window done: {state["i"]} requests started; '
              f'clients returned {joined - duration_s:.2f} s after the deadline; GPU idle after {settle_s} s '
              f'(settled {settled})', flush=True)
        return {'concurrency': c, 'mode': 'window', 'start_wall': w0, 'window_s': duration_s,
                't0_mono': t0, 'deadline_mono': deadline, 'n_started': state['i'],
                'clients_returned_after_deadline_s': round(joined - duration_s, 3),
                'settle_s': settle_s, 'settled': settled,
                'energy_j': self.mon.energy_j(t0, deadline) if self.mon else None}


def host_info():
    smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader'],
                         capture_output=True, text=True).stdout.strip()
    return {'kernel': platform.release(), 'gpu': smi, 'python': platform.python_version()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--repeat', type=int, default=1)
    ap.add_argument('--sections', default='warmup,S1,S3,S4')
    ap.add_argument('--nonce', choices=['random', 'none'], default='random')
    ap.add_argument('--limit-s', type=int, default=2400)
    ap.add_argument('--prompts', default=str(PROMPTS))
    ap.add_argument('--max-short', type=int, default=MAX_SHORT)
    ap.add_argument('--max-long', type=int, default=MAX_LONG)
    ap.add_argument('--max-warmup', type=int, default=MAX_WARMUP)
    ap.add_argument('--s4-mode', choices=['window', 'closed'], default='closed')
    ap.add_argument('--s4-window-s', type=float, default=1200)
    a = ap.parse_args()

    cfg = engines.load(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    short, longc = load_prompts(Path(a.prompts))
    sections = a.sections.split(',')
    info = {'config': cfg, 'repeat': a.repeat, 'sections': sections, 'nonce': a.nonce, 'limit_s': a.limit_s,
            'max_short': a.max_short, 'max_long': a.max_long, 'max_warmup': a.max_warmup, 'warmup_ids': WARMUP, 's4_mode': a.s4_mode, 's4_window_s': a.s4_window_s,
            'host': host_info(), 'pid': os.getpid(), 'start_wall': time.time(), 'section_info': {}}
    blk = Block(cfg, out, a.repeat, a.nonce, a.limit_s, a.max_short, a.max_long)
    blk.mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: engines.stop(cfg))
    try:
        info['mem_before_gib'] = round(mem_avail_gib(), 2)
        info['server'] = engines.start(cfg, out / 'server_start.log')
        info['mem_after_load_gib'] = round(mem_avail_gib(), 2)
        print(f'server ready in {info["server"]["startup_s"]} s', flush=True)
        for s in sections:
            t0, w0 = time.perf_counter(), time.time()
            extra = {}
            if s == 'warmup':
                for pid in WARMUP:
                    blk.one(short[pid], 'warmup', a.max_warmup)
            elif s == 'tune':
                for pid in s1_order(short, split='tune'):
                    blk.one(short[pid], 'tune', a.max_short)
            elif s == 'S1':
                for pid in s1_order(short):
                    blk.one(short[pid], 'S1', a.max_short)
            elif s == 'S3':
                for pid in s3_order(longc):
                    blk.one(longc[pid], 'S3', a.max_long)
            elif s == 'S4':
                rows = [short[p] for p in s1_order(short)]
                cs = [c for c in (2, 4) if c <= cfg.get('parallel', 1)]
                if a.s4_mode == 'window':
                    extra['runs'] = [blk.window(rows, c, f'S4w{c}', a.s4_window_s) for c in cs]
                else:
                    extra['runs'] = [blk.concurrent(rows, c, f'S4c{c}') for c in cs]
            elif s == 'idle':
                time.sleep(30)
            elif s == 'probe':
                row = longc['L-log-32k']
                na, nb = secrets.token_hex(8), secrets.token_hex(8)
                for k, n in enumerate((na, na, nb)):
                    blk.one(row, 'probe-cache', 16, nonce=n, extra={'probe_step': k})
                t07 = short['T07']
                nf = secrets.token_hex(8)
                for k, sd in enumerate((1, 1, 2)):
                    blk.one(t07, 'probe-seed', 256, nonce=nf, seed=sd, extra={'probe_step': k})
            else:
                raise SystemExit(f'unknown section {s}')
            t1 = time.perf_counter()
            info['section_info'][s] = {'start_wall': w0, 'seconds': round(t1 - t0, 1),
                                       'energy_j': blk.mon.energy_j(t0, t1), 'mean_power_w': blk.mon.mean_power_w(t0, t1),
                                       'min_mem_gib': blk.mon.min_mem_gib(t0, t1), **extra}
            info['container_state'] = engines.container_running(cfg)
    except Exception as e:  # noqa: BLE001 - record, stop the server, re-raise
        info['error'] = f'{type(e).__name__}: {e}'
        raise
    finally:
        info['container_state_end'] = engines.container_running(cfg)
        try:
            info['stop'] = engines.stop(cfg, out / 'server.log')
        except Exception as e:  # noqa: BLE001
            info['stop_error'] = str(e)
        info['guard_fired'] = blk.mon.guard_fired
        blk.mon.close()
        info['end_wall'] = time.time()
        info['n_request_errors'] = blk.n_err
        (out / 'block.json').write_text(json.dumps(info, indent=1, default=str))
        print('BLOCK-DONE', cfg['name'], 'errors', blk.n_err, flush=True)


if __name__ == '__main__':
    main()
