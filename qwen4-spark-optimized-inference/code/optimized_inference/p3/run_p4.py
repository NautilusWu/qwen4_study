"""Phase 3 (PLAN.md, "第三阶段"): one segment = one config x one 25-item block, at concurrency 1.

  python3 -u run_p4.py --bx b1 --block Q2

- Fresh server (p2/servers.py, isolated network), egress check, then E3's warm-up W01 and T01 (cap 8,192, not scored;
  an engine without tool calling may answer T01 with an error: recorded only).
- The block's 25 VRB items in E3's order (Part 1 run_e3.load_rows, seed 7919: Q1 = positions 1-25, Q2 = 26-50,
  Q3 = 51-75, Q4 = 76-100), one at a time: VRB's system prompt + item, seed_for(id, 1), the unified sampling, xhigh,
  max_tokens = 262,144 - official prompt tokens (p2/prompt_counts.json), per-request limit 7 days.
- Retry rule (user, 2026-12-16): only confirmable infrastructure failures (server exited or not answering, connection
  error, HTTP 5xx; the 12 GiB memory guard stops the server, which counts as a crash) are retried, once, with the same
  config and seed; the failed attempt, the restart and the warm-up count in the item's formal time. A second failure
  of the same item, or a second guard trip in the segment, stops the segment (reported). A server that sends nothing
  for STALL_S (30 minutes) counts as not answering (the request ends with TimeoutError and is retried like the other
  infrastructure failures; the 30 minutes count). Model-side outcomes (loops,
  bad format, empty answer, full window) are never retried. HTTP 4xx stops the segment (a request problem).
- Writes private/p3/<bx>_<block>/ (chmod 700): requests.jsonl (replies), preds_<split>.jsonl (VRB format),
  segment.json (ids, counts, times only). Prints ids, counts and times only.
- v2b (PLAN.md, 2026-12-19): --resume-from <id> continues a stopped segment from the item it stopped on, in
  private/p3/<bx>_<block>r/, with a fresh server, egress check and warm-up, the same seeds and the same rules. The
  stopped segment must have stopped on exactly that item. Only p3/run_all.sh's approved resume uses it.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/s0'))
import s0  # noqa: E402  (Part 3, locked: load_prompts, Monitor, mem_avail_gib)
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'p2'))
import client4  # noqa: E402
import servers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality'))
import run_e3  # noqa: E402  (Part 1, locked)

BLOCKS = {'Q1': (0, 25), 'Q2': (25, 50), 'Q3': (50, 75), 'Q4': (75, 100)}
LIMIT_S = 7 * 24 * 3600
WARM_CAP = 8192
STALL_S = 1800  # Phase 2: longest silence 114 s (a 254K prefill), longest gap between chunks 0.29 s


def infra_failure(rec, cfg):
    """True for a confirmable infrastructure failure; False for a model outcome; 'stop' for HTTP 4xx."""
    st = rec.get('http_status')
    if st is not None and 400 <= st < 500:
        return 'stop'
    if (st is not None and st >= 500) or (rec.get('error') and st in (None, 200)):
        return True
    alive = bool(servers.sh(['docker', 'ps', '-q', '-f', f'name=^{cfg["container"]}$']).stdout.strip())
    return not alive and rec.get('finish') is None


def warm(blk, short):
    for pid in ('W01', 'T01'):
        blk.one(short[pid], 'warmup', WARM_CAP, nonce=None)


def select(bx, block, resume_from=None, p3=None):
    """The rows to run, the output directory name and the block position of the first row (v2b: resume)."""
    p3 = p3 or ROOT / 'private' / 'p3'
    rows = run_e3.load_rows()[slice(*BLOCKS[block])]
    name = f'{bx}_{block}'
    if not resume_from:
        return rows, name, 0
    prev = json.loads((p3 / name / 'segment.json').read_text())
    ids = [r['id'] for r in rows]
    k0 = ids.index(resume_from)
    assert prev['items'] == ids and prev['stopped'] and prev['items_done'] == k0, 'not where the segment stopped'
    assert set(prev.get('formal_s', {})) == set(ids[:k0]), 'the stopped segment did not finish the items before it'
    return rows[k0:], name + 'r', k0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bx', required=True, choices=['b0', 'b1', 'b2', 'b3'])
    ap.add_argument('--block', required=True, choices=list(BLOCKS))
    ap.add_argument('--resume-from', default=None, help='v2b: continue a stopped segment from this item')
    a = ap.parse_args()
    rows, name, k0 = select(a.bx, a.block, a.resume_from)
    out = ROOT / 'private' / 'p3' / name
    out.mkdir(parents=True, exist_ok=False)
    out.chmod(0o700)
    servers.use_container_urls()
    cfg = servers.server_cfg(a.bx)
    short, _ = s0.load_prompts()
    counts = json.loads((ROOT / 'p2' / 'prompt_counts.json').read_text())
    seg = {'bx': a.bx, 'block': a.block, 'items': [r['id'] for r in rows], 'start_wall': time.time(),
           'mem_before_gib': round(s0.mem_avail_gib(), 2), 'restarts': [], 'items_done': 0, 'stopped': None}
    if a.resume_from:
        seg.update({'resume_of': f'{a.bx}_{a.block}', 'first_pos': k0})
    mon = s0.Monitor(out / 'monitor.csv', on_low_memory=lambda: servers.sh(['docker', 'kill', cfg['container']]))
    guard_trips = 0

    def boot():
        t = time.monotonic()
        info = servers.start(cfg, out / f'server_start_{len(seg["restarts"])}.json')
        blk = client4.P4Block(cfg, out, 1, 'none', LIMIT_S, max_short=32768)
        blk.mon = mon
        blk.stall_s = STALL_S
        eg = servers.egress_check(cfg)
        if not eg['isolated'] or not eg['host_reaches_server']:
            raise SystemExit(f'STOP egress check failed: {eg}')
        warm(blk, short)
        return blk, {'startup_s': info['startup_s'], 'boot_and_warm_s': round(time.monotonic() - t, 1),
                     'mem_after_load_gib': round(s0.mem_avail_gib(), 2), 'egress': eg}

    try:
        blk, b = boot()
        seg['boot'] = b
        print(f'P3 {a.bx} {a.block} ready in {b["startup_s"]} s (boot+warm {b["boot_and_warm_s"]} s), '
              f'MemAvailable {b["mem_after_load_gib"]} GiB', flush=True)
        for k, row in enumerate(rows, start=k0):
            cap = servers.WINDOW - counts[row['id']]
            rec = blk.one(row, 'vrb', cap, nonce=None, extra={'attempt': 1, 'block_pos': k})
            formal = rec['t_end']
            kind = infra_failure(rec, cfg)
            if kind == 'stop':
                seg['stopped'] = f'HTTP {rec.get("http_status")} on {row["id"]}'
                break
            if kind:
                guard_trips += int(mon.guard_fired)
                if guard_trips >= 2:
                    seg['stopped'] = f'second guard trip at {row["id"]}'
                    break
                t = time.monotonic()
                servers.stop(cfg, out / f'server_crash_{len(seg["restarts"])}.log')
                mon.guard_fired = False
                blk, b = boot()
                restart_s = round(time.monotonic() - t, 1)
                seg['restarts'].append({'id': row['id'], 'error': (rec.get('error') or '')[:200],
                                        'http_status': rec.get('http_status'), 'restart_s': restart_s, **b})
                rec2 = blk.one(row, 'vrb', cap, nonce=None, extra={'attempt': 2, 'block_pos': k,
                                                                   'retry_overhead_s': formal + restart_s})
                formal += restart_s + rec2['t_end']
                if infra_failure(rec2, cfg):
                    seg['stopped'] = f'retry failed on {row["id"]}'
                    break
            seg.setdefault('formal_s', {})[row['id']] = round(formal, 3)
            seg['items_done'] += 1
    except SystemExit as e:
        seg['stopped'] = str(e)
    except Exception as e:  # noqa: BLE001
        seg['stopped'] = f'crash: {type(e).__name__}: {e}'[:400]
    finally:
        seg['guard_fired_last'] = mon.guard_fired
        try:
            seg['stop'] = servers.stop(cfg, out / 'server.log')
        except Exception as e:  # noqa: BLE001
            seg['stop_error'] = str(e)
        mon.close()
        seg['end_wall'] = time.time()
        recs = [json.loads(line) for line in open(out / 'requests.jsonl')] if (out / 'requests.jsonl').exists() else []
        final = {}
        for r in recs:
            if r['section'] == 'vrb':
                final[r['id']] = r  # attempt 2 (if any) overwrites attempt 1
        split_of = {r['id']: r['split'] for r in run_e3.load_rows()}
        files = {s: open(out / f'preds_{s}.jsonl', 'w') for s in run_e3.SPLITS}
        for i in seg['items']:
            if i in final:
                r = final[i]
                p = {'id': i, 'response': r['answer'] or '', 'latency_seconds': seg.get('formal_s', {}).get(i, r['t_end'])}
                if isinstance(r.get('completion_tokens'), int):
                    p['completion_tokens'] = r['completion_tokens']
                files[split_of[i]].write(json.dumps(p, ensure_ascii=False) + '\n')
        for f in files.values():
            f.close()
        seg['first_attempt_ok'] = sum(1 for r in recs if r['section'] == 'vrb' and r.get('attempt') == 1
                                      and not infra_failure(r, {'container': cfg['container']}))
        (out / 'segment.json').write_text(json.dumps(seg, indent=1, default=str))
        print(f'P3-DONE {a.bx} {a.block}{" resume" if a.resume_from else ""} items {seg["items_done"]}/{len(rows)} '
              f'restarts {len(seg["restarts"])} '
              f'stopped {seg["stopped"]}', flush=True)


if __name__ == '__main__':
    main()
