"""Distribution test (dist_test/PLAN.md, Q-010): does vLLM's MTP speculative sampling change the output distribution?

Three servers, all from Phase 3's B0 command (p2/servers.py b0_cmd), differing in one item each:
  S1 = B0 as run (snapshot 96ea0a85, MTP 3); S0 = S1 without --speculative-config; S2 = snapshot 7e689cc8 (old MTP).
Batches (seeds = 1e6 * batch code + 1e4 * prompt number + i), requests of a batch shuffled across prompts (seed 7):
  S0: S0a (P1-P5), S0t (P1-P4 at temperature 0.9), S0b (P1-P5); S1: S1 (P1-P5), S1c1 (P1, P3, one at a time); S2: S2.
Public prompts only (prompts.json). Writes results/<batch>/samples.jsonl, metrics snapshots, per-server start info,
logs, monitor and egress check, and results/run.json. Prints DIST-BATCH lines, then DIST-DONE or STOP <reason>.

  setsid nohup python3 -u dist_test/run_dist.py > dist_test/run.log 2>&1 &
"""
import json
import random
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'p2'))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness'))
import servers  # noqa: E402  (Phase 3, locked in plan_v2b.lock)
from monitor import Monitor, mem_avail_gib  # noqa: E402  (Part 1 harness, locked in plan_v2b.lock)

OUT = HERE / 'results'
PROMPTS = json.loads((HERE / 'prompts.json').read_text())
NEW, OLD = '96ea0a8503cae69ab63ba4710bce595e50d2998e', '7e689cc8aa1658cac9c3186dacd502852f312385'
MAX_TOKENS = 16
N_MAIN, N_C1 = 2000, 800
SAMPLING = dict(servers.SAMPLING)           # temperature 1.0, top_p 0.95, top_k 20, min_p 0, penalties off
SPEC_LINE = re.compile(r'SpecDecoding metrics:.*?Accepted: (\d+) tokens, Drafted: (\d+) tokens')
ANSI = re.compile(r'\x1b\[[0-9;]*m')

# (batch, code, prompts, n per prompt, concurrency, temperature)
PLAN = {
    's0': [('S0a', 1, ['P1', 'P2', 'P3', 'P4', 'P5'], N_MAIN, 32, 1.0),
           ('S0t', 3, ['P1', 'P2', 'P3', 'P4'], N_MAIN, 32, 0.9),
           ('S0b', 2, ['P1', 'P2', 'P3', 'P4', 'P5'], N_MAIN, 32, 1.0)],
    's1': [('S1', 4, ['P1', 'P2', 'P3', 'P4', 'P5'], N_MAIN, 32, 1.0),
           ('S1c1', 5, ['P1', 'P3'], N_C1, 1, 1.0)],
    's2': [('S2', 6, ['P1', 'P2', 'P3', 'P4', 'P5'], N_MAIN, 32, 1.0)],
}


def server_cmd(sx):
    cmd, port = servers.b0_cmd()
    cmd = list(cmd)
    cmd[cmd.index('--name') + 1] = f'dt-{sx}'
    if sx == 's0':
        i = cmd.index('--speculative-config')
        del cmd[i:i + 2]
    if sx == 's2':
        cmd = [c.replace(NEW, OLD) for c in cmd]
        assert any(OLD in c for c in cmd)
    return cmd, port


def idle(timeout_s=1200):
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if not servers.sh(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).stdout.strip() \
                and mem_avail_gib() >= 100:
            return True
        time.sleep(5)
    return False


def start(sx, d):
    servers.ensure_net()
    cmd, port = server_cmd(sx)
    cfg = {'container': f'dt-{sx}', 'url': None}
    servers.sh(['docker', 'rm', '-f', cfg['container']])
    t0 = time.time()
    r = servers.sh(cmd)
    if r.returncode != 0:
        raise RuntimeError(f'docker run failed: {r.stderr[-300:]}')
    ip = ''
    for _ in range(60):
        ip = servers.container_ip(cfg['container'])
        if ip:
            break
        time.sleep(1)
    cfg['url'] = f'http://{ip}:{port}'
    while time.time() - t0 < 2400:
        if not servers.sh(['docker', 'ps', '-q', '-f', f'name=^{cfg["container"]}$']).stdout.strip():
            logs = servers.sh(['docker', 'logs', '--tail', '80', cfg['container']])
            (d / 'server_failed.log').write_text(logs.stdout + logs.stderr)
            raise RuntimeError('server exited during startup')
        if servers.healthy(cfg['url']):
            try:
                if urllib.request.urlopen(cfg['url'] + '/v1/models', timeout=5).status == 200:
                    break
            except Exception:  # noqa: BLE001
                pass
        time.sleep(5)
    else:
        raise RuntimeError('server not ready in time')
    insp = json.loads(servers.sh(['docker', 'inspect', cfg['container']]).stdout)[0]
    info = {'startup_s': round(time.time() - t0, 1), 'url': cfg['url'], 'image_id': insp['Image'], 'cmd': cmd,
            'network': list(insp['NetworkSettings']['Networks'])}
    (d / 'server_start.json').write_text(json.dumps(info, indent=1))
    return cfg, info


def post(url, body, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def body_for(pid, seed, temperature, token_ids):
    p = PROMPTS[pid]
    b = {'model': 'Qwen4-35B-A3B-FP8', 'max_tokens': MAX_TOKENS, 'seed': seed, **SAMPLING, 'temperature': temperature}
    if token_ids:
        b['return_token_ids'] = True
    if p['kind'] == 'chat':
        b['messages'] = p['messages']
        b['chat_template_kwargs'] = {'reasoning_effort': 'xhigh'}
    else:
        b['prompt'] = p['prompt']
    return b, ('/v1/chat/completions' if p['kind'] == 'chat' else '/v1/completions')


def one(url, pid, seed, temperature, token_ids):
    b, path = body_for(pid, seed, temperature, token_ids)
    t0 = time.time()
    try:
        r = post(url + path, b)
    except Exception as e:  # noqa: BLE001
        return {'pid': pid, 'seed': seed, 'error': f'{type(e).__name__}: {e}'[:200]}
    c = r['choices'][0]
    if 'message' in c:
        m = c['message']
        text = (m.get('reasoning') or m.get('reasoning_content') or '') + (m.get('content') or '')
    else:
        text = c.get('text') or ''
    rec = {'pid': pid, 'seed': seed, 'text': text, 'finish': c.get('finish_reason'),
           'completion_tokens': (r.get('usage') or {}).get('completion_tokens'), 'secs': round(time.time() - t0, 3)}
    tid = c.get('token_ids')
    if tid is not None:
        rec['token_ids'] = tid
    return rec


def spec_counts(container, since):
    logs = servers.sh(['docker', 'logs', '--since', since, container])
    acc = dra = n = 0
    for line in (logs.stdout + logs.stderr).splitlines():
        m = SPEC_LINE.search(ANSI.sub('', line))
        if m:
            acc += int(m.group(1)); dra += int(m.group(2)); n += 1
    return {'spec_lines': n, 'accepted': acc, 'drafted': dra}


def metrics(url, path):
    try:
        path.write_text(urllib.request.urlopen(url + '/metrics', timeout=30).read().decode())
    except Exception as e:  # noqa: BLE001
        path.write_text(f'unavailable: {type(e).__name__}')


def run_batch(cfg, sx, batch, code, pids, n, conc, temperature, token_ids):
    d = OUT / batch
    d.mkdir(parents=True, exist_ok=False)
    jobs = [(pid, code * 1_000_000 + int(pid[1:]) * 10_000 + i) for pid in pids for i in range(n)]
    random.Random(7).shuffle(jobs)
    metrics(cfg['url'], d / 'metrics_before.txt')
    since = time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(time.time() - 1)) + 'Z'
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        recs = list(ex.map(lambda j: one(cfg['url'], j[0], j[1], temperature, token_ids), jobs))
    secs = time.time() - t0
    time.sleep(12)  # one more stats interval so the batch's last SpecDecoding line is logged
    metrics(cfg['url'], d / 'metrics_after.txt')
    with open(d / 'samples.jsonl', 'w') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    errs = sum(1 for r in recs if r.get('error'))
    toks = sum(r.get('completion_tokens') or 0 for r in recs)
    res = {'batch': batch, 'server': sx, 'requests': len(recs), 'errors': errs, 'secs': round(secs, 1),
           'tokens': toks, 'tok_s': round(toks / secs, 1), 'concurrency': conc, 'temperature': temperature,
           'with_token_ids': sum(1 for r in recs if 'token_ids' in r), **spec_counts(cfg['container'], since)}
    print('DIST-BATCH', json.dumps(res), flush=True)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    run = {'batches': [], 'servers': {}}
    for sx in ('s0', 's1', 's2'):
        d = OUT / sx
        d.mkdir()
        if not idle():
            print('STOP GPU not idle before', sx, flush=True)
            break
        cfg = None
        for attempt in (1, 2):
            try:
                cfg, info = start(sx, d)
                break
            except Exception as e:  # noqa: BLE001
                print(f'start {sx} attempt {attempt} failed: {e}', flush=True)
                servers.stop({'container': f'dt-{sx}'}, d / f'server_attempt{attempt}.log')
        if cfg is None:
            print('STOP server', sx, 'failed to start twice', flush=True)
            break
        mon = Monitor(d / 'monitor.csv', on_low_memory=lambda c=cfg['container']: servers.sh(['docker', 'kill', c]))
        stop_reason = None
        try:
            eg = servers.egress_check(cfg)
            (d / 'egress.json').write_text(json.dumps(eg, indent=1))
            if not (eg['isolated'] and eg['host_reaches_server']):
                stop_reason = 'egress check failed'
            else:
                for i in range(4):  # warm-up, not recorded
                    one(cfg['url'], 'P1' if i % 2 == 0 else 'P5', 999_000 + i, 1.0, False)
                probe = one(cfg['url'], 'P1', 999_100, 1.0, True)
                token_ids = not probe.get('error') and 'token_ids' in probe
                run['servers'][sx] = {**info, 'token_ids_supported': token_ids}
                for (batch, code, pids, n, conc, temp) in PLAN[sx]:
                    res = run_batch(cfg, sx, batch, code, pids, n, conc, temp, token_ids)
                    run['batches'].append(res)
                    if res['errors'] > 0.01 * res['requests']:
                        stop_reason = f'{batch}: {res["errors"]} errors'
                        break
                    if sx in ('s1', 's2') and res['drafted'] == 0:
                        stop_reason = f'{batch}: no drafts logged (speculative decoding not active)'
                        break
                    if sx == 's0' and res['drafted'] > 0:
                        stop_reason = f'{batch}: drafts logged with MTP off'
                        break
                    if mon.guard_fired:
                        stop_reason = 'memory guard fired'
                        break
        finally:
            run['servers'].setdefault(sx, {})['guard_fired'] = mon.guard_fired
            servers.stop(cfg, d / 'server.log')
            mon.close()
            (OUT / 'run.json').write_text(json.dumps(run, indent=1))
        if stop_reason:
            print('STOP', stop_reason, flush=True)
            return
    else:
        print('DIST-DONE', time.strftime('%Y-%m-%dT%H:%M:%S%z'), flush=True)
        return


if __name__ == '__main__':
    main()
