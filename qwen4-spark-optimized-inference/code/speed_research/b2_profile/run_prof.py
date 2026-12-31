"""B2 forward-pass profile (PLAN.md): M1 read floors, R1 plain, R2 under nsys, R3 expert routing. Prints ids, counts and times only.

  setsid nohup python3 -u run_prof.py > run.log 2>&1 &
"""
import base64
import json
import re
import subprocess
import time
import urllib.request

import common as c

OUT = c.HERE / 'results'
TOK = json.loads((c.HERE / 'private/ctx_tok.json').read_text())
ITEMS = ('VRB-P021', 'VRB-P034', 'VRB-P037', 'VRB-P038')
CTX = [(i, n) for n in (4096, 32768, 131072) for i in ITEMS] + [('VRB-P021', 200000), ('VRB-P038', 200000)]
GEN = 1500
EXPERT = 1179648, 589824            # bytes of one expert's gate_up / down (NVFP4: 4-bit weights + FP8 scale per 16)
SIZES = {'hc_down': 2228224, 'hc_up': 2097152, 'gdn_in': 25165824, 'gdn_out': 8388608, 'att_in': 20185088, 'att_out': 8388608,
         'shared_gate_up': 2097152, 'shared_down': 1048576, 'router': 1048576, 'ple_kv': 20971520, 'lm_head': 508559360,
         'd_fc': 20971520, 'd_qkv': 5242880, 'd_o': 4194304, 'd_gate_up': 25165824, 'd_down': 12582912, 'd_conv': 2097152,
         'd_ctx_kv': 10485760, 'd_head': 56623104, 'd_proj': 1048576}
E_GRID = (8, 12, 16, 20, 24, 28, 32)


def m1():
    """F(size): best of 288 launch configurations on cold buffers, then 3 fresh processes with the winner."""
    exe, res = str(c.HERE / 'bw/bw_groups'), {}
    todo = sorted(set(SIZES.values()) | {e * b for e in E_GRID for b in EXPERT})
    for b in todo:
        tot = max(1 << 30, 2 * b)
        r = subprocess.run([exe, 'cold', str(b), str(tot), '3'], capture_output=True, text=True, check=True)
        rows = sorted((json.loads(x) for x in r.stdout.splitlines()), key=lambda x: x['us_median'])
        conf = []
        for _ in range(3):
            q = subprocess.run([exe, 'cold', str(b), str(tot), '15', rows[0]['cfg']], capture_output=True, text=True, check=True)
            conf.append(json.loads(q.stdout)['us_median'])
        f = sorted(conf)[1]
        res[b] = {'cfg': rows[0]['cfg'], 'us': f, 'confirm': conf, 'gb_s': round(b / f / 1e3, 1)}
    (OUT / 'm1.json').write_text(json.dumps(res, indent=1))
    print('PROF-M1 sizes', len(res), 'GB/s range', min(v['gb_s'] for v in res.values()), max(v['gb_s'] for v in res.values()), flush=True)


def spec(url):
    t = urllib.request.urlopen(url + '/metrics', timeout=30).read().decode()
    return {k: float(m.group(1)) if (m := re.search(rf'^vllm:spec_decode_num_{k}_total(?:\{{[^}}]*\}})? ([0-9.e+]+)$', t, re.M)) else None
            for k in ('drafts', 'draft_tokens', 'accepted_tokens')}


def contexts(url):
    out = []
    for item, n in CTX:
        v = TOK[item]
        r = post(url, '/v1/chat/completions', {'model': c.MODEL, 'messages': v['messages'], 'max_tokens': 1, 'temperature': 0, 'return_token_ids': True,
                                               'chat_template_kwargs': {'reasoning_effort': 'xhigh'}})
        p = r['prompt_token_ids']
        assert len(p) == v['prompt_tokens'], (item, len(p), v['prompt_tokens'])
        ids = p + v['reasoning_ids'][:n - len(p)]
        assert len(ids) == n
        out.append((item, n, ids))
    return out


def post(url, path, body, timeout=1800):
    r = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())


def boot(name, **kw):
    d = OUT / name
    d.mkdir()
    for attempt in (1, 2):
        t0 = time.time()
        while not c.gpu_free() or c.mem_avail_gib() < 100:
            assert time.time() - t0 < 1200, 'GPU not idle'
            time.sleep(5)
        try:
            cfg, info, fol = c.start(d, **kw)
            break
        except Exception as e:  # noqa: BLE001
            print(f'start {name} attempt {attempt} failed: {e}'[:400], flush=True)
            c.servers.stop({'container': 'p4-b2'}, d / f'server_attempt{attempt}.log')
    else:
        raise SystemExit(f'STOP {name} failed to start twice')
    mon = c.Monitor(d / 'monitor.csv', on_low_memory=lambda: c.servers.sh(['docker', 'kill', 'p4-b2']))
    eg = c.servers.egress_check(cfg)
    (d / 'egress.json').write_text(json.dumps(eg, indent=1))
    if not (eg['isolated'] and eg['host_reaches_server']):
        raise SystemExit('STOP egress check failed')
    print(f'PROF-{name} started {info["startup_s"]} s, MemAvailable {c.mem_avail_gib():.1f} GiB', flush=True)
    return d, cfg, mon


def halt(d, cfg, mon):
    c.servers.stop(cfg, d / 'server.log')
    fired = mon.guard_fired
    mon.close()
    if fired:
        raise SystemExit('STOP memory guard fired')


def generate(url, ids, seed):
    a = spec(url)
    s = c.stream(url, {'prompt': ids, 'max_tokens': GEN, 'seed': seed}, path='/v1/completions')
    time.sleep(1)
    b = spec(url)
    return s, {k: (b[k] - a[k]) if None not in (a[k], b[k]) else None for k in a}


def timed(name, reps, prof=None):
    d, cfg, mon = boot(name, **({'prof': prof} if prof else {}))
    try:
        ctx = contexts(cfg['url'])
        generate(cfg['url'], ctx[0][2], 1)                   # warm-up, not recorded
        with open(d / 'requests.jsonl', 'w') as f:
            for rep in range(1, reps + 1):
                for k, (item, n, ids) in enumerate(ctx):
                    if prof:
                        r = c.nsys(cfg, 'start', '--session=b2', '--sample=none', '--cpuctxsw=none', '-o', f'/prof/{k:02d}', '--force-overwrite=true')
                        assert r.returncode == 0, r.stderr[-300:]
                    s, sp = generate(cfg['url'], ids, 7_000_000 + 100 * rep + k)
                    if prof:
                        r = c.nsys(cfg, 'stop', '--session=b2')
                        assert r.returncode == 0 and (d / f'{k:02d}.nsys-rep').exists(), r.stderr[-300:]
                    st = c.step_stats(s)
                    f.write(json.dumps({'k': k, 'rep': rep, 'item': item, 'pos': n, 'stats': st, 'spec': sp, 'finish': s['finish'],
                                        'tokens': len(s['ids']), 'times': [round(t, 5) for t in s['times']], 'counts': s['counts']}) + '\n')
                    f.flush()
                    assert st is not None, (item, n, len(s['ids']))
                    print(f'PROF-{name} rep {rep} {k:02d} {item} @{n}: {st["ms_per_step"]} ms/step, {st["tokens_per_step"]} tok/step, {st["tok_s"]} tok/s', flush=True)
    finally:
        halt(d, cfg, mon)


def routing():
    d, cfg, mon = boot('r3', routing=True)
    try:
        with open(d / 'requests.jsonl', 'w') as f:
            for k, (item, n, ids) in enumerate(contexts(cfg['url'])):
                r = post(cfg['url'], '/v1/completions', {'model': c.MODEL, 'prompt': ids, 'max_tokens': GEN, 'seed': 7_000_100 + k, 'return_token_ids': True,
                                                         'routed_experts_prompt_start': n, **c.servers.SAMPLING})
                ch = r['choices'][0]
                raw = base64.b64decode(ch['routed_experts'])
                (d / f'{k:02d}.npy').write_bytes(raw)
                f.write(json.dumps({'k': k, 'item': item, 'pos': n, 'tokens': len(ch['token_ids']), 'npy_bytes': len(raw)}) + '\n')
                print(f'PROF-r3 {k:02d} {item} @{n}: {len(ch["token_ids"])} tokens, routing {len(raw)} bytes', flush=True)
    finally:
        halt(d, cfg, mon)


def main():
    assert c.gpu_free(), 'GPU not free'
    OUT.mkdir()
    m1()
    timed('r1', 2)
    timed('r2', 1, prof={'trace': 'cuda-hw'})
    routing()
    print('PROF-DONE', time.strftime('%Y-%m-%dT%H:%M:%S%z'), flush=True)


if __name__ == '__main__':
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        print(f'STOP {type(e).__name__}: {e}'[:500], flush=True)
        raise
