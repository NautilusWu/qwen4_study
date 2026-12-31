"""Next-token distributions of several servers on the same recorded texts (hook/).   python3 kd_run.py <name> <fp8|opt|new> [n texts]
Texts: B2's own replies to the 14 public VRB items of ../drafter_ft's test split. Writes private/kd/<name>/<tag>.*.npy; prints ids, counts and rates only."""
import json
import sys
import time
from pathlib import Path

import run_new as rn
from run_new import HERE, rb
c, rp = rb.c, rb.rp
sys.path.insert(0, str(HERE.parent / 'drafter_ft'))
from collect import npy  # noqa: E402

SNAP = '/hf/extra/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/96ea0a8503cae69ab63ba4710bce595e50d2998e'


def hooked(argv, kind, ckpt, feat, util):
    argv = list(argv)
    argv[argv.index('--gpu-memory-utilization') + 1] = util                       # room for the hook's fp32 output head
    add = ['-e', f'KD_CAP={kind}', '-e', f'KD_CKPT={ckpt}', '-e', 'PYTHONPATH=/hook', '-v', f'{HERE}/hook:/hook:ro', '-v', f'{feat}:/hook/run']
    argv[2:2] = add                                                              # after "docker run"
    return argv


def fp8_cmd(feat):
    argv, port = c.servers.b0_cmd()
    i = argv.index('--speculative-config')
    argv[i:i + 2] = ['--enforce-eager']                                          # reading only: no drafts, no captured graphs the hook could miss
    return hooked(argv, 'vllm', SNAP, feat, '0.70'), port


def boot(d, kind, feat):
    if kind != 'fp8':
        argv, port = rn.new_cmd() if kind == 'new' else rb.opt_cmd()
        c.PLAIN_CMD = lambda: (hooked(argv, 'b2', '/models/Qwen4-35B-A3B-NVFP4', feat, '0.72'), port)
        rp.OUT = d.parent; d.parent.mkdir(parents=True, exist_ok=True)
        return rp.boot(d.name)
    d.mkdir(parents=True)
    c.servers.BUILDERS['b0'] = lambda: fp8_cmd(feat)
    cfg = c.servers.server_cfg('b0')
    info = c.servers.start(cfg, d / 'server_start.json')
    mon = c.Monitor(d / 'monitor.csv', on_low_memory=lambda: c.servers.sh(['docker', 'kill', 'p4-b0']))
    eg = c.servers.egress_check(cfg)
    (d / 'egress.json').write_text(json.dumps(eg, indent=1))
    if not (eg['isolated'] and eg['host_reaches_server']):
        raise SystemExit('STOP egress check failed')
    print(f'KD {d.name} started {info["startup_s"]} s, MemAvailable {c.mem_avail_gib():.1f} GiB', flush=True)
    return d, cfg, mon


def main(name, kind, n=None):
    assert c.gpu_free(), 'GPU not free'
    feat = HERE / 'private/kd' / name
    feat.mkdir(parents=True, exist_ok=True)

    def tell(**kw):
        (feat / 'cmd.tmp').write_text(json.dumps(kw))
        (feat / 'cmd.tmp').rename(feat / 'cmd.json')
    tell(on=False)
    T = [t for t in json.loads((HERE.parent / 'drafter_ft/private/texts.json').read_text()) if t['split'] == 'test' and t['run'] == 'B2']
    T = sorted(T, key=lambda t: len(t['ids']))[:n]
    d, cfg, mon = boot(HERE / 'results/kd' / name, kind, feat)
    try:
        t0, tot = time.time(), 0
        for k, t in enumerate(T):
            ids, f = t['ids'], feat / f'{t["tag"]}.ids.npy'
            tell(on=True, tag=t['tag'], n=len(ids))
            rp.post(cfg['url'], '/v1/completions', {'model': cfg['model'], 'prompt': ids, 'max_tokens': 1, 'temperature': 0, 'seed': 1, 'cache_salt': f'k{k}'})
            for _ in range(600):
                if f.exists() and f.stat().st_size >= 4 * len(ids) and npy(f, last=True) != -1:
                    break
                time.sleep(0.1)
            tell(on=False)
            got = npy(f) if f.exists() else []
            miss = sum(a != b for a, b in zip(got, ids)) + len(ids) - len(got)
            tot += len(ids)
            print(f'KD {name} {t["tag"]} {len(ids)} tokens, rows missing {miss}, {tot / (time.time() - t0):.0f} tok/s', flush=True)
            if miss:
                raise SystemExit('STOP rows missing')
    finally:
        rp.halt(d, cfg, mon)
    print('KD-DONE', name, flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
