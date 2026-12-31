"""B2 forward-pass profiling: shared helpers. The B2 launch is Phase 3's (optimized_inference/p2/servers.py b2_cmd),
unchanged except that the profiled variant is started by the host's own Nsight Systems, mounted read-only:

  docker run ... --entrypoint <nsys> IMAGE launch --trace=<T> --cuda-graph-trace=node --session-new=b2 python3 <B2 args>

No extra privileges: CPU sampling (perf_event_open) stays off, only CUDA activity is traced."""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
P4 = Path(__file__).resolve().parents[2] / 'optimized_inference'
sys.path.insert(0, str(P4 / 'p2'))
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness'))
import servers  # noqa: E402
from monitor import Monitor, mem_avail_gib  # noqa: E402

NSYS_ROOT = '/opt/nvidia/nsight-systems/2025.3.2'
NSYS = f'{NSYS_ROOT}/target-linux-sbsa-armv8/nsys'
PLAIN_CMD = servers.b2_cmd
MODEL = servers.MODEL['b2']


def prof_cmd(out_dir, trace='cuda-hw', launch_args=()):
    cmd, port = PLAIN_CMD()
    cmd = list(cmd)
    i = cmd.index('--entrypoint')
    entry, image, rest = cmd[i + 1], cmd[i + 2], cmd[i + 3:]
    assert entry == 'python3' and '@sha256:' in image
    head = cmd[:i] + ['-v', f'{NSYS_ROOT}:{NSYS_ROOT}:ro', '-v', f'{out_dir}:/prof']
    return head + ['--entrypoint', NSYS, image, 'launch', f'--trace={trace}', '--cuda-graph-trace=node',
                   '--session-new=b2', *launch_args, entry, *rest], port


def gpu_free():
    return not servers.sh(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).stdout.strip() 


def routing_cmd():
    """Plain B2 plus the flag that returns the experts each token used (routing data only, never timed)."""
    cmd, port = PLAIN_CMD()
    return [*cmd, '--enable-return-routed-experts'], port


def start(d, prof=None, routing=False):
    """prof = None: plain B2; else dict(trace=...). routing = True: B2 + routing_cmd's flag. Returns cfg, info, log follower."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    assert not (prof and routing)
    servers.BUILDERS['b2'] = routing_cmd if routing else (PLAIN_CMD if prof is None else (lambda: prof_cmd(d, **prof)))
    cfg = servers.server_cfg('b2')
    info = servers.start(cfg, d / 'server_start.json')
    follow = subprocess.Popen(['docker', 'logs', '-f', '-t', cfg['container']], stdout=open(d / 'server_live.log', 'w'),
                              stderr=subprocess.STDOUT)
    return cfg, info, follow


def nsys(cfg, *args, timeout=900):
    return servers.sh(['docker', 'exec', cfg['container'], NSYS, *args], timeout=timeout)


def stream(url, body, path='/v1/chat/completions', timeout=1800):
    """SSE request; returns arrival times and token counts of every chunk that carries tokens."""
    body = {'model': MODEL, 'stream': True, 'stream_options': {'include_usage': True}, 'return_token_ids': True,
            **servers.SAMPLING, **body}
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    times, counts, ids, usage, finish = [], [], [], None, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for line in r:
            if not line.startswith(b'data: '):
                continue
            p = line[6:].strip()
            if p == b'[DONE]':
                break
            j = json.loads(p)
            usage = j.get('usage') or usage
            for c in j.get('choices') or []:
                t = c.get('token_ids')
                finish = c.get('finish_reason') or finish
                if t:
                    times.append(time.perf_counter() - t0); counts.append(len(t)); ids.extend(t)
    return {'times': times, 'counts': counts, 'ids': ids, 'usage': usage, 'finish': finish}


def step_stats(s, skip=20):
    """Chunk = one verify step. Mean step time and tokens per step after the first `skip` chunks."""
    t, n = s['times'][skip:], s['counts'][skip:]
    if len(t) < 10:
        return None
    dt = t[-1] - t[0]
    return {'steps': len(t) - 1, 'ms_per_step': round(1000 * dt / (len(t) - 1), 3), 'tokens_per_step': round(sum(n[1:]) / (len(t) - 1), 3),
            'tok_s': round(sum(n[1:]) / dt, 1)}
