"""Part 4: start / stop the four servers on the isolated Docker network (PLAN.md, phases 2 and 3).

Every server runs in a container on the internal network NET (no route out); the host talks to it by container IP.
Changes from the authors' launches are only the ones PLAN.md allows (network, ports, names, paths, window 262,144,
memory settings for the 12 GiB guard); each function below says which.

    cfg = server_cfg('b1'); start(cfg, log_path); ... stop(cfg, log_path)
The returned cfg works with the Part 1 harness (engines.base_url is pointed at cfg['url'] by use_container_urls()).
"""
import json
import os
import shlex
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HUB = Path(os.environ.get('HF_DIR', 'HF_DIR_not_set')) / 'extra/hub'
NET = 'p4net'
RADIX = HUB.parent / 'p4-localdirs/Qwen4-35B-A3B-NVFP4'    # hard links to the HF blobs (plain files, as run.sh expects)
DFLASH = HUB.parent / 'p4-localdirs/Qwen4-35B-A3B-Dflash2'
NINFER_ART = HUB / 'models--neroued--Qwen4-35B-A3B-NInfer/snapshots/3250bca609af3575a8f22f775171453effb5d897'
W3 = ('/hf/hub/models--prestonlogan--Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana/snapshots/'
      '4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68')
WINDOW = 262144

SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 0.0,
            'repetition_penalty': 1.0}


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def ensure_net():
    if sh(['docker', 'network', 'inspect', NET]).returncode != 0:
        r = sh(['docker', 'network', 'create', '--internal', NET])
        assert r.returncode == 0, r.stderr


def container_ip(name):
    r = sh(['docker', 'inspect', '-f', '{{(index .NetworkSettings.Networks "%s").IPAddress}}' % NET, name])
    return r.stdout.strip()


def b0_cmd():
    """B0 = Part 3 A3 config with the new MTP snapshot (configs/b0_new.json). Changes: --network host -> NET,
    vLLM --host 127.0.0.1 -> 0.0.0.0 (so the host can reach it by IP), container name."""
    c = json.loads((ROOT / 'configs/b0_new.json').read_text())
    args = [os.path.expandvars(x) for x in c['docker_args']]   # the config has ${HF_DIR}, ${SB_CACHE_DIR}
    i = args.index('--network')
    args[i + 1] = NET
    cmd = list(c['cmd'])
    cmd[cmd.index('--host') + 1] = '0.0.0.0'
    return ['docker', 'run', '-d', '--name', 'p4-b0'] + args + [c['image']] + cmd, c['port']


def b1_cmd():
    """B1 = NInfer c64a4600f, the author's examples/configs/spark-qwen4-35b-a3b.toml with our model path, server host
    0.0.0.0 (container network) and memory_headroom 20GiB (p2/b1.toml; 12 GiB guard)."""
    return ['docker', 'run', '-d', '--name', 'p4-b1', '--gpus', 'all', '--network', NET, '--user', '1000:1000',
            '-e', 'HOME=/tmp', '-v', f'{ROOT}/src/ninfer:/src:ro', '-v', f'{HUB.parent}:/hf:ro',
            '-v', f'{ROOT}/p2:/cfg:ro', 'ninfer-build:13.4.3',
            '/src/build/dgx-spark-release/apps/ninfer-serve', '--config', '/cfg/b1.toml'], 8080


def b2_cmd():
    """B2 = the docker command Alssndr0's run.sh prints with DRY_RUN=1 (same image, env, mounts and flags), with
    -p 127.0.0.1:8000:8000 -> --network NET, container name p4-b2.
    v2b (PLAN.md, 2026-12-19, the user chose option A): --max-model-len stays at the author's 300000. Phases 2-3 used
    262144, and with it the engine stopped near 260,730 tokens ("exceeds row capacity", KB-022). The 262,144 window
    comes from max_tokens = 262,144 - prompt tokens (run_p4.py), as for the other configs."""
    env = {'NAME': 'p4-b2', 'PORT': '8000', 'HOST': '127.0.0.1', 'DRY_RUN': '1', 'TARGET_DIR': str(RADIX),
           'DRAFT_DIR': str(DFLASH), 'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': str(Path.home())}
    r = sh(['./run.sh'], cwd=ROOT / 'src/alssndr0', env=env)
    assert r.returncode == 0, r.stderr
    cmd = shlex.split(r.stdout.strip().splitlines()[-1])
    i = cmd.index('-p')
    assert cmd[i + 1] == '127.0.0.1:8000:8000', cmd[i + 1]
    cmd[i:i + 2] = ['--network', NET]
    j = cmd.index('--max-model-len')
    assert cmd[j + 1] == '300000'  # kept since v2b (see above)
    return cmd, 8000


def b3_cmd():
    """B3 = Hibana fast mode exactly as r3/run_r3.py (container, HIBANA_HOST_FLOOR_GIB=16), on NET instead of -p."""
    return ['docker', 'run', '-d', '--name', 'p4-b3', '--gpus', 'all', '--shm-size', '16g', '--network', NET,
            '--user', '1000:1000', '-e', 'HOME=/tmp',
            '-e', 'UV_CACHE_DIR=/uvcache/cache', '-e', 'UV_PYTHON_INSTALL_DIR=/uvcache/python', '-e', 'UV_OFFLINE=1',
            '-e', 'HF_HOME=/hf', '-e', 'HF_HUB_OFFLINE=1',
            '-e', 'HIBANA_CONFIG_FILE=/recipe/tools/hibana-fast.env', '-e', f'HIBANA_W3_CHECKPOINT={W3}',
            '-e', 'HIBANA_MODEL_ALIAS=Qwen4-35B-A3B', '-e', 'TRITON_CACHE_DIR=/uvcache/triton',
            '-e', 'HIBANA_HOST_FLOOR_GIB=16',
            '-v', f'{ROOT}/engines/hibana/uvcache:/uvcache', '-v', f'{ROOT}/src/hibana:/hibana',
            '-v', f'{HUB.parent}:/hf:ro', '-v', f'{ROOT}/src/preston:/recipe:ro', '-w', '/hibana', 'hibana-env:13.0.1',
            'uv', 'run', '--frozen', 'hibana', 'serve', 'qwen4', '--host', '0.0.0.0', '--port', '8000'], 8000


BUILDERS = {'b0': b0_cmd, 'b1': b1_cmd, 'b2': b2_cmd, 'b3': b3_cmd}
MODEL = {'b0': 'Qwen4-35B-A3B-FP8', 'b1': 'qwen4-35b-a3b', 'b2': 'qwen4-35b-a3b', 'b3': 'Qwen4-35B-A3B'}


def server_cfg(bx):
    """A cfg dict for the Part 1 harness (external server; url set at start)."""
    return {'name': f'p4_{bx}', 'bx': bx, 'container': f'p4-{bx}', 'model': MODEL[bx], 'external': True,
            'sampling': dict(SAMPLING), 'request_extra': {'chat_template_kwargs': {'reasoning_effort': 'xhigh'}},
            'template_marker': 'Reasoning effort is set to xhigh', 'metrics_path': '/metrics', 'port': None,
            'url': None}


def use_container_urls():
    """Point the Part 1 harness at cfg['url'] (container IP) instead of 127.0.0.1:port."""
    import engines  # the harness module (already on sys.path when the runner imports s0 / run_block)
    orig = engines.base_url
    engines.base_url = lambda cfg: cfg.get('url') or orig(cfg)


def evict_b2_models():
    """Alssndr0's run.sh keeps the model files out of the page cache during the load (dd iflag=nocache)."""
    for d in (RADIX, DFLASH):
        for f in Path(d).glob('*.safetensors'):
            sh(['dd', f'if={f.resolve()}', 'iflag=nocache', 'count=0', 'status=none'])


def healthy(url):
    try:
        return urllib.request.urlopen(url + '/health', timeout=3).status == 200
    except Exception:  # noqa: BLE001
        return False


def start(cfg, log_path, timeout_s=2400):
    """docker run the server, wait for /health (and /v1/models); fills cfg['url'], cfg['port']; returns info."""
    ensure_net()
    bx = cfg['bx']
    cmd, port = BUILDERS[bx]()
    sh(['docker', 'rm', '-f', cfg['container']])
    if bx == 'b2':
        (ROOT / 'src/alssndr0/models').mkdir(exist_ok=True)
        smooth = ROOT / 'src/alssndr0/cache/mbx-smooth.json'
        if not smooth.exists():
            smooth.write_text((ROOT / 'src/alssndr0/files/mbx-smooth.json').read_text())
        evict_b2_models()
    t0 = time.time()
    r = sh(cmd)
    if r.returncode != 0:
        raise RuntimeError(f'docker run failed: {r.stderr[-400:]}')
    ip = ''
    for _ in range(60):
        ip = container_ip(cfg['container'])
        if ip:
            break
        time.sleep(1)
    cfg['port'], cfg['url'] = port, f'http://{ip}:{port}'
    while time.time() - t0 < timeout_s:
        if bx == 'b2':
            evict_b2_models()
        if not sh(['docker', 'ps', '-q', '-f', f'name=^{cfg["container"]}$']).stdout.strip():
            logs = sh(['docker', 'logs', '--tail', '60', cfg['container']])
            Path(log_path).write_text(logs.stdout + logs.stderr)
            raise RuntimeError('server exited during startup')
        if healthy(cfg['url']):
            try:
                if urllib.request.urlopen(cfg['url'] + '/v1/models', timeout=5).status == 200:
                    break
            except Exception:  # noqa: BLE001
                pass
        time.sleep(5)
    else:
        raise RuntimeError('server not ready in time')
    insp = json.loads(sh(['docker', 'inspect', cfg['container']]).stdout)[0]
    info = {'startup_s': round(time.time() - t0, 1), 'url': cfg['url'], 'image_id': insp['Image'],
            'cmd': cmd, 'network': list(insp['NetworkSettings']['Networks'])}
    Path(log_path).write_text(json.dumps(info, indent=1))
    return info


def stop(cfg, log_path=None, wait_s=120):
    logs = sh(['docker', 'logs', cfg['container']])
    if log_path:
        Path(log_path).write_text(logs.stdout + logs.stderr)
    sh(['docker', 'stop', '-t', '60', cfg['container']])
    sh(['docker', 'rm', '-f', cfg['container']])
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if not sh(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']).stdout.strip():
            break
        time.sleep(2)
    return {'stopped_after_s': round(time.time() - t0, 1)}


def egress_check(cfg):
    """Inside the server container: DNS lookup and an HTTPS request to a public host must both fail."""
    py = ("import socket,urllib.request\n"
          "r={}\n"
          "try:\n socket.getaddrinfo('huggingface.co',443); r['dns']='resolved'\n"
          "except Exception as e: r['dns']='failed: '+type(e).__name__\n"
          "try:\n urllib.request.urlopen('https://1.1.1.1',timeout=5); r['https']='connected'\n"
          "except Exception as e: r['https']='failed: '+type(e).__name__\n"
          "print(r)")
    r = sh(['docker', 'exec', cfg['container'], 'sh', '-c',
            f'command -v python3 >/dev/null && python3 -c "{py}" || '
            f'(getent hosts huggingface.co && echo dns=resolved || echo dns=failed; '
            f'timeout 6 bash -c "echo > /dev/tcp/1.1.1.1/443" && echo tcp=connected || echo tcp=failed)'])
    out = (r.stdout + r.stderr).strip()
    ok = ('resolved' not in out) and ('connected' not in out)
    return {'isolated': ok, 'detail': out[-300:], 'host_reaches_server': healthy(cfg['url'])}
