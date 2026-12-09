"""Start and stop one model server per block, from a JSON config (harness/configs/*.json).

Config fields:
  name, engine, model (served name), port, container (docker name), image,
  docker_args (between `docker run -d --name <container>` and the image), cmd (after the image),
  ready: "tensorfold" (GET /health answers and is not warming) or "openai" (GET /health 200, then GET /v1/models 200),
  sampling (request fields), request_extra (request fields, e.g. chat_template_kwargs), parallel,
  external: true for a server the harness does not start (the mock server in tests).
"""
import json
import os
import subprocess
import time
import urllib.request

BLOCKERS = tuple(os.environ.get('BLOCKERS', '').split())   # as run: the names of three local model servers


def load(path):
    with open(path) as f:
        cfg = json.load(f)
    cfg['_path'] = str(path)
    return cfg


def base_url(cfg):
    return f'http://127.0.0.1:{cfg["port"]}'


def gpu_apps():
    return subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'],
                          capture_output=True, text=True).stdout.strip()


def running_containers():
    out = subprocess.run(['docker', 'ps', '--format', '{{.Names}}'], capture_output=True, text=True).stdout
    return out.split()


def preflight(cfg):
    """Conditions for starting a measured server; returns a list of problems (empty = ok)."""
    problems = []
    if gpu_apps():
        problems.append('GPU has compute processes')
    names = running_containers()
    for b in BLOCKERS:
        if b in names:
            problems.append(f'container {b} is running')
    if cfg.get('container') in names:
        problems.append(f'container {cfg["container"]} already exists')
    try:
        urllib.request.urlopen(base_url(cfg) + '/health', timeout=2)
        problems.append(f'port {cfg["port"]} already answers')
    except OSError:
        pass
    return problems


def _get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = r.read()
        return r.status, body


def is_ready(cfg):
    try:
        status, body = _get(base_url(cfg) + '/health')
        if status != 200:
            return False
        if cfg.get('ready', 'openai') == 'tensorfold':
            try:
                return not json.loads(body or b'{}').get('warming')
            except json.JSONDecodeError:
                return False
        status, _ = _get(base_url(cfg) + '/v1/models')
        return status == 200
    except OSError:
        return False


def image_info(image):
    r = subprocess.run(['docker', 'image', 'inspect', '-f', '{{.Id}} {{json .RepoDigests}}', image],
                       capture_output=True, text=True)
    image_id, _, digests = r.stdout.strip().partition(' ')
    return {'image': image, 'image_id': image_id, 'repo_digests': json.loads(digests or '[]')}


def start(cfg, log_path, timeout_s=2400):
    if cfg.get('external'):
        t0 = time.time()
        while not is_ready(cfg):
            if time.time() - t0 > 60:
                raise RuntimeError('external server not ready')
            time.sleep(0.5)
        return {'external': True, 'startup_s': 0.0}
    problems = preflight(cfg)
    if problems:
        raise RuntimeError('preflight: ' + '; '.join(problems))
    argv = ['docker', 'run', '-d', '--name', cfg['container'], *map(os.path.expandvars, cfg['docker_args']),
            cfg['image'], *cfg['cmd']]   # as run: host paths written out in docker_args
    t0 = time.time()
    subprocess.run(argv, check=True, capture_output=True)
    while not is_ready(cfg):
        state = subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', cfg['container']],
                               capture_output=True, text=True).stdout.strip()
        if state != 'true' or time.time() - t0 > timeout_s:
            save_logs(cfg, log_path)
            raise RuntimeError(f'server did not start (running={state}); log: {log_path}')
        time.sleep(2)
    startup = round(time.time() - t0, 1)
    save_logs(cfg, log_path)
    return {'argv': argv, 'startup_s': startup, **image_info(cfg['image'])}


def save_logs(cfg, log_path):
    if cfg.get('external'):
        return
    r = subprocess.run(['docker', 'logs', cfg['container']], capture_output=True, text=True)
    with open(log_path, 'w') as f:
        f.write(r.stdout + r.stderr)


def container_running(cfg):
    if cfg.get('external'):
        return True
    return subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}} {{.RestartCount}}', cfg['container']],
                          capture_output=True, text=True).stdout.strip()


def stop(cfg, log_path=None, wait_s=600):
    """Remove the container, then wait until the GPU has no compute process (the next server needs the memory)."""
    if cfg.get('external'):
        return {'gpu_free_after_s': 0.0}
    if log_path:
        save_logs(cfg, log_path)
    subprocess.run(['docker', 'rm', '-f', cfg['container']], capture_output=True)
    t0 = time.time()
    while gpu_apps():
        if time.time() - t0 > wait_s:
            raise RuntimeError('GPU still busy after stopping the server')
        time.sleep(2)
    return {'gpu_free_after_s': round(time.time() - t0, 1)}
