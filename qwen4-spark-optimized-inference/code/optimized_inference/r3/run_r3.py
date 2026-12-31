"""R3 (Part 4 PLAN, first stage): B3 = Hibana fast mode with the recipe's own bench_realistic.py (agent turns).
Recipe prestonlogan/Qwen4-35B-Single-DGX-Spark v1.8.0 (src/preston @19cd9d29), Hibana fork @4073e1ff (src/hibana, uv
environment from engines/hibana/setup.sh), 3-bit experts @4c786e3e, RadixArk NVFP4 7d83fac3 + DFlash2 cb9d9b21 from our
verified HF cache. Same settings file as the author (tools/hibana-fast.env, mounted read-only).
Changes from the author (user 2026-12-16 + pre-run addendum): Hibana runs in a container (hibana-env:13.0.1, same CUDA
13.0 toolkit and driver) instead of natively; no privileged page-cache drop; HIBANA_HOST_FLOOR_GIB=16 instead of 10 so
MemAvailable stays above our 12 GiB guard (environment beats the settings file in Hibana's order). A host-side Monitor
(12 GiB floor) kills the container if MemAvailable falls below 12 GiB. Public prompts only (the recipe's bench).

  python3 -u run_r3.py
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness'))
from monitor import Monitor, mem_avail_gib  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HF = Path(__import__('os').environ.get('HF_DIR', 'HF_DIR_not_set')) / 'extra'
W3 = '/hf/hub/models--prestonlogan--Qwen4-35B-A3B-Experts-W3-GPTQ-Hibana/snapshots/4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68'
NAME, PORT, IMG = 'p4-b3', 8001, 'hibana-env:13.0.1'
DOCKER = ['docker', 'run', '-d', '--name', NAME, '--gpus', 'all', '--shm-size', '16g', '-p', f'127.0.0.1:{PORT}:8000',
          '--user', '1000:1000', '-e', 'HOME=/tmp',
          '-e', 'UV_CACHE_DIR=/uvcache/cache', '-e', 'UV_PYTHON_INSTALL_DIR=/uvcache/python', '-e', 'UV_OFFLINE=1',
          '-e', 'HF_HOME=/hf', '-e', 'HF_HUB_OFFLINE=1',
          '-e', 'HIBANA_CONFIG_FILE=/recipe/tools/hibana-fast.env', '-e', f'HIBANA_W3_CHECKPOINT={W3}',
          '-e', 'HIBANA_MODEL_ALIAS=Qwen4-35B-A3B', '-e', 'TRITON_CACHE_DIR=/uvcache/triton',
          '-e', 'HIBANA_HOST_FLOOR_GIB=16',
          '-v', f'{ROOT}/engines/hibana/uvcache:/uvcache', '-v', f'{ROOT}/src/hibana:/hibana',
          '-v', f'{HF}:/hf:ro', '-v', f'{ROOT}/src/preston:/recipe:ro', '-w', '/hibana', IMG,
          'uv', 'run', '--frozen', 'hibana', 'serve', 'qwen4', '--host', '0.0.0.0', '--port', '8000']


def healthy():
    try:
        return urllib.request.urlopen(f'http://127.0.0.1:{PORT}/health', timeout=3).status == 200
    except Exception:  # noqa: BLE001
        return False


def main():
    out = HERE / 'results'
    out.mkdir(parents=True, exist_ok=False)
    info = {'cmd': DOCKER, 'mem_before_gib': round(mem_avail_gib(), 2), 'start_wall': time.time()}
    mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: subprocess.run(['docker', 'kill', NAME]))
    t0 = time.monotonic()
    try:
        subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
        subprocess.run(DOCKER, capture_output=True, text=True, check=True)
        for _ in range(360):  # 30 min: the first start compiles kernels
            if healthy() or not subprocess.run(['docker', 'ps', '-q', '-f', f'name=^{NAME}$'], capture_output=True,
                                                text=True).stdout.strip():
                break
            time.sleep(5)
        info['healthy'] = healthy()
        info['startup_s'] = round(time.monotonic() - t0, 1)
        info['mem_after_load_gib'] = round(mem_avail_gib(), 2)
        print(f'R3 server healthy {info["healthy"]} after {info["startup_s"]} s, MemAvailable '
              f'{info["mem_after_load_gib"]} GiB', flush=True)
        if info['healthy']:
            t1 = time.monotonic()
            # no -I: the bench imports bench/common.py from its own folder (attempt 1 failed on that)
            b = subprocess.run(['python3', 'bench/bench_realistic.py', str(out / 'bench_realistic.json'),
                                '--url', f'http://127.0.0.1:{PORT}', '--model', 'Qwen4-35B-A3B'],
                               cwd=ROOT / 'src/preston', capture_output=True, text=True)
            (out / 'bench_stdout.log').write_text(b.stdout + b.stderr)
            info['bench_rc'] = b.returncode
            info['bench_window'] = (t1, time.monotonic())
            print(f'R3 bench rc {b.returncode}; tail: {b.stdout.strip().splitlines()[-3:] if b.stdout else ""}',
                  flush=True)
    finally:
        logs = subprocess.run(['docker', 'logs', NAME], capture_output=True, text=True)
        (out / 'server.log').write_text(logs.stdout + logs.stderr)
        subprocess.run(['docker', 'stop', '-t', '60', NAME], capture_output=True)
        subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
        t2 = time.monotonic()
        info.update({'wall_s': round(t2 - t0, 1), 'guard_fired': mon.guard_fired, 'min_mem_gib': mon.min_mem_gib(t0, t2),
                     'end_wall': time.time()})
        if 'bench_window' in info:
            info['bench_energy_j'] = mon.energy_j(*info['bench_window'])
        mon.close()
        (out / 'run.json').write_text(json.dumps(info, indent=1, default=str))


if __name__ == '__main__':
    main()
