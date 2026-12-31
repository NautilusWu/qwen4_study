"""R2 (Part 4 PLAN, first stage): B2's own speed card at 1 stream, with the author's run.sh and bench/speedcard.py
(src/alssndr0 @dceb73b3; image myllmbox/qwen4-35b-a3b-vllm:v1@sha256:0ce8fa44...; RadixArk NVFP4 7d83fac3 and DFlash2
cb9d9b21 from our verified HF cache via TARGET_DIR/DRAFT_DIR, which run.sh checks against its assets.sha256).
Changes from the author: vm.compaction_proactiveness stays 20 (user); container name p4-b2; speed card levels 1 only
(the author's default runs 1,2,4,8,12; each level is its own set of waves); output dir ours. A host-side Monitor (12 GiB
floor) kills the container if MemAvailable falls below 12 GiB. Public prompts only (sparkDash's).

  python3 -u run_r2.py
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness'))
from monitor import Monitor, mem_avail_gib  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'src' / 'alssndr0'
HUB = Path(__import__('os').environ.get('HF_DIR', 'HF_DIR_not_set')) / 'extra/hub'
NAME = 'p4-b2'
ENV = dict(os.environ, NAME=NAME, PORT='8000', HOST='127.0.0.1',
           TARGET_DIR=str(HUB.parent / 'p4-localdirs/Qwen4-35B-A3B-NVFP4'),   # hard links to the verified HF blobs:
           DRAFT_DIR=str(HUB.parent / 'p4-localdirs/Qwen4-35B-A3B-Dflash2'))  # plain files like the author's local dirs


def main():
    out = HERE / 'results'
    out.mkdir(parents=True, exist_ok=False)
    info = {'mem_before_gib': round(mem_avail_gib(), 2), 'start_wall': time.time(),
            'compaction_proactiveness': Path('/proc/sys/vm/compaction_proactiveness').read_text().strip()}
    mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: subprocess.run(['docker', 'kill', NAME]))
    t0 = time.monotonic()
    try:
        p = subprocess.run(['./run.sh'], cwd=SRC, env=ENV, capture_output=True, text=True)
        (out / 'run_sh.log').write_text(p.stdout + p.stderr)
        info['run_sh_rc'] = p.returncode
        info['startup_s'] = round(time.monotonic() - t0, 1)
        info['mem_after_load_gib'] = round(mem_avail_gib(), 2)
        print(f'R2 server rc {p.returncode} after {info["startup_s"]} s, MemAvailable {info["mem_after_load_gib"]} GiB',
              flush=True)
        if p.returncode == 0:
            insp = subprocess.run(['docker', 'inspect', NAME, '--format', '{{.Image}}'], capture_output=True, text=True)
            info['container_image'] = insp.stdout.strip()
            t1 = time.monotonic()
            b = subprocess.run(['python3', '-I', 'bench/speedcard.py', 'r2', '--levels', '1', '--out-dir', str(out)],
                               cwd=SRC, capture_output=True, text=True)
            (out / 'speedcard_stdout.log').write_text(b.stdout + b.stderr)
            info['bench_rc'] = b.returncode
            info['bench_window'] = (t1, time.monotonic())
            card = json.loads((out / 'r2.json').read_text())
            info['level1'] = {k: {f: v[0][f] for f in ('aggregate_tps', 'stream_tps', 'ttft_s', 'failed',
                                                         'reasoning_chunks')} for k, v in card['types'].items()}
            print('R2 level 1:', json.dumps(info['level1']), flush=True)
    finally:
        logs = subprocess.run(['docker', 'logs', NAME], capture_output=True, text=True)
        (out / 'server.log').write_text(logs.stdout + logs.stderr)
        subprocess.run(['./stop.sh'], cwd=SRC, env=ENV, capture_output=True)
        t2 = time.monotonic()
        info.update({'wall_s': round(t2 - t0, 1), 'guard_fired': mon.guard_fired, 'min_mem_gib': mon.min_mem_gib(t0, t2),
                     'end_wall': time.time()})
        if 'bench_window' in info:
            info['bench_energy_j'] = mon.energy_j(*info['bench_window'])
        mon.close()
        (out / 'run.json').write_text(json.dumps(info, indent=1, default=str))


if __name__ == '__main__':
    main()
