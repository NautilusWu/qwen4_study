"""R1 (Part 4 PLAN, first stage): NInfer's own fixed-corpus benchmark for B1 at C=1, with the author's Spark command
(src/ninfer master docs/performance/qwen4-35b-a3b.md, suite 4; the Spark campaign ran engine c64a4600f; the bench
tool is unchanged since 12-05). Runs tools/bench/run_serve_concurrency.py from our pinned clone (c64a4600f) inside
ninfer-build:13.4.3 with no network, against our dgx-spark-release build and the artifact @3250bca6.
Changes from the author: only C=1 (the author's points each use a fresh server), our paths, memory_headroom 20GiB
(see perf-qwen4.local.toml). A host-side Monitor (Part 3's, 12 GiB floor) kills the container if MemAvailable falls
below 12 GiB. The corpus is the author's public one; prints counts and times only.

  python3 -u run_r1.py --artifact-dir <snapshot dir with qwen4_35b_a3b.ninfer>
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/harness'))
from monitor import Monitor, mem_avail_gib  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / 'src' / 'ninfer'
IMG = 'ninfer-build:13.4.3'
NAME = 'p4-r1'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--artifact-dir', required=True)
    ap.add_argument('--out', default=str(HERE / 'results'))
    a = ap.parse_args()
    out = Path(a.out)
    hf = Path(__import__('os').environ['HF_DIR']) / 'extra'
    # A hard link named *.ninfer (p4-localdirs/ninfer): the bench resolves symlinks, and the HF blob name has no
    # .ninfer suffix, which ninfer-serve rejects (attempt 1: 'NInfer accepts only .ninfer artifacts').
    art = '/hf/p4-localdirs/ninfer/qwen4_35b_a3b.ninfer'
    assert (hf / 'p4-localdirs/ninfer/qwen4_35b_a3b.ninfer').samefile(Path(a.artifact_dir) / 'qwen4_35b_a3b.ninfer')
    out.mkdir(parents=True, exist_ok=False)
    bench = ['python3', 'tools/bench/run_serve_concurrency.py',
             '--serve', 'build/dgx-spark-release/apps/ninfer-serve',
             '--artifact', 'qwen4_35b_a3b=' + art,
             '--config', '/r1/perf-qwen4.local.toml',
             '--sampling', 'stochastic', '--proposal-head', 'optimized',
             '--kv-dtype', 'fp8', '--context-capacity', 'auto',
             '--prefill-chunk', '4096', '--device', '0', '--thinking', 'fixture', '--port', '18951',
             '--mode', 'dflash2_7', '--suite', 'corpus-makespan', '--concurrency', '1',
             '--max-context', '131072', '--output', '/out/corpus-makespan']
    docker = ['docker', 'run', '-d', '--name', NAME, '--gpus', 'all', '--network', 'none',
              '--user', '1000:1000', '-e', 'HOME=/tmp',
              '-v', f'{SRC}:/src:ro', '-v', f'{hf}:/hf:ro', '-v', f'{HERE}:/r1:ro',
              '-v', f'{out}:/out', '-w', '/src', IMG] + bench
    info = {'cmd': docker, 'mem_before_gib': round(mem_avail_gib(), 2), 'start_wall': time.time()}
    mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: subprocess.run(['docker', 'kill', NAME]))
    t0 = time.monotonic()
    try:
        subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
        cid = subprocess.run(docker, capture_output=True, text=True, check=True).stdout.strip()
        info['container'] = cid[:12]
        rc = subprocess.run(['docker', 'wait', NAME], capture_output=True, text=True).stdout.strip()
        info['exit_code'] = int(rc) if rc.lstrip('-').isdigit() else rc
    finally:
        t1 = time.monotonic()
        logs = subprocess.run(['docker', 'logs', NAME], capture_output=True, text=True)
        (out / 'bench_stdout.log').write_text(logs.stdout + logs.stderr)
        subprocess.run(['docker', 'rm', '-f', NAME], capture_output=True)
        info.update({'wall_s': round(t1 - t0, 1), 'guard_fired': mon.guard_fired,
                     'min_mem_gib': mon.min_mem_gib(t0, t1), 'energy_j': mon.energy_j(t0, t1),
                     'end_wall': time.time()})
        mon.close()
        (out / 'run.json').write_text(json.dumps(info, indent=1, default=str))
    print(f'R1 exit {info.get("exit_code")} wall {info["wall_s"]} s guard {info["guard_fired"]} '
          f'min mem {info["min_mem_gib"]}', flush=True)


if __name__ == '__main__':
    main()
