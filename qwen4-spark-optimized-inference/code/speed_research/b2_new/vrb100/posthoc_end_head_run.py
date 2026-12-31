"""Runs posthoc_end_head.py in the author's image with the same environment as the server of the VRB-100 run, no network.   python3 posthoc_end_head_run.py"""
import subprocess
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import run_new as rn

assert rn.c.gpu_free(), 'GPU not free'
argv, _ = rn.new_cmd()
i = argv.index('--entrypoint')
pre, image = argv[2:i], argv[i + 2]
pre.remove('-d')
pre[pre.index('--name') + 1] = 'new-endhead'
pre[pre.index('--network') + 1] = 'none'
here, cap = str(rn.HERE), str(rn.rb.ROOT / 'private')
raise SystemExit(subprocess.call(['docker', 'run', '--rm', *pre, '-e', 'PYTHONDONTWRITEBYTECODE=1', '-e', 'PYTHONPATH=/w', '-v', f'{here}:/w', '-v', f'{cap}:/cap:ro',
                                  '--entrypoint', 'bash', image, '-c', 'python3 /recipe/files/apply.py >&2 && exec python3 -u /w/vrb100/posthoc_end_head.py "$@"', 'x', *sys.argv[1:]]))
