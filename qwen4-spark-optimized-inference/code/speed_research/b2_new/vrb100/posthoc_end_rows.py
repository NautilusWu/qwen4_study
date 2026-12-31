"""Added after seeing the results (report only): the new version's hidden states where it may end its thinking (hook_end/), on the 14 public texts of ../kd_run.py.
python3 posthoc_end_rows.py [n texts]     writes ../private/kd/end_all/<tag>.end.pt, ../results/kd/end_all (a trial: end_try); prints ids, counts and rates only"""
import sys
from pathlib import Path

V = Path(__file__).resolve().parent
sys.path.insert(0, str(V.parent))
import kd_run as k  # noqa: E402

orig = k.hooked


def hooked(argv, *a):
    argv, old = orig(argv, *a), f'{k.HERE}/hook:/hook:ro'
    argv[argv.index(old)] = f'{V}/hook_end:/hook:ro'
    argv[2:2] = ['-v', f'{k.HERE}/hook:/hook_orig:ro']
    return argv


k.hooked = hooked
n = int(sys.argv[1]) if len(sys.argv) > 1 else None
k.main('end_try' if n else 'end_all', 'new', n)
