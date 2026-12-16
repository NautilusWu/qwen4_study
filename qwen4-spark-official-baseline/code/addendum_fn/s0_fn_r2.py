"""Addendum A1, revision 2 (see ADDENDUM.md): stage 0 for Flash Next with the locked s0.py, only the ladder replaced
by the two revision-2 configs (revision 1 + --gpu-memory-utilization 0.7). Their names do not start with
"fn_fp4l_b12x", so s0.py does not pull eugr/spark-vllm-b12x:latest; run_fn_r2.sh checks the local image id instead.

  python3 -u s0_fn_r2.py --model fn --out <dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 's0'))
import s0  # noqa: E402  (locked, unchanged)

s0.LADDER['fn'] = ['fn_r2_b12x_l2', 'fn_r2_b12x_l3']

if __name__ == '__main__':
    s0.main()
