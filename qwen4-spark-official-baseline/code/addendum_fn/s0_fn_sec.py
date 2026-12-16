"""Addendum A1 (see ADDENDUM.md): stage 0 for Flash Next with the locked s0.py, only the ladder replaced by the two
custom-seccomp configs of revision 1 (level 1, the unified vLLM nightly, is not retried: it failed on unknown arguments, not on seccomp).
s0.py itself pulls eugr/spark-vllm-b12x:latest before the first b12x level, as in the main plan.

  python3 -u s0_fn_sec.py --model fn --out <dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 's0'))
import s0  # noqa: E402  (locked, unchanged)

s0.LADDER['fn'] = ['fn_fp4l_b12x_l2_iou', 'fn_fp4l_b12x_l3_iou']

if __name__ == '__main__':
    s0.main()
