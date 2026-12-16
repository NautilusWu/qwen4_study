"""Addendum A3 (see ADDENDUM.md): stage 0 for Qwen4, run through the locked s0.py's own main() unchanged. Only one row
is added to s0.LADDER, with the same structure as 27B and Inkling in the main plan:
  level 1 (q4_fp8_nightly_l1); if it does not start, one more level: 2m (q4_fp8_nightly_l2m, gpu-memory-utilization
  0.7) after the memory guard fired or an OOM kill, else 2e (q4_fp8_nightly_l2e, --enforce-eager); a level that starts
  but fails a check ends stage 0 (not passed). No fallback to the qwen4 image (user, 2026-12-14).
Writes <out>/s0.json in s0.py's format and prints S0-DONE q4 ...

  python3 -u s0_q4.py --out <dir>
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 's0'))
import s0  # noqa: E402  (locked, unchanged)

s0.LADDER['q4'] = ['q4_fp8_nightly_l1', {'2m': 'q4_fp8_nightly_l2m', '2e': 'q4_fp8_nightly_l2e'}]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.argv = [sys.argv[0], '--model', 'q4', '--out', a.out]
    s0.main()
