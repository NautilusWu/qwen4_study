"""Addendum A3 (see ADDENDUM.md): summary with the locked analyze_vrb.py; only its model table and pairs are replaced.
Locked for A3: Qwen4 correct xx/100 (Wilson 95%); Qwen4 vs Inkling, vs 27B (main run), vs Flash Next (revision 2):
exact two-sided McNemar, Holm over the pairs actually run, bootstrap 95% of the difference (10,000, seed 2026).
Then report-only: Qwen4 vs Part 1 E3 vLLM (high effort, cap 65,536) and the 27B main run vs A2 (12 clients).
Ids, counts and numbers only, never task or reply text.

  python3 analyze_q4.py <combined root with inkling/ q27/ fn/ q4/> > summary.md
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'vrb'))
import analyze_vrb as av  # noqa: E402  (locked, unchanged)

av.MODELS = [('q4', 'Qwen4-35B-A3B (official FP8, vLLM + MTP 3, xhigh)')] + av.MODELS
av.PAIRS = [('q4', 'inkling'), ('q4', 'q27'), ('q4', 'fn')]
E3 = Path(os.environ.get('E3_DIR', 'E3_DIR_not_set'))   # results folder of Part 1's E3 run
A2 = HERE.parent / 'private' / 'run2_conc' / 'q27'


def discord(a, b):
    ids = sorted(set(a) & set(b))
    x = sum(1 for i in ids if a[i] == 'correct' and b[i] != 'correct')
    y = sum(1 for i in ids if b[i] == 'correct' and a[i] != 'correct')
    return len(ids), x, y


def extra(root):
    L = ['\n## A3 report-only references (not tested)\n']
    q4 = av.load(Path(root), 'q4')
    st_q4 = q4['status'] if q4 and not q4.get('skipped') else {}
    st_e3, _ = av.scores(E3, 'score_V_')
    if st_q4 and st_e3:
        n, x, y = discord(st_q4, st_e3)
        L.append(f'- Qwen4 here {sum(v == "correct" for v in st_q4.values())}/100 vs Part 1 E3 vLLM (effort high, cap '
                 f'65,536, 4 clients, MTP 1, fp8 KV) {sum(v == "correct" for v in st_e3.values())}/100: on {n} items '
                 f'only here {x}, only E3 {y}')
    st_main, _ = av.scores(Path(root) / 'q27')
    st_a2, _ = av.scores(A2)
    if st_main and st_a2:
        n, x, y = discord(st_main, st_a2)
        L.append(f'- 27B main run (32 clients) {sum(v == "correct" for v in st_main.values())}/100 vs A2 (12 clients) '
                 f'{sum(v == "correct" for v in st_a2.values())}/100: on {n} items only main {x}, only A2 {y} '
                 f'(same model and settings run twice: a reference for single-run noise)')
    if len(L) == 1:
        L.append('- none available')
    print('\n'.join(L))


if __name__ == '__main__':
    av.main(sys.argv[1])
    extra(sys.argv[1])
