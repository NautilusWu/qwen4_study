"""Draw the two figures of the README from data/ and Part 1's data/ (needs matplotlib; we used 3.10).

  python3 figures/make_figures.py
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'code'))
import tables  # noqa: E402

OUT = ROOT / 'figures'
T = json.loads((ROOT / 'data' / 'tests_preregistered.json').read_text())
R = json.loads((ROOT / 'data' / 'reported_only.json').read_text())
# categorical slots in a CVD-checked order (V, S, F, Q adjacent pairs pass); every mark is also labelled directly.
# vLLM and SGLang keep Part 1's colours, Flash Next and 27B keep the Qwen3.8 series' colours.
COL = {'V': '#2a78d6', 'S': '#eb6834', 'F': '#7a3fb0', 'Q': '#1b8a6b'}
NAME = {'Q': 'Qwen3.8-27B\n(default thinking)', 'F': 'Qwen3.8-Flash-Next\n(low thinking)',
        'V': 'Qwen4 · vLLM + MTP 1', 'S': 'Qwen4 · SGLang + DFlash2'}
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 1. correct answers against minutes per correct answer ---------------------------------------------------------------
rows = T['rows']
fig, ax = plt.subplots(figsize=(7.0, 4.6))
place = {'Q': (0.8, 0, 'left', 'center'), 'F': (-0.8, 0, 'right', 'center'), 'V': (0.8, 0, 'left', 'center'),
         'S': (0.5, -9.6, 'left', 'top')}   # S below and right of its interval, clear of the F and V bars
for k in 'VSFQ':
    c, t = rows[k]['correct'], rows[k]['min_per_correct']
    lo, hi = rows[k]['wilson_lo'] * 100, rows[k]['wilson_hi'] * 100
    ax.errorbar(t, c, yerr=[[c - lo], [hi - c]], fmt='o', ms=9, color=COL[k], ecolor=COL[k], elinewidth=2, capsize=5,
                zorder=3, mec=SURF, mew=2)
    dx, dy, ha, va = place[k]
    ax.text(t + dx, c + dy, f'{NAME[k]}\n{c}/100 · {t:.1f} min', ha=ha, va=va, fontsize=8.8, color=INK)
ax.set_xlim(30, 62)
ax.set_ylim(25, 70)
ax.set_xlabel('Minutes per correct answer (sum of item times ÷ correct; 4 requests sharing the GPU)')
ax.set_ylabel('Correct answers out of 100 (95% interval)')
q_s = next(p for p in T['pairs'] if p['pair'] == 'Q-S')
ax.set_title('VRB-100: the older Qwen3.8-27B answers the most, and fastest per correct answer;\n'
             f'no accuracy difference passes the locked test (smallest Holm p = {q_s["p_holm"]:.3f})', loc='left',
             fontsize=10, color=INK)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / 'accuracy_vs_time.png', dpi=160)
plt.close(fig)

# 2. how the replies ended -----------------------------------------------------------------------------------------------
by, _ = tables.load()
order = ['Q', 'F', 'V', 'S']
cnt = {k: Counter(tables.kind(r) for r in by[k].values()) for k in order}
# status colours with text labels on every segment and in the legend (never colour alone)
kinds = [('correct', 'Correct', '#0ca30c', 'white'), ('wrong', 'Answered, wrong', '#d03b3b', 'white'),
         ('cap', 'Still reasoning at the 65,536-token cap', '#fab219', INK),
         ('empty', 'Stopped after long reasoning, no reply text', '#ec835a', INK),
         ('invalid', 'Reply without a valid FINAL line', '#b9b7ae', INK)]
fig, ax = plt.subplots(figsize=(8.4, 3.9))
for yi, k in enumerate(order):
    left = 0
    for key, lab, col, tc in kinds:
        n = cnt[k].get(key, 0)
        if n:
            ax.barh(yi, n, left=left, color=col, edgecolor=SURF, linewidth=2, height=0.62)
            if n >= 2:
                ax.text(left + n / 2, yi, str(n), ha='center', va='center', fontsize=9, color=tc)
        left += n
ax.set_yticks(range(len(order)), [NAME[k].replace('\n', ' ') for k in order])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel('VRB-100 problems')
ax.legend(handles=[Patch(color=col, label=lab) for _, lab, col, _ in kinds], frameon=False, loc='upper center',
          bbox_to_anchor=(0.36, -0.22), ncol=2, fontsize=8.3)
ax.set_title('How the replies ended: most misses ran out of tokens,\nand Flash Next often stopped without an answer',
             loc='left', fontsize=10.5, color=INK)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / 'outcomes.png', dpi=160)
plt.close(fig)
print('wrote accuracy_vs_time.png, outcomes.png')
