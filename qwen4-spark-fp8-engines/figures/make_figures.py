"""Draw the three figures of the README from data/ (needs matplotlib; we used 3.10).

  python3 figures/make_figures.py
"""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / 'data', ROOT / 'figures'
T = json.loads((DATA / 'tests_preregistered.json').read_text())
R = json.loads((DATA / 'reported_only.json').read_text())
VLLM, SGL, REF = '#2a78d6', '#eb6834', '#8f8d86'   # categorical slots 1-2 (CVD-checked); reference = neutral gray
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='y', color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# 1. per-stream generation speed in three situations -----------------------------------------------------------------
groups = ['One request at a time\nshort prompts (E2)', 'Four at a time\nshort prompts (E2)',
          'Four at a time\nVRB-100, long answers (E3)']
v = [T['e2_main']['scores']['V'], R['s4']['V c4']['per_stream_3chunks'], R['e3']['V']['gen_per_stream_3chunks']]
s = [T['e2_main']['scores']['S'], R['s4']['S c4']['per_stream_3chunks'], R['e3']['S']['gen_per_stream_3chunks']]
r = [T['e2_main']['scores']['R'], R['s4']['R c4']['per_stream_3chunks'], None]
ratio = [T['e2_main']['ratios']['S/V']['point'], s[1] / v[1], s[2] / v[2]]
fig, ax = plt.subplots(figsize=(8.2, 4.3))
w, gap = 0.26, 0.03
for gi in range(3):
    for j, (val, col, name) in enumerate(((v[gi], VLLM, 'vLLM + MTP 1'), (s[gi], SGL, 'SGLang + DFlash2'),
                                          (r[gi], REF, 'Qwen3.8-27B reference'))):
        x = gi + (j - 1) * (w + gap)
        if val is None:
            ax.text(x, 1.5, 'not\nmeasured', ha='center', va='bottom', fontsize=8, color=INK2)
            continue
        ax.bar(x, val, w, color=col, label=name if gi == 0 else None, zorder=2)
        ax.text(x, val + 1.2, f'{val:.1f}', ha='center', va='bottom', fontsize=9, color=INK)
    top = max(x for x in (v[gi], s[gi], r[gi]) if x)
    ax.text(gi, top + 9, f'SGLang ÷ vLLM = {ratio[gi]:.2f}', ha='center', fontsize=9.5, color=INK, weight='bold')
ax.set_xticks(range(3), groups)
ax.set_ylabel('Generation speed per request (tokens/s)')
ax.set_ylim(0, 92)
ax.legend(frameon=False, loc='upper right', fontsize=9)
ax.set_title('SGLang\'s speed lead shrinks under load and on long answers', loc='left', fontsize=11.5, color=INK)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / 'speed_by_situation.png', dpi=160)
plt.close(fig)

# 2. E3: correct answers against minutes per correct answer ---------------------------------------------------------
m = T['e3_main']


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return c - h, c + h


fig, ax = plt.subplots(figsize=(6.4, 4.3))
for k, col, name, dx in (('V', VLLM, 'vLLM + MTP 1', 0.6), ('S', SGL, 'SGLang + DFlash2', -0.6)):
    c, t = m['correct'][k], m['min_per_correct'][k]
    lo, hi = wilson(c, 100)
    ax.errorbar(t, c, yerr=[[c - lo * 100], [hi * 100 - c]], fmt='o', ms=9, color=col, ecolor=col, elinewidth=2,
                capsize=5, zorder=3, mec=SURF, mew=2)
    ax.text(t + dx, c, f'{name}\n{c}/100, {t:.1f} min', ha='left' if dx > 0 else 'right', va='center', fontsize=9,
            color=INK)
ax.set_xlim(44, 62)
ax.set_ylim(30, 62)
ax.set_xlabel('Minutes per correct answer (sum of item times ÷ correct; 4 requests sharing the GPU)')
ax.set_ylabel('Correct answers out of 100 (95% interval)')
ax.set_title(f'VRB-100: a tie by the locked rule\n(time ratio {m["ratio_V_over_S"]:.2f}, 95% {m["ratio_lo"]:.2f}-'
             f'{m["ratio_hi"]:.2f}; accuracy {m["only_V"]}:{m["only_S"]} discordant, p = {m["mcnemar_p"]:.2f})',
             loc='left', fontsize=10.5, color=INK)
clean(ax)
ax.grid(axis='x', color=GRID, lw=0.8)
fig.tight_layout()
fig.savefig(OUT / 'e3_accuracy_vs_time.png', dpi=160)
plt.close(fig)

# 3. E3: how each reply ended ------------------------------------------------------------------------------------------
items = list(csv.DictReader(open(DATA / 'e3_items.csv')))
ref = list(csv.DictReader(open(DATA / 'e3_reference_27b_items.csv')))


def outcome(r):
    if r['status'] == 'correct':
        return 'correct'
    if r['finish'] == 'length':
        return 'cap'
    if r['status'] == 'wrong':
        return 'wrong'
    return 'other'


rows = [('vLLM + MTP 1', Counter(outcome(r) for r in items if r['engine'] == 'V')),
        ('SGLang + DFlash2', Counter(outcome(r) for r in items if r['engine'] == 'S')),
        ('Qwen3.8-27B reference\n(greedy, other engine)', Counter(outcome(r) for r in ref))]
kinds = [('correct', 'Correct', '#0ca30c', 'white'), ('wrong', 'Answered, wrong', '#d03b3b', 'white'),
         ('cap', 'Still reasoning at the 65,536-token cap', '#fab219', INK),
         ('other', 'Other invalid or timed out', '#b9b7ae', INK)]
fig, ax = plt.subplots(figsize=(8.2, 3.6))
for yi, (name, cnt) in enumerate(rows):
    left = 0
    for key, lab, col, tc in kinds:
        n = cnt.get(key, 0)
        if n:
            ax.barh(yi, n, left=left, color=col, edgecolor=SURF, linewidth=2, height=0.62)
            ax.text(left + n / 2, yi, str(n), ha='center', va='center', fontsize=9, color=tc)
        left += n
ax.set_yticks(range(3), [x[0] for x in rows])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel('VRB-100 items')
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=col, label=lab) for _, lab, col, _ in kinds], frameon=False, loc='upper center',
          bbox_to_anchor=(0.42, -0.28), ncol=2, fontsize=8.5)
ax.set_title('How the replies ended: most misses ran out of tokens while still reasoning', loc='left', fontsize=11,
             color=INK)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
fig.tight_layout()
fig.savefig(OUT / 'e3_outcomes.png', dpi=160)
plt.close(fig)
print('wrote speed_by_situation.png, e3_accuracy_vs_time.png, e3_outcomes.png')
