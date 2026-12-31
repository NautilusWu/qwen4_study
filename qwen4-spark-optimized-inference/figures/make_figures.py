"""Draw the figures of Part 4 from data/ (needs matplotlib; we used 3.10).

  python3 figures/make_figures.py
"""
import csv
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D, OUT = ROOT / 'data', ROOT / 'figures'
sys.path.insert(0, str(ROOT / 'code'))
import tables  # noqa: E402  (sets up the analysis modules as run)

A, ap, a3 = tables.A, tables.ap, tables.av.a3
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK,
                     'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})
# one colour per setup, in the order of the lines in speed_by_position (neighbouring lines were checked for colour-blind readers); every mark is also labelled
COL = {'b0': '#2a78d6', 'b1': '#eb6834', 'b2': '#1baf7a', 'b2opt': '#eda100', 'new': '#e87ba4', 'new_s2': '#e87ba4', 'b3': '#008300'}
NAME = {'b0': 'Official FP8, vLLM', 'b1': 'NInfer', 'b2': 'Alssndr0 recipe, Dec 11', 'b3': 'Hibana fast mode', 'b2opt': 'Dec 11 recipe + our changes',
        'new': 'Dec 22 recipe + our drafter', 'new_s2': 'the same again, new seeds', 'a3': 'Official FP8, Part 3 (22 at once)'}

ITEMS = defaultdict(dict)
for row in tables.read('items.csv'):
    if row['final'] == '1':
        ITEMS[row['run']][row['id']] = row
IDS = sorted(ITEMS['b0'])
FRESH = [i for i in IDS if i not in A.TRAINED]               # the 79 problems our drafter was not trained on
TL = defaultdict(list)
for x in tables.read('timelines.csv'):
    TL[(x['run'], x['id'])].append((float(x['t']), float(x['tokens'])))
OK = {k: [v[i]['status'] == 'correct' for i in IDS] for k, v in ITEMS.items()}
HOURS = {k: [float(v[i]['formal_s']) / 3600 for i in IDS] for k, v in ITEMS.items() if k != 'a3'}


def clean(ax, axis='both'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.8, axis=axis)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def accuracy_vs_time():
    fig, ax = plt.subplots(figsize=(7.6, 4.9))
    at = {'b0': (1.06, 0, 'left'), 'b1': (1.05, 5.5, 'left'), 'b2': (1.05, -5.5, 'left'), 'b3': (1.05, -2.5, 'left'), 'b2opt': (0.95, 4.5, 'right'), 'new': (0.95, -6.5, 'right')}
    for k in [x for x in ('b0', 'b1', 'b2', 'b3', 'b2opt', 'new', 'new_s2') if x in OK]:
        n, m = sum(OK[k]), 60 * sum(HOURS[k]) / sum(OK[k])
        lo, hi = a3.wilson(n, 100)
        ax.errorbar([m], [n], yerr=[[n - 100 * lo], [100 * hi - n]], fmt='o', ms=8, lw=1.8, capsize=0, color=COL[k], mfc=SURF if k == 'new_s2' else COL[k], mew=2, zorder=3)
        if k == 'new_s2':                                    # same score, 0.25 minutes from the first run: one label for both marks
            continue
        fx, dy, ha = at[k]
        what = f'{n}/100 · {m:.1f} min'
        if k == 'new' and 'new_s2' in OK:
            what += f'\nagain, new seeds (open mark):\n{sum(OK["new_s2"])}/100 · {60 * sum(HOURS["new_s2"]) / sum(OK["new_s2"]):.1f} min'
        ax.annotate(f'{NAME[k].replace(" + ", chr(10) + "+ ")}\n{what}', (m, n), (m * fx, n + dy), color=INK, fontsize=9, ha=ha, va='center')
    ax.set_xscale('log')
    ax.set_xticks([5, 10, 20, 40])
    ax.set_xticklabels(['5', '10', '20', '40'])
    ax.minorticks_off()
    ax.set_xlim(4.6, 90)
    ax.set_ylim(22, 76)
    ax.set_xlabel('Minutes per correct answer (all time, wrong answers included; log scale)')
    ax.set_ylabel('Correct answers out of 100')
    ax.set_title('Qwen4-35B-A3B on one DGX Spark, one request at a time, thinking at xhigh, no output limit\nVRB-100; the Dec 22 recipe ran twice; vertical bars: Wilson 95% interval', fontsize=10, loc='left', color=INK)
    clean(ax)
    save(fig, 'accuracy_vs_time.png')


def speed_by_position():
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    pos = [4096, 16384, 65536, 131072]
    ends, left = {}, []
    for k in ('b0', 'b1', 'b2', 'b2opt', 'new', 'b3'):
        y = []
        for p in pos:
            v = []
            for run in ((k, 'new_s2') if k == 'new' and 'new_s2' in OK else (k,)):       # the newest setup: the replies of both runs
                for i in FRESH:
                    a, b = ap.interp(TL[(run, i)], p), ap.interp(TL[(run, i)], p + 4096)
                    if a is not None and b is not None and b > a:
                        v.append(4096 / (b - a))
            y.append(statistics.median(v))
        left.append(len(v))
        ax.plot(range(len(pos)), y, color=COL[k], lw=2, marker='o', ms=6, zorder=3)
        ends[k] = y[-1]
    last = None
    for k, y in sorted(ends.items(), key=lambda x: x[1]):    # labels at the line ends, at least 11 units apart
        y1 = y if last is None or y - last >= 11 else last + 11
        ax.annotate(NAME[k], (len(pos) - 1, y), (len(pos) - 0.9, y1), color=INK, fontsize=9, va='center')
        last = y1
    ax.set_xticks(range(len(pos)))
    ax.set_xticklabels(['4K', '16K', '64K', '128K'])
    ax.set_xlim(-0.2, 4.75)
    ax.set_ylim(0, 260)
    ax.set_xlabel(f'Tokens already written in the reply (at 128K only {min(left)} to {max(left)} replies are left per setup)')
    ax.set_ylabel('Tokens per second (median over replies)')
    ax.set_title('Speed over the next 4,096 tokens, by position in the reply\nThe 79 problems our drafter was not trained on; Dec 22 recipe: both runs', fontsize=10, loc='left', color=INK)
    clean(ax)
    save(fig, 'speed_by_position.png')


def accuracy_change():
    """Against this part's official run (locked for NInfer, Dec 11 and Hibana) and against both official runs (reported)."""
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    rows = ['b1', 'b2', 'b3', 'b2opt', 'new'] + (['new_s2'] if 'new_s2' in OK else [])
    rng = random.Random(ap.SEED)
    samples = [[rng.randrange(100) for _ in range(100)] for _ in range(ap.B)]
    for y, k in enumerate(rows):
        d = [100 * sum(OK[k][j] - OK['b0'][j] for j in s) / 100 for s in samples]
        lo, hi = ap.pctl(d)
        m = sum(OK[k]) - sum(OK['b0'])
        e = [100 * (OK[k][j] - (OK['b0'][j] + OK['a3'][j]) / 2) for j in range(100)]
        m2, h = statistics.mean(e), A.T975[99] * statistics.stdev(e) / 10
        for v, a, b, dy, mfc in ((m, lo, hi, 0.14, COL['b0']), (m2, m2 - h, m2 + h, -0.14, SURF)):
            ax.plot([a, b], [y - dy] * 2, color=COL['b0'], lw=2, zorder=2, solid_capstyle='round')
            ax.plot([v], [y - dy], 'o', ms=8, color=COL['b0'], mfc=mfc, mew=2, zorder=3)
            ax.annotate((f'{v:+.0f}' if mfc != SURF else f'{v:+.1f}').replace('-', '\u2212'), (b, y - dy), (6, 0), textcoords='offset points', fontsize=8.5, va='center', color=INK2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([NAME[k] for k in rows])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(-34, 26)
    ax.set_xlabel('Change in correct answers, points of 100 (95% interval)')
    ax.plot([], [], 'o', color=COL['b0'], ms=8, mew=2, label="against the official FP8, this part's run (51)")
    ax.plot([], [], 'o', color=COL['b0'], mfc=SURF, ms=8, mew=2, label='against both official runs (51, 62)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.3, 1.17), ncol=2, frameon=False, fontsize=9)
    clean(ax, 'x')
    save(fig, 'accuracy_change.png')


def speedup():
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    rows = ['b1', 'b2', 'b3', 'b2opt', 'new'] + (['new_s2'] if 'new_s2' in OK else [])
    rate = lambda k, i: (int(ITEMS[k][i]['completion_tokens']) - 1) / (float(ITEMS[k][i]['t_last']) - float(ITEMS[k][i]['t_first']))
    rng = random.Random(ap.SEED)
    samples = [[rng.randrange(100) for _ in range(100)] for _ in range(ap.B)]
    X = {k: {i: {'v': rate(k, i)} for i in IDS} for k in ('b0', *rows)}
    per = lambda k, s: sum(HOURS[k][j] for j in s) / max(1, sum(OK[k][j] for j in s))
    for y, k in enumerate(rows):
        g = A.geo(X[k], X['b0'], FRESH, 'v')
        e = per('b0', range(100)) / per(k, range(100))
        lo, hi = ap.pctl([per('b0', s) / per(k, s) for s in samples])
        for v, a, b, dy, mfc in ((g['ratio'], g['lo'], g['hi'], 0.14, COL['b1']), (e, lo, hi, -0.14, SURF)):
            ax.plot([a, b], [y - dy] * 2, color=COL['b1'], lw=2, zorder=2, solid_capstyle='round')
            ax.plot([v], [y - dy], 'o', ms=8, color=COL['b1'], mfc=mfc, mew=2, zorder=3)
            ax.annotate(f'{v:.2f}×', (b, y - dy), (6, 0), textcoords='offset points', fontsize=8.5, va='center', color=INK2)
    ax.axvline(1, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([NAME[k] for k in rows])
    ax.set_ylim(len(rows) - 0.5, -0.6)
    ax.set_xlim(0.8, 6)
    ax.set_xlabel('Times faster than the official FP8 on vLLM (95% interval)')
    ax.plot([], [], 'o', color=COL['b1'], ms=8, mew=2, label='tokens per second')
    ax.plot([], [], 'o', color=COL['b1'], mfc=SURF, ms=8, mew=2, label='time per correct answer')
    ax.legend(loc='upper center', bbox_to_anchor=(0.3, 1.17), ncol=2, frameon=False, fontsize=9)
    clean(ax, 'x')
    save(fig, 'speedup.png')


def outcomes():
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    rows = [k for k in ('a3', 'b0', 'b1', 'b2', 'b3', 'b2opt', 'new', 'new_s2') if k in ITEMS]
    kinds = [('correct', '#2a78d6', 'correct', '#ffffff'), ('F01', '#cfcdc4', 'wrong answer', INK), ('F05', '#8f8d86', 'answer line in the wrong form', '#ffffff'),
             ('F02', '#eb6834', 'filled the whole window, no answer', INK)]
    for y, k in enumerate(rows):
        c = defaultdict(int)
        for r in ITEMS[k].values():
            o = 'correct' if r['status'] == 'correct' else 'F02' if r['finish'] == 'length' else 'F05' if r['status'] in ('invalid', 'missing') else 'F01'
            c[o] += 1
        assert sum(c.values()) == 100
        x = 0
        for o, col, _, ink in kinds:
            if c[o]:
                ax.barh(y, c[o], left=x, color=col, edgecolor=SURF, linewidth=1.5, height=0.72, zorder=3)
                if o == 'F02':
                    ax.annotate(str(c[o]), (101, y), ha='left', va='center', fontsize=9, color=INK)
                elif c[o] > 2:
                    ax.annotate(str(c[o]), (x + c[o] / 2, y), ha='center', va='center', fontsize=9, color=ink, zorder=4)
            x += c[o]
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([NAME[k] for k in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel('Replies out of 100 (on the right: how many filled the window)')
    for _, col, name, _ in kinds:
        ax.barh([0], [0], color=col, label=name)
    ax.legend(loc='upper center', bbox_to_anchor=(0.3, 1.2), ncol=2, frameon=False, fontsize=9)
    clean(ax, 'x')
    save(fig, 'outcomes.png')


if __name__ == '__main__':
    for f in (accuracy_vs_time, speed_by_position, accuracy_change, speedup, outcomes):
        f()
    print('5 figures written')
