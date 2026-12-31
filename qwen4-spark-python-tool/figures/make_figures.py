"""Draw the figures of Part 5 from data/ and Part 4's data/ (needs matplotlib; we used 3.10).

  python3 figures/make_figures.py
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D, OUT = ROOT / 'data', ROOT / 'figures'
N = json.loads((D / 'readme_numbers.json').read_text())
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})
COL = {'official': '#2a78d6', 'b2opt': '#eda100', 'new': '#e87ba4'}                          # as in Part 4
NAME = {'official': 'Official FP8, vLLM', 'b2opt': 'B2-opt', 'new': 'Dec 22 recipe\n+ our drafter'}
PLAIN = {'official': ('part3', 'part4'), 'b2opt': ('dec11', 'b2opt'), 'new': ('run1', 'run2')}
CAT = {'novel_rules': 'Novel rules', 'logic': 'Logic', 'math': 'Math', 'algorithm': 'Algorithms', 'error_insufficiency': 'Find the error, or\nwhat is missing'}
TRAINED = {f'VRB-P{k:03d}' for k in (1, 2, 4, 5, 9, 11, 12, 13, 16, 17, 18, 21, 22, 25, 26, 27, 29, 33, 34, 35, 37)}


def clean(ax, axis='x'):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.8, axis=axis)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=160)
    plt.close(fig)


def with_and_without():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.6), gridspec_kw={'width_ratios': [1, 1.08]})
    rows = ['official', 'b2opt', 'new']
    for y, k in enumerate(rows):
        c = COL[k]
        x0, x1 = [N['without'][f'{k}/{n}']['correct'] for n in PLAIN[k]], N['with_the_tool'][k]['correct']
        a.plot([min(x0), x1], [y, y], color=c, lw=2, zorder=2)
        for j, v in enumerate(x0):
            a.plot(v, y, 'o', ms=9, mfc=SURF, mec=c, mew=2, zorder=3)
        a.plot(x1, y, 'o', ms=11, color=c, mec=SURF, mew=1.5, zorder=4)
        a.annotate(f'{min(x0)}, {max(x0)}', (sum(x0) / 2, y), (0, -17), textcoords='offset points', ha='center', fontsize=9, color=INK2)
        a.annotate(str(x1), (x1, y), (0, -18), textcoords='offset points', ha='center', fontsize=10.5, color=INK, fontweight='bold')
        m0 = N['without']['new/both runs' if k == 'new' else f'{k}/{PLAIN[k][1]}']['minutes_per_correct_79']
        m1 = N['with_the_tool'][k]['minutes_per_correct_79']
        b.plot([m0, m1], [y, y], color=c, lw=2, zorder=2)
        b.plot(m0, y, 'o', ms=9, mfc=SURF, mec=c, mew=2, zorder=3)
        b.plot(m1, y, 'o', ms=11, color=c, mec=SURF, mew=1.5, zorder=4)
        b.annotate(f'{m0:.1f}', (m0, y), (0, -17), textcoords='offset points', ha='center', fontsize=9, color=INK2)
        b.annotate(f'{m1:.1f}', (m1, y), (0, -18), textcoords='offset points', ha='center', fontsize=10.5, color=INK, fontweight='bold')
    for ax in (a, b):
        ax.set_yticks(range(3))
        ax.set_ylim(2.6, -0.55)
        ax.tick_params(axis='y', length=0)
        clean(ax)
    a.set_yticklabels([NAME[k] for k in rows])
    b.set_yticklabels([])
    a.set_xlim(40, 101)
    a.set_xlabel('Correct answers of 100')
    b.set_xscale('log')
    b.set_xticks([1, 2, 5, 10, 20, 50])
    b.set_xticklabels(['1', '2', '5', '10', '20', '50'])
    b.minorticks_off()
    b.set_xlim(0.8, 62)
    b.set_xlabel('Minutes per correct answer, 79 problems (log scale)')
    h = [plt.Line2D([], [], marker='o', ls='', ms=9, mfc=SURF, mec=INK2, mew=2), plt.Line2D([], [], marker='o', ls='', ms=11, color=INK2)]
    fig.legend(h, ['without tools (two runs each on the left)', 'with the offline Python tool'], loc='upper left', bbox_to_anchor=(0.12, 1.0), ncol=2, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, 'with_and_without.png')


def per_problem():
    p4 = ROOT.parent / 'qwen4-spark-optimized-inference/data/items.csv'
    X = {r['id']: r for r in csv.DictReader(open(p4)) if r['run'] == 'b2opt' and r['final'] == '1'}
    st = json.loads((D / 'tool_runs/b2opt/status.json').read_text())
    Y = {x['id']: x for f in sorted((D / 'tool_runs/b2opt').glob('Q?.jsonl')) for x in map(json.loads, open(f))}
    ids = [i for i in sorted(Y) if i not in TRAINED]
    assert len(ids) == 79
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    g = {'both': [], 'tool': [], 'plain': [], 'none': []}
    for i in ids:
        u, v = X[i]['status'] == 'correct', st[i] == 'correct'
        g['both' if u and v else 'tool' if v else 'plain' if u else 'none'].append((float(X[i]['formal_s']) / 60, Y[i]['wall_s'] / 60))
    lim = (0.1, 75)
    ax.plot(lim, lim, color=INK2, lw=1)
    ax.plot(lim, [x / 10 for x in lim], color=INK2, lw=1, ls=(0, (4, 3)))
    ax.annotate('same time', (42, 42), (0, 5), textcoords='offset points', rotation=45, rotation_mode='anchor', fontsize=9, color=INK2, ha='center')
    ax.annotate('10 times less', (42, 4.2), (0, 5), textcoords='offset points', rotation=45, rotation_mode='anchor', fontsize=9, color=INK2, ha='center')
    for k, kw, name in (('both', {'mfc': SURF, 'mec': '#2a78d6', 'mew': 1.8, 'marker': 'o', 'ms': 7}, 'right both times'), ('tool', {'mfc': '#2a78d6', 'mec': SURF, 'mew': 0.8, 'marker': 'o', 'ms': 8}, 'right only with the tool'),
                        ('plain', {'mfc': '#eb6834', 'mec': SURF, 'mew': 0.8, 'marker': 's', 'ms': 8}, 'right only without it'), ('none', {'mfc': SURF, 'mec': '#eb6834', 'mew': 1.8, 'marker': 's', 'ms': 7}, 'wrong both times')):
        ax.plot([x for x, _ in g[k]], [y for _, y in g[k]], ls='', zorder=3, label=f'{name} ({len(g[k])})', **kw)
    ax.set_xscale('log')
    ax.set_yscale('log')
    for s in (ax.set_xticks, ax.set_yticks):
        s([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50], ['0.1', '0.2', '0.5', '1', '2', '5', '10', '20', '50'])
    ax.minorticks_off()
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect('equal')
    ax.set_xlabel('Minutes for the problem without tools (log scale)')
    ax.set_ylabel('Minutes with the Python tool (log scale)')
    ax.set_title('B2-opt, one mark per problem (79 problems)', fontsize=10, loc='left', color=INK)
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    clean(ax, 'both')
    fig.tight_layout()
    save(fig, 'per_problem_time.png')


def by_category():
    fig, ax = plt.subplots(figsize=(7.8, 4.1))
    B = N['by_category_of_20']
    for y, c in enumerate(CAT):
        ax.plot([-0.5, 20.5], [y, y], color=GRID, lw=0.8, zorder=1)
        for d, k in ((-0.22, 'official'), (0, 'b2opt'), (0.22, 'new')):
            v = [B[c][f'{k}/{n}'] for n in PLAIN[k]]
            w = B[c][f'{k} with']
            ax.plot([min(v), w], [y + d] * 2, color=COL[k], lw=1.4, zorder=2)
            for x in v:
                ax.plot(x, y + d, 'o', ms=6, mfc=SURF, mec=COL[k], mew=1.6, zorder=3)
            ax.plot(w, y + d, 'o', ms=8, color=COL[k], mec=SURF, mew=1, zorder=4)
    ax.set_yticks(range(len(CAT)))
    ax.set_yticklabels(list(CAT.values()))
    ax.set_ylim(len(CAT) - 0.5, -0.55)
    ax.set_xlim(0, 20.8)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.tick_params(axis='y', length=0)
    ax.set_xlabel('Correct answers of 20')
    h = [plt.Line2D([], [], color=COL[k], marker='o', ms=8, lw=1.4) for k in COL] + [plt.Line2D([], [], marker='o', ls='', ms=6, mfc=SURF, mec=INK2, mew=1.6), plt.Line2D([], [], marker='o', ls='', ms=8, color=INK2)]
    fig.legend(h, ['Official FP8', 'B2-opt', 'Dec 22 recipe + our drafter', 'without tools (two runs)', 'with the tool'], loc='upper center', bbox_to_anchor=(0.54, 1.0), ncol=3, frameon=False, fontsize=9)
    clean(ax)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, 'by_category.png')


if __name__ == '__main__':
    for f in (with_and_without, per_problem, by_category):
        f()
    print('3 figures written')
