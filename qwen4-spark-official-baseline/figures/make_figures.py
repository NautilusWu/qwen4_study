"""Draw the four figures of Part 3 from data/ (needs matplotlib; we used the version in our analysis image, 3.10).

  python3 figures/make_figures.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / 'data'
OUT = ROOT / 'figures'
sys.path.insert(0, str(ROOT / 'code'))
import tables  # noqa: E402  (sets up the analysis modules; tables.av.a3.wilson is the locked Wilson interval)

# Qwen4 keeps Part 1/2's vLLM blue and the 27B the Qwen3.8 series' green; Inkling takes the yellow slot of the same
# validated palette (blue/yellow/green: CVD-checked, worst adjacent pair dE 16.8). Every mark is labelled directly.
COL = {'q4': '#2a78d6', 'inkling': '#eda100', 'q27': '#1b8a6b', 'q27_c12': '#1b8a6b'}
NAME = {'q4': 'Qwen4-35B-A3B FP8 · 22 clients', 'inkling': 'Inkling 2 Mini · 32 clients',
        'q27': 'Qwen3.8-27B BF16 · 32 clients', 'q27_c12': 'Qwen3.8-27B BF16 · 12 clients (A2)'}
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e1e0d9', '#fcfcfb'
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})

RUNS = json.loads((D / 'runs.json').read_text())
ITEMS = defaultdict(dict)
with open(D / 'items.csv') as fh:
    for row in csv.DictReader(fh):
        ITEMS[row['run']][row['id']] = row


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def correct(key):
    return sum(r['status'] == 'correct' for r in ITEMS[key].values())


def accuracy_vs_time():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for key in ('inkling', 'q27', 'q27_c12', 'q4'):
        k = correct(key)
        mpc = RUNS[key]['block_json']['run']['makespan_s'] / 60 / k
        lo, hi = tables.av.a3.wilson(k, 100)
        hollow = key == 'q27_c12'
        ax.errorbar([mpc], [k], yerr=[[k - 100 * lo], [100 * hi - k]], fmt='o', ms=8, lw=2, capsize=0,
                    color=COL[key], mfc=SURF if hollow else COL[key], mew=2, zorder=3)
        dy = {'q27_c12': -5.5, 'q27': 3.0, 'inkling': 4.0, 'q4': -6.0}[key]
        ax.annotate(f'{NAME[key]}\n{k}/100 · {mpc:.1f} min per correct', (mpc, k), (mpc * 1.07, k + dy),
                    color=INK, fontsize=9, ha='left', va='center')
    ax.set_xscale('log')
    ax.set_xticks([5, 10, 20, 40, 80])
    ax.set_xticklabels(['5', '10', '20', '40', '80'])
    ax.set_xlim(4.5, 110)
    ax.set_ylim(40, 90)
    ax.set_xlabel('Minutes of wall time per correct answer (whole set, log scale)')
    ax.set_ylabel('Correct answers out of 100')
    ax.set_title('VRB-100 on one DGX Spark: official checkpoints, official settings, no output limit\n'
                 'vertical bars: Wilson 95% interval; hollow: the same 27B setup run a second time',
                 fontsize=10, loc='left', color=INK)
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'accuracy_vs_time.png', dpi=160)
    plt.close(fig)


def budget_curves():
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = [2 ** e for e in range(10, 19)]
    for key in ('inkling', 'q27', 'q4', 'q27_c12'):
        toks = [int(r['completion_tokens']) for r in ITEMS[key].values() if r['status'] == 'correct']
        ys = [sum(t <= x for t in toks) for x in xs]
        ax.plot(xs, ys, color=COL[key], lw=2, ls='--' if key == 'q27_c12' else '-', marker='o', ms=4)
        lbl = NAME[key].split(' · ')[0] + (' (2nd run)' if key == 'q27_c12' else '')
        off = {'inkling': 5.0, 'q27': -0.5, 'q4': -7.0, 'q27_c12': -5.5}[key]
        ax.annotate(f'{lbl}: {ys[-1]}', (xs[-1], ys[-1]), (xs[-1] * 1.08, ys[-1] + off), color=INK, fontsize=9,
                    va='center')
    ax.set_xscale('log', base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f'{x // 1024}K' for x in xs])
    ax.set_xlim(900, 2 ** 18 * 3.6)
    ax.set_ylim(0, 85)
    ax.set_xlabel('Output-token budget B (reply length, thinking included)')
    ax.set_ylabel('Correct answers with a reply of at most B tokens')
    ax.set_title('How long the correct answers were (each problem run once; 262,144-token window)',
                 fontsize=10, loc='left', color=INK)
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'budget_curves.png', dpi=160)
    plt.close(fig)


def flash_next_memory():
    mem = defaultdict(list)
    with open(D / 'flash_next_memory.csv') as fh:
        for row in csv.DictReader(fh):
            mem[row['attempt']].append((float(row['t_s']), float(row['mem_avail_gib'])))
    style = {'fn_fp4l_b12x_l2_iou': ('#7a3fb0', '-', 'rev. 1, memory fraction 0.8, 32 seqs'),
             'fn_fp4l_b12x_l3_iou': ('#7a3fb0', '--', 'rev. 1, memory fraction 0.8, 8 seqs'),
             'fn_r2_b12x_l2': ('#1baf7a', '-', 'rev. 2, memory fraction 0.7, 32 seqs'),
             'fn_r2_b12x_l3': ('#1baf7a', '--', 'rev. 2, memory fraction 0.7, 8 seqs')}
    ph = json.loads((D / 'posthoc.json').read_text())['flash_next_memory']
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for att, (c, ls, lab) in style.items():
        stop = ph[att]['first_below_12_s']   # the guard stops the container at the first sample below 12 GiB
        pts = [(t, m) for t, m in mem[att] if t <= stop]
        ax.plot([t for t, _ in pts], [m for _, m in pts], color=c, ls=ls, lw=2, label=lab)
        t, m = pts[-1]
        ax.plot([t], [m], marker='x', color=c, ms=8, mew=2)
    ax.axhline(12, color=INK2, lw=1, ls=':')
    ax.annotate('our memory guard: stop the server below 12 GiB available', (5, 12), (5, 14.5), fontsize=9, color=INK2)
    wl = ph['fn_r2_b12x_l3']['weights_loaded_s']
    ax.axvline(wl, color=INK2, lw=1, ls=':')
    ax.annotate(f'weights loaded at {wl:.0f} s\n(the one start log we kept, rev. 2, 8 seqs)', (wl, 60), (wl - 3, 60),
                fontsize=9, color=INK2, ha='right')
    ax.annotate('about 35 s later, with no new log line,\nthe available memory falls by about 27 GiB\n'
                'within a few seconds; the guard stops\nthe server at the first sample below 12 GiB (x)',
                (175, 10), (46, 96), fontsize=9, color=INK, va='top',
                arrowprops={'arrowstyle': '->', 'color': INK2, 'lw': 1})
    ax.set_xlim(0, 200)
    ax.set_ylim(0, 125)
    ax.set_xlabel('Seconds since the container started')
    ax.set_ylabel('MemAvailable of the whole machine, GiB')
    ax.set_title('Qwen3.8-Flash-Next (NVIDIA FP4-Local), community vLLM b12x image:\n'
                 'the four starts that loaded the weights (memory sampled once a second)',
                 fontsize=10, loc='left', color=INK)
    ax.legend(loc='upper right', fontsize=8.5, frameon=False)
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / 'flash_next_memory.png', dpi=160)
    plt.close(fig)


def generating_at_once():
    import datetime
    rows = defaultdict(list)
    with open(D / 'sched_lines.csv') as fh:
        for row in csv.DictReader(fh):
            if row['run'] in ('q4', 'inkling'):
                rows[row['run']].append(row)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4), sharex=True)
    for ax, key in zip(axes, ('q4', 'inkling')):
        busy = [r for r in rows[key] if int(r['running']) + int(r['waiting']) > 0]
        t0 = datetime.datetime.strptime('2026-' + busy[0]['stamp'], '%Y-%m-%d %H:%M:%S')
        hs = [(datetime.datetime.strptime('2026-' + r['stamp'], '%Y-%m-%d %H:%M:%S') - t0).total_seconds() / 3600
              for r in busy]
        ax.fill_between(hs, [int(r['running']) for r in busy], step='post', color=COL[key], alpha=0.85, lw=0,
                        label='generating')
        ax.plot(hs, [int(r['running']) + int(r['waiting']) for r in busy], drawstyle='steps-post', color=INK2,
                lw=0.8, label='generating + waiting in vLLM')
        n = RUNS[key]['run_json']['clients']
        ax.axhline(n, color=INK, lw=1, ls=':')
        ax.annotate(f'{n} clients', (0.1, n), (0.1, n + 1.2), fontsize=9, color=INK)
        ax.set_ylim(0, 36)
        ax.set_ylabel('requests')
        ax.set_title(NAME[key].split(' · ')[0] + f' ({RUNS[key]["kv_tokens"]:,}-token KV cache at this start)',
                     fontsize=10, loc='left', color=INK)
        clean(ax)
    axes[0].legend(loc='lower right', fontsize=8.5, frameon=False)
    axes[1].set_xlabel('Hours since the first request (vLLM stats lines, about every 10 s)')
    fig.tight_layout()
    fig.savefig(OUT / 'generating_at_once.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    accuracy_vs_time()
    budget_curves()
    flash_next_memory()
    generating_at_once()
    print('4 figures written to', OUT.name + '/')
