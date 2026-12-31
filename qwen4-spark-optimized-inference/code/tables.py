"""Rebuild Part 4's as-run summaries from the published data and compare them with what the analysis code wrote during the study.

The summaries in data/as_run/ were written by the locked analysis code (optimized_inference/p3/analyze_p4.py, b2_opt/vrb100/analyze.py,
speed_research/b2_new/vrb100/analyze.py, speed_research/b2_new/vrb100_s2/analyze.py) and, after the results were seen, by posthoc_text.py and posthoc_steps.py. This script rebuilds the run folders that code reads from
data/, runs the same code on them and compares the output line by line. That covers the locked tests, every interval (same seeds) and every reported table.

Three things need the reply text, which is not published: the loop detector, the share of repeated 12-word sequences, and the zlib ratio of replies that filled the window. They were
computed with the same code when data/ was built and are read from data/items.csv.

  python3 code/tables.py            print the rebuilt summaries (the later ones are in Chinese, as run)
  python3 code/tables.py --check    compare with data/as_run/ and data/readme_numbers.json; exit 1 on any difference
"""
import contextlib
import csv
import importlib.util
import io
import json
import math
import os
import re
import statistics as stt
import sys
import tempfile
import types
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent / 'data'
REPO = HERE.parent.parent
sys.dont_write_bytecode = True
# Part 1's analysis imports the Qwen3.8 series' loop detector (via PART7_CODE). It is not needed here: its results are in data/items.csv.
try:
    sys.path.insert(0, os.environ.get('PART7_CODE', 'PART7_CODE_not_set'))
    import loopdetect  # noqa: E402,F401
except ImportError:
    sys.modules['loopdetect'] = types.SimpleNamespace(LoopDetector=None)


def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.path.insert(0, str(path.parent))
    sp.loader.exec_module(m)
    return m


pt = load('posthoc_text', HERE / 'speed_research/b2_new/vrb100/posthoc_text.py')
sys.modules['posthoc_text'] = pt
ps = load('posthoc_steps', HERE / 'speed_research/b2_new/vrb100/posthoc_steps.py')
N, A, ap, av = pt.N, pt.A, pt.ap, pt.av                      # the three analyses, as run
FOLDER = {'b0': 'optimized_inference', 'b1': 'optimized_inference', 'b2': 'optimized_inference', 'b3': 'optimized_inference', 'b2opt': 'b2_opt/vrb100', 'new': 'b2_new/vrb100', 'new_s2': 'b2_new/vrb100_s2'}
LABEL = {'b2opt': 'b2', 'new': 'b2', 'new_s2': 'b2'}                         # the runner's folder names say b2 there
num = lambda s, t=float: None if s in ('', None) else t(s)


def read(name):
    with open(D / name, newline='') as fh:
        return list(csv.DictReader(fh))


def tag(r):
    return f'<not published|{r["loop_detector"]}|{r["words"]}|{r["repeated_12grams"]}|{r["repeated_12grams_last_fifth"]}>'


def from_tag(text):
    return re.search(r'<not published\|([^|]*)\|([^|]*)\|([^|]*)\|([^>]*)>', text).groups()


av.a3.loop_fired = lambda text, step=2048: int(from_tag(text)[0])
pt.repeats = lambda text: (int(from_tag(text)[1]), float(from_tag(text)[2]), float(from_tag(text)[3]))


def build(tmp):
    items, tl, lines = read('items.csv'), defaultdict(list), defaultdict(list)
    for x in read('timelines.csv'):
        tl[(x['run'], x['id'])].append((float(x['t']), float(x['tokens']), x['from_characters'] == '1'))
    for x in read('server_lines.csv'):
        lines[(x['run'], x['segment'], x['log'])].append(x)
    segs = json.loads((D / 'segments.json').read_text())
    ap.run_e3.load_rows = lambda: [{'id': x['id'], 'split': x['split'], 'category': x['category'], 'difficulty': x['difficulty']} for x in items if x['run'] == 'b0']
    for run, folder in FOLDER.items():
        if run not in segs:
            continue
        root, lab = tmp / folder / 'private/p3', LABEL.get(run, run)
        for s in segs[run]:
            d = root / f'{lab}_{s["segment"]}'
            d.mkdir(parents=True)
            (d / 'segment.json').write_text(json.dumps(s))
            (d / 'monitor.csv').write_text(f'wall,mem_avail_gib\n0,{s["lowest_mem_gib"]}\n')
            for k, img in enumerate(s['image_ids']):
                (d / f'server_start_{k}.json').write_text(json.dumps({'image_id': img}))
            with open(d / 'requests.jsonl', 'w') as fh:
                for r in items:
                    if r['run'] != run or r['segment'] != s['segment']:
                        continue
                    t = tl[(run, r['id'])] if r['final'] == '1' else []
                    n = num(r['completion_tokens'], int)
                    fh.write(json.dumps({
                        'section': 'vrb', 'id': r['id'], 'attempt': int(r['attempt']), 'block_pos': int(r['block_pos']), 'http_status': num(r['http_status'], int),
                        **{k: num(r[k]) for k in ('t_sent_wall', 't_first', 't_last', 't_end', 't_first_answer', 'gen_tok_s', 'max_gap_s')},
                        'completion_tokens': n, 'prompt_tokens': num(r['prompt_tokens'], int), 'n_chunks': num(r['n_chunks'], int), 'finish': r['finish'] or None, 'error': r['error'] or None,
                        'cancelled': r['cancelled'] == '1', 'energy_j_overlapping': num(r['energy_j']), 'min_mem_gib': num(r['min_mem_gib']), 'answer': '' if r['answer_empty'] == '1' else ' x',
                        'reasoning': tag(r), 'timeline': [[a, int(b)] for a, b, c in t if not c], 'char_timeline': [[a, b, 0] for a, b, c in t if c]}) + '\n')
            logs = {k[2]: v for k, v in lines.items() if k[:2] == (run, s['segment'])}
            for name, v in logs.items():
                (d / name).write_text(''.join(f'{x["utc"]} INFO SpecDecoding metrics: Mean acceptance length: {x["mean_acceptance_length"]}, Accepted: {x["accepted"]} tokens, Drafted: {x["drafted"]} tokens\n'
                                              for x in v) + (f'Reqs Running: {s["running_max"]}, Waiting: {s["waiting_max"]}\n' if name == 'server.log' else ''))
        c = root / 'combined' / lab
        c.mkdir(parents=True)
        for split in ('public', 'dev', 'holdout'):
            (c / f'score_{split}.json').write_text(json.dumps({'items': [{k: r[k] for k in ('id', 'status', 'category', 'difficulty')} for r in items
                                                                         if r['run'] == run and r['final'] == '1' and r['split'] == split]}))
    for run, x in json.loads((D / 'machine_checks.json').read_text()).items():
        for t, v in x.items():
            if run in FOLDER and run in segs:
                (tmp / FOLDER[run] / f'private/p3/check_{t}.json').write_text(json.dumps({'speed_run_b2': v}))
    for bx, v in json.loads((D / 'phase2_probes.json').read_text()).items():
        d = tmp / 'optimized_inference/p2/results' / bx
        d.mkdir(parents=True)
        (d / 'check.json').write_text(json.dumps(v))
    # Part 3's Qwen4 run: its own published table gives the scores, ours the repeated-text shares
    a3 = [r for r in items if r['run'] == 'a3']
    p3 = {r['id']: r for r in csv.DictReader(open(REPO / 'qwen4-spark-official-baseline/data/items.csv')) if r['run'] == 'q4'}
    assert len(a3) == 100 and all(p3[r['id']]['status'] == r['status'] and p3[r['id']]['completion_tokens'] == r['completion_tokens'] for r in a3), 'differs from Part 3'
    d = tmp / 'a3/block'
    d.mkdir(parents=True)
    (d / 'requests.jsonl').write_text(''.join(json.dumps({'section': 'vrb', 'id': r['id'], 'completion_tokens': int(r['completion_tokens']), 'finish': r['finish'], 'reasoning': tag(r)}) + '\n' for r in a3))
    for split in ('public', 'dev', 'holdout'):
        (tmp / f'a3/score_{split}.json').write_text(json.dumps({'items': [{k: r[k] for k in ('id', 'status', 'category', 'difficulty')} for r in a3 if r['split'] == split]}))
    return items


def zlib_cell(text, items):
    """Last cell of "How the others ended": the median zlib ratio of the replies that filled the window, from the recorded values."""
    names, out, inside = {v: k for k, v in ap.CONFIGS}, [], False
    for line in text.split('\n'):
        inside = line.startswith('## How the others ended') or (inside and not line.startswith('## '))
        c = line.split(' | ')
        if inside and c[0][2:] in names:
            z = [float(r['zlib_tail8000']) for r in items if r['run'] == names[c[0][2:]] and r['final'] == '1' and r['outcome'] == 'F02']
            c[-1] = f'{av.f(av.med(z), 3)} |'
            line = ' | '.join(c)
        out.append(line)
    return '\n'.join(out)


def quiet(fn, *a):
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        fn(*a)
    return b.getvalue()


def readme_numbers(items):
    """The numbers of the README's tables that no as-run summary has in this form (reported only)."""
    runs = [k for k in ('b0', 'b1', 'b2', 'b3', 'b2opt', 'new', 'new_s2') if any(r['run'] == k for r in items)]
    R = {k: {r['id']: r for r in items if r['run'] == k and r['final'] == '1'} for k in (*runs, 'a3')}
    ids = sorted(R['b0'])
    fresh = [i for i in ids if i not in A.TRAINED]
    ok = {k: [int(v[i]['status'] == 'correct') for i in ids] for k, v in R.items()}
    A.T975.update({n: 1.99 for n in range(60, 99) if n not in A.T975})

    def rate(k, s):
        return sum(int(R[k][i]['completion_tokens']) for i in s) / sum(float(R[k][i]['t_last']) - float(R[k][i]['t_first']) for i in s)

    def points(a, b):
        """mean score of the runs a minus the runs b, points of 100, 95% t interval over the problems"""
        d = [100 * (sum(ok[k][j] for k in a) / len(a) - sum(ok[k][j] for k in b) / len(b)) for j in range(100)]
        m, h = stt.mean(d), A.T975[99] * stt.stdev(d) / 10
        return [round(x, 1) for x in (m, m - h, m + h)]
    X = {k: {i: {'v': (int(R[k][i]['completion_tokens']) - 1) / (float(R[k][i]['t_last']) - float(R[k][i]['t_first']))} for i in ids} for k in runs}
    out = {}
    for k in runs:
        full = [i for i in ids if R[k][i]['finish'] == 'length']
        h, n = sum(float(R[k][i]['formal_s']) for i in ids) / 3600, sum(ok[k])
        g = A.geo(X[k], X['b0'], fresh, 'v') if k != 'b0' else None
        out[k] = {'correct': n, 'wilson': [round(100 * x) for x in av.a3.wilson(n, 100)], 'tok_s_79': round(rate(k, fresh), 1), 'tok_s_79_without_filled': round(rate(k, [i for i in fresh if i not in full]), 1),
                  'tok_s_100': round(rate(k, ids), 1), 'hours': round(h, 2), 'minutes_per_correct': round(60 * h / n, 2), 'filled_window': len(full), 'output_tokens_per_correct': round(sum(int(R[k][i]['completion_tokens']) for i in ids) / n),
                  'times_official_tok_s': [round(g[x], 2) for x in ('ratio', 'lo', 'hi')] if g else None, 'points_against_both_official_runs': points([k], ['a3', 'b0']) if k != 'b0' else None}
    out['b2 and b2opt together'] = {'correct_of_200': sum(ok['b2']) + sum(ok['b2opt']), 'points_against_both_official_runs': points(['b2', 'b2opt'], ['a3', 'b0'])}
    out['official twice'] = {'correct_of_200': sum(ok['a3']) + sum(ok['b0']), 'problems_that_differ': sum(a != b for a, b in zip(ok['a3'], ok['b0'])), 'problems_all_official_runs_solved': sum(a and b for a, b in zip(ok['a3'], ok['b0']))}
    def replies(ks):
        """the replies that filled the window, of the runs ks, next to the others"""
        every = [(k, i) for k in ks for i in ids]
        full = [(k, i) for k, i in every if R[k][i]['finish'] == 'length']
        t = lambda s: sum(int(R[k][i]['completion_tokens']) for k, i in s)
        g = lambda s: sum(float(R[k][i]['t_last']) - float(R[k][i]['t_first']) for k, i in s)
        h = lambda s: round(sum(float(R[k][i]['formal_s']) for k, i in s) / 3600, 2)
        rest = [x for x in every if x not in full]
        return {'replies': len(full), 'of': len(every), 'with_an_answer': sum(R[k][i]['answer_empty'] == '0' for k, i in full), 'tok_s': round(t(full) / g(full)), 'tok_s_of_the_others': round(t(rest) / g(rest)),
                'share_of_tokens': round(t(full) / t(every), 3), 'hours': h(full), 'of_hours': h(every),
                'right_on_these_problems_in_five_other_runs': [sum(ok[o][ids.index(i)] for _, i in full for o in ('a3', 'b0', 'b1', 'b2', 'b2opt')), 5 * len(full)]}

    def more_often(a, n, b, m):
        """one-sided chance of a or more of the a + b filled windows in the first n of n + m replies, if all were equally likely"""
        return round(sum(math.comb(a + b, j) * (n / (n + m)) ** j * (m / (n + m)) ** (a + b - j) for j in range(a, a + b + 1)), 4)
    full = {k: sum(R[k][i]['finish'] == 'length' for i in ids) for k in R}
    out['replies that filled the window'] = {'new': replies(['new'])}
    if 'new_s2' in runs:
        two = {i: {'v': math.sqrt(X['new'][i]['v'] * X['new_s2'][i]['v'])} for i in ids}
        q = {k: A.geo(two, X[k], fresh, 'v') for k in ('b0', 'b2', 'b2opt', 'b3')}
        sec = sum(float(R[k][i]['formal_s']) for k in ('new', 'new_s2') for i in ids)
        out['new, both runs'] = {'correct_of_200': sum(ok['new']) + sum(ok['new_s2']), 'points_against_both_official_runs': points(['new', 'new_s2'], ['a3', 'b0']),
                                 'minutes_per_correct': round(sec / 60 / (sum(ok['new']) + sum(ok['new_s2'])), 2),
                                 'output_tokens_per_correct': round(sum(int(R[k][i]['completion_tokens']) for k in ('new', 'new_s2') for i in ids) / (sum(ok['new']) + sum(ok['new_s2']))),
                                 'tok_s_ratio': {k: [round(g[x], 3) for x in ('ratio', 'lo', 'hi')] for k, g in q.items()}}
        out['replies that filled the window'].update({'new_s2': replies(['new_s2']), 'new, both runs': replies(['new', 'new_s2']),
                                                      'one_sided_p': {'second run against b2 and b2opt (the locked test)': more_often(full['new_s2'], 100, full['b2'] + full['b2opt'], 200),
                                                                      'second run against the official setup twice': more_often(full['new_s2'], 100, full['a3'] + full['b0'], 200),
                                                                      'both runs against b2 and b2opt': more_often(full['new'] + full['new_s2'], 200, full['b2'] + full['b2opt'], 200),
                                                                      'both runs against the official setup twice': more_often(full['new'] + full['new_s2'], 200, full['a3'] + full['b0'], 200)}})
    # two runs that write the same distribution, taken together: their tokens per correct answer at each setup's own speed
    def both(k, pair):
        return round(sum(int(R[x][i]['completion_tokens']) for x in pair for i in ids) / sum(sum(ok[x]) for x in pair) / rate(k, ids) / 60, 1)
    out['minutes_per_correct_with_both_runs_answers'] = {'b0': both('b0', ('a3', 'b0')), 'b2': both('b2', ('b2', 'b2opt')), 'b2opt': both('b2opt', ('b2', 'b2opt'))}
    g = A.geo(X['new'], X['b3'], fresh, 'v')
    out['new / Hibana, tok_s'] = [round(g[x], 3) for x in ('ratio', 'lo', 'hi')]
    return out


def rebuild():
    tmp = Path(tempfile.mkdtemp(prefix='part4_'))
    items = build(tmp)
    oi, bo, bn = tmp / 'optimized_inference', tmp / 'b2_opt/vrb100', tmp / 'b2_new/vrb100'
    ap.HERE, ap.A3_Q4 = oi / 'p3', tmp / 'a3'
    A.P4 = N.P4 = pt.P4 = oi
    N.OPT, N.HERE, pt.HERE = bo, bn, bn
    out = {'summary_phase3.md': zlib_cell(quiet(ap.main, str(oi / 'private/p3')), items)}
    quiet(A.main, bo / 'private/p3', 'b2')
    out['summary_b2opt.md'] = (bo / 'private/p3/combined/summary_b2.md').read_text()
    quiet(N.main, bn / 'private/p3', 'b2')
    out['summary_new.md'] = (bn / 'private/p3/combined/summary_b2.md').read_text()
    quiet(pt.main)
    quiet(ps.main)
    for k in ('posthoc_text', 'posthoc_steps'):
        out[f'{k}.json'] = (bn / f'private/p3/combined/{k}.json').read_text()
    if any(r['run'] == 'new_s2' for r in items):             # the second run of the newest setup: its own analysis, which also reads the first
        Z, b2 = load('vrb_s2', HERE / 'speed_research/b2_new/vrb100_s2/analyze.py'), tmp / 'b2_new/vrb100_s2'
        Z.P4 = Z.N.P4 = Z.N.A.P4 = oi
        Z.OPT = Z.N.OPT = bo
        Z.FIRST, Z.HERE = bn / 'private/p3', b2
        quiet(Z.main, b2 / 'private/p3')
        out['summary_new_s2.md'] = (b2 / 'private/p3/combined/summary_b2.md').read_text()
        out['summary_s2.md'] = (b2 / 'private/p3/combined/summary_s2.md').read_text()
    out['readme_numbers.json'] = json.dumps(readme_numbers(items), indent=1)
    return out


def main():
    out = rebuild()
    if '--check' not in sys.argv:
        for name, text in out.items():
            print(f'===== {name}\n{text}')
        return
    bad = 0
    for name, text in out.items():
        want = (D / name if (D / name).exists() else D / 'as_run' / name).read_text().rstrip('\n').split('\n')
        got = text.rstrip('\n').split('\n')
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(want, got)) if a != b] + ([(-1, f'{len(want)} lines', f'{len(got)} lines')] if len(want) != len(got) else [])
        print(f'{name}: ' + ('all match' if not diff else f'{len(diff)} of {len(want)} lines differ'))
        for i, a, b in diff[:6]:
            print(f'  line {i + 1}\n    as run : {a}\n    rebuilt: {b}')
        bad += bool(diff)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
