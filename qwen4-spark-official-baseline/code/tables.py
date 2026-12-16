"""Rebuild Part 3's as-run summaries from the published data and check them, plus the README's after-the-run numbers.

The three summaries in data/as_run/ were written by the locked analysis code during the study. This script rebuilds the
run folders that code reads (run.json, score files, block.json, requests.jsonl, the Prometheus counters and the
scheduler stats lines) from data/, runs the same code (code/vrb/analyze_vrb.py, code/addendum_q4/analyze_q4.py,
code/addendum_conc/analyze_conc.py) on them, and compares the output with data/as_run/ line by line.

Two columns need the reply text, which is not published: in "How the others ended", the loop-detector count and the
median zlib ratio of capped replies. They are filled in from the values recorded per item in data/items.csv
(columns loop_tag and zlib_tail8000), which the locked code computed on the text at build time.

  python3 code/tables.py            print the rebuilt summaries
  python3 code/tables.py --check    compare with data/as_run/ and data/posthoc.json; exit 1 on any difference
"""
import contextlib
import csv
import datetime
import io
import json
import os
import statistics
import sys
import tempfile
import types
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent / 'data'
REPO = HERE.parent.parent
P1D = REPO / 'qwen4-spark-fp8-engines' / 'data'
P2D = REPO / 'qwen4-spark-vs-qwen38' / 'data'
for sub in ('vrb', 'addendum_q4', 'addendum_conc'):
    sys.path.insert(0, str(HERE / sub))
# Part 1's analysis imports the Qwen3.8 series' loop detector (its Part 7 code, via PART7_CODE). This script does not
# need it: the loop flags come from data/items.csv. A stand-in is used when the real module is not on the path.
try:
    sys.path.insert(0, os.environ.get('PART7_CODE', 'PART7_CODE_not_set'))
    import loopdetect  # noqa: E402,F401
except ImportError:
    sys.modules['loopdetect'] = types.SimpleNamespace(LoopDetector=None)
import analyze_vrb as av  # noqa: E402
av.a3.loop_fired = lambda tail, step=2048: 0   # needs the reply text; replaced by the recorded values below
MAIN_MODELS, MAIN_PAIRS = list(av.MODELS), list(av.PAIRS)
import analyze_q4 as aq  # noqa: E402  (importing it adds Qwen4 to av.MODELS and sets the A3 pairs)
A3_MODELS, A3_PAIRS = list(av.MODELS), list(av.PAIRS)
import analyze_conc as ac  # noqa: E402

SPLITS = ('public', 'dev', 'holdout')


def num(s, typ=float):
    return None if s == '' else typ(s)


def load_items():
    items = defaultdict(dict)
    with open(D / 'items.csv') as fh:
        for row in csv.DictReader(fh):
            items[row['run']][row['id']] = row
    tl = defaultdict(list)
    with open(D / 'timelines.csv') as fh:
        for row in csv.DictReader(fh):
            tl[(row['run'], row['id'])].append([float(row['t']), int(row['tokens'])])
    return items, tl


def write_scores(d, rows, prefix='score_'):
    for s in SPLITS:
        its = [{'id': r['id'], 'status': r['status'], 'category': r['category'], 'difficulty': r['difficulty']}
               for r in rows if r['split'] == s]
        if its:
            (d / f'{prefix}{s}.json').write_text(json.dumps({'items': its}))


def build_model_dir(d, key, runs, items, tl, sched):
    d.mkdir(parents=True, exist_ok=True)
    rj = runs[key]['run_json']
    (d / 'run.json').write_text(json.dumps(rj))
    if 'block_dir' not in runs[key]:
        return
    rows = [items[key][i] for i in rj['order']]
    write_scores(d, rows)
    bd = d / runs[key]['block_dir']
    bd.mkdir(parents=True, exist_ok=True)
    (bd / 'block.json').write_text(json.dumps(runs[key]['block_json']))
    with open(bd / 'requests.jsonl', 'w') as fh:
        for r in rows:
            fh.write(json.dumps({
                'section': 'vrb', 'id': r['id'], 't_sent_wall': float(r['t_sent_wall']), 't_first': num(r['t_first']),
                't_first_answer': num(r['t_first_answer']), 't_end': float(r['t_end']),
                'completion_tokens': num(r['completion_tokens'], int), 'prompt_tokens': num(r['prompt_tokens'], int),
                'tokens_at_first_answer': num(r['tokens_at_first_answer'], int), 'gen_tok_s': num(r['gen_tok_s']),
                'max_gap_s': num(r['max_gap_s']), 'n_chunks': num(r['n_chunks'], int), 'finish': r['finish'] or None,
                'error': 'error (recorded)' if r['error'] == '1' else None, 'cancelled': r['cancelled'] == '1',
                'answer': '' if r['answer_empty'] == '1' else '<not published>', 'reasoning': '',
                'timeline': tl.get((key, r['id']), [])}) + '\n')
    for name, vals in runs[key]['metrics'].items():
        (bd / f'{name}.txt').write_text(''.join(f'{k} {v!r}\n' for k, v in vals.items()))
    (bd / 'server.log').write_text(''.join(
        f"{s['stamp']} INFO Avg generation tput: {s['gen_tok_s']} toks/s, Reqs Running: {s['running']}, "
        f"Waiting: {s['waiting']}, GPU KV cache used: {s['kv_pct']}%\n" for s in sched.get(key, [])))


def fill_text_columns(text, items, key_of):
    """Replace the last two cells of the 'How the others ended' rows with the recorded per-item values."""
    out, inside = [], False
    for line in text.split('\n'):
        if line.startswith('## How the others ended'):
            inside = True
        elif line.startswith('## '):
            inside = False
        cells = line.split(' | ')
        if inside and line.startswith('| ') and len(cells) == 9 and cells[0][2:] in key_of:
            rows = [r for r in items[key_of[cells[0][2:]]].values() if r['outcome'] == 'F02']
            loops = sum(int(r['loop_tag']) for r in rows)
            zr = av.med([float(r['zlib_tail8000']) for r in rows])
            cells[7], cells[8] = str(loops), f'{av.f(zr, 3)} |'
            line = ' | '.join(cells)
        out.append(line)
    return '\n'.join(out)


def run_capture(fn, *args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*args)
    return buf.getvalue()


def rebuild():
    runs = json.loads((D / 'runs.json').read_text())
    items, tl = load_items()
    sched = defaultdict(list)
    with open(D / 'sched_lines.csv') as fh:
        for row in csv.DictReader(fh):
            sched[row['run']].append(row)
    tmp = Path(tempfile.mkdtemp(prefix='part3_'))
    # Part 2's two rows and Part 1's E3 vLLM row, as score files
    for path, prefix, eng in ((P2D / 'p2_items.csv', 'score_Q_', 'Q'), (P2D / 'p2_items.csv', 'score_F_', 'F'),
                              (P1D / 'e3_items.csv', 'score_V_', 'V')):
        with open(path) as fh:
            rows = [r for r in csv.DictReader(fh) if r['engine'] == eng]
        d = tmp / ('p2' if eng in 'QF' else 'e3')
        d.mkdir(exist_ok=True)
        write_scores(d, rows, prefix)
    av.REF, aq.E3 = tmp / 'p2', tmp / 'e3'
    # main run with Flash Next revision 2 (data/as_run/summary_main_r2.md)
    main = tmp / 'run1_combined_r2'
    for key, m in (('inkling', 'inkling'), ('q27', 'q27'), ('fn_r2', 'fn')):
        build_model_dir(main / m, key, runs, items, tl, sched)
    key_of = {'inkling': 'inkling', 'q27': 'q27', 'q4': 'q4'}
    av.MODELS, av.PAIRS = MAIN_MODELS, MAIN_PAIRS
    out = {'summary_main_r2.md': fill_text_columns(run_capture(av.main, str(main)), items, key_of)}
    # A3: the same plus Qwen4 (data/as_run/summary_a3.md)
    a3 = tmp / 'run3_combined'
    for key, m in (('inkling', 'inkling'), ('q27', 'q27'), ('fn_r2', 'fn'), ('q4', 'q4')):
        build_model_dir(a3 / m, key, runs, items, tl, sched)
    build_model_dir(tmp / 'run2_conc' / 'q27', 'q27_c12', runs, items, tl, sched)
    aq.A2 = tmp / 'run2_conc' / 'q27'
    av.MODELS, av.PAIRS = A3_MODELS, A3_PAIRS
    out['summary_a3.md'] = fill_text_columns(run_capture(av.main, str(a3)) + run_capture(aq.extra, str(a3)),
                                             items, key_of)
    av.MODELS, av.PAIRS = MAIN_MODELS, MAIN_PAIRS
    # A2 (data/as_run/summary_a2.md): main-run folders plus the 12-client run and Flash Next revision 1 (not run)
    build_model_dir(tmp / 'run1' / 'inkling', 'inkling', runs, items, tl, sched)
    build_model_dir(tmp / 'run1' / 'q27', 'q27', runs, items, tl, sched)
    build_model_dir(tmp / 'run1_fn_sec' / 'fn', 'fn_r1', runs, items, tl, sched)
    ac.RUNS = [('q27_c32', tmp / 'run1', 'q27'), ('q27_c12', tmp / 'run2_conc', 'q27')]
    ac.OTHERS = [('inkling', tmp / 'run1', 'inkling'), ('fn', tmp / 'run1_fn_sec', 'fn')]
    out['summary_a2.md'] = run_capture(ac.main)
    return out, runs, items, sched


def posthoc(runs, items, sched):
    """The after-the-run numbers in the README and FLASH_NEXT.md (reported only, not tested)."""
    res = {}
    for key in ('inkling', 'q27', 'q27_c12', 'q4'):
        rows = list(items[key].values())
        k = sum(r['status'] == 'correct' for r in rows)
        tok = sum(int(r['completion_tokens']) for r in rows)
        res[key] = {'correct': k, 'output_tokens': tok, 'tokens_per_correct': int(tok / k + 0.5),
                    'mean_tokens_per_item': int(tok / len(rows) + 0.5),
                    'ttft_over_60s': sum(float(r['t_first']) > 60 for r in rows),
                    'kv_tokens': runs[key]['kv_tokens'], 'clients': runs[key]['run_json']['clients']}
    # Qwen4: KV used by the warm-up's single request and by the first 22 short requests
    q = [s for s in sched['q4'] if int(s['running']) + int(s['waiting']) > 0]
    res['q4_kv_one_request_pct'] = sorted({float(s['kv_pct']) for s in q[:4] if s['running'] == '1'})
    res['q4_kv_22_requests_pct'] = float(next(s['kv_pct'] for s in q if s['running'] == '22'))
    # KV size at each Qwen4 start: smoke test, stage 0, VRB
    st0 = json.loads((D / 'stage0.json').read_text())
    sm = json.loads((D / 'smoke_q4.json').read_text())
    res['q4_kv_tokens_by_start'] = {'smoke': sm['q4_fp8_nightly_l1']['kv_tokens'],
                                    'stage0': st0['results_q4/q4']['attempts'][0]['kv_tokens'],
                                    'vrb': runs['q4']['kv_tokens']}
    # Flash Next: per start, the last sample at or above 30 GiB, the first sample below the 12 GiB guard
    mem = defaultdict(list)
    with open(D / 'flash_next_memory.csv') as fh:
        for row in csv.DictReader(fh):
            mem[row['attempt']].append((float(row['t_s']), float(row['mem_avail_gib'])))
    fn = {}
    for att, pts in sorted(mem.items()):
        below = [t for t, m in pts if m < 12]
        fn[att] = {'samples': len(pts), 'start_gib': pts[0][1], 'min_gib': min(m for _, m in pts),
                   'first_below_12_s': below[0] if below else None}
        if below:
            fn[att]['plateau_gib_10s_before'] = [m for t, m in pts if below[0] - 12 <= t <= below[0] - 8][-1]
            fn[att]['drop_start_s'] = [t for t, m in pts if t < below[0] and m >= 30][-1]   # last sample >= 30 GiB
    # the one start log we kept (revision 2, L3): when the weights finished loading, seconds after the start
    st = next(a for a in st0['results_fn_r2/fn']['attempts'] if a['config'] == 'fn_r2_b12x_l3')['start_wall']
    line = next(ln for ln in (D / 'flash_next_r2_l3_start_log.txt').read_text().splitlines()
                if 'Loading weights took' in ln)
    stamp = datetime.datetime.fromisoformat(line.split()[0][:26] + '+00:00')
    fn['fn_r2_b12x_l3']['weights_loaded_s'] = round(stamp.timestamp() - st, 1)
    res['flash_next_memory'] = fn
    res['medians_tokens_per_item'] = {k: statistics.median(int(r['completion_tokens']) for r in items[k].values())
                                      for k in ('inkling', 'q27', 'q4')}
    return res


def main():
    out, runs, items, sched = rebuild()
    ph = posthoc(runs, items, sched)
    if '--check' not in sys.argv:
        for name, text in out.items():
            print(f'===== {name}\n{text}')
        print(json.dumps(ph, indent=1))
        return
    bad = 0
    for name, text in out.items():
        want = (D / 'as_run' / name).read_text().rstrip('\n').split('\n')
        got = text.rstrip('\n').split('\n')
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(want, got)) if a != b]
        if len(want) != len(got):
            diff.append((min(len(want), len(got)), f'{len(want)} lines', f'{len(got)} lines'))
        print(f'{name}: ' + ('all match' if not diff else f'{len(diff)} lines differ'))
        for i, a, b in diff[:5]:
            print(f'  line {i + 1}\n    as run : {a}\n    rebuilt: {b}')
        bad += bool(diff)
    want = json.loads((D / 'posthoc.json').read_text())
    if json.loads(json.dumps(ph)) == want:
        print('posthoc.json: all match')
    else:
        bad += 1
        print('posthoc.json: differs')
        for k in want:
            if json.loads(json.dumps(ph.get(k))) != want[k]:
                print(f'  {k}: recorded {want[k]} / recomputed {ph.get(k)}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
