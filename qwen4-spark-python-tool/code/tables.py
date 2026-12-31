"""Rebuild Part 5's as-run summaries and the README's numbers from the published data, and compare them with what the analysis code wrote during the study.

Uses this folder's data/, and the folders of Parts 3 and 4 next to it (their data, Part 4's code/tables.py). It rebuilds the run folders the analysis code reads, runs the same code on them
(speed_research/, as run) and compares the output line by line: the locked rules, every interval (same seeds), every reported table. No GPU, no task files, no replies needed.

  python3 code/tables.py            print the rebuilt summaries
  python3 code/tables.py --check    compare with data/as_run/ and data/readme_numbers.json; exit 1 on any difference
"""
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
D, REPO = HERE.parent / 'data', HERE.parent.parent
P4, P3 = REPO / 'qwen4-spark-optimized-inference', REPO / 'qwen4-spark-official-baseline'
sys.dont_write_bytecode = True
RUNS = {'b2opt': 'tools100/results', 'new': 'tools_setups/results/new', 'official': 'tools_setups/results/fp8'}


def build(tmp):
    """The run folders: Part 4's from its data (with its own script), Part 3's Qwen4 run, and the runs with the tool."""
    sp = importlib.util.spec_from_file_location('part4_tables', P4 / 'code/tables.py')
    t4 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(t4)
    t4.build(tmp)
    S = tmp / 'speed_research'
    S.mkdir()
    (tmp / 'b2_new').rename(S / 'b2_new')
    q4 = tmp / 'spark_baseline/private/run3_q4'
    q4.mkdir(parents=True)
    (tmp / 'a3').rename(q4 / 'q4')
    rows = [r for r in csv.DictReader(open(P3 / 'data/items.csv')) if r['run'] == 'q4']
    assert len(rows) == 100
    (q4 / 'q4/block/requests.jsonl').write_text(''.join(json.dumps({'section': 'vrb', 'id': r['id'], 'error': None if r['error'] in ('', '0') else r['error'], 'finish': r['finish'], 'completion_tokens': int(r['completion_tokens']), 't_end': float(r['t_end']),
                                                                    't_first': float(r['t_first']), 't_last': float(r['t_end'])}) + '\n' for r in rows))       # 22 requests at once: its times are not used
    os.symlink(P4 / 'code/b2_opt/vrb100/analyze.py', tmp / 'b2_opt/vrb100/analyze.py')         # its step-time fit
    (tmp / 'stub').mkdir()
    (tmp / 'stub/loopdetect.py').write_text('LoopDetector = None\n')        # Part 1's analysis imports the Qwen3.8 series' loop detector; it is not used here
    for f in (HERE / 'speed_research').rglob('*.py'):
        out = S / f.relative_to(HERE / 'speed_research')
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, out)
    shutil.copy(HERE / 'extra_numbers.py', S / 'tools_setups/extra_numbers.py')
    shutil.copy(D / 'arxivmath.csv', S / 'tools_setups/arxivmath.csv')
    shutil.copytree(D / 'tool_runs/pilot', S / 'pipeline_2026-12-27/results/tools_vrb40')
    lines = defaultdict(list)
    for x in csv.DictReader(open(D / 'server_lines.csv')):
        lines[(x['run'], x['segment'], x['log'])].append(x)
    for run, folder in RUNS.items():
        shutil.copytree(D / 'tool_runs' / run, S / folder)
        for (r, seg, log), v in lines.items():
            if r == run:
                (S / folder / seg).mkdir(exist_ok=True)
                (S / folder / seg / log).write_text(''.join(f'{x["utc"]} INFO SpecDecoding metrics: Mean acceptance length: {x["mean_acceptance_length"]}, Accepted: {x["accepted"]} tokens, Drafted: {x["drafted"]} tokens\n' for x in v))
    return S


def rebuild():
    with tempfile.TemporaryDirectory(prefix='part5_') as t:
        tmp = Path(t).resolve()
        S = build(tmp)

        def run(folder, *a, stops=False):
            r = subprocess.run([sys.executable, '-B', *a], cwd=S / folder, env={**os.environ, 'STUDY_ROOT': str(tmp), 'PYTHONPATH': str(tmp / 'stub')}, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if r.returncode and not stops:
                raise SystemExit(f'{a[0]}: {r.stderr[-1500:]}')
            return r.stdout
        return {'pilot.txt': run('pipeline_2026-12-27', 'analyze_tools.py', stops=True).split('--- what the scripts used')[0],       # its last lines read the dialogs, which are not published
                'b2opt_with_the_tool.txt': run('tools100', 'analyze.py'), 'power_b2opt.txt': run('tools100', 'power.py'),
                'official_and_new_with_the_tool.txt': run('tools_setups', 'analyze_setups.py'), 'power_official_and_new.txt': run('tools_setups', 'power.py'),
                'where_the_gain_of_new_comes_from.txt': run('tools_setups', 'check_speed.py'), 'readme_numbers.json': run('tools_setups', 'extra_numbers.py')}


def main():
    out = rebuild()
    if '--check' not in sys.argv:
        for name, text in out.items():
            print(f'===== {name}\n{text}')
        return
    bad = 0
    for name, text in out.items():
        want, got = ((D / name if (D / name).exists() else D / 'as_run' / name).read_text().rstrip('\n').split('\n'), text.rstrip('\n').split('\n'))
        diff = [(i, a, b) for i, (a, b) in enumerate(zip(want, got)) if a != b] + ([(-1, f'{len(want)} lines', f'{len(got)} lines')] if len(want) != len(got) else [])
        print(f'{name}: ' + ('all match' if not diff else f'{len(diff)} of {len(want)} lines differ'))
        for i, a, b in diff[:6]:
            print(f'  line {i + 1}\n    as run : {a}\n    rebuilt: {b}')
        bad += bool(diff)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
