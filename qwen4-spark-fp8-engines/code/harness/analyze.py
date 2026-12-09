"""Grade and summarize blocks written by run_block.py.

  python3 analyze.py grade <block_dir>...                 writes <block_dir>/graded.jsonl (code runs in the sandbox)
  python3 analyze.py summary <block_dir>... [--compare A B] writes nothing, prints a Markdown summary

Generation speed per section = geometric mean over requests of (completion_tokens - 1) / (t_last - t_first);
with several repeats of the same prompt, the median per prompt first.
S4 window runs (S4w2, S4w4): tokens in the window = usage of the requests that ended inside it + the tokenizer
recount (recount.jsonl, same line order as requests.jsonl) of the text received from the requests cut at the deadline;
without a recount file the cut part is estimated from characters (tokens per character of the run's completed
requests) and marked as an estimate. Throughput = tokens in the window / window length. Cut requests are not graded. Paired comparisons: ratio of geometric means,
95% interval from 10,000 bootstrap resamples of prompts (seed 2026).
"""
import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def rows_of(d):
    return [json.loads(l) for l in open(Path(d) / 'requests.jsonl')]


def graded_of(d):
    p = Path(d) / 'graded.jsonl'
    if not p.exists():
        return {}
    out = {}
    for l in open(p):
        g = json.loads(l)
        out[(g['section'], g['id'], g['n'])] = g
    return out


def gmean(xs):
    xs = [x for x in xs if x]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None


def per_prompt(rows):
    by = defaultdict(list)
    for r in rows:
        if r['gen_tok_s']:
            by[r['id']].append(r['gen_tok_s'])
    return {k: statistics.median(v) for k, v in by.items()}


def ratio_ci(a, b, n=10000, seed=2026):
    keys = sorted(set(a) & set(b))
    logs = [math.log(a[k] / b[k]) for k in keys]
    point = math.exp(sum(logs) / len(logs))
    rng = random.Random(seed)
    boots = sorted(math.exp(sum(rng.choice(logs) for _ in logs) / len(logs)) for _ in range(n))
    return point, boots[int(0.025 * n)], boots[int(0.975 * n) - 1], len(keys)


def cmd_grade(dirs):
    import checks
    import run_block
    short, longc = run_block.load_prompts()
    prompts = {**short, **longc}
    for d in dirs:
        out = []
        seen = defaultdict(int)
        for r in rows_of(d):
            k = (r['section'], r['id'])
            seen[k] += 1
            if r['section'].startswith('probe') or r.get('cut_at_deadline'):
                continue
            ok, detail = checks.check(prompts[r['id']], r)
            out.append({'section': r['section'], 'id': r['id'], 'n': seen[k], 'ok': ok, 'detail': detail,
                        'finish': r['finish']})
        with open(Path(d) / 'graded.jsonl', 'w') as f:
            for g in out:
                f.write(json.dumps(g) + '\n')
        print(d, 'graded', len(out), 'ok', sum(g['ok'] for g in out))


def fmt(x, nd=1):
    return '-' if x is None else f'{x:,.{nd}f}'


def recount_of(d, rows):
    p = Path(d) / 'recount.jsonl'
    if not p.exists():
        return None
    rc = [json.loads(l) for l in open(p)]
    if len(rc) != len(rows) or any(a['id'] != b['id'] or a['section'] != b['section'] for a, b in zip(rc, rows)):
        raise SystemExit(f'{p}: lines do not match requests.jsonl')
    return rc


def text_chars(r):
    return len(r.get('reasoning') or '') + len(r.get('answer') or '') + \
        sum(len(c.get('name', '')) + 1 + len(c.get('arguments', '')) for c in r.get('tool_calls') or [])


def window_stats(rows, rc, run):
    """rows: all requests of the block (with '_i' = line index); run: block.json S4 run in window mode."""
    c = run['concurrency']
    sub = [r for r in rows if r['section'] == f'S4w{c}']
    done = [r for r in sub if not r.get('cut_at_deadline') and r['completion_tokens']]
    cut = [r for r in sub if r.get('cut_at_deadline')]
    tok_done = sum(r['completion_tokens'] for r in done)
    if rc is not None:
        tok_cut, how = sum(rc[r['_i']]['recount'] for r in cut), 'recount'
    else:
        per_char = tok_done / max(1, sum(text_chars(r) for r in done))
        tok_cut, how = sum(text_chars(r) for r in cut) * per_char, 'estimate from characters'
    t0, t1 = run['t0_mono'], run['deadline_mono']
    ev = sorted([(max(t0, r['t0_mono']), 1) for r in sub] + [(min(t1, r['t0_mono'] + r['t_end']), -1) for r in sub])
    busy, n, last = 0.0, 0, t0
    for t, dlt in ev:
        if n >= c:
            busy += max(0.0, t - last)
        n += dlt
        last = t
    tot = tok_done + tok_cut
    return {'c': c, 'window_s': run['window_s'], 'started': len(sub), 'done': len(done), 'cut': len(cut),
            'tok_done': tok_done, 'tok_cut': tok_cut, 'how': how, 'tokens': tot, 'tok_s': tot / run['window_s'],
            'all_busy': busy / run['window_s'], 'gen': gmean([r['gen_tok_s'] for r in done]),
            'tpj': tot / run['energy_j'] if run.get('energy_j') else None, 'settle_s': run.get('settle_s'),
            'settled': run.get('settled'), 'late_s': run.get('clients_returned_after_deadline_s')}


def cmd_summary(dirs, compare):
    for d in dirs:
        info = json.load(open(Path(d) / 'block.json'))
        rows = rows_of(d)
        for i, r in enumerate(rows):
            r['_i'] = i
        rc_rows = recount_of(d, rows)
        graded = graded_of(d)
        seen = defaultdict(int)
        for r in rows:
            seen[(r['section'], r['id'])] += 1
            r['_grade'] = graded.get((r['section'], r['id'], seen[(r['section'], r['id'])]))
        cfg = info['config']
        print(f'## {cfg["name"]} (repeat {info["repeat"]})\n')
        srv = info.get('server', {})
        si = info.get('section_info', {})
        print(f'- engine: {cfg.get("engine")}; parallel {cfg.get("parallel")}; startup {srv.get("startup_s")} s; '
              f'MemAvailable before {info.get("mem_before_gib")} GiB, after load {info.get("mem_after_load_gib")} GiB')
        print(f'- request errors {info.get("n_request_errors")}; memory guard fired: {info.get("guard_fired")}; '
              f'container at end: {info.get("container_state_end")}; GPU free {info.get("stop", {}).get("gpu_free_after_s")} s after stop')
        if 'idle' in si:
            print(f'- idle power of the loaded server: {fmt(si["idle"]["mean_power_w"], 2)} W')
        mon = list(csv.DictReader(open(Path(d) / 'monitor.csv')))
        gpu = [m for m in mon if m['kind'] == 'gpu']
        disp = sorted({(m['monitors'], m['dpms']) for m in mon if m['kind'] == 'display'})
        span = (info['end_wall'] - info['start_wall'])
        temps = [float(m['temp_c']) for m in gpu if m['temp_c'] not in ('', '[N/A]')]
        print(f'- power samples {len(gpu)} over {span:.0f} s ({len(gpu) / span:.2f}/s); GPU temperature max '
              f'{max(temps) if temps else "-"} °C; display states (monitors, DPMS): {disp}\n')
        print('| section | requests | errors | cut at limit | checks ok | gen tok/s (geomean) | median TTFT s | '
              'output tokens | tokens/J | min MemAvailable GiB |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        wruns = {f'S4w{x["concurrency"]}': window_stats(rows, rc_rows, x)
                 for x in si.get('S4', {}).get('runs', []) if x.get('mode') == 'window'}
        for s in sorted({r['section'] for r in rows}, key=lambda x: ['warmup', 'tune', 'S1', 'S3', 'S4c2', 'S4c4', 'S4w2',
                                                                       'S4w4', 'probe-cache', 'probe-seed'].index(x)):
            sub = [r for r in rows if r['section'] == s]
            g = [r['_grade'] for r in sub if r['_grade']]
            e = [r['energy_j'] for r in sub if r['energy_j']]
            toks = sum(r['completion_tokens'] or 0 for r in sub)
            tpj = None
            if s in wruns:
                toks, tpj = round(wruns[s]['tokens']), wruns[s]['tpj']
            elif s.startswith('S4'):
                run = next((x for x in si.get('S4', {}).get('runs', []) if f'S4c{x["concurrency"]}' == s), None)
                tpj = toks / run['energy_j'] if run and run.get('energy_j') else None
            elif len(e) == len(sub):
                tpj = toks / sum(e)
            mm = [r['min_mem_gib'] for r in sub if r['min_mem_gib']]
            print(f'| {s} | {len(sub)} | {sum(bool(r["error"]) or r["cancelled"] for r in sub)} | '
                  f'{sum(r["finish"] == "length" for r in sub)} | '
                  f'{(str(sum(x["ok"] for x in g)) + "/" + str(len(g))) if g else "-"} | '
                  f'{fmt(gmean([r["gen_tok_s"] for r in sub]))} | '
                  f'{fmt(statistics.median([r["t_first"] for r in sub if r["t_first"] is not None]), 2) if sub else "-"} | '
                  f'{toks:,} | {fmt(tpj, 2)} | {fmt(min(mm) if mm else None, 1)} |')
        s1 = [r for r in rows if r['section'] == 'S1']
        if s1:
            print('\nS1 by category:\n\n| category | gen tok/s (geomean) | output tokens (median) | checks ok |\n|---|---|---|---|')
            for c in ('code', 'math', 'writing', 'chinese', 'tool'):
                sub = [r for r in s1 if r['category'] == c]
                g = [r['_grade'] for r in sub if r['_grade']]
                print(f'| {c} | {fmt(gmean([r["gen_tok_s"] for r in sub]))} | '
                      f'{statistics.median([r["completion_tokens"] or 0 for r in sub]):,.0f} | '
                      f'{(str(sum(x["ok"] for x in g)) + "/" + str(len(g))) if g else "-"} |')
        s3 = [r for r in rows if r['section'] == 'S3']
        if s3:
            print('\nS3 long context:\n\n| prompt | prompt tokens | TTFT s | prefill tok/s | gen tok/s | output tokens | check |'
                  '\n|---|---|---|---|---|---|---|')
            for r in s3:
                g = r['_grade']
                print(f'| {r["id"]} | {r["prompt_tokens"] or "-":,} | {fmt(r["t_first"], 2)} | {fmt(r["prefill_tok_s"], 0)} | '
                      f'{fmt(r["gen_tok_s"])} | {r["completion_tokens"]} | {g["detail"] if g else "-"} |')
        runs = [x for x in si.get('S4', {}).get('runs', []) if x.get('mode') != 'window']
        if wruns:
            print('\nS4 timed windows (clients kept busy; requests still running at the deadline are cut):\n\n'
                  '| clients | window s | requests started | ended inside | cut at deadline | tokens in window | tok/s in '
                  'window | share of window with all clients busy | per-request gen tok/s (ended inside, geomean) | '
                  'tokens/J | clients back after deadline s | GPU idle after s |\n|---|---|---|---|---|---|---|---|---|---|---|---|')
            for w in wruns.values():
                print(f'| {w["c"]} | {w["window_s"]:,.0f} | {w["started"]} | {w["done"]} | {w["cut"]} | '
                      f'{w["tokens"]:,.0f} ({w["tok_cut"]:,.0f} from cut requests, {w["how"]}) | {w["tok_s"]:,.1f} | '
                      f'{w["all_busy"]:.1%} | {fmt(w["gen"])} | {fmt(w["tpj"], 2)} | {fmt(w["late_s"], 2)} | '
                      f'{w["settle_s"]} ({"settled" if w["settled"] else "not settled" if w["settled"] is False else "-"}) |')
        if runs:
            print('\nS4 concurrency:\n\n| clients | makespan s | output tokens | total tok/s | per-request gen tok/s (geomean) | '
                  'tokens/J |\n|---|---|---|---|---|---|')
            for run in runs:
                sub = [r for r in rows if r['section'] == f'S4c{run["concurrency"]}']
                toks = sum(r['completion_tokens'] or 0 for r in sub)
                print(f'| {run["concurrency"]} | {run["makespan_s"]:,} | {toks:,} | {toks / run["makespan_s"]:,.1f} | '
                      f'{fmt(gmean([r["gen_tok_s"] for r in sub]))} | '
                      f'{fmt(toks / run["energy_j"] if run.get("energy_j") else None, 2)} |')
        rc_path = Path(d) / 'recount.jsonl'
        if rc_path.exists():
            rc = [json.loads(l) for l in open(rc_path)]
            big = [x for x in rc if x['ratio'] and x['recount'] >= 500]
            devs = sorted(abs(x['ratio'] - 1) for x in big)
            if devs:
                print(f'\nToken recount (requests with ≥ 500 recounted tokens: {len(big)}): usage / recount median '
                      f'{statistics.median(x["ratio"] for x in big):.4f}, median |ratio − 1| {statistics.median(devs):.2%}, '
                      f'max {devs[-1]:.2%}')
        pc = [r for r in rows if r['section'] == 'probe-cache']
        if pc:
            print('\nPrefix-cache probe (L-log-32k, 16 output tokens): TTFT with nonce A, A again, B = ' +
                  ', '.join(fmt(r['t_first'], 2) + ' s' for r in pc))
        ps = [r for r in rows if r['section'] == 'probe-seed']
        if ps:
            key = [(r['reasoning'], r['answer']) for r in ps]
            print(f'Sampling probe (T07, one nonce, seeds 1, 1, 2): seed 1 twice identical: {key[0] == key[1]}; '
                  f'seed 2 differs from seed 1: {key[2] != key[0]}')
        print()
    if compare:
        a, b = compare
        pa = per_prompt([r for r in rows_of(a) if r['section'] == 'S1'])
        pb = per_prompt([r for r in rows_of(b) if r['section'] == 'S1'])
        point, lo, hi, n = ratio_ci(pa, pb)
        na = json.load(open(Path(a) / 'block.json'))['config']['name']
        nb = json.load(open(Path(b) / 'block.json'))['config']['name']
        print(f'S1 speed ratio {na} / {nb}: {point:.3f} (95% bootstrap {lo:.3f}–{hi:.3f}), {n} prompts paired\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['grade', 'summary'])
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--compare', nargs=2)
    a = ap.parse_args()
    if a.cmd == 'grade':
        cmd_grade(a.dirs)
    else:
        cmd_summary(a.dirs, a.compare)


if __name__ == '__main__':
    main()
