"""Summaries for P1-E2 (see PLAN.md). Prints Markdown.

  python3 analyze_e2.py e2a <E2a results dir>
  python3 analyze_e2.py e2b <E2b results dir>

Generation speed of a request = (completion_tokens - 1) / (t_last - t_first) (harness/stream.py).
Main ranking (E2b, PLAN.md): per S1 prompt the median over the 3 passes, engine score = geometric mean over the 30
prompts; pairwise speed ratio = geometric mean of per-prompt ratios, 95% interval from 10,000 paired bootstrap
resamples of prompts (seed 2026; harness/analyze.py ratio_ci). "A faster than B": point >= 1.05 and lower bound > 1.00.
Acceptance per section from /metrics snapshots: vLLM 1 + accepted / drafts; SGLang generated tokens / verify calls.
"""
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'harness'))
from analyze import gmean, ratio_ci  # noqa: E402

CATS = ['code', 'math', 'writing', 'chinese', 'tool']


def jsonl(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def fmt(x, nd=1):
    return '-' if x is None else f'{x:,.{nd}f}'


def read_metrics(p):
    if not p.exists() or p.read_text().startswith('unavailable'):
        return None
    vals = defaultdict(float)
    for line in p.read_text().splitlines():
        if line.startswith('#'):
            continue
        m = re.match(r'([a-zA-Z_:]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$', line)
        if m:
            vals[m.group(1)] += float(m.group(3))
    return vals


def acceptance(d):
    """{section: tokens per verify step} from consecutive metrics snapshots."""
    snaps = sorted(Path(d).glob('metrics_*.txt'), key=lambda p: int(p.name.split('_')[1]))
    out, prev = {}, None
    for p in snaps:
        cur = read_metrics(p)
        sec = p.stem.split('_', 2)[2]
        if prev is not None and cur is not None:
            dv = {k: cur.get(k, 0) - prev.get(k, 0) for k in cur}
            drafts = dv.get('vllm:spec_decode_num_drafts_total')
            calls = dv.get('sglang:spec_verify_calls_total')
            if drafts:
                out[sec] = 1 + dv.get('vllm:spec_decode_num_accepted_tokens_total', 0) / drafts
            elif calls:
                out[sec] = dv.get('sglang:generation_tokens_total', 0) / calls
        prev = cur if cur is not None else prev
    return out


def display_states(d):
    p = Path(d) / 'monitor.csv'
    if not p.exists():
        return []
    return sorted({(m['monitors'], m['dpms']) for m in csv.DictReader(open(p)) if m['kind'] == 'display'})


# --- E2a -----------------------------------------------------------------------------------------------------------

def cmd_e2a(root):
    root = Path(root)
    for eng in ('vllm', 'sglang'):
        p = root / eng / 'selection.json'
        if not p.exists():
            print(f'## {eng}: no selection.json\n')
            continue
        sel = json.loads(p.read_text())
        rows = sel['step1'] + ([sel['step2']] if sel.get('step2') else [])
        print(f'## E2a {eng}\n')
        print('| setting | started | startup s | MemAvailable after load GiB | tune checks | tune gen tok/s (geomean) | '
              'tokens per verify step (tune) | cap hits | prefill 32K tok/s (median of 3) | not eligible because |')
        print('|---|---|---|---|---|---|---|---|---|---|')
        for r in rows:
            acc = acceptance(root / eng / r['config']).get('tune')
            chk = f'{r["checks"][0]}/{r["checks"][1]}' if r.get('checks') else '-'
            print(f'| {r["config"]} | {r["started"]} | {fmt(r["startup_s"])} | {fmt(r["mem_after_load_gib"])} | {chk} | '
                  f'{fmt(r["score"])} | {fmt(acc, 2)} | {r.get("cap_hits", "-")} | {fmt(r["prefill_median"], 0)} | '
                  f'{"; ".join(r.get("not_eligible") or []) or "-"} |')
        print(f'\n- step 1 pick: {sel.get("step1_pick")} (within 2% of the best: {sel.get("step1_tied")})')
        print(f'- final: **{sel.get("final")}**' + (f'; stopped: {sel["stopped"]}' if sel.get('stopped') else ''))
        disp = sorted({s for r in rows for s in display_states(root / eng / r['config'])})
        print(f'- display states seen (monitors, DPMS): {disp}\n')


# --- E2b -----------------------------------------------------------------------------------------------------------

def blocks(root):
    run = json.loads((Path(root) / 'e2b_run.json').read_text())
    out = []
    for b in run['blocks']:
        d = Path(root) / b['dir']
        info = json.loads((d / 'block.json').read_text()) if (d / 'block.json').exists() else {}
        out.append({**b, 'path': d, 'info': info, 'rows': jsonl(d / 'requests.jsonl'), 'acc': acceptance(d)})
    return run, out


def per_prompt(rows):
    by = defaultdict(list)
    for r in rows:
        if r['gen_tok_s']:
            by[r['id']].append(r['gen_tok_s'])
    return {k: statistics.median(v) for k, v in by.items()}


def cmd_e2b(root):
    run, bl = blocks(root)
    names = {'V': 'vLLM', 'S': 'SGLang', 'R': 'reference (TF 0.6.0 + Qwen3.8-27B NVFP4 + DFlash2)'}
    print(f'## E2b\n\n- picks: {run["picks"]}; stopped: {run.get("stopped")}\n')
    s1 = {k: [r for b in bl if b['engine'] == k for r in b['rows'] if r['section'] == 'S1'] for k in 'VSR'}
    pp = {k: per_prompt(v) for k, v in s1.items() if v}
    print('### Main ranking (S1, single stream)\n')
    print('| engine | config | prompts | S1 requests | gen tok/s (geomean of per-prompt medians) |')
    print('|---|---|---|---|---|')
    for k in pp:
        print(f'| {names[k]} | {run["picks"][k]} | {len(pp[k])} | {len(s1[k])} | {fmt(gmean(pp[k].values()), 2)} |')
    print('\n| comparison | ratio (geomean) | 95% interval | prompts | rule: faster? |\n|---|---|---|---|---|')
    verdict = {}
    for a, b in (('V', 'S'), ('S', 'V'), ('V', 'R'), ('S', 'R')):
        if a in pp and b in pp:
            pt, lo, hi, n = ratio_ci(pp[a], pp[b])
            fast = pt >= 1.05 and lo > 1.00
            verdict[(a, b)] = fast
            tag = '' if 'R' not in (a, b) else ' (report only)'
            print(f'| {names[a]} / {names[b]} | {pt:.3f} | {lo:.3f}-{hi:.3f} | {n} | {"yes" if fast else "no"}{tag} |')
    if 'V' in pp and 'S' in pp:
        first = 'V' if verdict[('V', 'S')] else 'S' if verdict[('S', 'V')] else None
        print(f'\n- result by the locked rule: {names[first] + " is first" if first else "tie (neither is faster by the rule)"}\n')

    print('### S1 by category (geomean of per-prompt medians, tok/s)\n')
    print('| engine | ' + ' | '.join(CATS) + ' |\n|---|' + '---|' * len(CATS))
    cat_of = {r['id']: r['category'] for v in s1.values() for r in v}
    for k in pp:
        print(f'| {names[k]} | ' + ' | '.join(fmt(gmean([v for i, v in pp[k].items() if cat_of[i] == c])) for c in CATS) + ' |')

    print('\n### Blocks\n')
    print('| block | started | startup s | MemAvailable after load GiB | errors | S1 gen tok/s | S1 tokens/J | '
          'S1 output tokens | tokens per verify step (S1) | cap hits (S1/S3/S4) | checks | minutes | display |')
    print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    for b in bl:
        info, rows = b['info'], b['rows']
        sub = [r for r in rows if r['section'] == 'S1']
        e = [r['energy_j'] for r in sub if r['energy_j']]
        toks = sum(r['completion_tokens'] or 0 for r in sub)
        caps = '/'.join(str(sum(r['finish'] == 'length' for r in rows if r['section'].startswith(s))) for s in ('S1', 'S3', 'S4'))
        chk = ', '.join(f'{s} {v[0]}/{v[1]}' for s, v in (info.get('checks') or {}).items())
        mins = (info.get('end_wall', 0) - info.get('start_wall', 0)) / 60 if info else None
        print(f'| {b["dir"]} | {b["started"]} | {fmt((info.get("server") or {}).get("startup_s"))} | '
              f'{fmt(info.get("mem_after_load_gib"))} | {info.get("n_request_errors")} | '
              f'{fmt(gmean([r["gen_tok_s"] for r in sub]))} | {fmt(toks / sum(e) if e and len(e) == len(sub) else None, 2)} | '
              f'{toks:,} | {fmt(b["acc"].get("S1"), 2)} | {caps} | {chk} | {fmt(mins, 0)} | {display_states(b["path"])} |')

    print('\n### S3 long context (all passes)\n')
    print('| engine | length | requests | prefill tok/s (median) | TTFT s (median) | gen tok/s (geomean) | cap hits |')
    print('|---|---|---|---|---|---|---|')
    for k in 'VSR':
        rows = [r for b in bl if b['engine'] == k for r in b['rows'] if r['section'] == 'S3']
        for n in ('8k', '32k', '128k'):
            sub = [r for r in rows if r['id'].endswith('-' + n)]
            if not sub:
                continue
            pf = [r['prefill_tok_s'] for r in sub if r['prefill_tok_s']]
            tf = [r['t_first'] for r in sub if r['t_first'] is not None]
            print(f'| {names[k]} | {n} | {len(sub)} | {fmt(statistics.median(pf) if pf else None, 0)} | '
                  f'{fmt(statistics.median(tf) if tf else None, 2)} | {fmt(gmean([r["gen_tok_s"] for r in sub]))} | '
                  f'{sum(r["finish"] == "length" for r in sub)} |')

    print('\n### S4 concurrency (pass 1, closed: each prompt once, until the last one ends)\n')
    print('| engine | clients | requests | output tokens | makespan s | total tok/s | per-stream gen tok/s (geomean) | tokens/J |')
    print('|---|---|---|---|---|---|---|---|')
    for b in bl:
        for x in (b['info'].get('section_info', {}).get('S4', {}) or {}).get('runs', []):
            c = x['concurrency']
            sub = [r for r in b['rows'] if r['section'] == f'S4c{c}']
            toks = sum(r['completion_tokens'] or 0 for r in sub)
            print(f'| {names[b["engine"]]} ({b["config"]}) | {c} | {len(sub)} | {toks:,} | {fmt(x["makespan_s"])} | '
                  f'{fmt(toks / x["makespan_s"] if x["makespan_s"] else None)} | {fmt(gmean([r["gen_tok_s"] for r in sub]))} | '
                  f'{fmt(toks / x["energy_j"] if x.get("energy_j") else None, 2)} |')


if __name__ == '__main__':
    {'e2a': cmd_e2a, 'e2b': cmd_e2b}[sys.argv[1]](sys.argv[2])
