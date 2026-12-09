"""Run the 40 public VRB-100 items on one server, the way E3 ran each of its blocks, then score the replies.

  python3 run_vrb_public.py --config configs/e2_sglang_dflash2.json --out ../../results/vrb_S [--ids VRB-P016,VRB-P032]

Written for this repository (E3 itself ran run_e3.py on all 100 items); the block is run_e3.block, unchanged:
start the server, warm up (W01, T01; 8,192 tokens; not counted), send the items with 4 clients (each item once,
the block ends when the last one ends), cap 65,536 tokens, 5,400 s per item, /metrics before and after, stop.
- Items: the public 40 in E3's order (VRB's order seed 7919 over all 100 ids, private ids kept out), or --ids.
- Messages: tasks/vrb100_public/system_prompt.txt + the item prompt, no nonce. Seed per item: seed_for(id, 1),
  the seed E3 used. Sampling and reasoning effort come from the config.
- Writes <out>/requests.jsonl (with the full replies), block.json, monitor.csv, metrics_*.txt, server logs,
  predictions.jsonl (VRB format), and prints the score (code/e3_quality/score_vrb.py).
Sampling is random and the engines' outputs are not reproducible run to run (see the README), so expect different
replies and a different score from ours; data/e3_items.csv has our per-item results.
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_e3  # noqa: E402  (as run; imports the harness and e2_block)
import score_vrb  # noqa: E402

TASKS = HERE.parent.parent / 'tasks' / 'vrb100_public'


def public_rows():
    system = (TASKS / 'system_prompt.txt').read_text()
    qs = [json.loads(l) for l in (TASKS / 'questions.jsonl').read_text().splitlines()]
    # E3's order: run_e3.load_rows read public, dev (D001-D020), holdout (H001-H040) and shuffled with seed 7919.
    # A shuffle depends only on the list's length, so the same order follows from the ids alone.
    ids = [q['id'] for q in qs] + [f'VRB-D{i:03d}' for i in range(1, 21)] + [f'VRB-H{i:03d}' for i in range(1, 41)]
    random.Random(run_e3.ORDER_SEED).shuffle(ids)
    by = {q['id']: q for q in qs}
    return [{'id': i, 'category': by[i]['category'], 'difficulty': by[i]['difficulty'], 'split': 'public',
             'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': by[i]['prompt']}]}
            for i in ids if i in by]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', help='comma-separated subset of the public ids (E3 order is kept)')
    ap.add_argument('--max-tokens', type=int, default=run_e3.MAX_TOKENS)
    ap.add_argument('--limit-s', type=int, default=run_e3.LIMIT_S)
    a = ap.parse_args()
    rows = public_rows()
    if a.ids:
        want = set(a.ids.split(','))
        unknown = want - {r['id'] for r in rows}
        if unknown:
            raise SystemExit(f'not public VRB ids: {sorted(unknown)}')
        rows = [r for r in rows if r['id'] in want]
    out = Path(a.out)
    cfg = run_e3.engines.load(a.config)
    print(f'{len(rows)} items on {cfg["name"]}; cap {a.max_tokens}; limit {a.limit_s} s; clients {run_e3.CLIENTS}',
          flush=True)
    started, info = run_e3.block(cfg, out, rows, a.max_tokens, a.limit_s)
    if not started:
        raise SystemExit(f'server did not start: {info.get("start_error")}')
    recs = [r for r in map(json.loads, (out / 'requests.jsonl').read_text().splitlines()) if r['section'] == 'vrb']
    preds = []
    for r in recs:
        p = {'id': r['id'], 'response': r['answer'] or ''}
        if r.get('t_end') is not None:
            p['latency_seconds'] = r['t_end']
        if isinstance(r.get('completion_tokens'), int):
            p['completion_tokens'] = r['completion_tokens']
        preds.append(p)
    with open(out / 'predictions.jsonl', 'w') as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False) + '\n')
    st = {r['id']: r['status'] for r in score_vrb.score(preds)}
    done = [r['id'] for r in recs]
    ok = sum(st[i] == 'correct' for i in done)
    caps = sum(r['finish'] == 'length' for r in recs)
    secs = sum(r['t_end'] or 0 for r in recs)
    print(f'correct {ok}/{len(done)}; cap hits {caps}; sum of item times {secs / 60:.1f} min'
          + (f'; {secs / 60 / ok:.2f} min per correct answer' if ok else ''), flush=True)
    for i in done:
        print(f'{i} {st[i]}')


if __name__ == '__main__':
    main()
