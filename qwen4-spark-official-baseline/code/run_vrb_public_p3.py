"""Run the 40 public VRB-100 problems with one of Part 3's server configs, the way Part 3's VRB runs did, and score them.

  python3 code/run_vrb_public_p3.py --config code/configs/q4_fp8_nightly_l1.json --out results/q4
  python3 code/run_vrb_public_p3.py --config code/configs/inkling_vllm_l1.json --clients 8 --out results/inkling
  python3 code/run_vrb_public_p3.py --config code/configs/q27_bf16_vllm_l1.json --ids VRB-P013,VRB-P009 --out results/q27

Written for this repository (Part 3 ran code/vrb/run_vrb.py on all 100 problems). The block is run_vrb.block, unchanged:
start the server; Part 1's E3 warm-up (W01, T01; 8,192 tokens; not counted); the problems with N clients (each problem
once, the block ends when the last one ends); VRB's system prompt + the problem, no nonce; seed per problem
seed_for(id, 1); no max_tokens (the server allows the rest of the 262,144-token window); 7 days per problem; stop.
- Problems: the 40 public ones in Part 3's order (Part 1's E3 order over all 100 ids, the private ids left out), or --ids.
- Clients: --clients, default 4. Our runs used 32 (Inkling, the 27B) and 22 (Qwen4) on all 100 problems. The number of
  clients changes the time, not how the replies are generated.
- Writes <out>/block/ (requests.jsonl with the full replies, block.json, monitor.csv, server logs, Prometheus counters)
  and <out>/predictions.jsonl (VRB's format), and prints the score (Part 1's code/e3_quality/score_vrb.py).
Replies are sampled and not reproducible run to run: expect a score a few problems away from ours (data/items.csv,
rows with split = public). Expect hours: replies run to tens of thousands of tokens.
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'vrb'))
import run_vrb  # noqa: E402  (as run; imports Part 1's run_e3 and harness)
run_e3 = run_vrb.run_e3
sys.path.insert(0, str(HERE.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e3_quality'))
import score_vrb  # noqa: E402

TASKS = HERE.parent.parent / 'qwen4-spark-fp8-engines' / 'tasks' / 'vrb100_public'


def public_rows():
    system = (TASKS / 'system_prompt.txt').read_text()
    qs = [json.loads(line) for line in (TASKS / 'questions.jsonl').read_text().splitlines()]
    # run_e3.load_rows reads public, dev (D001-D020) and holdout (H001-H040) and shuffles the 100 rows with seed 7919.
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
    ap.add_argument('--clients', type=int, default=4)
    ap.add_argument('--ids', help='comma-separated subset of the public ids (the order is kept)')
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
    print(f'{len(rows)} problems on {cfg["name"]}; clients {a.clients}; no max_tokens', flush=True)
    started, info = run_vrb.block(cfg, out / 'block', rows, a.clients)
    if not started:
        raise SystemExit(f'server did not start: {info.get("start_error")}')
    recs = [r for r in map(json.loads, (out / 'block' / 'requests.jsonl').read_text().splitlines())
            if r['section'] == 'vrb']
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
    toks = sum(r['completion_tokens'] or 0 for r in recs)
    print(f'correct {ok}/{len(done)}; window hits {caps}; output tokens {toks:,}; set time '
          f'{info["run"]["makespan_s"] / 60:.1f} min', flush=True)
    for i in done:
        print(f'{i} {st[i]}')


if __name__ == '__main__':
    main()
