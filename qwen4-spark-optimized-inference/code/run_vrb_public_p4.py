"""Send the 40 public VRB-100 problems to a server that is already running, the way Part 4's runs did, and score them.

  python3 code/run_vrb_public_p4.py --url http://127.0.0.1:8000 --model qwen4-35b-a3b --out results/new
  python3 code/run_vrb_public_p4.py --url ... --model ... --ids VRB-P013,VRB-P009 --out results/try

Works with any OpenAI-compatible server of Qwen4-35B-A3B; REPRODUCE.md starts the six setups of Part 4. Written for this repository. Our runs used
optimized_inference/p3/run_p4.py on all 100 problems; the requests here come from the same client code (optimized_inference/p2/client4.py):
- one problem at a time, in our order (the private ids left out); VRB's system prompt and the problem, nothing else;
- temperature 1.0, top_p 0.95, top_k 20, reasoning_effort xhigh; seed per problem seed_for(id, run), run 1 = our first run;
- max_tokens = 262,144 minus the prompt, so thinking is limited only by the window; a server that sends nothing for 30 minutes counts as failed.
Prints and writes (<out>/requests.jsonl with the full replies, predictions.jsonl, summary.json): correct answers, replies that filled the window, tokens per second from the first
to the last token (all tokens / all seconds), minutes per correct answer, and our own results on the same problems.
Replies are sampled, and these engines do not repeat a text exactly even with the same seed: expect a score a few problems away from ours. Expect hours for all 40.
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE / 'optimized_inference/p2'))
import client4  # noqa: E402  (as run; imports Part 3's code/lib and Part 1's harness)
import servers  # noqa: E402  (as run: sampling, window)
sys.path.insert(0, str(REPO / 'qwen4-spark-fp8-engines/code/e3_quality'))
import score_vrb  # noqa: E402
TASKS = REPO / 'qwen4-spark-fp8-engines/tasks/vrb100_public'
ORDER_SEED = 7919


def rows():
    system = (TASKS / 'system_prompt.txt').read_text()
    by = {q['id']: q for q in map(json.loads, (TASKS / 'questions.jsonl').read_text().splitlines())}
    # our order is a shuffle of all 100 ids; a shuffle depends only on the length of the list, so the ids are enough
    ids = list(by) + [f'VRB-D{i:03d}' for i in range(1, 21)] + [f'VRB-H{i:03d}' for i in range(1, 41)]
    random.Random(ORDER_SEED).shuffle(ids)
    return [{'id': i, 'category': by[i]['category'], 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': by[i]['prompt']}]} for i in ids if i in by]


def ours(ids):
    out = {}
    for r in csv.DictReader(open(HERE.parent / 'data/items.csv')):
        if r['final'] == '1' and r['id'] in ids and r['run'] != 'a3':
            o = out.setdefault(r['run'], [0, 0, 0.0])
            o[0] += r['status'] == 'correct'
            o[1] += int(r['completion_tokens']) - 1
            o[2] += float(r['t_last']) - float(r['t_first'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True, help='http://host:port, without /v1')
    ap.add_argument('--model', required=True, help='the name GET /v1/models shows')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', help='comma-separated subset of the public ids (our order is kept)')
    ap.add_argument('--run', type=int, default=1, help='which seeds: 1 = our first run (default), 2 = our second run of the newest setup')
    a = ap.parse_args()
    R = rows()
    if a.ids:
        want = set(a.ids.split(','))
        if want - {r['id'] for r in R}:
            raise SystemExit(f'not public VRB ids: {sorted(want - {r["id"] for r in R})}')
        R = [r for r in R if r['id'] in want]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    counts = json.loads((HERE / 'optimized_inference/p2/prompt_counts.json').read_text())
    servers.use_container_urls()
    cfg = {**servers.server_cfg('b1'), 'name': out.name, 'model': a.model, 'url': a.url.rstrip('/')}     # 'b1': usage once at the end, which every engine supports
    blk = client4.P4Block(cfg, out, a.run, 'none', 7 * 24 * 3600, max_short=32768)
    blk.stall_s = 1800
    recs = []
    for r in R:
        rec = blk.one(r, 'vrb', servers.WINDOW - counts[r['id']], nonce=None)
        if rec['error'] or not isinstance(rec['completion_tokens'], int):
            raise SystemExit(f'{r["id"]}: {rec["error"] or "the server reported no token count"}')
        recs.append(rec)
    preds = [{'id': r['id'], 'response': r['answer'] or '', 'latency_seconds': r['t_end'], 'completion_tokens': r['completion_tokens']} for r in recs]
    (out / 'predictions.jsonl').write_text(''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in preds))
    st = {x['id']: x['status'] for x in score_vrb.score(preds)}
    ok = sum(st[r['id']] == 'correct' for r in recs)
    gen = sum(r['t_last'] - r['t_first'] for r in recs)
    s = {'problems': len(recs), 'correct': ok, 'filled_window': sum(r['finish'] == 'length' for r in recs), 'output_tokens': sum(r['completion_tokens'] for r in recs),
         'tokens_per_second': round(sum(r['completion_tokens'] - 1 for r in recs) / gen, 1), 'minutes': round(sum(r['t_end'] for r in recs) / 60, 1),
         'minutes_per_correct': round(sum(r['t_end'] for r in recs) / 60 / ok, 2) if ok else None, 'status': {r['id']: st[r['id']] for r in recs}}
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != 'status'}))
    print('our runs on the same problems (correct, tokens per second): ' + ', '.join(f'{k} {v[0]}/{len(recs)} {v[1] / v[2]:.0f}' for k, v in ours({r['id'] for r in recs}).items()))


if __name__ == '__main__':
    main()
