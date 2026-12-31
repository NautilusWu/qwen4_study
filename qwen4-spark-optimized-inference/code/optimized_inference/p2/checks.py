"""Phase 2 checks (PLAN.md, "第二阶段") for one Part 4 config. Public prompts only; prints ids, counts and times.

  python3 -u checks.py --bx b0     (b0 first: it also writes the official prompt counts and the long probe rows)
  python3 -u checks.py --bx b1 | b2 | b3

a  start; MemAvailable after load (the 12 GiB Monitor guard runs throughout)
k  loaded configuration: server log kept (startup and after the checks) for reading
t  template: prompt tokens the engine reports for a public VRB item == the official count; vLLM engines also render
   the prompt (/tokenize + /detokenize) and must contain "Reasoning effort is set to xhigh"
n  network isolation inside the server container (DNS and HTTPS must fail; the host reaches the server)
p  parsing on the 4 shortest public VRB items (VRB-P013, P009, P012, P010) under the unified conditions
f  four public 128K documents, one at a time, cap 8,192
c  output caps: two public VRB items that ran past 49K tokens in Part 3 (VRB-P032, VRB-P025), cap = window - prompt
   (a reply past 32,768 tokens must not stop with finish=length below the window); and Part 3's ~254K prompt (w)
   with cap = window - prompt (no error, prompt >= 250,000; if cut, then at the window end)
v  speed by position (record only): public documents cut to 4K/16K/64K/128K/200K tokens + M03, 2,048 tokens, 3 runs
g  stability: server alive, guard not fired
"""
import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/s0'))
import s0  # noqa: E402  (Part 3, locked: load_prompts, sb, Monitor, mem_avail_gib)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import client4  # noqa: E402
import servers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality'))
import run_e3  # noqa: E402  (Part 1, locked: load_rows = the 100 VRB items in E3's order)
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'qwen4-spark-fp8-engines/code/e3_quality'))
import score_vrb  # noqa: E402  (Part 1 public scorer, VRB's strict rule)

COUNTS = HERE / 'prompt_counts.json'      # id -> official prompt tokens (B0's /tokenize, xhigh template)
PROBES = HERE / 'probe_rows.json'         # public long rows: w-254k and v-4k..v-200k (built on B0)
SHORT4 = ['VRB-P013', 'VRB-P009', 'VRB-P012', 'VRB-P010']
LONG2 = ['VRB-P032', 'VRB-P025']
V_TARGETS = {'v-4k': 4096, 'v-16k': 16384, 'v-64k': 65536, 'v-128k': 131072, 'v-200k': 204800}
LIMIT_S = 7200
KW = {'reasoning_effort': 'xhigh'}


def post(cfg, path, body):
    req = urllib.request.Request(cfg['url'] + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(req, timeout=600).read())


def tok_count(cfg, messages):
    return post(cfg, '/tokenize', {'model': cfg['model'], 'messages': messages, 'add_generation_prompt': True,
                                   'chat_template_kwargs': KW})['count']


def build_probe_rows(cfg, short, longc):
    """On B0 (official tokenizer): w = Part 3's ~254K prompt; v-N = documents cut to N tokens + the same tail."""
    w, build = s0.build_w(cfg, KW, short, longc)
    kinds = ['log', 'code', 'table', 'notes']
    docs = '\n\n'.join(longc[f'L-{k}-128k']['messages'][-1]['content'] for k in kinds)
    tail = '\n\nIgnore the documents above and answer the following.\n\n' + short['M03']['messages'][-1]['content']
    rows, log = {'w-254k': w}, {'w-254k': build}
    for vid, target in V_TARGETS.items():
        lo, hi = 0, len(docs)
        for _ in range(24):  # binary search on characters for the chat prompt length
            mid = (lo + hi) // 2
            n = tok_count(cfg, [{'role': 'user', 'content': docs[:mid] + tail}])
            if n < target:
                lo = mid
            else:
                hi = mid
            if abs(n - target) <= 64:
                break
        rows[vid] = {'id': vid, 'category': 'probe', 'messages': [{'role': 'user', 'content': docs[:mid] + tail}]}
        log[vid] = {'chars': mid, 'prompt_tokens': n}
    PROBES.write_text(json.dumps(rows))
    return log


def write_counts(cfg, rows, extra):
    counts = {r['id']: tok_count(cfg, r['messages']) for r in rows}
    counts.update({r['id']: tok_count(cfg, r['messages']) for r in extra})
    COUNTS.write_text(json.dumps(counts, indent=0, sort_keys=True))
    return len(counts)


def cap_for(counts, row):
    return servers.WINDOW - counts[row['id']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bx', required=True, choices=['b0', 'b1', 'b2', 'b3'])
    a = ap.parse_args()
    out = HERE / 'results' / a.bx
    out.mkdir(parents=True, exist_ok=False)
    servers.use_container_urls()
    cfg = servers.server_cfg(a.bx)
    short, longc = s0.load_prompts()
    vrb = {r['id']: r for r in run_e3.load_rows()}
    res = {'bx': a.bx, 'start_wall': time.time(), 'mem_before_gib': round(s0.mem_avail_gib(), 2)}
    blk = None
    mon = s0.Monitor(out / 'monitor.csv', on_low_memory=lambda: servers.sh(['docker', 'kill', cfg['container']]))
    try:
        res['a'] = servers.start(cfg, out / 'server_start.json')
        res['a']['mem_after_load_gib'] = round(s0.mem_avail_gib(), 2)
        print(f'P2 {a.bx} a: ready in {res["a"]["startup_s"]} s, MemAvailable {res["a"]["mem_after_load_gib"]} GiB',
              flush=True)
        blk = client4.P4Block(cfg, out, 1, 'none', LIMIT_S, max_short=32768)
        blk.mon = mon
        blk.one(short['W01'], 'warmup', 8192, nonce=None)
        if a.bx == 'b0':
            res['probe_build'] = build_probe_rows(cfg, short, longc)
            probes = json.loads(PROBES.read_text())
            res['counts_written'] = write_counts(cfg, list(vrb.values()), list(probes.values()) + [
                longc[f'L-{k}-128k'] for k in ('log', 'code', 'table', 'notes')])
        counts = json.loads(COUNTS.read_text())
        probes = json.loads(PROBES.read_text())
        # t: template
        t = {}
        r1 = blk.one(vrb['VRB-P013'], 't', 1, nonce=None)
        t['engine_prompt_tokens'], t['official_prompt_tokens'] = r1['prompt_tokens'], counts['VRB-P013']
        if a.bx in client4.VLLM:
            msgs = vrb['VRB-P013']['messages']
            tk = post(cfg, '/tokenize', {'model': cfg['model'], 'messages': msgs, 'add_generation_prompt': True,
                                         'chat_template_kwargs': KW})
            text = post(cfg, '/detokenize', {'model': cfg['model'], 'tokens': tk['tokens']})['prompt']
            t['marker_found'] = cfg['template_marker'] in text
        t['ok'] = t['engine_prompt_tokens'] == t['official_prompt_tokens'] and t.get('marker_found', True)
        res['t'] = t
        print(f'P2 {a.bx} t: {t}', flush=True)
        # n: network isolation
        res['n'] = servers.egress_check(cfg)
        print(f'P2 {a.bx} n: {res["n"]}', flush=True)
        # p: parsing on the 4 shortest public items
        recs = [blk.one(vrb[i], 'p', cap_for(counts, vrb[i]), nonce=None) for i in SHORT4]
        graded = {g['id']: g['status'] for g in score_vrb.score(
            [{'id': r['id'], 'response': r['answer']} for r in recs])}
        res['p'] = {'errors': sum(1 for r in recs if r['error']), 'status': {i: graded[i] for i in SHORT4},
                    'reasoning_separate': all(bool(r['reasoning']) for r in recs),
                    'usage_chunks': [r['usage_chunks'] for r in recs]}
        res['p']['ok'] = res['p']['errors'] == 0 and res['p']['reasoning_separate'] and all(
            graded[i] != 'invalid' or recs[k]['finish'] == 'length' for k, i in enumerate(SHORT4))
        print(f'P2 {a.bx} p: {res["p"]}', flush=True)
        # f: four public 128K inputs
        fr = [blk.one(longc[f'L-{k}-128k'], 'f', 8192, nonce=None) for k in ('log', 'code', 'table', 'notes')]
        res['f'] = {'errors': [r['error'] for r in fr], 'prompt_tokens': [r['prompt_tokens'] for r in fr],
                    'completion_tokens': [r['completion_tokens'] for r in fr]}
        res['f']['ok'] = not any(res['f']['errors']) and all(r['completion_tokens'] for r in fr)
        print(f'P2 {a.bx} f: {res["f"]}', flush=True)
        # c (w): ~254K prompt continued to the window end
        wr = blk.one(probes['w-254k'], 'c-w', cap_for(counts, probes['w-254k']), nonce=None)
        tot = (counts['w-254k'] or 0) + (wr['completion_tokens'] or 0)
        res['c_w'] = {'error': wr['error'], 'official_prompt_tokens': counts['w-254k'],
                      'engine_prompt_tokens': wr['prompt_tokens'], 'completion_tokens': wr['completion_tokens'],
                      'finish': wr['finish'], 'total_official': tot}
        res['c_w']['ok'] = (not wr['error'] and counts['w-254k'] >= 250000 and
                            (wr['finish'] != 'length' or tot >= 0.99 * servers.WINDOW))
        print(f'P2 {a.bx} c-w: {res["c_w"]}', flush=True)
        # c (long): two public VRB items that ran long in Part 3
        lr = [blk.one(vrb[i], 'c-long', cap_for(counts, vrb[i]), nonce=None) for i in LONG2]
        res['c_long'] = {i: {'completion_tokens': r['completion_tokens'], 'finish': r['finish'], 'error': r['error']}
                         for i, r in zip(LONG2, lr)}
        res['c_long_ok'] = all(not r['error'] and not (r['finish'] == 'length' and
                                                        counts[i] + (r['completion_tokens'] or 0) < 0.99 * servers.WINDOW)
                               for i, r in zip(LONG2, lr))
        res['c_long_past_32768'] = sum(1 for r in lr if (r['completion_tokens'] or 0) > 32768)
        print(f'P2 {a.bx} c-long: {res["c_long"]} ok {res["c_long_ok"]}', flush=True)
        # v: speed by position (record only)
        res['v'] = {}
        for vid in V_TARGETS:
            runs = [blk.one(probes[vid], 'v', 2048, nonce=None, seed=1000 + k) for k in range(3)]
            res['v'][vid] = {'prompt_tokens_official': counts[vid],
                             'gen_tok_s': [round(r['gen_tok_s'], 2) if r['gen_tok_s'] else None for r in runs],
                             'completion_tokens': [r['completion_tokens'] for r in runs],
                             'ttft_s': [round(r['t_first'], 2) if r['t_first'] else None for r in runs],
                             'errors': [r['error'] for r in runs]}
            print(f'P2 {a.bx} v {vid}: {res["v"][vid]["gen_tok_s"]}', flush=True)
        res['g'] = {'alive': bool(servers.sh(['docker', 'ps', '-q', '-f', f'name=^{cfg["container"]}$']).stdout.strip()),
                    'guard_fired': mon.guard_fired, 'request_errors': blk.n_err}
    except Exception as e:  # noqa: BLE001 - a crash is a failed check, recorded
        res['crash'] = f'{type(e).__name__}: {e}'[:600]
        print(f'P2 {a.bx} CRASH {res["crash"]}', flush=True)
    finally:
        res['guard_fired'] = mon.guard_fired
        try:
            res['stop'] = servers.stop(cfg, out / 'server.log')
        except Exception as e:  # noqa: BLE001
            res['stop_error'] = str(e)
        mon.close()
        res['end_wall'] = time.time()
        (out / 'check.json').write_text(json.dumps(res, indent=1, default=str))
        print(f'P2-DONE {a.bx}', flush=True)


if __name__ == '__main__':
    main()
