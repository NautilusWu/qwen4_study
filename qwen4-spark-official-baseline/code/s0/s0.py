"""Stage 0 of the Spark baseline for one model (see PLAN.md): compatibility on public prompts, then the concurrency scan.

  python3 -u s0.py --model q27|inkling|fn --out <dir>

Fallback ladder (pre-registered): 27B and Inkling try level 1; if it does not start, one more level (2m when the memory
guard fired or the container was OOM-killed, else 2e). Flash Next tries level 1 (unified vLLM nightly), then 2 (the
community container named on NVIDIA's card, pulled as :latest just before), then 3 (that container, --max-num-seqs 8);
for Flash Next a level that starts but fails the output checks also moves on to the next level.
On a started server: t (template renders the effort line), warmup (W01, T01, cap 8,192), b (5 public Part 4 examples at
once, cap 32,768), f (4 public 128K prompts at once, cap 8,192), w (one ~254K-token public prompt, cap 4,096),
r (reproducibility, record only), scan (closed windows of 300 s at 1, 2, 4, 8, 16, 32 clients on Part 1's 30 public test
prompts, cap 32,768, requests cut at the window's end). All prompts are public. Prints ids, counts and times only.
Writes <out>/s0.json with pass/fail and the chosen concurrency.
"""
import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'lib'))
sys.path.insert(0, str(ROOT.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'harness'))
sys.path.insert(0, str(ROOT.parent.parent / 'qwen4-spark-fp8-engines' / 'code' / 'e1_compat' / 'day0'))
import sb  # noqa: E402
import engines  # noqa: E402
from monitor import Monitor, mem_avail_gib  # noqa: E402
from run_block import host_info, load_prompts, s1_order, seed_for  # noqa: E402
import analyze_day0  # noqa: E402  (grade_examples: Part 4's grader in the offline sandbox)

CONF = ROOT / 'configs'
EX = analyze_day0.EX
LADDER = {'q27': ['q27_bf16_vllm_l1', {'2m': 'q27_bf16_vllm_l2m', '2e': 'q27_bf16_vllm_l2e'}],
          'inkling': ['inkling_vllm_l1', {'2m': 'inkling_vllm_l2m', '2e': 'inkling_vllm_l2e'}],
          'fn': ['fn_fp4l_vllm_l1', 'fn_fp4l_b12x_l2', 'fn_fp4l_b12x_l3']}
LIMIT_S = 7200
SCAN = [1, 2, 4, 8, 16, 32]
SCAN_WINDOW_S = 300
GAIN = 1.05
W_TARGET, W_REPLY = 254000, 4096
REPRO_IDS = ['M03', 'C03']


def post(cfg, path, body, timeout=600):
    req = urllib.request.Request(engines.base_url(cfg) + path, json.dumps(body).encode(),
                                 {'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def oom_killed(cfg):
    r = subprocess.run(['docker', 'inspect', '-f', '{{.State.OOMKilled}} {{.State.ExitCode}}', cfg['container']],
                       capture_output=True, text=True)
    return r.stdout.strip()


def alive(cfg):
    r = engines.container_running(cfg)
    return r is True or str(r).startswith('true')


def at_once(blk, items, section):
    out = [None] * len(items)

    def go(i):
        row, cap, seed = items[i]
        out[i] = blk.one(row, section, cap, nonce=None, seed=seed)
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(items))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def bad(r):
    return bool(r['error'] or r['cancelled'])


def build_w(cfg, kw, short, longc):
    # w: one ~254K-token prompt (public 128K documents in the order log, code, table, notes, the last one cut;
    # then a public short prompt). The length is measured with the server's own chat tokenizer and corrected.
    # (Fix 2026-12-11, see PLAN.md "偏离": the first version used only two documents, which are ~224K tokens under
    # Inkling's tokenizer, so w could not reach 250,000.)
    kinds = ['log', 'code', 'table', 'notes']
    docs = {k: longc[f'L-{k}-128k']['messages'][-1]['content'] for k in kinds}
    tail = '\n\nIgnore the documents above and answer the following.\n\n' + short['M03']['messages'][-1]['content']
    ntok = {k: post(cfg, '/tokenize', {'model': cfg['model'], 'prompt': docs[k], 'add_special_tokens': False})['count']
            for k in kinds}

    def chat_count(user):
        return post(cfg, '/tokenize', {'model': cfg['model'], 'messages': [{'role': 'user', 'content': user}],
                                       'add_generation_prompt': True, 'chat_template_kwargs': kw})['count']
    full, used, last, cut = [], 0, None, 0
    for k in kinds:
        if used + ntok[k] <= W_TARGET - 2000:
            full.append(k)
            used += ntok[k]
        else:
            last, cut = k, int((W_TARGET - 2000 - used) * len(docs[k]) / ntok[k])
            break
    build = []
    for _ in range(5):
        body = '\n\n'.join([docs[k] for k in full] + ([docs[last][:max(0, cut)]] if last else []))
        n = chat_count(body + tail)
        build.append({'full_docs': list(full), 'cut_doc': last, 'cut_chars': cut, 'prompt_tokens': n})
        if abs(n - W_TARGET) <= 1500 or last is None:
            break
        cut = max(0, min(len(docs[last]), cut + int((W_TARGET - n) * len(docs[last]) / ntok[last])))
    user = body + tail
    wrow = {'id': 'w-254k', 'category': 'probe', 'messages': [{'role': 'user', 'content': user}]}
    return wrow, build


def run_checks(blk, info, short, longc, examples):
    cfg = blk.cfg
    res = info['checks'] = {}
    # t: the effort line is in the rendered prompt
    msgs = short['M03']['messages']
    kw = (cfg.get('request_extra') or {}).get('chat_template_kwargs', {})
    tok = post(cfg, '/tokenize', {'model': cfg['model'], 'messages': msgs, 'add_generation_prompt': True,
                                  'chat_template_kwargs': kw})
    text = post(cfg, '/detokenize', {'model': cfg['model'], 'tokens': tok['tokens']})['prompt']
    res['t'] = {'marker': cfg['template_marker'], 'found': cfg['template_marker'] in text, 'prompt_tokens': tok['count'],
                'max_model_len': tok.get('max_model_len')}
    print(f'CHECK t marker found {res["t"]["found"]}; max_model_len {res["t"]["max_model_len"]}', flush=True)
    for pid in ('W01', 'T01'):
        blk.one(short[pid], 'warmup', 8192, nonce=None)
    # b: 5 public examples at once
    b = at_once(blk, [(r, 32768, seed_for(r['id'], 1)) for r in examples], 'b')
    res['b'] = {'n': len(b), 'errors': sum(bad(r) for r in b),
                'answered': sum(1 for r in b if not bad(r) and r['finish'] == 'stop' and (r['answer'] or '').strip()),
                'finish': [r['finish'] for r in b], 'tokens': [r['completion_tokens'] for r in b]}
    # f: 4 public 128K prompts at once
    f = at_once(blk, [(longc[f'L-{k}-128k'], 8192, seed_for(f'L-{k}-128k', 1)) for k in ('log', 'code', 'table', 'notes')],
                'f')
    res['f'] = {'n': len(f), 'errors': sum(bad(r) for r in f),
                'produced': sum(1 for r in f if not bad(r) and ((r['answer'] or '') + (r['reasoning'] or '')).strip()),
                'prompt_tokens': [r['prompt_tokens'] for r in f], 'finish': [r['finish'] for r in f]}
    wrow, res['w_build'] = build_w(cfg, kw, short, longc)
    w = blk.one(wrow, 'w', W_REPLY, nonce=None, seed=1)
    res['w'] = {'error': w['error'], 'cancelled': w['cancelled'], 'prompt_tokens': w['prompt_tokens'],
                'completion_tokens': w['completion_tokens'], 'finish': w['finish'], 't_first': w['t_first'],
                'gen_tok_s': w['gen_tok_s']}
    print(f'CHECK w prompt tokens {w["prompt_tokens"]} error {w["error"]}', flush=True)
    # r: reproducibility (record only): same seed twice in a row, then 4 copies of the first prompt at once
    rr = {}
    for pid in REPRO_IDS:
        a1 = blk.one(short[pid], 'r-seq', 2048, nonce=None, seed=12345)
        a2 = blk.one(short[pid], 'r-seq', 2048, nonce=None, seed=12345)
        rr[pid] = {'same_text_seq': (a1['reasoning'], a1['answer']) == (a2['reasoning'], a2['answer']),
                   'tokens': [a1['completion_tokens'], a2['completion_tokens']]}
        if pid == REPRO_IDS[0]:
            ref = (a1['reasoning'], a1['answer'])
    c4 = at_once(blk, [(short[REPRO_IDS[0]], 2048, 12345)] * 4, 'r-c4')
    rr['c4_same_as_seq'] = sum((r['reasoning'], r['answer']) == ref for r in c4)
    res['r'] = rr
    print(f'CHECK r {json.dumps(rr)}', flush=True)


def ok_checks(info):
    c = info.get('checks') or {}
    t, b, f, w = c.get('t', {}), c.get('b', {}), c.get('f', {}), c.get('w', {})
    why = []
    if not t.get('found'):
        why.append('t: effort line not in the rendered prompt')
    if b.get('errors') or (b.get('answered') or 0) < 3:
        why.append(f'b: errors {b.get("errors")}, answered {b.get("answered")}/5')
    if f.get('errors') or (f.get('produced') or 0) < 4:
        why.append(f'f: errors {f.get("errors")}, produced {f.get("produced")}/4')
    if w.get('error') or w.get('cancelled') or (w.get('prompt_tokens') or 0) < 250000:
        why.append(f'w: error {w.get("error")}, prompt tokens {w.get("prompt_tokens")}')
    if info.get('guard_fired'):
        why.append('memory guard fired')
    if not info.get('alive_after_checks'):
        why.append('container not running after the checks')
    return why


def scan(blk, info, short):
    cfg = blk.cfg
    # Part 1's 30 public test prompts without the 6 tool-calling ones (fix 2026-12-11, see PLAN.md "偏离" 4): VRB has
    # no tools, and Inkling's official config has no tool parser, so a tool prompt fails there with HTTP 400.
    rows = [short[p] for p in s1_order(short) if short[p]['category'] != 'tool']
    levels, chosen = [], None
    blk.quiet = True
    for c in [x for x in SCAN if x <= cfg.get('parallel', 1)]:
        if not alive(cfg) or blk.mon.guard_fired:
            break
        n0 = blk.n_err
        before = sum(1 for _ in open(blk.out / 'requests.jsonl'))
        run = blk.window(rows, c, f'scan{c}', SCAN_WINDOW_S)
        recs = [json.loads(l) for l in list(open(blk.out / 'requests.jsonl'))[before:]]
        toks = sum(r['completion_tokens'] or 0 for r in recs)
        errs = blk.n_err - n0 - sum(1 for r in recs if r['cancelled'] and not r['error'])
        lv = {'clients': c, 'requests': len(recs), 'tokens': toks, 'tok_s': round(toks / SCAN_WINDOW_S, 2),
              'errors': errs, 'energy_j': run.get('energy_j'), 'settle_s': run.get('settle_s'),
              'min_mem_gib': blk.mon.min_mem_gib(run['t0_mono'], run['deadline_mono'])}
        levels.append(lv)
        print(f'SCAN c={c} tok/s {lv["tok_s"]} requests {lv["requests"]} errors {errs} min mem {lv["min_mem_gib"]}',
              flush=True)
        if errs or blk.mon.guard_fired:
            lv['failed'] = True
            break
    blk.quiet = False
    good = [lv for lv in levels if not lv.get('failed')]
    for i, lv in enumerate(good):
        chosen = lv['clients']
        if i + 1 < len(good) and good[i + 1]['tok_s'] < GAIN * lv['tok_s']:
            break
    info['scan'] = {'levels': levels, 'chosen': chosen, 'rule': f'highest level until doubling gains < {GAIN - 1:.0%}'}
    print(f'SCAN chosen concurrency {chosen}', flush=True)
    return chosen


def serve(cfg, out, short, longc, examples):
    out.mkdir(parents=True, exist_ok=True)
    info = {'config': cfg, 'host': host_info(), 'start_wall': time.time()}
    blk = sb.SBBlock(cfg, out, 1, 'none', LIMIT_S, max_short=32768)
    blk.mon = Monitor(out / 'monitor.csv', on_low_memory=lambda: engines.stop(cfg))
    started = False
    try:
        info['mem_before_gib'] = round(mem_avail_gib(), 2)
        try:
            info['server'] = engines.start(cfg, out / 'server_start.log')
        except Exception as e:  # noqa: BLE001 - a start failure is a finding
            info['start_error'] = f'{type(e).__name__}: {e}'
            info['oom_killed_exit'] = oom_killed(cfg)
            print(f'START FAILED {cfg["name"]}: {info["start_error"][:300]} (OOMKilled/exit {info["oom_killed_exit"]})',
                  flush=True)
            return False, info
        started = True
        info['mem_after_load_gib'] = round(mem_avail_gib(), 2)
        print(f'server ready in {info["server"]["startup_s"]} s ({cfg["name"]}), MemAvailable '
              f'{info["mem_after_load_gib"]} GiB', flush=True)
        try:
            run_checks(blk, info, short, longc, examples)
        except Exception as e:  # noqa: BLE001 - a crashed check is a failed check
            info['check_error'] = f'{type(e).__name__}: {e}'[:500]
            print(f'CHECK ERROR {info["check_error"]}', flush=True)
        info['alive_after_checks'] = alive(cfg)
        info['guard_fired'] = blk.mon.guard_fired
        info['why_not'] = ok_checks(info) + ([info['check_error']] if info.get('check_error') else [])
        if not info['why_not']:
            info['concurrency'] = scan(blk, info, short)
    finally:
        info['container_state_end'] = engines.container_running(cfg)
        info['guard_fired'] = blk.mon.guard_fired
        try:
            info['stop'] = engines.stop(cfg, out / 'server.log')
        except Exception as e:  # noqa: BLE001
            info['stop_error'] = str(e)
        blk.mon.close()
        info['end_wall'] = time.time()
        info['n_request_errors'] = blk.n_err
        if started:
            recs = [json.loads(l) for l in open(out / 'requests.jsonl')]
            b = [r for r in recs if r['section'] == 'b']
            info.setdefault('checks', {}).setdefault('b', {})['graded'] = analyze_day0.grade_examples(b) if b else []
            info['checks']['b']['correct'] = sum(1 for x in info['checks']['b']['graded'] if x[1])
        (out / 'block.json').write_text(json.dumps(info, indent=1, default=str))
    return started, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(LADDER), required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    short, longc = load_prompts()
    examples = analyze_day0.jsonl(EX / 'tasks' / 'dev.jsonl')
    res = {'model': a.model, 'attempts': [], 'pass': False, 'concurrency': None}
    lad = LADDER[a.model]
    names = [lad[0]]
    i = 0
    while i < len(names):
        name = names[i]
        if name.startswith('fn_fp4l_b12x') and not any(x.get('pulled') for x in res['attempts']):
            p = subprocess.run(['docker', 'pull', 'eugr/spark-vllm-b12x:latest'], capture_output=True, text=True)
            res['attempts'].append({'pulled': 'eugr/spark-vllm-b12x:latest', 'rc': p.returncode,
                                    'tail': (p.stdout + p.stderr)[-300:]})
        cfg = engines.load(CONF / f'{name}.json')
        ok, info = serve(cfg, out / name, short, longc, examples)
        att = {'config': name, 'started': ok, 'error': info.get('start_error'), 'oom': info.get('oom_killed_exit'),
               'guard': info.get('guard_fired'), 'why_not': info.get('why_not'),
               'image': (info.get('server') or {}).get('repo_digests')}
        res['attempts'].append(att)
        passed = ok and not info.get('why_not') and info.get('concurrency')
        if passed:
            res.update({'pass': True, 'config': name, 'concurrency': info['concurrency'],
                        'b_correct': info['checks']['b'].get('correct')})
            break
        if a.model == 'fn':
            names = lad
        elif i == 0 and not ok:
            mem = info.get('guard_fired') or str(info.get('oom_killed_exit') or '').startswith('true')
            names = [lad[0], lad[1]['2m' if mem else '2e']]
        i += 1
    (out / 's0.json').write_text(json.dumps(res, indent=1, default=str))
    print('S0-DONE', a.model, 'pass', res['pass'], 'config', res.get('config'), 'concurrency', res['concurrency'],
          flush=True)


if __name__ == '__main__':
    main()
