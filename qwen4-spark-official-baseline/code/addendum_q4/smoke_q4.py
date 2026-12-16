"""Addendum A3 smoke test (before locking; public prompts only; see ADDENDUM.md "冒烟测试").

One server on level 1 only (q4_fp8_nightly_l1). If it does not start, that is a problem: SMOKE-DONE PROBLEMS, and
run_q4.sh does not start the formal run (stricter than stage 0's fallbacks 2m/2e). Checks:
  1. start time, MemAvailable after load, KV size in tokens;
  2. effort: /tokenize with chat_template_kwargs renders "Reasoning effort is set to xhigh."; prompt length with xhigh
     vs high; a real chat request (max_tokens 16) must use the xhigh prompt: its prompt_token_ids (vLLM's
     return_token_ids) equal the xhigh /tokenize ids, or, if the server returns no ids, usage.prompt_tokens equals the
     xhigh length (decisive only when the xhigh and high lengths differ);
  3. M03 streamed without max_tokens: no error, finish "stop", per-chunk token counts present;
  4. T01 (tool call, cap 8,192): no error and a tool call returned;
  5. preview of the A3 client cap from the KV size, floor(KV / 65,536) (the scan is not run here).
Writes <out>/<config>/smoke.json. Prints ids, counts, times and flags only.

  python3 -u smoke_q4.py --out <dir>
"""
import argparse
import json
import sys
import time
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 's0'))
import s0  # noqa: E402  (locked: post, engines, sb, Monitor, mem_avail_gib, load_prompts, oom_killed)
import make_s0_q4_final as fin  # noqa: E402  (kv_tokens, PER_ITEM)

LEVELS = ['q4_fp8_nightly_l1']   # no second level (user, 2026-12-14: no fallback to the qwen4 image)
LIMIT_S = 7200


def chat_ids(cfg, msgs, kw):
    body = {'model': cfg['model'], 'messages': msgs, 'max_tokens': 16, 'stream': False, 'seed': 1,
            **cfg['sampling'], 'chat_template_kwargs': kw}
    try:
        r = s0.post(cfg, '/v1/chat/completions', {**body, 'return_token_ids': True}, timeout=600)
        asked = True
    except urllib.error.HTTPError:
        r = s0.post(cfg, '/v1/chat/completions', body, timeout=600)
        asked = False
    return {'asked_ids': asked, 'prompt_tokens': (r.get('usage') or {}).get('prompt_tokens'),
            'prompt_token_ids': r.get('prompt_token_ids')}


def smoke(cfg, out, short):
    out.mkdir(parents=True, exist_ok=True)
    res = {'config': cfg['name'], 'image': cfg['image'], 'problems': []}
    bad = res['problems'].append
    blk = s0.sb.SBBlock(cfg, out, 1, 'none', LIMIT_S, max_short=None)
    blk.mon = s0.Monitor(out / 'monitor.csv', on_low_memory=lambda: s0.engines.stop(cfg))
    started = False
    try:
        res['mem_before_gib'] = round(s0.mem_avail_gib(), 2)
        try:
            res['server'] = s0.engines.start(cfg, out / 'server_start.log')
        except Exception as e:  # noqa: BLE001 - a start failure is a finding
            res['start_error'] = f'{type(e).__name__}: {e}'[:500]
            res['oom_killed_exit'] = s0.oom_killed(cfg)
            bad('did not start')
            print(f'START FAILED {cfg["name"]}: {res["start_error"][:300]}', flush=True)
            return False, res
        started = True
        res['mem_after_load_gib'] = round(s0.mem_avail_gib(), 2)
        res['kv_tokens'], _, _ = fin.kv_tokens(out)
        print(f'server ready in {res["server"]["startup_s"]} s ({cfg["name"]}), MemAvailable '
              f'{res["mem_after_load_gib"]} GiB, KV {res["kv_tokens"]} tokens', flush=True)
        if res['kv_tokens'] is None:
            bad('KV size not in the start log')
        # 2. effort
        msgs = short['M03']['messages']
        kw = cfg['request_extra']['chat_template_kwargs']
        tok = {}
        for e in ('xhigh', 'high'):
            t = s0.post(cfg, '/tokenize', {'model': cfg['model'], 'messages': msgs, 'add_generation_prompt': True,
                                           'chat_template_kwargs': {**kw, 'reasoning_effort': e}})
            text = s0.post(cfg, '/detokenize', {'model': cfg['model'], 'tokens': t['tokens']})['prompt']
            tok[e] = {'count': t['count'], 'tokens': t['tokens'], 'marker': f'Reasoning effort is set to {e}.' in text}
        real = chat_ids(cfg, msgs, kw)
        ef = {'marker_xhigh': tok['xhigh']['marker'], 'marker_high': tok['high']['marker'],
              'len_xhigh': tok['xhigh']['count'], 'len_high': tok['high']['count'], 'asked_ids': real['asked_ids'],
              'real_prompt_tokens': real['prompt_tokens'], 'real_ids_returned': real['prompt_token_ids'] is not None}
        if ef['real_ids_returned']:
            ef['real_ids_equal_xhigh'] = real['prompt_token_ids'] == tok['xhigh']['tokens']
            ef['verified'] = ef['real_ids_equal_xhigh']
        elif ef['len_xhigh'] != ef['len_high']:
            ef['verified'] = ef['real_prompt_tokens'] == ef['len_xhigh']
        else:
            ef['verified'] = None   # not decidable from lengths
        res['effort'] = ef
        print(f'CHECK effort {json.dumps(ef)}', flush=True)
        if not ef['marker_xhigh']:
            bad('effort line not rendered by /tokenize')
        if ef['verified'] is False:
            bad('real request did not use the xhigh prompt')
        if ef['verified'] is None:
            bad('xhigh in real requests not decidable (no ids returned, same length as high)')
        # 3. M03 without max_tokens
        r = blk.one(short['M03'], 'smoke-nomax', None, nonce=None, seed=1)
        res['m03'] = {'error': r['error'], 'finish': r['finish'], 'completion_tokens': r['completion_tokens'],
                      'n_chunks': r.get('n_chunks'), 'timeline_points': len(r.get('timeline') or []),
                      't_end': r.get('t_end'), 'gen_tok_s': r.get('gen_tok_s')}
        print(f'CHECK m03 {json.dumps(res["m03"])}', flush=True)
        if r['error'] or r['finish'] != 'stop' or not res['m03']['timeline_points']:
            bad('M03 without max_tokens not clean')
        # 4. T01 (tool call)
        r = blk.one(short['T01'], 'warmup', 8192, nonce=None)
        res['t01'] = {'error': r['error'], 'http_status': r.get('http_status'), 'finish': r['finish'],
                      'tool_calls': len(r.get('tool_calls') or [])}
        print(f'CHECK t01 {json.dumps(res["t01"])}', flush=True)
        if r['error'] or not res['t01']['tool_calls']:
            bad('T01 returned no tool call')
        # 5. preview of the client cap
        res['clients_cap_preview'] = max(1, res['kv_tokens'] // fin.PER_ITEM) if res['kv_tokens'] else None
    finally:
        res['guard_fired'] = blk.mon.guard_fired
        if res['guard_fired']:
            bad('memory guard fired')
        if started:
            res['alive_at_end'] = s0.alive(cfg)
            if not res['alive_at_end']:
                bad('container not running at the end')
        try:
            res['stop'] = s0.engines.stop(cfg, out / 'server.log')
        except Exception as e:  # noqa: BLE001
            res['stop_error'] = str(e)
        blk.mon.close()
        (out / 'smoke.json').write_text(json.dumps(res, indent=1, default=str))
    return True, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    short, _ = s0.load_prompts()
    for name in LEVELS:
        cfg = s0.engines.load(s0.CONF / f'{name}.json')
        t0 = time.time()
        started, res = smoke(cfg, out / name, short)
        print(f'SMOKE {name} started {started} problems {res["problems"]} minutes {(time.time() - t0) / 60:.1f}',
              flush=True)
        if started:
            break
    print('SMOKE-DONE', 'PASS' if started and not res['problems'] else 'PROBLEMS', res['config'], flush=True)


if __name__ == '__main__':
    main()
