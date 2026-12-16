"""Spark baseline client: the Qwen4 harness's streaming request and Block, with three additions.

The shared harness (qwen4/harness) is locked by Parts 1-3 and is not edited. This module copies stream.send and
subclasses run_block.Block so that every request also records:
- t_first_answer: send -> first chunk that carries answer text or a tool call (TTFO); None if the reply never answers;
- tokens_at_first_answer: completion tokens counted by the server at that chunk (the thinking length in tokens);
- timeline: [seconds since send, completion tokens] every TIMELINE_STEP tokens, plus the last point (speed by position).
Both come from vLLM's per-chunk usage (stream_options.continuous_usage_stats). A cut or cancelled stream keeps the
last usage it saw, so tokens generated before a cut are known.

max_tokens=None leaves max_tokens out of the request: vLLM then allows everything the window has left
(max_model_len - prompt tokens). That is the baseline's "no limit".
"""
import http.client
import json
import secrets
import sys
import time
from urllib.parse import urlsplit

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'qwen4-spark-fp8-engines' / 'code' / 'harness'))
import run_block  # noqa: E402
from run_block import seed_for, with_nonce  # noqa: E402

TIMELINE_STEP = 2048


def send(url, body, limit_s=2400, connect_timeout=30, deadline_mono=None):
    u = urlsplit(url)
    out = {'error': None, 'cancelled': False, 'cut_at_deadline': False, 'http_status': None}
    reasoning, answer, calls, usage, ext = [], [], {}, {}, {}
    finish, first, last, n_chunks, max_gap, prev = None, None, None, 0, 0.0, None
    first_answer, tok_at_answer, timeline, next_mark = None, None, [], TIMELINE_STEP
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=max(connect_timeout, limit_s + 60))
    t0 = time.perf_counter()
    out['t0_mono'], out['t_sent_wall'] = t0, time.time()
    try:
        conn.request('POST', u.path, json.dumps(body), {'Content-Type': 'application/json',
                                                         'Accept': 'text/event-stream'})
        resp = conn.getresponse()
        out['http_status'] = resp.status
        if resp.status != 200:
            out['error'] = f'HTTP {resp.status}: {resp.read()[:500]!r}'
        else:
            while True:
                if time.perf_counter() - t0 > limit_s:
                    out['cancelled'] = True
                    break
                if deadline_mono is not None and time.perf_counter() > deadline_mono:
                    out['cut_at_deadline'] = True
                    break
                line = resp.readline()
                if not line:
                    break
                if not line.startswith(b'data:'):
                    continue
                raw = line[5:].strip()
                if raw == b'[DONE]':
                    break
                if not raw:
                    continue
                now = time.perf_counter() - t0
                x = json.loads(raw)
                if x.get('error'):
                    out['error'] = str(x['error'])[:500]
                    break
                if x.get('usage'):
                    usage.update(x['usage'])
                    n_now = usage.get('completion_tokens') or 0
                    if n_now >= next_mark:
                        timeline.append([round(now, 3), n_now])
                        next_mark = (n_now // TIMELINE_STEP + 1) * TIMELINE_STEP
                for k, v in x.items():
                    if k not in ('id', 'object', 'created', 'model', 'choices', 'usage', 'system_fingerprint'):
                        ext[k] = v
                got = False
                for c in x.get('choices') or []:
                    finish = c.get('finish_reason') or finish
                    d = c.get('delta') or {}
                    r_txt = d.get('reasoning_content') or d.get('reasoning') or ''
                    a_txt = d.get('content') or ''
                    if r_txt:
                        reasoning.append(r_txt)
                    if a_txt:
                        answer.append(a_txt)
                    for tc in d.get('tool_calls') or []:
                        slot = calls.setdefault(tc.get('index', 0), {'name': '', 'arguments': ''})
                        fn = tc.get('function') or {}
                        slot['name'] += fn.get('name') or ''
                        slot['arguments'] += fn.get('arguments') or ''
                    if first_answer is None and (a_txt or d.get('tool_calls')):
                        first_answer = now
                        tok_at_answer = usage.get('completion_tokens')
                    got = got or bool(r_txt or a_txt or d.get('tool_calls'))
                if got:
                    n_chunks += 1
                    if first is None:
                        first = now
                    if prev is not None:
                        max_gap = max(max_gap, now - prev)
                    prev = last = now
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
        out['error'] = f'{type(e).__name__}: {e}'[:500]
    finally:
        conn.close()
    end = time.perf_counter() - t0
    n = usage.get('completion_tokens')
    if n and (not timeline or timeline[-1][1] != n) and last is not None:
        timeline.append([round(last, 3), n])
    speed = None
    if n and n > 1 and first is not None and last is not None and last > first:
        speed = (n - 1) / (last - first)
    return {**out, 't_first': first, 't_last': last, 't_end': end, 'finish': finish,
            'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': n, 'usage': usage,
            'gen_tok_s': speed, 'prefill_tok_s': (usage.get('prompt_tokens') / first) if first and usage.get('prompt_tokens') else None,
            'n_chunks': n_chunks, 'max_gap_s': round(max_gap, 4),
            't_first_answer': first_answer, 'tokens_at_first_answer': tok_at_answer, 'timeline': timeline,
            'reasoning': ''.join(reasoning), 'answer': ''.join(answer),
            'tool_calls': [calls[k] for k in sorted(calls)], 'ext': ext}


class SBBlock(run_block.Block):
    """run_block.Block with sb.send, per-chunk usage, optional max_tokens and per-request sampling override."""
    sampling_override = None

    def body(self, row, max_tokens, nonce, seed):
        b = {'model': self.cfg['model'], 'messages': with_nonce(row['messages'], nonce), 'stream': True,
             'stream_options': {'include_usage': True, 'continuous_usage_stats': True}, 'seed': seed,
             **self.cfg['sampling'], **self.cfg.get('request_extra', {})}
        if max_tokens is not None:
            b['max_tokens'] = max_tokens
        if self.sampling_override is not None:
            for k in ('temperature', 'top_p', 'top_k', 'min_p', 'presence_penalty', 'repetition_penalty'):
                b.pop(k, None)
            b.update(self.sampling_override)
        if row.get('tools'):
            b['tools'] = row['tools']
        return b

    def one(self, row, section, max_tokens, nonce='auto', seed=None, extra=None, deadline=None):
        if nonce == 'auto':
            nonce = None if self.nonce_mode == 'none' else secrets.token_hex(8)
        seed = seed_for(row['id'], self.repeat) if seed is None else seed
        res = send(self.url, self.body(row, max_tokens, nonce, seed), limit_s=self.limit_s, deadline_mono=deadline)
        t0, t1 = res['t0_mono'], res['t0_mono'] + res['t_end']
        rec = {'config': self.cfg['name'], 'repeat': self.repeat, 'section': section, 'id': row['id'],
               'category': row.get('category'), 'seed': seed, 'nonce': nonce, 'max_tokens': max_tokens,
               **(extra or {}), **res, 'energy_j_overlapping': self.mon.energy_j(t0, t1) if self.mon else None,
               'min_mem_gib': self.mon.min_mem_gib(t0, t1) if self.mon else None}
        with self.wlock:
            self.f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            self.f.flush()
        if res['error'] or res['cancelled']:
            self.n_err += 1
        if not self.quiet:
            sp = f'{res["gen_tok_s"]:.1f}' if res['gen_tok_s'] else '-'
            print(f'{time.strftime("%H:%M:%S")} {section:8s} {row["id"]:13s} out={res["completion_tokens"]} '
                  f'ttft={res["t_first"] if res["t_first"] is None else round(res["t_first"], 2)} gen={sp} '
                  f'finish={res["finish"]} err={res["error"]} cancelled={res["cancelled"]}'
                  + (' CUT' if res['cut_at_deadline'] else ''), flush=True)
        return rec

    quiet = False
