"""One streaming chat request to an OpenAI-compatible server, timed on the client.

Kept for every request:
- t_first: send -> first chunk that carries generated text (thinking, answer or a tool call);
- t_last:  send -> last chunk that carries generated text;
- t_end:   send -> end of the stream;
- the thinking text, the answer text, the tool calls, the server's usage, the finish reason;
- every engine-specific extension field found in the chunks (for example TensorFold's `tensorfold`), raw.

Generation speed = (completion_tokens - 1) / (t_last - t_first). The first token is excluded because its time
belongs to the prefill. With multi-token prediction a chunk can carry several tokens; that does not change the formula.
"""
import http.client
import json
import time
from urllib.parse import urlsplit

TEXT_FIELDS = ('reasoning_content', 'reasoning', 'content')


def send(url, body, limit_s=2400, connect_timeout=30, deadline_mono=None):
    """POST body to url (…/v1/chat/completions) with stream=True; returns a dict, never raises for server errors.

    limit_s: per-request time limit; going over it is an error (cancelled=True).
    deadline_mono: optional perf_counter time at which a timed window ends; the stream is then closed on purpose
    (cut_at_deadline=True, not an error). The check runs at each received line, so a cut lands within one chunk gap.
    """
    u = urlsplit(url)
    out = {'error': None, 'cancelled': False, 'cut_at_deadline': False, 'http_status': None}
    reasoning, answer, calls, usage, ext = [], [], {}, {}, {}
    finish, first, last, n_chunks, max_gap, prev = None, None, None, 0, 0.0, None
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
    speed = None
    if n and n > 1 and first is not None and last is not None and last > first:
        speed = (n - 1) / (last - first)
    return {**out, 't_first': first, 't_last': last, 't_end': end, 'finish': finish,
            'prompt_tokens': usage.get('prompt_tokens'), 'completion_tokens': n, 'usage': usage,
            'gen_tok_s': speed, 'prefill_tok_s': (usage.get('prompt_tokens') / first) if first and usage.get('prompt_tokens') else None,
            'n_chunks': n_chunks, 'max_gap_s': round(max_gap, 4),
            'reasoning': ''.join(reasoning), 'answer': ''.join(answer),
            'tool_calls': [calls[k] for k in sorted(calls)], 'ext': ext}
