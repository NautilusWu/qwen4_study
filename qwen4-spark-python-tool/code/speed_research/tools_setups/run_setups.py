"""VRB-100 with the offline Python tool on two more setups (PLAN.md): `new` = the B2 author's version of 2026-12-22 with our drafter, `fp8` = the official FP8 on vLLM.
  python3 -u run_setups.py new|fp8 Q1|Q2|Q3|Q4     25 problems, one at a time, on a fresh server
  python3 -u run_setups.py new|fp8 score           VRB's own scorer over the four blocks
  python3 -u run_setups.py new|fp8 probe           before the plan is locked: the same prompts as B2-opt got? calls written wrong on purpose, a long result
  python3 -u run_setups.py fp8 window              before the plan is locked: a reply up to the end of the window, a prompt that is too long
Problems, order, blocks, seeds, sandbox, tool text and loop are those of B2-opt's run (../tools100/run_tools.py). Different here:
- the server: the exact commands of these setups' runs without a tool;
- a script's output that no longer fits into the window ends the problem as "window full"; the official server (limit exactly 262,144) would refuse the request;
- an HTTP 4xx stops the setup, it is not retried; the times of every request are kept.
Prints ids, counts and times only; the dialogs stay in private/. TOOLS_SMOKE=1: two public problems per block, other seeds, other folders."""
import http.client
import json
import os
import sys
import time
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tools100'))
import run_tools as t  # noqa: E402  (B2-opt's run, locked: calls read back from plain text, scoring)
p = t.p
Q4 = p.Q4
SMOKE = bool(os.environ.get('TOOLS_SMOKE'))
SEED = 3 if SMOKE else 4                                     # 4 = the seeds of B2-opt's run
WINDOW, times, used = p.WINDOW, [], [0]


def measured(cmd, record):
    """The command must be the one of the run without a tool, but for the container's name."""
    old = json.loads(record.read_text())['cmd']
    assert len(old) == len(cmd) and [(a, b) for a, b in zip(old, cmd) if a != b] in ([], [('p4-b0', 'p4-b2')]), 'not the command of the run without a tool'
    return cmd


def new_cmd():
    cmd, port = NEW()
    return measured(cmd, HERE.parent / 'b2_new/vrb100/private/p3/b2_Q1/server_start_0.json'), port


def fp8_cmd():
    cmd, port = p.s.b0_cmd()
    cmd[cmd.index('p4-b0')] = 'p4-b2'                        # the name pipe.py's Server uses
    return measured(cmd, Q4 / 'optimized_inference/private/p3/b0_Q1/server_start_0.json'), port


NEW, files = p.SETUP['new']
p.SETUP.update(new=(new_cmd, files), fp8=(fp8_cmd, []))


def post(url, path, body):
    con = http.client.HTTPConnection(urlsplit(url).hostname, urlsplit(url).port, timeout=600)
    con.request('POST', path, json.dumps({'model': p.c.MODEL, **body}), {'Content-Type': 'application/json'})
    r = con.getresponse()
    return r.status, json.loads(r.read())


def ask(url, path, body, **k):
    """B2-opt's ask; a prompt that leaves less than 1,024 tokens is not sent but ends the problem, and the times are kept."""
    if body.get('tools') and len(body['messages']) > 2:
        last = max(i for i, m in enumerate(body['messages']) if m['role'] == 'assistant')
        if WINDOW - used[0] - sum(len(m['content'].encode()) + 64 for m in body['messages'][last + 1:]) < 1024:         # may not fit (a token is at least one byte): count it
            st, x = post(url, '/tokenize', {'messages': body['messages'], 'tools': body['tools'], 'add_generation_prompt': True, **p.XHIGH})
            if st != 200 or WINDOW - len(x['tokens']) < 1024:
                times.append([round(time.time(), 3), None, None])
                return {'t0': time.time(), 't1': time.time(), 'at': [], 'counts': [], 'ids': [], 'reasoning': '', 'content': '', 'calls': [], 'finish': 'length',
                        'usage': {'prompt_tokens': used[0], 'completion_tokens': 0}}
    a = t.ask(url, path, body, **k)
    used[0] = a['usage']['prompt_tokens'] + a['usage']['completion_tokens']
    times.append([round(x, 3) for x in (a['t0'], *(a['at'][:1] + a['at'][-1:]))] if a['at'] else [round(a['t0'], 3), None, None])
    return a


p.ask = ask


def boot(setup, name):
    S = p.Server(setup, name)
    ask(S.url, '/v1/completions', {'prompt': 'Count from 1 to 300, one number per line.\n1\n2\n3\n', 'max_tokens': 1024, 'seed': 1})      # warm-up
    return S


def sandbox():
    p.box(True)
    assert p.python('import socket\ntry:\n    socket.create_connection(("1.1.1.1", 443), 3); print("open")\nexcept OSError as e: print("closed")')[0].strip() == 'closed'


def block(setup, q):
    rows = p.p4.run_e3.load_rows()[slice(*p.p4.BLOCKS[q])]
    if SMOKE:
        rows = [r for r in rows if r['split'] == 'public'][:2]
    (p.PRIV / q).mkdir(parents=True)
    S, n = None, 1
    try:
        S = boot(setup, f'{q}_server1')
        with open(p.PRIV / q / 'dialogs.jsonl', 'w') as raw, open(p.RES / f'{q}.jsonl', 'w') as f:
            for r in rows:
                sandbox()
                t0, failed, before = time.time(), None, len(t.reread)
                times.clear()
                try:
                    msgs, turns, _ = p.solve(S.url, r, p.seed_for(r['id'], SEED))
                except (RuntimeError, OSError, http.client.HTTPException) as e:
                    failed = f'{type(e).__name__}: {e}'[:200]
                    if failed.startswith('RuntimeError: HTTP 4'):
                        raise
                    p.say('SERVER FAILED', r['id'], failed)
                    S.__exit__()
                    n, S = n + 1, None
                    S = boot(setup, f'{q}_server{n}')
                    sandbox()
                    times.clear()
                    msgs, turns, _ = p.solve(S.url, r, p.seed_for(r['id'], SEED))
                wall = time.time() - t0
                assert len(times) == len(turns)
                for u, w in zip(turns, times):
                    u['at'] = w                              # sent, first token, last token (clock time)
                raw.write(json.dumps({'id': r['id'], 'split': r['split'], 'messages': msgs}, ensure_ascii=False) + '\n')
                raw.flush()
                x = {'id': r['id'], 'split': r['split'], 'category': r['category'], 'wall_s': round(wall, 2), 'out': sum(u['out'] for u in turns), 'calls': sum(u['calls'] for u in turns),
                     'tool_s': round(sum(z['s'] for u in turns for z in u['tool']), 2), 'tool_failed': sum(z['rc'] != 0 for u in turns for z in u['tool']), 'wait_s': round(sum(u['first_token_s'] or 0 for u in turns), 2),
                     'gen_s': round(sum(u['gen_s'] for u in turns), 2), 'finish': turns[-1]['finish'], 'calls_reread': len(t.reread) - before, 'server_failed': failed, 'turns': turns}
                f.write(json.dumps(x) + '\n')
                f.flush()
                p.say('TOOLS', setup, q, {k: v for k, v in x.items() if k != 'turns'})
    finally:
        if S:
            S.__exit__()
        p.box(False)


# ---- before the lock
def probe(setup):
    """Does this server get the same prompts as B2-opt's did, round by round? Are calls that are written wrong read back? Does a long result of digits still fit?"""
    out = {}
    S = boot(setup, 'probe')
    try:
        src = HERE.parent / 'tools100'
        R = {x['id']: x for f in sorted((src / 'results').glob('Q?.jsonl')) for x in map(json.loads, open(f))}
        same = total = 0
        hashes = {}
        for d in (json.loads(l) for f in sorted((src / 'private').glob('Q?/dialogs.jsonl')) for l in open(f)):
            at = [i for i, m in enumerate(d['messages']) if m['role'] == 'assistant']
            for k, i in enumerate(at):
                st, x = post(S.url, '/tokenize', {'messages': d['messages'][:i], 'tools': [p.TOOL], 'add_generation_prompt': True, **p.XHIGH})
                assert st == 200, (d['id'], k, st, str(x)[:200])
                total, same = total + 1, same + (len(x['tokens']) == R[d['id']]['turns'][k]['prompt'])
                hashes[f'{d["id"]}/{k}'] = sha256(json.dumps(x['tokens']).encode()).hexdigest()[:16]
        out['prompts'] = {'rounds': total, 'same_length_as_b2opt': same, 'sha256_of_all': sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()}
        p.say('PROMPTS', setup, out['prompts'])
        want = ('This is a test of a parser. In one reply, write two calls of the tool python: the first with no parameters at all (an empty call), the second with the code print(1). '
                'Do not leave out the empty call and write nothing else.')
        out['broken'] = []
        for seed in range(1, 9):
            a = p.plain(S.url, '/v1/chat/completions', {'messages': [{'role': 'system', 'content': p.SYSTEM}, {'role': 'user', 'content': want}], 'tools': [p.TOOL], 'max_tokens': 8192, 'seed': seed, **p.XHIGH})
            back = t.call_in(a['content'])
            out['broken'].append({'finish': a['finish'], 'calls': [x['arguments'][:40] for x in a['calls']], 'markup_in_text': '<function=' in a['content'] or '<tool_call>' in a['content'], 'read_back': back})
            p.say('BROKEN', setup, out['broken'][-1])
        digits = ' '.join(str(k) for k in range(100000, 102800))[:19000]                                       # almost every character is a token
        msgs = [{'role': 'system', 'content': p.SYSTEM}, {'role': 'user', 'content': 'Print the numbers with the tool, then answer FINAL: 1'},
                {'role': 'assistant', 'content': '', 'reasoning_content': 'I call the tool.', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'python', 'arguments': json.dumps({'code': 'print(1)'})}}]},
                {'role': 'tool', 'tool_call_id': 'c1', 'content': digits}]
        first = len(post(S.url, '/tokenize', {'messages': msgs[:3], 'tools': [p.TOOL], 'add_generation_prompt': False, **p.XHIGH})[1]['tokens'])
        real = len(post(S.url, '/tokenize', {'messages': msgs, 'tools': [p.TOOL], 'add_generation_prompt': True, **p.XHIGH})[1]['tokens'])
        old = WINDOW - first - len(digits) // 2 - 64
        a = p.plain(S.url, '/v1/chat/completions', {'messages': msgs, 'tools': [p.TOOL], 'max_tokens': old, 'seed': 1, **p.XHIGH})       # prompt + max_tokens is above 262,144
        row = {'prompt': real, 'characters': len(digits), 'max_tokens': old, 'over_the_window_by': real + old - WINDOW, 'finish': a['finish']}
        out['long_result'] = row
        p.say('LONG RESULT', setup, row)
    finally:
        S.__exit__()
    (p.RES / 'probe.json').write_text(json.dumps(out, indent=1))


def window(setup):
    """Public documents (253,984 tokens) and a reply that may not stop: max_tokens is 5,000 more than what fits. Then a prompt longer than the window."""
    row = json.loads((Q4 / 'optimized_inference/p2/probe_rows.json').read_text())['w-254k']
    S = boot(setup, 'window')
    try:
        fits = WINDOW - json.loads((Q4 / 'optimized_inference/p2/prompt_counts.json').read_text())['w-254k']
        a = p.plain(S.url, '/v1/chat/completions', {'messages': row['messages'], 'max_tokens': fits + 5000, 'ignore_eos': True, 'seed': 1, **p.XHIGH})
        u = a['usage']
        out = {'max_tokens': fits + 5000, 'prompt': u['prompt_tokens'], 'out': u['completion_tokens'], 'total': u['prompt_tokens'] + u['completion_tokens'], 'finish': a['finish'], 'first_token_s': round(a['at'][0] - a['t0'], 1), 'healthy_after': p.s.healthy(S.url)}
        m = [*row['messages'][:-1], {**row['messages'][-1], 'content': row['messages'][-1]['content'] + ' 1' * 12000}]
        st, x = post(S.url, '/v1/chat/completions', {'messages': m, 'max_tokens': 16, **p.XHIGH})
        out['prompt_too_long'] = [st, str(x.get('error') or x)[:300]]
        a = p.plain(S.url, '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Say hello.'}], 'max_tokens': 8, **p.XHIGH})
        out['answers_after'] = a['usage']['completion_tokens']
        p.say('WINDOW', setup, out)
    finally:
        S.__exit__()
    (p.RES / 'window.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    os.umask(0o077)
    setup, what = sys.argv[1:3]
    p.plain = t.plain_ask
    tag = '_smoke' if SMOKE else '_probe' if what in ('probe', 'window') else ''
    p.RES, p.PRIV = HERE / f'results{tag}' / setup, HERE / f'private{tag}' / setup
    p.RES.mkdir(parents=True, exist_ok=True)
    if setup == 'fp8':
        p.c.MODEL = p.s.MODEL['b0']
    {'score': t.score, 'probe': lambda: probe(setup), 'window': lambda: window(setup)}.get(what, lambda: block(setup, what))()
    p.say('SETUPS-DONE', setup, what)
