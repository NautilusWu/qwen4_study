"""Pilots for the whole pipeline (PLAN.md): start-up, several requests at once, reading prompts, a forced answer after very long thinking, a Python tool.
  python3 -u pipe.py startup <opt|new>            how long until the first token, as shipped and with start-up shortcuts
  python3 -u pipe.py multi <opt|new>              tokens per second at 1, 2, 4, 8, 12 requests at once; seconds to read new prompts
  python3 -u pipe.py force                        new version: recorded replies cut at a length, the answer forced, scored
  python3 -u pipe.py tools <name> [ids...]        B2-opt with a Python tool on the public VRB problems
Prints ids, counts and times only; texts and token ids go to private/. Servers: the exact commands of the VRB-100 runs, on the network without a route out."""
import http.client
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
Q4 = Path(__import__('os').environ.get('STUDY_ROOT', 'STUDY_ROOT_not_set'))
sys.path[:0] = [str(Q4 / 'speed_research/b2_new'), str(Q4 / 'optimized_inference/p3')]
import run_p4 as p4  # noqa: E402  (the formal runner: its rows, client and server helpers)
import run_new as n  # noqa: E402  (launch commands of B2-opt and the new version)
from run_block import seed_for  # noqa: E402

o, c, s = n.rb, n.c, n.c.servers
OURS = o.ROOT / 'b2-opt/drafter'
SETUP = {'opt': (o.opt_cmd, [s.RADIX, OURS]), 'new': (lambda: n.new_cmd('draft=ours;scale=1;cut=0.12,4:0.15;pair=0.7;topp=0.92'), [s.RADIX, OURS, n.WEIGHTS])}
XHIGH = {'chat_template_kwargs': {'reasoning_effort': 'xhigh'}}
END_THINK, WINDOW = 248069, s.WINDOW
PRIV, RES = HERE / 'private', HERE / 'results'
SMOKE = bool(os.environ.get('PIPE_SMOKE'))                   # small versions of multi and force, to test the code; other output folders


def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Server:
    """One server: started with the formal command plus `args`; first token timed; stopped at the end. The memory guard kills it below 12 GiB."""

    def __init__(self, setup, name, args=()):
        t = time.time()
        while not c.gpu_free() or c.mem_avail_gib() < 100:
            assert time.time() - t < 900, 'GPU not idle'
            time.sleep(3)
        build, models = SETUP[setup]
        cmd, port = build()
        s.ensure_net()
        s.sh(['docker', 'rm', '-f', 'p4-b2'])
        for d in models:                                     # keep the model files out of the page cache, as the recipes' run.sh does
            for f in Path(d).glob('*.safetensors'):
                s.sh(['dd', f'if={f.resolve()}', 'iflag=nocache', 'count=0', 'status=none'])
        self.dir = RES / name
        self.dir.mkdir(parents=True)
        self.cfg = {**s.server_cfg('b2'), 'port': port}
        self.mon = c.Monitor(self.dir / 'monitor.csv', on_low_memory=lambda: s.sh(['docker', 'kill', 'p4-b2']))
        t0 = time.time()
        r = s.sh([*cmd, *args])
        assert r.returncode == 0, r.stderr[-400:]
        ip = ''
        while not ip:
            time.sleep(0.2)
            ip = s.container_ip('p4-b2')
        self.url = self.cfg['url'] = f'http://{ip}:{port}'
        while not s.healthy(self.url):
            assert time.time() - t0 < 1500 and s.sh(['docker', 'ps', '-q', '-f', 'name=^p4-b2$']).stdout.strip(), 'server did not start'
            time.sleep(0.25)
        t1 = time.time()
        a = ask(self.url, '/v1/chat/completions', {'messages': [{'role': 'user', 'content': 'Say hello.'}], 'max_tokens': 8, **XHIGH})
        t2 = time.time()
        self.info = {'setup': setup, 'args': list(args), 'healthy_s': round(t1 - t0, 1), 'first_reply_s': round(t2 - t0, 1), 'first_token_after_healthy_s': round(a['at'][0] - a['t0'], 2),
                     'mem_after_load_gib': round(c.mem_avail_gib(), 2), 'egress': s.egress_check(self.cfg)}
        assert self.info['egress']['isolated']
        (self.dir / 'server.json').write_text(json.dumps(self.info, indent=1))
        say('SERVER', name, {k: v for k, v in self.info.items() if k != 'egress'})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        s.stop(self.cfg, self.dir / 'server.log')
        self.mon.close()
        say('STOPPED', self.dir.name, 'guard fired' if self.mon.guard_fired else '')


def ask(url, path, body, stall=1800):
    """One streamed request. Arrival time (absolute) and token count of every chunk, the text parts, tool calls, usage."""
    u = urlsplit(url)
    body = {'model': c.MODEL, 'stream': True, 'stream_options': {'include_usage': True}, 'return_token_ids': True, **s.SAMPLING, **body}
    con = http.client.HTTPConnection(u.hostname, u.port, timeout=stall)
    out = {'t0': time.time(), 'at': [], 'counts': [], 'ids': [], 'reasoning': [], 'content': [], 'calls': {}, 'usage': {}, 'finish': None}
    con.request('POST', path, json.dumps(body), {'Content-Type': 'application/json'})
    r = con.getresponse()
    if r.status != 200:
        raise RuntimeError(f'HTTP {r.status}: {r.read()[:300]!r}')
    for line in r:
        if not line.startswith(b'data:') or line[5:].strip() in (b'', b'[DONE]'):
            continue
        j = json.loads(line[5:])
        if j.get('error'):
            raise RuntimeError(str(j['error'])[:300])
        out['usage'] = j.get('usage') or out['usage']
        for x in j.get('choices') or []:
            out['finish'] = x.get('finish_reason') or out['finish']
            t = x.get('token_ids')
            if t:
                out['at'].append(time.time())
                out['counts'].append(len(t))
                out['ids'].extend(t)
            d = x.get('delta') or {}
            out['reasoning'].append(d.get('reasoning_content') or d.get('reasoning') or '')
            out['content'].append(d.get('content') or x.get('text') or '')
            for tc in d.get('tool_calls') or []:
                z = out['calls'].setdefault(tc.get('index', 0), {'id': None, 'name': '', 'arguments': ''})
                z['id'] = tc.get('id') or z['id']
                z['name'] += (tc.get('function') or {}).get('name') or ''
                z['arguments'] += (tc.get('function') or {}).get('arguments') or ''
    con.close()
    out['t1'] = time.time()
    out['reasoning'], out['content'], out['calls'] = ''.join(out['reasoning']), ''.join(out['content']), [out['calls'][k] for k in sorted(out['calls'])]
    return out


def cached(a):
    return (a['usage'].get('prompt_tokens_details') or {}).get('cached_tokens') or 0


# ---- start-up
SHORT = {'opt': [('as-shipped', []), ('fast-load', ['--load-format', 'instanttensor']), ('fast-load_kv', ['--load-format', 'instanttensor', '--kv-cache-memory-bytes', str(40 << 30)]),
                 ('fast-load_kv_text', ['--load-format', 'instanttensor', '--kv-cache-memory-bytes', str(40 << 30), '--language-model-only'])],
         'new': [('as-shipped', []), ('kv', ['--kv-cache-memory-bytes', str(40 << 30)]), ('kv_text', ['--kv-cache-memory-bytes', str(40 << 30), '--language-model-only'])]}


def startup(setup):
    for name, args in SHORT[setup]:
        for k in (1, 2):                                     # the second start finds every kernel in the cache
            with Server(setup, f'startup_{setup}_{name}_{k}', args):
                pass


# ---- several requests at once, reading prompts
def together(url, jobs, N, gen):
    """N workers take jobs (token ids, seed) from a queue. Speed is counted only while all N are writing."""
    q, rec, lock = queue.Queue(), [], threading.Lock()
    for j in jobs:
        q.put(j)

    def work(w):
        while True:
            try:
                ids, seed = q.get_nowait()
            except queue.Empty:
                return
            a = ask(url, '/v1/completions', {'prompt': ids, 'max_tokens': gen, 'seed': seed})
            with lock:
                rec.append((w, a))
    T = [threading.Thread(target=work, args=(w,)) for w in range(N)]
    for t in T:
        t.start()
    for t in T:
        t.join()
    lo = max(min(a['at'][0] for w, a in rec if w == k) for k in range(N))
    hi = min(max(a['at'][-1] for w, a in rec if w == k) for k in range(N))
    tok = sum(m for _, a in rec for t, m in zip(a['at'], a['counts']) if lo < t <= hi)
    one = sorted((sum(a['counts'][1:]) / (a['at'][-1] - a['at'][0])) for _, a in rec if len(a['at']) > 10)
    return {'at_once': N, 'requests': len(rec), 'window_s': round(hi - lo, 1), 'tokens_in_window': tok, 'total_tok_s': round(tok / (hi - lo), 1),
            'per_request_tok_s_median': round(one[len(one) // 2], 1), 'cached_share': round(sum(cached(a) for _, a in rec) / sum(a['usage']['prompt_tokens'] for _, a in rec), 3)}


def multi(setup):
    ctx = json.loads((n.HERE / 'private/ctx.json').read_text())   # 14 public problems our drafter was not trained on, each cut at 30% and 65% of a recorded reply
    texts = json.loads((Q4 / 'speed_research/drafter_ft/private/texts.json').read_text())
    pool = [i for t in texts if t['split'] == 'train' for i in t['ids']]       # public and general replies, only to be read
    if SMOKE:
        ctx = sorted(ctx, key=lambda x: x['pos'])[:6]
    with Server(setup, f'multi_{setup}' + '_smoke' * SMOKE) as S:
        rows, at = [], 0
        for L in (1000, 8000, 32000, 100000, 200000)[:2 if SMOKE else 5]:
            for k in (1, 2):
                ids, at = pool[at:at + L], at + L
                a = ask(S.url, '/v1/completions', {'prompt': ids, 'max_tokens': 1, 'seed': 1})
                rows.append({'prompt': L, 'pass': k, 'first_token_s': round(a['at'][0] - a['t0'], 3), 'cached': cached(a)})
                say('READ', rows[-1])
        for x in ctx:                                        # put every context into the prefix cache
            ask(S.url, '/v1/completions', {'prompt': x['ids'], 'max_tokens': 1, 'seed': 1})
        many = []
        for N, m in ((1, 2), (4, 8)) if SMOKE else ((1, 14), (2, 28), (4, 32), (8, 48), (12, 60)):
            jobs = [(ctx[(3 * k) % len(ctx) if len(ctx) % 3 else k % len(ctx)]['ids'], 50_000_000 + 1000 * N + k) for k in range(m)]
            many.append(together(S.url, jobs, N, 256 if SMOKE else 1536))
            say('MULTI', setup, many[-1])
        (S.dir / 'read.json').write_text(json.dumps(rows, indent=1))
        (S.dir / 'multi.json').write_text(json.dumps(many, indent=1))


# ---- a forced answer after very long thinking
FORCE = '\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n'     # the sentence of Qwen3's technical report


def tokens(url, text):
    con = http.client.HTTPConnection(urlsplit(url).hostname, urlsplit(url).port, timeout=600)
    con.request('POST', '/tokenize', json.dumps({'model': c.MODEL, 'prompt': text, 'add_special_tokens': False}), {'Content-Type': 'application/json'})
    return json.loads(con.getresponse().read())['tokens']


def score(d, preds):
    """VRB's own scorer on a part of the items; preds = {id: (split, response)}. Returns {id: status}."""
    out = {}
    for sp in ('public', 'dev', 'holdout'):
        f = d / f'preds_{sp}.jsonl'
        f.write_text(''.join(json.dumps({'id': i, 'response': r, 'latency_seconds': 1.0}) + '\n' for i, (q, r) in preds.items() if q == sp))
        if f.stat().st_size:
            r = subprocess.run([sys.executable, 'bench.py', 'score', '--split', sp, '--predictions', str(f), '--details'], cwd=os.environ['VRB_DIR'], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr[-300:]
            out.update({x['id']: x['status'] for x in json.loads(r.stdout)['items'] if x['id'] in preds})
    return out


def force():
    rows = {r['id']: r for r in p4.run_e3.load_rows()}
    jobs = []
    for run, seed in (('vrb100', 1), ('vrb100_s2', 2)):
        root = n.HERE / run / 'private/p3'
        st = {x['id']: x['status'] for sp in ('public', 'dev', 'holdout') for x in json.loads((root / f'combined/b2/score_{sp}.json').read_text())['items']}
        for q in range(1, 5):
            for r in map(json.loads, open(root / f'b2_Q{q}/requests.jsonl')):
                if r['section'] == 'vrb' and r['completion_tokens'] > 131072:
                    for cap in (98304, 131072) + ((257000,) if r['finish'] == 'length' else ()):
                        jobs.append((run, seed, r, st[r['id']], cap))
                elif r['section'] == 'vrb' and r['completion_tokens'] > 98304:
                    jobs.append((run, seed, r, st[r['id']], 98304))
    if SMOKE:
        jobs = [j for j in jobs if j[2]['id'] == 'VRB-P006' and j[0] == 'vrb100_s2']
    d = PRIV / ('force' + '_smoke' * SMOKE)
    d.mkdir(parents=True)
    d.chmod(0o700)
    say('FORCE', len(jobs), 'requests,', {k: sum(j[4] == k for j in jobs) for k in (98304, 131072, 257000)})
    with Server('new', 'force' + '_smoke' * SMOKE) as S, open(d / 'requests.jsonl', 'w') as raw:
        out, tok = [], {}
        for run, seed, r, was, cap in sorted(jobs, key=lambda j: (j[0], j[2]['id'], j[4])):
            i = r['id']
            if (run, i) not in tok:
                p = ask(S.url, '/v1/chat/completions', {'messages': rows[i]['messages'], 'max_tokens': 1, 'seed': 1, **XHIGH})
                assert p['usage']['prompt_tokens'] == r['prompt_tokens'], i
                con = http.client.HTTPConnection(urlsplit(S.url).hostname, urlsplit(S.url).port, timeout=600)
                con.request('POST', '/v1/chat/completions', json.dumps({'model': c.MODEL, 'messages': rows[i]['messages'], 'max_tokens': 1, 'temperature': 0, 'return_token_ids': True, **XHIGH}),
                            {'Content-Type': 'application/json'})
                tok = {(run, i): (json.loads(con.getresponse().read())['prompt_token_ids'], tokens(S.url, r['reasoning']))}
            pid, think = tok[(run, i)]
            if cap > len(think):                             # the thinking ended before the cap, only the answer was still being written
                say('SKIP', run, i, cap, len(think))
                continue
            ids = pid + think[:cap] + tokens(S.url, FORCE) + [END_THINK]
            a = ask(S.url, '/v1/completions', {'prompt': ids, 'max_tokens': 8192, 'seed': seed_for(i, seed) ^ cap})
            raw.write(json.dumps({'run': run, 'id': i, 'cap': cap, 'text': a['content']}) + '\n')
            raw.flush()
            out.append({'run': run, 'id': i, 'cap': cap, 'was': was, 'was_tokens': r['completion_tokens'], 'was_finish': r['finish'], 'gen_s': r['t_last'] - r['t_first'], 'recount': len(think),
                        'answer_tokens': len(a['ids']), 'finish': a['finish'], 'first_token_s': round(a['at'][0] - a['t0'], 1), 'total_s': round(a['t1'] - a['t0'], 1), 'cached': cached(a)})
            say('FORCED', {k: out[-1][k] for k in ('run', 'id', 'cap', 'was', 'answer_tokens', 'finish', 'total_s')})
    texts = {(x['run'], x['id'], x['cap']): x['text'] for x in map(json.loads, open(d / 'requests.jsonl'))}
    for run in ('vrb100', 'vrb100_s2'):
        for cap in (98304, 131072, 257000):
            sub = d / f'{run}_{cap}'
            sub.mkdir()
            st = score(sub, {x['id']: (rows[x['id']]['split'], texts[(run, x['id'], cap)]) for x in out if x['run'] == run and x['cap'] == cap})
            for x in out:
                if x['run'] == run and x['cap'] == cap:
                    x['forced'] = st[x['id']]
    (S.dir / 'items.json').write_text(json.dumps(out, indent=1))
    for cap in (98304, 131072, 257000):
        z = [x for x in out if x['cap'] == cap]
        say(f'CAP {cap}: {len(z)} replies, right as they were {sum(x["was"] == "correct" for x in z)}, right with a forced answer {sum(x["forced"] == "correct" for x in z)}, both {sum(x["was"] == x["forced"] == "correct" for x in z)}')


# ---- a Python tool
IMAGE, BOX = 'qwen38-study:0.1.0', 'p4-pybox'
SYSTEM = ('Solve the problem independently. You have one tool, python, which runs a script and returns what it prints. Use it whenever code is faster or more reliable than working by hand, '
          'for example to search, count, simulate or check. Follow the stated answer format. Put the answer on one final line starting with FINAL: followed by one valid JSON value. '
          'Use JSON integers for integers and double quotes for strings. You may reason before the final line.')
TOOL = {'type': 'function', 'function': {'name': 'python', 'description': 'Run a Python 3.12 script and return everything it prints (stdout and stderr). Every call starts a fresh interpreter: nothing is kept '
        'between calls, so a script must define everything it needs and print what you want to see. numpy, scipy, sympy, networkx and pandas are installed. No network. Limits: 120 seconds, 3 GB of memory, 4 cores, '
        '20,000 characters of output.', 'parameters': {'type': 'object', 'properties': {'code': {'type': 'string', 'description': 'the complete script'}}, 'required': ['code']}}}
MAX_CALLS = 200


def box(up):
    s.sh(['docker', 'rm', '-f', BOX])
    if up:
        r = s.sh(['docker', 'run', '-d', '--name', BOX, '--network', 'none', '--read-only', '--tmpfs', '/tmp:rw,size=256m,mode=1777', '--user', '65534:65534', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
                  '--memory', '3g', '--memory-swap', '3g', '--pids-limit', '128', '--cpus', '4', '--cpuset-cpus', '0-4,10-14', '-e', 'HOME=/tmp', '-e', 'OMP_NUM_THREADS=4', '-e', 'OPENBLAS_NUM_THREADS=4',
                  '-e', 'MPLCONFIGDIR=/tmp', '-w', '/tmp', '--entrypoint', 'sleep', IMAGE, 'infinity'])
        assert r.returncode == 0, r.stderr


def python(code):
    """(what the model reads, seconds, exit code)"""
    t = time.time()
    try:
        r = subprocess.run(['docker', 'exec', '-i', BOX, 'timeout', '-k', '2', '120', 'python3', '-I', '-u', '-'], input=code.encode(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=150)
        text, rc = r.stdout.decode(errors='replace'), r.returncode
    except subprocess.TimeoutExpired:
        text, rc = '', 124
    if len(text) > 20000:
        text = text[:10000] + f'\n[... {len(text) - 20000} characters cut ...]\n' + text[-10000:]
    if rc == 124:
        text += '\n[stopped after 120 seconds]'
    elif rc == 137:
        text += '\n[killed: out of memory]'
    return text if text.strip() else '[no output]', time.time() - t, rc


def solve(url, row, seed0):
    """One problem with the tool, until the model answers without a call or the window is full."""
    msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': row['messages'][1]['content']}]
    assert row['messages'][0]['role'] == 'system' and row['messages'][1]['role'] == 'user' and len(row['messages']) == 2
    t0, turns, used = time.time(), [], 0
    while True:
        a = ask(url, '/v1/chat/completions', {'messages': msgs, 'tools': [TOOL], 'max_tokens': WINDOW - used - 64 if turns else WINDOW - 2048, 'seed': (seed0 + len(turns)) & 0x7fffffff, **XHIGH})
        u = a['usage']
        used = u['prompt_tokens'] + u['completion_tokens']
        turn = {'prompt': u['prompt_tokens'], 'cached': cached(a), 'out': u['completion_tokens'], 'first_token_s': round(a['at'][0] - a['t0'], 3) if a['at'] else None, 'gen_s': round(a['at'][-1] - a['at'][0], 3) if a['at'] else 0,
                'finish': a['finish'], 'calls': len(a['calls']), 'tool': []}
        turns.append(turn)
        msgs.append({'role': 'assistant', 'content': a['content'], 'reasoning_content': a['reasoning'], **({'tool_calls': [
            {'id': x['id'] or f'call_{len(turns)}_{k}', 'type': 'function', 'function': {'name': x['name'], 'arguments': x['arguments']}} for k, x in enumerate(a['calls'])]} if a['calls'] else {})})
        if not a['calls'] or a['finish'] == 'length' or len(turns) > MAX_CALLS:
            break
        for x in msgs[-1]['tool_calls']:
            try:
                code = json.loads(x['function']['arguments'])['code']
                text, sec, rc = python(code) if x['function']['name'] == 'python' else (f'[unknown tool {x["function"]["name"]}]', 0.0, -1)
            except (ValueError, KeyError, TypeError) as e:
                text, sec, rc = f'[the call could not be read: {type(e).__name__}]', 0.0, -2
            turn['tool'].append({'s': round(sec, 2), 'rc': rc, 'chars': len(text)})
            msgs.append({'role': 'tool', 'tool_call_id': x['id'], 'content': text})
        used += sum(z['chars'] for z in turn['tool']) // 2       # a safe estimate; the next reply reports the real number
        if WINDOW - used < 4096:
            break
    return msgs, turns, time.time() - t0


def tools(name, ids):
    rows = [r for r in p4.run_e3.load_rows() if r['split'] == 'public' and (not ids or r['id'] in ids)]
    d = PRIV / f'tools_{name}'
    d.mkdir(parents=True)
    d.chmod(0o700)
    box(True)
    try:
        assert python('import socket\ntry:\n    socket.create_connection(("1.1.1.1", 443), 3); print("open")\nexcept OSError as e: print("closed")')[0].strip() == 'closed'
        with Server('opt', f'tools_{name}') as S, open(d / 'dialogs.jsonl', 'w') as raw, open(S.dir / 'items.jsonl', 'w') as f:
            ask(S.url, '/v1/completions', {'prompt': 'Count from 1 to 300, one number per line.\n1\n2\n3\n', 'max_tokens': 1024, 'seed': 1})      # warm-up
            preds = {}
            for r in rows:
                msgs, turns, wall = solve(S.url, r, seed_for(r['id'], 1))
                raw.write(json.dumps({'id': r['id'], 'messages': msgs}, ensure_ascii=False) + '\n')
                raw.flush()
                x = {'id': r['id'], 'category': r['category'], 'wall_s': round(wall, 2), 'out': sum(t['out'] for t in turns), 'calls': sum(t['calls'] for t in turns), 'tool_s': round(sum(z['s'] for t in turns for z in t['tool']), 2),
                     'tool_failed': sum(z['rc'] != 0 for t in turns for z in t['tool']), 'wait_s': round(sum(t['first_token_s'] or 0 for t in turns), 2), 'gen_s': round(sum(t['gen_s'] for t in turns), 2),
                     'finish': turns[-1]['finish'], 'turns': turns}
                preds[r['id']] = ('public', msgs[-1]['content'] if msgs[-1]['role'] == 'assistant' else '')
                f.write(json.dumps(x) + '\n')
                f.flush()
                say('TOOLS', {k: v for k, v in x.items() if k != 'turns'})
            st = score(d, preds)
            (S.dir / 'status.json').write_text(json.dumps(st, indent=1))
            say('TOOLS-SCORE', sum(v == 'correct' for v in st.values()), 'of', len(st))
    finally:
        box(False)


if __name__ == '__main__':
    os.umask(0o077)
    PRIV.mkdir(exist_ok=True)
    what, rest = sys.argv[1], sys.argv[2:]
    {'startup': lambda: startup(rest[0]), 'multi': lambda: multi(rest[0]), 'force': force, 'tools': lambda: tools(rest[0], rest[1:])}[what]()
    say('PIPE-DONE', what, *rest)
