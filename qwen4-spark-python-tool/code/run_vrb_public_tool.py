"""Give a running Qwen4 server an offline Python tool, send it the 40 public VRB-100 problems the way Part 5's runs did, and score the answers.

  docker build -t vrb-python-sandbox:1 sandbox
  python3 code/run_vrb_public_tool.py --url http://127.0.0.1:8000 --model qwen4-35b-a3b --out results/b2opt
  python3 code/run_vrb_public_tool.py --url ... --model ... --ids VRB-P010,VRB-P023,VRB-P007 --out results/try

Written for this repository; standard library and the docker command only. Our runs used speed_research/tools100/run_tools.py and speed_research/tools_setups/run_setups.py on all 100 problems.
The same here: system prompt, tool description, sandbox limits, order of the problems, seeds (--run 4), sampling, thinking level, window, and what happens when a call is written wrong.
The model's scripts run in a container without network, read-only, without privileges, new for every problem. They are untrusted code: do not loosen that container.
Needs a server that turns tool calls into the OpenAI format (vLLM: --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4).
Writes <out>/dialogs.jsonl (everything the model wrote), items.jsonl (numbers per problem), summary.json. Expect about an hour for all 40 on the fast setups, about three on the official one.
"""
import argparse
import hashlib
import http.client
import json
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO / 'qwen4-spark-fp8-engines/code/e3_quality'))
import score_vrb  # noqa: E402
TASKS = REPO / 'qwen4-spark-fp8-engines/tasks/vrb100_public'
TRAINED = {f'VRB-P{k:03d}' for k in (1, 2, 4, 5, 9, 11, 12, 13, 16, 17, 18, 21, 22, 25, 26, 27, 29, 33, 34, 35, 37)}      # our drafter was trained on these: leave them out when you compare speed
WINDOW, ORDER_SEED, MAX_ROUNDS = 262144, 7919, 200
SAMPLING = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0, 'presence_penalty': 0.0, 'repetition_penalty': 1.0}
THINK = {'chat_template_kwargs': {'reasoning_effort': 'xhigh'}}
SYSTEM = ('Solve the problem independently. You have one tool, python, which runs a script and returns what it prints. Use it whenever code is faster or more reliable than working by hand, '
          'for example to search, count, simulate or check. Follow the stated answer format. Put the answer on one final line starting with FINAL: followed by one valid JSON value. '
          'Use JSON integers for integers and double quotes for strings. You may reason before the final line.')
TOOL = {'type': 'function', 'function': {'name': 'python', 'description': 'Run a Python 3.12 script and return everything it prints (stdout and stderr). Every call starts a fresh interpreter: nothing is kept '
        'between calls, so a script must define everything it needs and print what you want to see. numpy, scipy, sympy, networkx and pandas are installed. No network. Limits: 120 seconds, 3 GB of memory, 4 cores, '
        '20,000 characters of output.', 'parameters': {'type': 'object', 'properties': {'code': {'type': 'string', 'description': 'the complete script'}}, 'required': ['code']}}}
MARK, CALL = r'<tool_call>|</tool_call>|<function=|</function>', r'<function=python>\s*<parameter=code>\n?(.*?)\n?</parameter>\s*</function>'
BOX = 'vrb-pybox'


def seed_for(pid, run):
    return int(hashlib.sha256(f'{pid}|{run}'.encode()).hexdigest()[:8], 16) & 0x7fffffff


def rows():
    by = {q['id']: q for q in map(json.loads, (TASKS / 'questions.jsonl').read_text().splitlines())}
    ids = list(by) + [f'VRB-D{i:03d}' for i in range(1, 21)] + [f'VRB-H{i:03d}' for i in range(1, 41)]                  # our order: a shuffle of all 100 ids, which depends only on the length of the list
    random.Random(ORDER_SEED).shuffle(ids)
    return [by[i] for i in ids if i in by]


class Sandbox:
    def __init__(self, image, cpuset):
        self.image, self.cpuset = image, cpuset

    def new(self):
        self.close()
        cmd = ['docker', 'run', '-d', '--name', BOX, '--network', 'none', '--read-only', '--tmpfs', '/tmp:rw,size=256m,mode=1777', '--user', '65534:65534', '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
               '--memory', '3g', '--memory-swap', '3g', '--pids-limit', '128', '--cpus', '4', *(['--cpuset-cpus', self.cpuset] if self.cpuset else []), '-e', 'HOME=/tmp', '-e', 'OMP_NUM_THREADS=4', '-e', 'OPENBLAS_NUM_THREADS=4',
               '-e', 'MPLCONFIGDIR=/tmp', '-w', '/tmp', '--entrypoint', 'sleep', self.image, 'infinity']
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if r.returncode:
            raise SystemExit(f'the sandbox did not start: {r.stderr.strip()[-300:]}')
        out = self.run('import socket\ntry:\n    socket.create_connection(("1.1.1.1", 443), 3); print("open")\nexcept OSError as e: print("closed")\nimport numpy, scipy, sympy, networkx, pandas')[0].strip()
        if out != 'closed':
            raise SystemExit(f'the sandbox is not as described (no network, five packages): {out[-300:]}')

    def run(self, code):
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

    def close(self):
        subprocess.run(['docker', 'rm', '-f', BOX], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def call_in(text):
    """The arguments of the last complete call written in `text`; {} if there is only a broken one; None if there is none, or an answer follows it."""
    last = [m.end() for m in re.finditer(MARK, text)]
    if not last or 'FINAL:' in text[last[-1]:]:
        return None
    whole = re.findall(CALL, text, re.S)
    return {'code': whole[-1]} if whole else {}


def ask(url, model, body):
    """One streamed request: text parts, tool calls, usage, times of the first and the last piece."""
    u = urlsplit(url)
    con = http.client.HTTPConnection(u.hostname, u.port, timeout=1800)
    body = {'model': model, 'stream': True, 'stream_options': {'include_usage': True}, **SAMPLING, **THINK, **body}
    o = {'t0': time.time(), 'first': None, 'last': None, 'reasoning': [], 'content': [], 'calls': {}, 'usage': {}, 'finish': None}
    con.request('POST', '/v1/chat/completions', json.dumps(body), {'Content-Type': 'application/json'})
    r = con.getresponse()
    if r.status != 200:
        raise SystemExit(f'HTTP {r.status}: {r.read()[:400]!r}')
    for line in r:
        if not line.startswith(b'data:') or line[5:].strip() in (b'', b'[DONE]'):
            continue
        j = json.loads(line[5:])
        if j.get('error'):
            raise SystemExit(f'the server failed: {str(j["error"])[:400]}')
        o['usage'] = j.get('usage') or o['usage']
        for x in j.get('choices') or []:
            o['finish'] = x.get('finish_reason') or o['finish']
            d = x.get('delta') or {}
            think, text, calls = d.get('reasoning_content') or d.get('reasoning') or '', d.get('content') or '', d.get('tool_calls') or []
            if think or text or calls:
                o['last'] = time.time()
                o['first'] = o['first'] or o['last']
            o['reasoning'].append(think)
            o['content'].append(text)
            for c in calls:
                z = o['calls'].setdefault(c.get('index', 0), {'id': None, 'name': '', 'arguments': ''})
                z['id'] = c.get('id') or z['id']
                z['name'] += (c.get('function') or {}).get('name') or ''
                z['arguments'] += (c.get('function') or {}).get('arguments') or ''
    con.close()
    o['reasoning'], o['content'], o['calls'], o['reread'] = ''.join(o['reasoning']), ''.join(o['content']), [o['calls'][k] for k in sorted(o['calls'])], False
    if not o['usage'].get('completion_tokens'):
        raise SystemExit('the server reported no token counts (stream_options.include_usage)')
    if not o['calls'] and o['finish'] != 'length' and call_in(o['content']) is not None:                                  # the server could not read the call and sent it back as text
        o['calls'], o['reread'] = [{'id': None, 'name': 'python', 'arguments': json.dumps(call_in(o['content']))}], True
        o['content'] = re.split(MARK, o['content'])[0]
    return o


def count(url, model, msgs):
    """Exact prompt length from the server's /tokenize (vLLM); None if it has none."""
    u = urlsplit(url)
    con = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    con.request('POST', '/tokenize', json.dumps({'model': model, 'messages': msgs, 'tools': [TOOL], 'add_generation_prompt': True, **THINK}), {'Content-Type': 'application/json'})
    r = con.getresponse()
    x = r.read()
    return len(json.loads(x)['tokens']) if r.status == 200 else None


def first_messages(q):
    return [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': q['prompt']}]


def solve(url, model, box, q, seed0):
    msgs, turns, used = first_messages(q), [], 0
    while True:
        if turns:
            new = sum(len(m['content'].encode()) + 64 for m in msgs[max(i for i, m in enumerate(msgs) if m['role'] == 'assistant') + 1:])
            if WINDOW - exact - new < 1024:                                                                                                # may not fit (a token is at least one byte): count it
                n = count(url, model, msgs)
                if n is None or WINDOW - n < 1024:
                    turns.append({'prompt': exact, 'out': 0, 'first_token_s': None, 'gen_s': 0, 'finish': 'length', 'calls': 0, 'tool': []})
                    msgs.append({'role': 'assistant', 'content': '', 'reasoning_content': ''})
                    break
        a = ask(url, model, {'messages': msgs, 'tools': [TOOL], 'max_tokens': WINDOW - used - 64 if turns else WINDOW - 2048, 'seed': (seed0 + len(turns)) & 0x7fffffff})
        exact = used = a['usage']['prompt_tokens'] + a['usage']['completion_tokens']
        turn = {'prompt': a['usage']['prompt_tokens'], 'out': a['usage']['completion_tokens'], 'first_token_s': round(a['first'] - a['t0'], 3) if a['first'] else None, 'gen_s': round(a['last'] - a['first'], 3) if a['first'] else 0,
                'finish': a['finish'], 'calls': len(a['calls']), 'reread': a['reread'], 'tool': []}
        turns.append(turn)
        msgs.append({'role': 'assistant', 'content': a['content'], 'reasoning_content': a['reasoning'], **({'tool_calls': [
            {'id': x['id'] or f'call_{len(turns)}_{k}', 'type': 'function', 'function': {'name': x['name'], 'arguments': x['arguments']}} for k, x in enumerate(a['calls'])]} if a['calls'] else {})})
        if not a['calls'] or a['finish'] == 'length' or len(turns) > MAX_ROUNDS:
            break
        for x in msgs[-1]['tool_calls']:
            try:
                code = json.loads(x['function']['arguments'])['code']
                text, sec, rc = box.run(code) if x['function']['name'] == 'python' else (f'[unknown tool {x["function"]["name"]}]', 0.0, -1)
            except (ValueError, KeyError, TypeError) as e:
                text, sec, rc = f'[the call could not be read: {type(e).__name__}]', 0.0, -2
            turn['tool'].append({'s': round(sec, 2), 'rc': rc, 'chars': len(text)})
            msgs.append({'role': 'tool', 'tool_call_id': x['id'], 'content': text})
        used += sum(z['chars'] for z in turn['tool']) // 2                                                                                  # a safe estimate; the next reply reports the real number
        if WINDOW - used < 4096:
            break
    return msgs, turns


def ours(ids):
    out = {}
    for run in ('b2opt', 'new', 'official'):
        d = HERE.parent / 'data/tool_runs' / run
        st = json.loads((d / 'status.json').read_text())
        R = [x for f in sorted(d.glob('Q?.jsonl')) for x in map(json.loads, open(f)) if x['id'] in ids]
        out[run] = (sum(st[x['id']] == 'correct' for x in R), sum(x['out'] for x in R), sum(x['wall_s'] for x in R))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True, help='http://host:port, without /v1')
    ap.add_argument('--model', required=True, help='the name GET /v1/models shows')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ids', help='comma-separated subset of the public ids (our order is kept)')
    ap.add_argument('--run', type=int, default=4, help='which seeds: 4 = our runs (default); any other number = a new sample')
    ap.add_argument('--image', default='vrb-python-sandbox:1', help='the sandbox image (sandbox/Dockerfile)')
    ap.add_argument('--cpuset', default='', help="cores for the scripts; ours: 0-4,10-14, the Spark's slow cores, so that they do not disturb the server")
    a = ap.parse_args()
    R = rows()
    if a.ids:
        want = set(a.ids.split(','))
        if want - {q['id'] for q in R}:
            raise SystemExit(f'not public VRB ids: {sorted(want - {q["id"] for q in R})}')
        R = [q for q in R if q['id'] in want]
    out, box = Path(a.out), Sandbox(a.image, a.cpuset)
    out.mkdir(parents=True, exist_ok=False)
    items, preds = [], []
    try:
        with open(out / 'dialogs.jsonl', 'w') as raw, open(out / 'items.jsonl', 'w') as f:
            for q in R:
                box.new()
                t = time.time()
                msgs, turns = solve(a.url.rstrip('/'), a.model, box, q, seed_for(q['id'], a.run))
                wall = time.time() - t
                raw.write(json.dumps({'id': q['id'], 'messages': msgs}, ensure_ascii=False) + '\n')
                raw.flush()
                last = msgs[-1]['content'] if msgs[-1]['role'] == 'assistant' and not turns[-1]['calls'] and turns[-1]['finish'] != 'length' else ''
                preds.append({'id': q['id'], 'response': last})
                x = {'id': q['id'], 'category': q['category'], 'wall_s': round(wall, 2), 'out': sum(u['out'] for u in turns), 'calls': sum(u['calls'] for u in turns), 'tool_s': round(sum(z['s'] for u in turns for z in u['tool']), 2),
                     'tool_failed': sum(z['rc'] != 0 for u in turns for z in u['tool']), 'gen_s': round(sum(u['gen_s'] for u in turns), 2), 'no_answer': not last, 'turns': turns}
                items.append(x)
                f.write(json.dumps(x) + '\n')
                f.flush()
                print(time.strftime('%H:%M:%S'), {k: v for k, v in x.items() if k != 'turns'}, flush=True)
    finally:
        box.close()
    st = {x['id']: x['status'] for x in score_vrb.score(preds)}
    ok, wall = sum(st[x['id']] == 'correct' for x in items), sum(x['wall_s'] for x in items)
    s = {'problems': len(items), 'correct': ok, 'no_answer': sum(x['no_answer'] for x in items), 'scripts': sum(x['calls'] for x in items), 'output_tokens': sum(x['out'] for x in items), 'tokens_per_second': round(sum(x['out'] for x in items) / sum(x['gen_s'] for x in items), 1),
         'minutes': round(wall / 60, 1), 'minutes_per_correct': round(wall / 60 / ok, 2) if ok else None, 'median_s': round(statistics.median(x['wall_s'] for x in items)), 'status': {x['id']: st[x['id']] for x in items}}
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps({k: v for k, v in s.items() if k != 'status'}))
    print('our runs on the same problems (correct, output tokens, minutes): ' + ', '.join(f'{k} {v[0]}/{len(items)} {v[1]} {v[2] / 60:.1f}' for k, v in ours({x['id'] for x in items}).items()))


if __name__ == '__main__':
    main()
