"""VRB-100 with a Python tool on B2-opt (PLAN.md).
  python3 -u run_tools.py Q1|Q2|Q3|Q4    25 problems, one at a time, on a fresh server; problems, order and blocks of the runs without a tool, seeds seed_for(id, 4)
  python3 -u run_tools.py score          VRB's own scorer over the four blocks
Server, sandbox, tool text and loop are the pilot's (../pipeline_2026-12-27/pipe.py). New here: a tool call that the server could not parse and sent back as plain text is read from that text (KB-047);
the sandbox is new for every problem; after a server failure the problem is run again once on a new server and in a new sandbox, and all of that time counts. A second failure stops the block.
Prints ids, counts and times only; the dialogs stay in private/. TOOLS_SMOKE=1: two public problems per block, in other folders."""
import http.client
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pipeline_2026-12-27'))
import pipe as p  # noqa: E402

SMOKE = '_smoke' * bool(os.environ.get('TOOLS_SMOKE'))
p.RES, p.PRIV = HERE / f'results{SMOKE}', HERE / f'private{SMOKE}'
MARK, CALL = r'<tool_call>|</tool_call>|<function=|</function>', r'<function=python>\s*<parameter=code>\n?(.*?)\n?</parameter>\s*</function>'
plain_ask, reread = p.ask, []


def call_in(text):
    """The arguments of the last complete call written in `text`; {} if there is only a broken one (the model is told so); None if there is none, or an answer follows it."""
    last = [m.end() for m in re.finditer(MARK, text)]
    if not last or 'FINAL:' in text[last[-1]:]:
        return None
    whole = re.findall(CALL, text, re.S)
    return {'code': whole[-1]} if whole else {}


def ask(url, path, body, **k):
    a = plain_ask(url, path, body, **k)
    if body.get('tools') and not a['calls'] and a['finish'] != 'length' and call_in(a['content']) is not None:
        reread.append(a['content'])
        a['calls'] = [{'id': None, 'name': 'python', 'arguments': json.dumps(call_in(a['content']))}]
        a['content'] = re.split(MARK, a['content'])[0]
    return a


p.ask = ask


def block(q):
    rows = p.p4.run_e3.load_rows()[slice(*p.p4.BLOCKS[q])]
    if SMOKE:
        rows = [r for r in rows if r['split'] == 'public'][:2]
    (p.PRIV / q).mkdir(parents=True)
    servers = []

    def boot():
        S = p.Server('opt', f'{q}_server{len(servers) + 1}')
        servers.append(S)
        ask(S.url, '/v1/completions', {'prompt': 'Count from 1 to 300, one number per line.\n1\n2\n3\n', 'max_tokens': 1024, 'seed': 1})      # warm-up
        return S

    try:
        S = boot()
        with open(p.PRIV / q / 'dialogs.jsonl', 'w') as raw, open(p.RES / f'{q}.jsonl', 'w') as f:
            for r in rows:
                p.box(True)
                assert p.python('import socket\ntry:\n    socket.create_connection(("1.1.1.1", 443), 3); print("open")\nexcept OSError as e: print("closed")')[0].strip() == 'closed'
                t0, failed, before = time.time(), None, len(reread)
                try:
                    msgs, turns, _ = p.solve(S.url, r, p.seed_for(r['id'], 4))
                except (RuntimeError, OSError, http.client.HTTPException) as e:
                    failed = f'{type(e).__name__}: {e}'[:200]
                    S.__exit__()
                    S = boot()
                    p.box(True)
                    msgs, turns, _ = p.solve(S.url, r, p.seed_for(r['id'], 4))
                wall = time.time() - t0
                raw.write(json.dumps({'id': r['id'], 'split': r['split'], 'messages': msgs}, ensure_ascii=False) + '\n')
                raw.flush()
                x = {'id': r['id'], 'split': r['split'], 'category': r['category'], 'wall_s': round(wall, 2), 'out': sum(t['out'] for t in turns), 'calls': sum(t['calls'] for t in turns),
                     'tool_s': round(sum(z['s'] for t in turns for z in t['tool']), 2), 'tool_failed': sum(z['rc'] != 0 for t in turns for z in t['tool']), 'wait_s': round(sum(t['first_token_s'] or 0 for t in turns), 2),
                     'gen_s': round(sum(t['gen_s'] for t in turns), 2), 'finish': turns[-1]['finish'], 'calls_reread': len(reread) - before, 'server_failed': failed, 'turns': turns}
                f.write(json.dumps(x) + '\n')
                f.flush()
                p.say('TOOLS', q, {k: v for k, v in x.items() if k != 'turns'})
    finally:
        if servers:
            servers[-1].__exit__()
        p.box(False)


def score():
    D = [d for f in sorted(p.PRIV.glob('Q*/dialogs.jsonl')) for d in map(json.loads, open(f))]
    (p.PRIV / 'score').mkdir()
    st = p.score(p.PRIV / 'score', {d['id']: (d['split'], d['messages'][-1]['content'] if d['messages'][-1]['role'] == 'assistant' else '') for d in D})
    (p.RES / 'status.json').write_text(json.dumps(st, indent=1))
    p.say('TOOLS-SCORE', sum(v == 'correct' for v in st.values()), 'of', len(st))


if __name__ == '__main__':
    os.umask(0o077)
    score() if sys.argv[1] == 'score' else block(sys.argv[1])
    p.say('TOOLS-DONE', sys.argv[1])
