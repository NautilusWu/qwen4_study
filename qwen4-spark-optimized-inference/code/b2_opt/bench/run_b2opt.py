"""Runs of the B2-opt finalization (PLAN.md). Prints ids, counts and times only; token ids go to private/.

  python3 bench/run_b2opt.py audit  <name>                 B2-opt with the step-by-step audit
  python3 bench/run_b2opt.py speed  <name> b2 opt opt b2   one server start per word, same requests in every start
  python3 bench/run_b2opt.py replay <name> b2 opt          both arms write the same recorded text (from <speed name>'s first b2 start)
Records: results/<name>/<nn-arm>/requests.jsonl (numbers), private/<name>/<nn-arm>.jsonl (token ids)."""
import json
import os
import shlex
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'bench'), str(Path(__file__).resolve().parents[2] / 'speed_research/b2_profile')]
import common as c  # noqa: E402
import run_prof as rp  # noqa: E402
from build_work import CLASSES  # noqa: E402

B2 = c.servers.b2_cmd                                    # Phase 3's command, from the author's folder
WORK = json.loads((ROOT / 'private/work.json').read_text())
CTX = [(cl, i, n) for cl, v in CLASSES.items() for i, n in v]
PASSES = {'short': 2, 'medium': 2, 'long': 3}
GEN = int(os.environ.get('B2OPT_GEN', '4096'))


def opt_cmd():
    """B2-opt: the docker command of its own run.sh, changed for the isolated network exactly like servers.b2_cmd does for B2.
    B2OPT_DRAFTER=radixark: B2-opt of 2026-12-24 (RadixArk's drafter with its settings); the two settings can be given as for run.sh."""
    s, which = c.servers, os.environ.get('B2OPT_DRAFTER', 'trained')
    env = {'NAME': 'p4-b2', 'PORT': '8000', 'HOST': '127.0.0.1', 'DRY_RUN': '1', 'TARGET_DIR': str(s.RADIX), 'DRAFTER': which,
           'DRAFT_DIR': str(ROOT / 'b2-opt/drafter' if which == 'trained' else s.DFLASH), 'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': str(Path.home()),
           **{k: os.environ[k] for k in ('MBX_DFLASH_DRAFT_SCALE', 'VP_CUT_TAU') if k in os.environ}}
    r = s.sh(['./run.sh'], cwd=ROOT / 'b2-opt/recipe', env=env)
    assert r.returncode == 0, r.stderr
    cmd = shlex.split(r.stdout.strip().splitlines()[-1])
    i = cmd.index('-p')
    assert cmd[i + 1] == '127.0.0.1:8000:8000'
    cmd[i:i + 2] = ['--network', s.NET]
    assert cmd[cmd.index('--max-model-len') + 1] == '300000'
    return cmd, 8000


def cmd(arm, box=None, env=(), hook=None, args=()):
    argv, port = (B2 if arm == 'b2' else opt_cmd)()
    argv = list(argv)
    j = argv.index('--entrypoint')
    add = []
    if box:
        add += ['-v', f'{box}:/b2opt']
    for e in env:
        add += ['-e', e]
    if hook:
        add += ['-e', 'PYTHONPATH=/hook', '-v', f'{ROOT}/bench/hook:/hook:ro', '-v', f'{hook}:/trace:ro', '-e', 'B2OPT_REPLAY=1']
    argv[j:j] = add
    return argv + list(args), port


def boot(d, arm, **kw):
    c.PLAIN_CMD = lambda: cmd(arm, **kw)
    rp.OUT = d.parent
    return rp.boot(d.name)


def prompts(url):
    """Chat prompt ids from the server's own template, then the item's recorded reasoning up to the cut."""
    out = []
    for cl, i, n in CTX:
        v = WORK[i]
        r = rp.post(url, '/v1/chat/completions', {'model': c.MODEL, 'messages': v['messages'], 'max_tokens': 1, 'temperature': 0, 'seed': 1,
                                                  'return_token_ids': True, 'chat_template_kwargs': {'reasoning_effort': 'xhigh'}})
        p = r['prompt_token_ids']
        assert len(p) == v['prompt_tokens'], (i, len(p), v['prompt_tokens'])
        ids = (p + v['ids'])[:n]
        assert len(ids) == n
        out.append((cl, i, n, ids, p))
    return out


def ask(url, ids, seed, gen, **over):
    """One streamed request; the engine's own counters before and after give steps, verified drafts and accepted drafts."""
    a = rp.spec(url)
    s = c.stream(url, {'prompt': ids, 'max_tokens': gen, 'seed': seed, **over}, path='/v1/completions')
    time.sleep(0.6)
    b = rp.spec(url)
    d = {k: int((b[k] or 0) - (a[k] or 0)) for k in a}
    n, t = len(s['ids']), s['times']
    return s, {'tokens': n, 'first': s['counts'][0], 'ttft_s': round(t[0], 4), 'total_s': round(t[-1], 4), 'chunks': len(t), 'finish': s['finish'],
               'steps': d['drafts'], 'drafts_verified': d['draft_tokens'], 'drafts_accepted': d['accepted_tokens']}


def line(r):
    dt = r['total_s'] - r['ttft_s']
    return (f'{r["tokens"]} tokens, {1000 * dt / max(r["steps"], 1):.2f} ms/step, {(r["tokens"] - r["first"]) / max(r["steps"], 1):.2f} tok/step, '
            f'{(r["tokens"] - r["first"]) / dt:.1f} tok/s, first token {r["ttft_s"]:.2f} s, {r["finish"]}')


def save(name, sub):
    d, p = ROOT / 'results' / name / sub, ROOT / 'private' / name
    d.parent.mkdir(parents=True, exist_ok=True)
    p.mkdir(parents=True, exist_ok=True)
    return d, open(p / f'{sub}.jsonl', 'w')


def note(f, raw, rec, s):
    f.write(json.dumps(rec) + '\n'); f.flush()
    raw.write(json.dumps({**{k: rec[k] for k in ('class', 'item', 'pos', 'seed')}, 'ids': s['ids'], 'counts': s['counts'],
                          'times': [round(t, 5) for t in s['times']]}) + '\n'); raw.flush()


def speed(name, arms):
    for n, arm in enumerate(arms, 1):
        sub = f'{n:02d}-{arm}'
        d, raw = save(name, sub)
        box = ROOT / 'private' / name / f'box-{sub}'
        box.mkdir()
        sd, cfg, mon = boot(d, arm, **({'box': box, 'env': ['B2OPT_STATS=/b2opt/paths.json']} if arm == 'opt' else {}))
        try:
            ctx = prompts(cfg['url'])
            ask(cfg['url'], ctx[0][3], 1, 1024)                                            # warm-up, not recorded
            with open(sd / 'requests.jsonl', 'w') as f:
                for ps in range(1, max(PASSES.values()) + 1):
                    for k, (cl, i, pos, ids, _) in enumerate(ctx):
                        if ps > PASSES[cl]:
                            continue
                        seed = 20_000_000 + 1000 * ps + k
                        s, r = ask(cfg['url'], ids, seed, GEN)
                        note(f, raw, {'arm': arm, 'start': n, 'pass': ps, 'k': k, 'class': cl, 'item': i, 'pos': pos, 'seed': seed, **r}, s)
                        print(f'SPEED {sub} pass {ps} {cl} {i} @{pos}: {line(r)}', flush=True)
            time.sleep(3)
            if arm == 'opt':
                (sd / 'paths.json').write_text((box / 'paths.json').read_text())
        finally:
            raw.close()
            rp.halt(sd, cfg, mon)


def replay(name, arms, src, gen, seeds=1):
    """Same text in both arms: the replies of the first b2 start of <src>, cut to `gen` tokens."""
    tr = ROOT / 'private' / name / 'trace'
    tr.mkdir(parents=True)
    todo = []
    for r in map(json.loads, open(sorted((ROOT / 'private' / src).glob('*-b2.jsonl'))[0])):
        if r['seed'] // 1000 % 10 == 1 and len(r['ids']) >= gen:
            for j in range(seeds):
                seed = r['seed'] + 1_000_000 * (j + 1)
                (tr / f'{seed}.json').write_text(json.dumps(r['ids'][:gen]))
                todo.append((r['class'], r['item'], r['pos'], seed, r['ids'][:gen]))
    print('REPLAY', len(todo), 'recorded replies of', gen, 'tokens', flush=True)
    for n, arm in enumerate(arms, 1):
        sub = f'{n:02d}-{arm}'
        d, raw = save(name, sub)
        sd, cfg, mon = boot(d, arm, hook=tr, args=['--enable-trace-replay'])
        try:
            ctx = {(i, pos): ids for _, i, pos, ids, _ in prompts(cfg['url'])}
            ask(cfg['url'], ctx[(todo[0][1], todo[0][2])], 1, 1024)
            with open(sd / 'requests.jsonl', 'w') as f:
                for cl, i, pos, seed, ids in todo:
                    s, r = ask(cfg['url'], ctx[(i, pos)], seed, gen)
                    r['same_as_recorded'] = s['ids'] == ids
                    note(f, raw, {'arm': arm, 'start': n, 'pass': 1, 'class': cl, 'item': i, 'pos': pos, 'seed': seed, **r}, s)
                    print(f'REPLAY {sub} {cl} {i} @{pos}: {line(r)}, text as recorded: {r["same_as_recorded"]}', flush=True)
        finally:
            raw.close()
            rp.halt(sd, cfg, mon)


# requests that must not use the two-stage head, and some that must
GATE = [('official sampling', {}, True), ('greedy', {'temperature': 0}, True), ('top-k 5', {'top_k': 5}, True), ('temperature 0.6', {'temperature': 0.6}, True),
        ('top-p 1', {'top_p': 1.0}, True), ('stop string', {'stop': ['@@@@']}, True), ('no seed', {'seed': None}, True),
        ('top-k 40', {'top_k': 40}, False), ('top-k off', {'top_k': 0}, False), ('log-probabilities', {'logprobs': 5}, False),
        ('repetition penalty', {'repetition_penalty': 1.05}, False), ('presence penalty', {'presence_penalty': 0.5}, False),
        ('frequency penalty', {'frequency_penalty': 0.2}, False), ('min-p', {'min_p': 0.05}, False), ('logit bias', {'logit_bias': {'100': 1.0}}, False),
        ('min tokens', {'min_tokens': 8}, False), ('JSON schema', {'structured_outputs': {'json': {'type': 'object', 'properties': {'a': {'type': 'integer'}}}}}, False)]


def control(name):
    """Does the audit see errors? Same audit, B2-opt broken on purpose (b2opt_audit.py, CONTROL)."""
    d, raw = save(name, '01-control')
    box = ROOT / 'private' / name / 'box-control'
    box.mkdir()
    sd, cfg, mon = boot(d, 'opt', box=box, env=['B2OPT_AUDIT=1', 'B2OPT_AUDIT_CONTROL=1', 'B2OPT_AUDIT_FILE=/b2opt/audit.json'])
    try:
        with open(sd / 'requests.jsonl', 'w') as f:
            for k, (cl, i, pos, ids, _) in enumerate(prompts(cfg['url'])[:4]):
                s, r = ask(cfg['url'], ids, 33_000_000 + k, 768)
                note(f, raw, {'arm': 'opt', 'run': 'control', 'class': cl, 'item': i, 'pos': pos, 'seed': 33_000_000 + k, **r}, s)
        time.sleep(5)
        a = json.loads((box / 'audit.json').read_text())
        (sd / 'audit.json').write_text(json.dumps(a, indent=1))
        s, w = a['control_short_list'], a['counts']
        must = ('rows_top20_incomplete', 'listed_logits_not_bit_equal', 'rows_filtered_logits_differ', 'steps_accepted_count_differs', 'steps_tokens_differ')
        ok = all(s[k] + w[k] > 0 for k in must)                  # every counter that has to be 0 in the real audit can be other than 0
        print('CONTROL short list:', {k: s[k] for k in ('steps', 'rows_read', 'rows_top20_incomplete', 'rows_filtered_logits_differ', 'steps_accepted_count_differs', 'steps_tokens_differ')},
              '| wrong scale:', {k: w[k] for k in ('steps', 'listed_logits', 'listed_logits_not_bit_equal', 'rows_filtered_logits_differ', 'steps_accepted_count_differs', 'steps_tokens_differ')},
              '| errors seen:', ok, flush=True)
    finally:
        raw.close()
        rp.halt(sd, cfg, mon)


def audit(name, gen, passes, gate=True, limit=None):
    d, raw = save(name, '01-opt')
    box = ROOT / 'private' / name / 'box'
    box.mkdir()
    sd, cfg, mon = boot(d, 'opt', box=box, env=['B2OPT_AUDIT=1', 'B2OPT_AUDIT_FILE=/b2opt/audit.json', 'B2OPT_STATS=/b2opt/paths.json'])
    paths = lambda: json.loads((box / 'paths.json').read_text()) if (box / 'paths.json').exists() else {'two_stage': 0, 'full': 0}
    try:
        url = cfg['url']
        ctx = prompts(url)[:limit]
        with open(sd / 'requests.jsonl', 'w') as f:
            def go(tag, cl, i, ids, seed, n, **over):
                s, r = ask(url, ids, seed, n, **over)
                note(f, raw, {'arm': 'opt', 'run': tag, 'class': cl, 'item': i, 'pos': len(ids), 'seed': seed, **r}, s)
                print(f'AUDIT {tag} {cl} {i} @{len(ids)}: {line(r)}', flush=True)
            for ps in range(1, passes + 1):
                for k, (cl, i, pos, ids, _) in enumerate(ctx):
                    go(f'pass {ps}', cl, i, ids, 30_000_000 + 1000 * ps + k, gen)
            seen = set()
            for k, (_, i, _, _, p) in enumerate(ctx):
                if i not in seen:
                    seen.add(i)
                    go('from the question', 'start', i, p, 31_000_000 + k, gen)
            for k, (cl, i, pos, ids, _) in enumerate(ctx[::4]):
                go('greedy', cl, i, ids, 32_000_000 + k, gen // 2, temperature=0)
        time.sleep(5)
        (sd / 'audit.json').write_text((box / 'audit.json').read_text())
        if gate:
            rows = []
            for tag, over, two in GATE:
                a = paths()
                r = rp.post(url, '/v1/completions', {'model': c.MODEL, 'prompt': ctx[0][3], 'max_tokens': 64, 'seed': 5, **c.servers.SAMPLING, **over})
                time.sleep(4.5)
                b = paths()
                got = {k: b[k] - a[k] for k in b}
                ok = (got['two_stage'] > 0 and got['full'] == 0) if two else (got['two_stage'] == 0 and got['full'] > 0)
                rows.append({'request': tag, 'two_stage_steps': got['two_stage'], 'full_head_steps': got['full'], 'expected': 'two-stage' if two else 'B2 head',
                             'ok': ok, 'tokens': r['usage']['completion_tokens']})
                print('GATE', json.dumps(rows[-1]), flush=True)
            (sd / 'gate.json').write_text(json.dumps(rows, indent=1))
        (sd / 'paths.json').write_text(json.dumps(paths()))
    finally:
        raw.close()
        rp.halt(sd, cfg, mon)


if __name__ == '__main__':
    for _ in range(60):                                      # a run or test that just ended
        if c.gpu_free():
            break
        time.sleep(2)
    assert c.gpu_free(), 'GPU not free'
    what, name, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    (ROOT / 'private/run.pid').write_text(str(os.getpid()))
    if what == 'audit':
        audit(name, 2048, 2)
        control(name)
    elif what == 'control':
        control(name)
    elif what == 'smoke':
        audit(name, 512, 1, limit=int(rest[0]) if rest else None)
    elif what == 'speed':
        speed(name, rest)
    elif what == 'replay':
        replay(name, rest[1:], rest[0], int(os.environ.get('B2OPT_REPLAY_GEN', '4096')))
    print('B2OPT-DONE', what, name, time.strftime('%Y-%m-%dT%H:%M:%S%z'), flush=True)
