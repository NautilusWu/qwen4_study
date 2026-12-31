"""Drafter pilot, data (one server start, B2-opt): 1. replies to the general prompts, 16 at a time; 2. features of every text in
private/vrb_tok.json (texts.py) and of the new replies, one at a time. Prints ids, counts and rates only.   python3 collect.py"""
import ast
import json
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / 'b2_opt/bench'), str(HERE)]
import run_b2opt as rb  # noqa: E402
from prompts import build  # noqa: E402
c, rp = rb.c, rb.rp
FEAT, CAP = HERE / 'private/feat', 5120
THINK_END, IM_END = 248069, 248046                               # </think>, <|im_end|> (tokenizer_config.json)


def cmd():
    argv, port = rb.opt_cmd()
    j = argv.index('--entrypoint')
    argv[j:j] = ['-e', 'DT_CAP=1', '-e', 'PYTHONPATH=/hook', '-v', f'{HERE}/hook:/hook:ro', '-v', f'{FEAT}:/hook/run']
    i = argv.index('--gpu-memory-utilization') + 1
    argv[i] = '0.72'                                                       # room for the hook's copy of the output head
    return argv, port


def npy(path, last=False):
    """Minimal .npy reader (this machine's own Python has no numpy): flat list of int32 or float16 values, or only the last one."""
    b = path.read_bytes() if not last else None
    with open(path, 'rb') as f:
        h = f.read(10)
        n = struct.unpack('<H', h[8:10])[0]
        d = ast.literal_eval(f.read(n).decode())
        c = {'<i4': 'i', '<f2': 'e'}[d['descr']]
        if last:
            f.seek(-struct.calcsize(c), 2)
            return struct.unpack(c, f.read())[0]
    return list(struct.unpack(f'<{(len(b) - 10 - n) // struct.calcsize(c)}{c}', b[10 + n:]))


def tell(**kw):
    (FEAT / 'cmd.tmp').write_text(json.dumps(kw))
    (FEAT / 'cmd.tmp').rename(FEAT / 'cmd.json')


def general(url):
    out = HERE / 'private/general.json'
    P, seen = [], set()
    for p in build():
        if p['prompt'] not in seen:
            seen.add(p['prompt']); P.append(p)

    def one(k_p):
        k, p = k_p
        r = rp.post(url, '/v1/chat/completions', {'model': c.MODEL, 'messages': [{'role': 'user', 'content': p['prompt']}], 'max_tokens': 1, 'temperature': 0,
                                                  'seed': 1, 'return_token_ids': True, 'chat_template_kwargs': {'reasoning_effort': 'xhigh'}})
        s = c.stream(url, {'prompt': r['prompt_token_ids'], 'max_tokens': CAP, 'seed': 51_000_000 + k}, path='/v1/completions')
        return {**{x: p[x] for x in ('id', 'kind', 'topic', 'split')}, 'prompt_ids': r['prompt_token_ids'], 'ids': s['ids'], 'finish': s['finish']}
    t0 = time.time()
    with ThreadPoolExecutor(16) as ex:
        res = []
        for r in ex.map(one, enumerate(P)):
            res.append(r)
            if len(res) % 40 == 0:
                n = sum(len(x['ids']) for x in res)
                print(f'GENERAL {len(res)}/{len(P)} replies, {n} tokens, {n / (time.time() - t0):.0f} tok/s', flush=True)
                (HERE / 'private/general_part.json').write_text(json.dumps(res))
    out.write_text(json.dumps(res))
    n = sum(len(x['ids']) for x in res)
    print(f'GENERAL-DONE {len(res)} replies, {n} tokens, {time.time() - t0:.0f} s, finish', {f: sum(x['finish'] == f for x in res) for f in ('stop', 'length')}, flush=True)
    return res


def merge(url):
    """All texts as token ids: [prompt, thinking, </think>, answer, <|im_end|>]. Prompt ids come from the server's own template; the thinking level
    is the one whose prompt length equals the recorded one."""
    V, G, prompts, out = json.loads((HERE / 'private/vrb_tok.json').read_text()), json.loads((HERE / 'private/general.json').read_text()), {}, []
    for r in V:
        for e in ('xhigh', 'high'):
            if (r['item'], e) not in prompts:
                q = rp.post(url, '/v1/chat/completions', {'model': c.MODEL, 'messages': r['messages'], 'max_tokens': 1, 'temperature': 0, 'seed': 1,
                                                          'return_token_ids': True, 'chat_template_kwargs': {'reasoning_effort': e}})
                prompts[(r['item'], e)] = q['prompt_token_ids']
        fit = [e for e in ('xhigh', 'high') if len(prompts[(r['item'], e)]) == r['prompt_tokens']]
        assert fit, (r['run'], r['item'], r['prompt_tokens'], [len(prompts[(r['item'], e)]) for e in ('xhigh', 'high')])
        p = prompts[(r['item'], fit[0])]
        ids = p + r['think'] + ([THINK_END] + r['answer'] if r['answer'] or r['finish'] == 'stop' else []) + ([IM_END] if r['finish'] == 'stop' else [])
        out.append({'tag': f'{r["run"]}-{r["item"][-4:]}', 'split': r['split'], 'item': r['item'], 'run': r['run'], 'prompt': len(p), 'level': fit, 'ids': ids})
    out += [{'tag': g['id'], 'split': g['split'], 'item': g['topic'], 'run': 'G', 'prompt': len(g['prompt_ids']), 'level': ['xhigh'], 'ids': g['prompt_ids'] + g['ids']} for g in G]
    first = {'test': 0, 'val': 1, 'train': 2}
    out.sort(key=lambda t: (first[t['split']], t['run'] != 'G', ('G', 'B2', 'B1', 'A3', 'B0', 'E3V', 'E3S').index(t['run']), t['tag']))
    assert len({t['tag'] for t in out}) == len(out)
    (HERE / 'private/texts.json').write_text(json.dumps(out))
    print('TEXTS', {s: (sum(t['split'] == s for t in out), sum(len(t['ids']) for t in out if t['split'] == s)) for s in first}, 'levels', sorted({str(t['level']) for t in out}),
          '| general replies: </think> seen in', sum(THINK_END in g['ids'] for g in G), 'of', len(G), flush=True)
    return out


def features(url, T):
    t0, tot = time.time(), 0
    for k, t in enumerate(T):
        ids = t['ids']
        if (FEAT / f'{t["tag"]}.ids.npy').exists():
            continue
        tell(on=True, tag=t['tag'], n=len(ids))
        rp.post(url, '/v1/completions', {'model': c.MODEL, 'prompt': ids, 'max_tokens': 1, 'temperature': 0, 'seed': 1, 'cache_salt': f'x{k}'})
        for _ in range(600):
            f = FEAT / f'{t["tag"]}.ids.npy'
            if f.exists() and f.stat().st_size >= 4 * len(ids) and npy(f, last=True) != -1:
                break
            time.sleep(0.1)
        else:
            raise SystemExit(f'STOP no features for {t["tag"]}')
        tell(on=False)
        got = npy(f)
        assert len(got) == len(ids)
        same = sum(x == y for x, y in zip(got, ids))
        tot += len(ids)
        if same != len(ids):
            print(f'FEATURE-GAP {t["tag"]}: {same}/{len(ids)} rows, first row present {next(i for i, x in enumerate(got) if x >= 0)}', flush=True)
        if k % 20 == 0 or k == len(T) - 1:
            print(f'FEATURE {k + 1}/{len(T)} {t["tag"]} {len(ids)} tokens, total {tot}, {tot / (time.time() - t0):.0f} tok/s', flush=True)
    print('FEATURE-DONE', tot, flush=True)


def selftest(url):
    """Before anything long: a 5,000-token text twice. Every row must be there both times (no prefix-cache hit) and the values must agree."""
    ids = json.loads((HERE.parent.parent / 'b2_opt/private/work.json').read_text())['VRB-P024']['ids'][:5000]
    features(url, [{'tag': f'self{j}', 'ids': ids} for j in (0, 1)])
    a, b = [{k: npy(FEAT / f'self{j}.{k}.npy') for k in ('ids', 'top', 'val')} for j in (0, 1)]
    ok, n = a['ids'] == ids and b['ids'] == ids, len(ids)
    print('SELFTEST rows complete:', ok, '| same best token', sum(x == y for x, y in zip(a['top'][::20], b['top'][::20])) / n, '| mean abs logit difference of rank 1',
          sum(abs(x - y) for x, y in zip(a['val'][::20], b['val'][::20])) / n, '| next token in the top 20', sum(ids[i + 1] in a['top'][20 * i:20 * i + 20] for i in range(n - 1)) / (n - 1), flush=True)
    if not ok:
        raise SystemExit('STOP feature hook self-test failed')


def main():
    assert c.gpu_free(), 'GPU not free'
    FEAT.mkdir(parents=True, exist_ok=True)
    tell(on=False)
    c.PLAIN_CMD = cmd
    rp.OUT = HERE / 'results'
    d, cfg, mon = rp.boot('collect' + (sys.argv[1] if len(sys.argv) > 1 else ''))
    try:
        url = cfg['url']
        selftest(url)
        if not (HERE / 'private/general.json').exists():
            general(url)
        features(url, merge(url))
    finally:
        rp.halt(d, cfg, mon)
    print('COLLECT-DONE', flush=True)


if __name__ == '__main__':
    main()
