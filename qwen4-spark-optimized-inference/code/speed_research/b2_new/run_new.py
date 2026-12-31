"""B2 author's release of 2026-12-22 (Alssndr0 44dfead, weights-1) next to B2 and B2-opt: same contexts, requests and counters as ../../b2_opt/bench/run_b2opt.py.
  python3 run_new.py speed <name> <arm> [<arm> ...]     one server start per word; tokens per request from B2OPT_GEN
Arms: b2, opt (B2-opt as in b2_opt); new = the author's version as shipped; new+<key>=<value>,...   with keys
  draft=ours  our trained drafter;  scale, cut, pair, topp = MBX_DFLASH_DRAFT_SCALE, VP_CUT_TAU, VP_DRAFT_PAIR, VP_DRAFT_TOP_P;  copy = VP_COPY_MIN
Prints ids, counts and times only; token ids go to private/."""
import json
import os
import shlex
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / 'b2_opt/bench')]
import run_b2opt as rb  # noqa: E402
c = rb.c
NEW, WEIGHTS = HERE / 'recipe', HERE.parent / 'downloads/alssndr0-weights-1'
KEYS = {'scale': 'MBX_DFLASH_DRAFT_SCALE', 'cut': 'VP_CUT_TAU', 'pair': 'VP_DRAFT_PAIR', 'topp': 'VP_DRAFT_TOP_P', 'copy': 'VP_COPY_MIN'}


def new_cmd(over=''):
    """The docker command the author's own run.sh prints, changed for the isolated network exactly like servers.b2_cmd does for B2."""
    s, o = c.servers, dict(x.split('=', 1) for x in over.split(';') if x)
    draft = o.pop('draft', 'radixark')
    env = {'NAME': 'p4-b2', 'PORT': '8000', 'HOST': '127.0.0.1', 'DRY_RUN': '1', 'TARGET_DIR': str(s.RADIX), 'WEIGHTS_DIR': str(WEIGHTS),
           'DRAFT_DIR': str(rb.ROOT / 'b2-opt/drafter' if draft == 'ours' else s.DFLASH), 'PATH': '/usr/bin:/bin:/usr/local/bin', 'HOME': str(Path.home())}
    r = s.sh(['./run.sh'], cwd=NEW, env=env)
    assert r.returncode == 0, r.stderr
    cmd = shlex.split(r.stdout.strip().splitlines()[-1])
    i = cmd.index('-p')
    assert cmd[i + 1] == '127.0.0.1:8000:8000'
    cmd[i:i + 2] = ['--network', s.NET]
    assert cmd[cmd.index('--max-model-len') + 1] == '300000'
    for k, v in o.items():
        j = next(n for n, a in enumerate(cmd) if a.startswith(KEYS[k] + '='))
        cmd[j] = f'{KEYS[k]}={v}'
    return cmd, 8000


def cmd(arm, box=None, env=(), hook=None, args=()):
    if not arm.startswith('new'):
        return old(arm, box=box, env=env, hook=hook, args=args)
    argv, port = new_cmd(arm.partition('+')[2])
    j = argv.index('--entrypoint')
    argv[j:j] = [x for e in env for x in ('-e', e)]
    return argv + list(args), port


def save(name, sub):
    tag = sub.replace('+', '_').replace('=', '').replace(';', '_').replace(':', '-').replace(',', '-')
    d, p = HERE / 'results' / name / tag, HERE / 'private' / name
    d.parent.mkdir(parents=True, exist_ok=True)
    p.mkdir(parents=True, exist_ok=True)
    (rb.ROOT / 'private' / name).mkdir(parents=True, exist_ok=True)          # rb.speed puts B2-opt's counter files there
    return d, open(p / f'{tag}.jsonl', 'w')


def contexts(url):
    """(class, item, position, token ids, prompt ids) of build_ctx.py's contexts: public items our drafter was not trained on."""
    return [(x['class'], x['item'], x['pos'], x['ids'], x['ids'][:x['prompt']]) for x in json.loads((HERE / 'private/ctx.json').read_text())]


old, rb.cmd, rb.save, rb.prompts, rb.PASSES = rb.cmd, cmd, save, contexts, {'short': 1, 'medium': 1, 'long': 1}

if __name__ == '__main__':
    if sys.argv[1] == 'show':
        print('\n'.join(cmd(sys.argv[2])[0]))
    elif sys.argv[1] == 'speed':
        assert c.gpu_free(), 'GPU not free'
        rb.speed(sys.argv[2], sys.argv[3:])
        print('NEW-DONE', sys.argv[2], flush=True)
