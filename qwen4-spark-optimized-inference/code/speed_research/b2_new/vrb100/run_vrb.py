"""VRB-100 with the B2 author's version of 2026-12-22 and our trained drafter (PLAN.md; "newours" in ../PLAN.md). One 25-item block, run by Phase 3's own
runner (optimized_inference/p3/run_p4.py, unchanged: same items, order, seeds, sampling, caps, warm-up, retry rule, records); only the server command differs.
  python3 -u run_vrb.py Q1|Q2|Q3|Q4          writes private/p3/b2_<block>/ (the runner's own naming: "b2" there means the new version)
VRB_SMOKE=1: the block's first two public items, window 2,048, into private/smoke/. Prints ids, counts and times only."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NEW, P4 = HERE.parent, Path(__file__).resolve().parents[3] / 'optimized_inference'
sys.path[:0] = [str(P4 / 'p3'), str(NEW)]
import run_p4 as r  # noqa: E402  (Phase 3, locked)
import run_new as n  # noqa: E402  (the launch command measured on 2026-12-26, locked in ../new.lock)

s = r.servers
assert n.c.servers is s
MEASURED = json.loads(next((NEW / 'results/speed').glob('03-new_draftours_*/server_start.json')).read_text())['cmd']


def new_cmd():
    cmd, port = n.new_cmd('draft=ours;scale=1;cut=0.12,4:0.15;pair=0.7;topp=0.92')
    assert cmd == MEASURED, 'not the server whose speed and distance were measured'
    return cmd, port


def evict():
    """Model files out of the page cache during the load, as the author's run.sh does: target, drafter and the recipe's weight files."""
    for d in (s.RADIX, n.rb.ROOT / 'b2-opt/drafter', n.WEIGHTS):
        for f in Path(d).glob('*.safetensors'):
            s.sh(['dd', f'if={f.resolve()}', 'iflag=nocache', 'count=0', 'status=none'])


s.BUILDERS['b2'], s.evict_b2_models = new_cmd, evict
r.ROOT = HERE                                               # results here; p2/prompt_counts.json is a copy of Phase 3's
assert (HERE / 'p2/prompt_counts.json').read_bytes() == (P4 / 'p2/prompt_counts.json').read_bytes()

if __name__ == '__main__':
    if os.environ.get('VRB_SMOKE'):
        r.ROOT = HERE / 'private/smoke'
        (r.ROOT / 'p2').mkdir(parents=True, exist_ok=True)
        (r.ROOT / 'p2/prompt_counts.json').write_bytes((HERE / 'p2/prompt_counts.json').read_bytes())
        s.WINDOW = 2048
        full = r.select
        r.select = lambda *a, **k: (lambda rows, name, k0: ([x for x in rows if x['split'] == 'public'][:2], name, k0))(*full(*a, **k))
    sys.argv = ['run_p4.py', '--bx', 'b2', '--block', sys.argv[1]]
    r.main()
