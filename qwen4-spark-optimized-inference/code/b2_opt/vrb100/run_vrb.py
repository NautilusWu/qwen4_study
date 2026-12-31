"""VRB-100 with B2-opt (PLAN.md). One 25-item block, run by Phase 3's own runner (optimized_inference/p3/run_p4.py, unchanged: same items, order, seeds,
sampling, caps, warm-up, retry rule, records); only the server command is B2-opt's instead of B2's.
  python3 -u run_vrb.py Q1|Q2|Q3|Q4          writes private/p3/b2_<block>/ (the runner's own naming: "b2" there means B2-opt)
VRB_SMOKE=1: the block's first two public items, window 2,048, into private/smoke/. Prints ids, counts and times only."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
P4 = Path(__file__).resolve().parents[2] / 'optimized_inference'
sys.path[:0] = [str(P4 / 'p3'), str(HERE.parent / 'bench')]
import run_p4 as r  # noqa: E402  (Phase 3, locked)
import run_b2opt as o  # noqa: E402  (B2-opt's launch command, locked)

s = r.servers
assert o.c.servers is s
assert not [k for k in ('B2OPT_DRAFTER', 'MBX_DFLASH_DRAFT_SCALE', 'VP_CUT_TAU') if k in os.environ], 'B2-opt runs with its defaults'
s.BUILDERS['b2'] = o.opt_cmd
s.DFLASH = HERE.parent / 'b2-opt/drafter'                   # kept out of the page cache during the load, as Phase 3 did with B2's drafter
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
