"""Second VRB-100 run of the new version (PLAN.md). The first run's code (../vrb100/run_vrb.py and Phase 3's runner, both locked) with one change: seed_for(id, 2) instead of
seed_for(id, 1). Same server command, items, order, sampling, caps, warm-up, retry rule, records.
  python3 -u run_vrb.py Q1|Q2|Q3|Q4          writes private/p3/b2_<block>/ (the runner's own naming: "b2" there means the new version)
VRB_SMOKE=1: the block's first two public items, window 2,048, into private/smoke/. Prints ids, counts and times only."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'vrb100'))
import run_vrb as v  # noqa: E402  (sets the server command; asserts it is the measured one)
assert Path(v.__file__).parent.name == 'vrb100'
r, s, first = v.r, v.s, v.r.client4.P4Block


class SecondSeeds(first):
    def __init__(self, cfg, out, repeat, *a, **k):
        assert repeat == 1
        super().__init__(cfg, out, 2, *a, **k)


r.client4.P4Block = SecondSeeds
r.ROOT = HERE
assert (HERE / 'p2/prompt_counts.json').read_bytes() == (HERE.parent / 'vrb100/p2/prompt_counts.json').read_bytes()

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
