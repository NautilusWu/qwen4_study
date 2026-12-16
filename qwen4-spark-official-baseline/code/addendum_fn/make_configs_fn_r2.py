"""Addendum A1, revision 2 (see ADDENDUM.md): the two Flash Next configs of revision 1 (custom seccomp profile) with
one change, --gpu-memory-utilization 0.8 -> 0.7 (user's decision "选择A吧", 2026-12-13: keep the 12 GiB memory guard;
0.7 is the main plan's memory fallback for 27B and Inkling). Everything else is copied; the script checks that nothing
else differs. The new names do not start with "fn_fp4l_b12x", so the locked s0.py does not pull :latest again; the
image is pinned by run_fn_r2.sh (local image id check).

  python3 make_configs_fn_r2.py      -> configs/fn_r2_b12x_l2.json, configs/fn_r2_b12x_l3.json
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONF = HERE.parent / 'configs'
OLD, NEW = '0.8', '0.7'

for lvl in ('l2', 'l3'):
    src = json.loads((CONF / f'fn_fp4l_b12x_{lvl}_iou.json').read_text())
    new = json.loads(json.dumps(src))
    new['name'] = f'fn_r2_b12x_{lvl}'
    new['note'] = (src['note'] + ' ADDENDUM A1 rev 2 (2026-12-13, user decision "A"): --gpu-memory-utilization 0.8 -> '
                   '0.7 because rev 1 was stopped by the 12 GiB memory guard at start-up (MemAvailable 7.9 / 7.5 GiB); '
                   'the guard stays 12 GiB; 0.7 = the main plan\'s memory fallback for 27B and Inkling.')
    hits = []

    def swap(o):
        if isinstance(o, list):
            for j, x in enumerate(o):
                if x == '--gpu-memory-utilization':
                    assert o[j + 1] == OLD, o[j + 1]
                    o[j + 1] = NEW
                    hits.append(j)
                else:
                    swap(x)
        elif isinstance(o, dict):
            for v in o.values():
                swap(v)
    swap(new)
    assert len(hits) == 1, hits
    a = {k: v for k, v in src.items() if k not in ('name', 'note')}
    b = json.loads(json.dumps({k: v for k, v in new.items() if k not in ('name', 'note')}).replace(f'"{NEW}"', f'"{OLD}"'))
    assert a == b, lvl
    s = json.dumps({k: v for k, v in new.items() if k != 'note'})   # the notes mention NVIDIA's unconfined
    assert '--privileged' not in s and 'apparmor' not in s and 'unconfined' not in s
    (CONF / f'{new["name"]}.json').write_text(json.dumps(new, indent=1) + '\n')
    print(new['name'], 'written; --gpu-memory-utilization', OLD, '->', NEW)
