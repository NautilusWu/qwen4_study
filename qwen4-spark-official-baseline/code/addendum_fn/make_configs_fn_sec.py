"""Addendum A1 (see ADDENDUM.md): the two Flash Next community-container configs with one change,
--security-opt seccomp=unconfined (user's decision, 2026-12-11). Everything else is copied from the locked configs;
the script checks that nothing else differs. No apparmor change, no --privileged.

  python3 make_configs_fn_sec.py      -> configs/fn_fp4l_b12x_l2_sec.json, configs/fn_fp4l_b12x_l3_sec.json
"""
import json
from pathlib import Path

CONF = Path(__file__).resolve().parent.parent / 'configs'
OPT = ['--security-opt', 'seccomp=unconfined']

for lvl in ('l2', 'l3'):
    src = json.loads((CONF / f'fn_fp4l_b12x_{lvl}.json').read_text())
    new = json.loads(json.dumps(src))
    new['name'] = f'fn_fp4l_b12x_{lvl}_sec'
    new['note'] = (src['note'] + ' ADDENDUM A1 (2026-12-11, user decision): adds --security-opt seccomp=unconfined, '
                   'as on the card, so that b12x can use io_uring (blocked by Docker\'s default seccomp profile); '
                   'still no apparmor=unconfined, no --privileged.')
    da = new['docker_args']
    i = da.index('stack=67108864') + 1          # same place as on NVIDIA's command: right after the ulimits
    new['docker_args'] = da[:i] + OPT + da[i:]
    # nothing else may differ
    a = {k: v for k, v in src.items() if k not in ('name', 'note')}
    b = {k: v for k, v in new.items() if k not in ('name', 'note')}
    b['docker_args'] = [x for j, x in enumerate(b['docker_args']) if not (i <= j < i + len(OPT))]
    assert a == b, lvl
    assert '--privileged' not in new['docker_args'] and not any('apparmor' in x for x in new['docker_args'])
    (CONF / f'{new["name"]}.json').write_text(json.dumps(new, indent=1) + '\n')
    print(new['name'], 'written; docker_args +', OPT)
