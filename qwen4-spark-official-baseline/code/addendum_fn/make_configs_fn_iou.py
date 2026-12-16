"""Addendum A1, revision 1 (see ADDENDUM.md): the two Flash Next community-container configs with one change,
--security-opt seccomp=<Docker 29.6.2 default profile + io_uring> (user's decision, 2026-12-12). Everything else is
copied from the locked configs; the script checks that nothing else differs. No apparmor change, no --privileged.

  python3 make_configs_fn_iou.py      -> configs/fn_fp4l_b12x_l2_iou.json, configs/fn_fp4l_b12x_l3_iou.json
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONF = HERE.parent / 'configs'
PROFILE = HERE / 'seccomp' / 'docker-29.6.2-default-plus-io_uring.json'
OPT = ['--security-opt', f'seccomp={PROFILE}']

assert PROFILE.exists(), 'run seccomp/make_profile.py first'
for lvl in ('l2', 'l3'):
    src = json.loads((CONF / f'fn_fp4l_b12x_{lvl}.json').read_text())
    new = json.loads(json.dumps(src))
    new['name'] = f'fn_fp4l_b12x_{lvl}_iou'
    new['note'] = (src['note'] + ' ADDENDUM A1 rev 1 (2026-12-12, user decision): adds --security-opt seccomp=<Docker '
                   '29.6.2 default profile + io_uring_setup/enter/register> so that b12x can use io_uring (blocked by '
                   'the default profile); NVIDIA uses seccomp=unconfined; still no apparmor=unconfined, no --privileged.')
    da = new['docker_args']
    i = da.index('stack=67108864') + 1          # same place as on NVIDIA's command: right after the ulimits
    new['docker_args'] = da[:i] + OPT + da[i:]
    a = {k: v for k, v in src.items() if k not in ('name', 'note')}
    b = {k: v for k, v in new.items() if k not in ('name', 'note')}
    b['docker_args'] = [x for j, x in enumerate(b['docker_args']) if not (i <= j < i + len(OPT))]
    assert a == b, lvl
    assert '--privileged' not in new['docker_args'] and not any('apparmor' in x or 'unconfined' in x
                                                                 for x in new['docker_args'])
    (CONF / f'{new["name"]}.json').write_text(json.dumps(new, indent=1) + '\n')
    print(new['name'], 'written; docker_args +', OPT)
