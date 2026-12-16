"""Addendum A1, revision 1 (see ../ADDENDUM.md): what does the custom seccomp profile change?

Runs one probe of system calls in three small containers (no GPU, no network, CPU 0): Docker's default profile, the
custom profile, and unconfined (record only). Each call runs in its own forked child, so one call cannot change the
next. Passes only if (1) the default profile refuses all three io_uring calls with EPERM, (2) the custom profile
refuses none of them, and (3) every other probe gives the same result under the custom and the default profile.

  python3 check_profile.py --profile <json> --image <image with python3> --out <result.json>
"""
import argparse
import json
import subprocess
import sys

PROBE = r'''
import ctypes, errno, json, os, platform
assert platform.machine() == 'aarch64', platform.machine()
libc = ctypes.CDLL(None, use_errno=True)
libc.syscall.restype = ctypes.c_long
N = None
CALLS = {   # name: (aarch64 number, args)
    'io_uring_setup': (425, (4, 'PARAMS')),
    'io_uring_enter': (426, (-1, 0, 0, 0, N, 0)),
    'io_uring_register': (427, (-1, 0, N, 0)),
    'keyctl': (219, (0, -3, 0)),
    'add_key': (217, (N, N, N, 0, 0)),
    'request_key': (218, (N, N, N, 0)),
    'unshare_user': (97, (0x10000000,)),
    'unshare_mount': (97, (0x00020000,)),
    'setns': (268, (-1, 0)),
    'mount': (40, (N, N, N, 0, N)),
    'bpf': (280, (-1, N, 0)),
    'perf_event_open': (241, (N, 0, -1, -1, 0)),
    'userfaultfd': (282, (0,)),
    'open_by_handle_at': (265, (-1, N, 0)),
    'ptrace_traceme': (117, (0, 0, 0, 0)),
    'personality_query': (92, (0xffffffff,)),
    'getpid': (172, ()),
}
def one(nr, args):
    a = [ctypes.create_string_buffer(120) if x == 'PARAMS' else (x if x is None else ctypes.c_long(x)) for x in args]
    ctypes.set_errno(0)
    r = libc.syscall(nr, *a)
    return 'ok' if r >= 0 else errno.errorcode.get(ctypes.get_errno(), str(ctypes.get_errno()))
out = {}
for name, (nr, args) in CALLS.items():
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(rfd)
        try:
            res = one(nr, args)
        except BaseException as e:
            res = 'probe error ' + type(e).__name__
        os.write(wfd, res.encode())
        os._exit(0)
    os.close(wfd)
    out[name] = os.read(rfd, 200).decode() or 'child died'
    os.close(rfd)
    os.waitpid(pid, 0)
print(json.dumps(out))
'''
IOU = ['io_uring_setup', 'io_uring_enter', 'io_uring_register']


def run(image, opt):
    argv = ['docker', 'run', '--rm', '--network', 'none', '--cpuset-cpus', '0', '--entrypoint', 'python3',
            *(['--security-opt', opt] if opt else []), image, '-I', '-c', PROBE]
    p = subprocess.run(argv, capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        return {'_error': (p.stderr or p.stdout)[-500:]}
    return json.loads(p.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profile', required=True)
    ap.add_argument('--image', default='eugr/spark-vllm-b12x:latest')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res = {'default': run(a.image, None), 'custom': run(a.image, f'seccomp={a.profile}'),
           'unconfined': run(a.image, 'seccomp=unconfined')}
    d, c = res['default'], res['custom']
    why = []
    if '_error' in d or '_error' in c:
        why.append('a probe container failed')
    else:
        why += [f'default does not refuse {k} ({d[k]})' for k in IOU if d[k] != 'EPERM']
        why += [f'custom refuses {k} ({c[k]})' for k in IOU if c[k] == 'EPERM']
        why += [f'{k}: default {d[k]} vs custom {c[k]}' for k in d if k not in IOU and d[k] != c[k]]
    res.update({'pass': not why, 'why_not': why, 'image': a.image, 'profile': a.profile})
    open(a.out, 'w').write(json.dumps(res, indent=1) + '\n')
    print('| call | default | custom | unconfined (record only) |\n|---|---|---|---|')
    for k in (d if '_error' not in d else {}):
        print(f'| {k} | {d[k]} | {c.get(k)} | {res["unconfined"].get(k)} |')
    print('SECCOMP-CHECK', 'PASS' if not why else 'FAIL', why)
    sys.exit(0 if not why else 1)


if __name__ == '__main__':
    main()
