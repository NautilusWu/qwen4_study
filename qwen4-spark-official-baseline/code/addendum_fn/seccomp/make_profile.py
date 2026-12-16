"""Addendum A1, revision 1 (see ../ADDENDUM.md): seccomp profile = Docker Engine 29.6.2's default profile + io_uring.

Source (in upstream/, with its Apache-2.0 LICENSE): moby/moby tag docker-v29.6.2, commit
3d80467678f6e36325fa9ae3dd486fe91e5652e3 (the GitCommit of the local engine), file
vendor/github.com/moby/profiles/seccomp/default.json, 13,470 bytes.
The only change is one added rule that allows io_uring_setup, io_uring_enter and io_uring_register. The script checks
the source's size and git blob hash, that io_uring is not mentioned anywhere in it, and that dropping the added rule
gives back exactly the source.

  python3 make_profile.py      -> docker-29.6.2-default-plus-io_uring.json
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'upstream' / 'default.json'
OUT = HERE / 'docker-29.6.2-default-plus-io_uring.json'
SRC_SIZE = 13470
SRC_BLOB = 'ea5a494afb8d64898fa0f4f47ae0c4f5ba9cbbc9'      # git blob sha1 of the source, from the GitHub tree at the commit above
IOU = ['io_uring_enter', 'io_uring_register', 'io_uring_setup']
RULE = {'names': IOU, 'action': 'SCMP_ACT_ALLOW'}

raw = SRC.read_bytes()
assert len(raw) == SRC_SIZE, len(raw)
assert hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest() == SRC_BLOB, 'source differs from upstream'
assert b'io_uring' not in raw, 'io_uring already mentioned in the source: stop, do not guess'
src = json.loads(raw)
new = json.loads(raw)
new['syscalls'].append(RULE)
back = json.loads(json.dumps(new))
assert back['syscalls'].pop() == RULE and back == src
OUT.write_text(json.dumps(new, indent='\t') + '\n')
print(OUT.name, 'sha256', hashlib.sha256(OUT.read_bytes()).hexdigest(), '| rules', len(src['syscalls']), '->',
      len(new['syscalls']), '| source sha256', hashlib.sha256(raw).hexdigest())
