"""B0 configs for Part 4: Part 3 A3's q4_fp8_nightly_l1.json with ONLY the checkpoint snapshot changed.
b0_old = 7e689cc8 (Part 3, old MTP), b0_new = 96ea0a85 (official MTP update; non-MTP tensors byte-identical, checked).
Asserts every other field is identical to A3's config."""
import json
from pathlib import Path
A3 = Path(__file__).resolve().parents[4] / 'qwen4-spark-official-baseline/code/configs/q4_fp8_nightly_l1.json'
OLD, NEW = '7e689cc8aa1658cac9c3186dacd502852f312385', '96ea0a8503cae69ab63ba4710bce595e50d2998e'
base = json.loads(A3.read_text())
assert OLD in json.dumps(base) and NEW not in json.dumps(base)
for name, rev in (('b0_old', OLD), ('b0_new', NEW)):
    c = json.loads(json.dumps(base).replace(OLD, rev))
    c['name'] = name
    c['note'] = f"Part 4 {name}: Part 3 A3 config q4_fp8_nightly_l1 with checkpoint snapshot {rev[:8]} only. " + base['note']
    diff = {k for k in set(c) | set(base) if c.get(k) != base.get(k)}
    assert diff <= {'name', 'note', 'checkpoint', 'cmd', 'docker_args'}, diff
    for k in ('cmd', 'docker_args'):
        d = [(x, y) for x, y in zip(c[k], base[k]) if x != y]
        assert all(x == y.replace(OLD, rev) for x, y in d) and len(c[k]) == len(base[k]), (k, d)
    Path(__file__).with_name(f'{name}.json').write_text(json.dumps(c, indent=1) + '\n')
    print(name, 'written; changed fields:', sorted(diff))
