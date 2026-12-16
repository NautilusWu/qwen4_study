"""Addendum A3 (see ADDENDUM.md, "并发", user's choice b): the number of VRB clients for Qwen4 is
  min(stage 0's scan choice, floor(KV tokens / 65,536)), at least 1,
where KV tokens = "GPU KV cache size: N tokens" in the start log of the stage-0 level that passed and 65,536 is the
expected mean context per item (prompt + thinking + answer). Copies <s0 dir>/s0.json, changes only 'concurrency' and
adds an 'a3_concurrency' note; asserts nothing else differs. If stage 0 did not pass, the copy is unchanged (run_vrb.py
then skips). Exits with an error if the KV size cannot be read (no fallback to the scan value).

  python3 make_s0_q4_final.py <s0 dir> <out json>
"""
import json
import re
import sys
from pathlib import Path

PER_ITEM = 65536
ANSI = re.compile(r'\x1b\[[0-9;]*m')
KV = re.compile(r'GPU KV cache size: ([\d,]+) tokens')


def kv_tokens(d):
    for name in ('server_start.log', 'server.log'):
        p = d / name
        if p.exists():
            found = [int(x.replace(',', '')) for x in KV.findall(ANSI.sub('', p.read_text(errors='replace')))]
            if found:
                return min(found), name, len(found)
    return None, None, 0


def main(s0_dir, out_path):
    s0_dir, out_path = Path(s0_dir), Path(out_path)
    src = json.loads((s0_dir / 's0.json').read_text())
    res = json.loads(json.dumps(src))
    if src.get('pass'):
        kv, log, n = kv_tokens(s0_dir / src['config'])
        if kv is None:
            sys.exit(f'KV size not found in the start log of {src["config"]}: client count not set')
        scan = int(src['concurrency'])
        cap = max(1, kv // PER_ITEM)
        res['concurrency'] = min(scan, cap)
        res['a3_concurrency'] = {'rule': 'min(scan choice, floor(KV tokens / 65,536)), at least 1 (ADDENDUM.md, user b)',
                                 'scan_choice': scan, 'kv_tokens': kv, 'kv_log': log, 'kv_lines': n,
                                 'per_item_tokens': PER_ITEM, 'kv_cap': cap, 'clients': res['concurrency']}
        diff = {k for k in set(src) | set(res) if src.get(k) != res.get(k)} - {'concurrency', 'a3_concurrency'}
        assert not diff, diff
        print(f'clients {res["concurrency"]} = min(scan {scan}, KV {kv:,} // {PER_ITEM:,} = {cap})')
    else:
        print('stage 0 did not pass: s0.json copied unchanged')
    out_path.write_text(json.dumps(res, indent=1) + '\n')


if __name__ == '__main__':
    main(*sys.argv[1:3])
