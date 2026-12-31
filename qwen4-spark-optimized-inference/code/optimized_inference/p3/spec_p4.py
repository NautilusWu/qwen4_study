"""Part 4 Phase 3, report-only (PLAN.md "分析", speculative-decoding item): tokens per target forward per config.

Written after the run (2026-12-21); no locked test depends on it. Ids and numbers only.

Same formula where the engine gives accepted draft tokens: tokens per target forward = generated / (generated -
accepted), since each verification forward keeps its accepted draft tokens plus one token of its own.
- B0, B2 (vLLM): accepted tokens from the "SpecDecoding metrics" lines of server.log and of the log a crashed server
  left (server_crash_<n>.log; B2 Q2's first server) (one per ~10 s, counts for the
  interval since the previous line). A line at time T (container log, UTC) is counted for the scored reply whose
  window (sent, sent + t_end + 10 s] contains it; lines during warm-up, failed attempts and idle time are left out.
  generated = the engine's completion tokens of the scored replies. B0 also: mean acceptance length from the same
  lines with its fixed 3 draft tokens per forward, 1 + accepted / (drafted / 3), as a check.
- B1 (NInfer): per reply from its timings (predicted_n, draft_n_accepted, draft_n).
- B3 (Hibana): the server log has no acceptance counts and none were recorded per request: not available.
Scored replies as in recount_p4.py (section vrb, no error, last record of an id).

  python3 p3/spec_p4.py private/p3
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

LINE = re.compile(r'(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\S*\s.*SpecDecoding metrics: Mean acceptance length: ([\d.]+).*?'
                  r'Accepted: (\d+) tokens, Drafted: (\d+) tokens')
ANSI = re.compile(r'\x1b\[[0-9;]*m')


def scored(p3, bx):
    best = {}
    for d in sorted(p3.glob(f'{bx}_Q[1-4]')) + sorted(p3.glob(f'{bx}_Q[1-4]r')):
        for line in open(d / 'requests.jsonl'):
            r = json.loads(line)
            if r.get('section') == 'vrb' and not r.get('error'):
                best[r['id']] = (d, r)
    return best


def vllm(p3, bx):
    best = scored(p3, bx)
    by_dir = {}
    for d, r in best.values():
        by_dir.setdefault(d, []).append((r['t_sent_wall'], r['t_sent_wall'] + r['t_end'] + 10, r['id']))
    acc = dra = n_lines = n_out = 0
    per_dir = {}
    for d, wins in by_dir.items():
        wins.sort()
        a_d = 0
        raws = (raw for f in sorted(d.glob('server*.log')) for raw in open(f, errors='replace'))  # + server_crash_<n>.log
        for raw in raws:
            if 'SpecDecoding metrics' not in raw:
                continue
            m = LINE.search(ANSI.sub('', raw))
            if not m:
                continue
            mo, dd, hh, mi, ss = map(int, m.groups()[:5])
            t = datetime(2026, mo, dd, hh, mi, ss, tzinfo=timezone.utc).timestamp()
            if any(a < t <= b for a, b, _ in wins):
                acc += int(m.group(7)); dra += int(m.group(8)); a_d += int(m.group(7)); n_lines += 1
            else:
                n_out += 1
        per_dir[d.name] = a_d
    gen = sum(r['completion_tokens'] for _, r in best.values())
    out = {'bx': bx, 'replies': len(best), 'generated': gen, 'accepted': acc, 'drafted': dra,
           'lines_counted': n_lines, 'lines_left_out': n_out,
           'tokens_per_forward': gen / (gen - acc), 'draft_acceptance': acc / dra if dra else None,
           'accepted_by_block': per_dir}
    if bx == 'b0':
        out['mean_acceptance_length_k3'] = 1 + acc / (dra / 3)
    return out


def ninfer(p3):
    best = scored(p3, 'b1')
    pn = acc = dn = miss = 0
    for _, r in best.values():
        t = (r.get('ext') or {}).get('timings')
        if not t:
            miss += 1
            continue
        pn += t['predicted_n']; acc += t['draft_n_accepted']; dn += t['draft_n']
    gen = sum(r['completion_tokens'] for _, r in best.values())
    return {'bx': 'b1', 'replies': len(best), 'replies_without_timings': miss, 'predicted_n': pn,
            'completion_tokens': gen, 'accepted': acc, 'drafted': dn, 'tokens_per_forward': pn / (pn - acc),
            'draft_acceptance': acc / dn if dn else None}


def main():
    p3 = Path(sys.argv[1])
    for res in (vllm(p3, 'b0'), ninfer(p3), vllm(p3, 'b2'),
                {'bx': 'b3', 'tokens_per_forward': None, 'note': 'no acceptance counts in the server log'}):
        print(json.dumps(res))


if __name__ == '__main__':
    main()
