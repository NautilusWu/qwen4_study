"""v2b (PLAN.md, 2026-12-19): one split's predictions for a block whose segment stopped and was continued.

  python3 merge_resume.py <p3>/<bx>_<block> <split>  >> combined preds      (score_p4.sh runs it)

The items the stopped segment finished come from <bx>_<block>/preds_<split>.jsonl. The item it stopped on and the
rest come from <bx>_<block>r/ (run_p4.py --resume-from). Checks that the two parts are disjoint and together are the
block's 25 items. Prints prediction lines only (no reading of task text).
"""
import json
import sys
from pathlib import Path


def parts(d):
    """(stopped dir, resume dir, ids finished before the stop, ids of the resume)."""
    d = Path(d)
    r = d.with_name(d.name + 'r')
    a = json.loads((d / 'segment.json').read_text())
    b = json.loads((r / 'segment.json').read_text())
    done, rest = set(a.get('formal_s', {})), set(b['items'])
    assert b.get('resume_of') == d.name, f'{r.name} is not a resume of {d.name}'
    assert a['stopped'] and not done & rest and done | rest == set(a['items']), 'parts do not add up to the block'
    return d, r, done, rest


def main(d, split):
    d, r, done, rest = parts(d)
    out = []
    for src, keep in ((d, done), (r, rest)):
        f = src / f'preds_{split}.jsonl'
        if f.exists():
            out += [line for line in f.read_text().splitlines() if json.loads(line)['id'] in keep]
    sys.stdout.write(''.join(line + '\n' for line in out))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
