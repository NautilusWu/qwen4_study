"""Score replies to the VRB-100 public items with VRB's strict rule (standard library only).

  python3 score_vrb.py <predictions.jsonl> [--tasks ../../tasks/vrb100_public] [--details]

Predictions: one JSON object per line, {"id": "VRB-P001", "response": "<the reply's final text>"}.
The rule is the one in VRB-100's own scorer (bench.py, v1.0.0), written out here:
- the reply's last line must be the only line that starts with "FINAL:";
- after "FINAL:" comes one JSON value: an integer, a string, or an array of these (nested arrays allowed);
- the value must equal the key exactly: same types, same order, same values;
- anything else (no FINAL line, two of them, text after it, bad JSON, other types) is "invalid"; a missing reply is
  "missing". Invalid and missing count as wrong.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

TASKS = Path(__file__).resolve().parent.parent.parent / 'tasks' / 'vrb100_public'


def json_answer(value, depth=0):
    if depth > 32:
        return False
    if type(value) in (int, str):
        return True
    return type(value) is list and all(json_answer(element, depth + 1) for element in value)


def matches(value, expected):
    if type(value) is not type(expected):
        return False
    if type(expected) is list:
        return len(value) == len(expected) and all(matches(a, b) for a, b in zip(value, expected))
    return value == expected


def parse_response(response):
    if not isinstance(response, str):
        raise ValueError('response must be text')
    lines = response.strip().splitlines()
    marked = [line for line in lines if line.startswith('FINAL:')]
    if len(marked) != 1 or marked[0] != lines[-1]:
        raise ValueError('expected one FINAL line at the end')
    try:
        value = json.loads(marked[0][6:].strip())
    except (ValueError, RecursionError) as exc:
        raise ValueError('FINAL line must contain valid JSON') from exc
    if not json_answer(value):
        raise ValueError('expected integer, string, or array of supported values')
    return value


def score(predictions, tasks=TASKS):
    questions = {q['id']: q for q in map(json.loads, (Path(tasks) / 'questions.jsonl').read_text().splitlines())}
    keys = {k['id']: k['answer'] for k in map(json.loads, (Path(tasks) / 'keys.jsonl').read_text().splitlines())}
    preds = {p['id']: p for p in predictions}
    unknown = set(preds) - set(questions)
    if unknown:
        raise SystemExit(f'predictions for unknown ids: {sorted(unknown)}')
    out = []
    for i, q in questions.items():
        p = preds.get(i)
        if p is None:
            st = 'missing'
        else:
            try:
                st = 'correct' if matches(parse_response(p.get('response')), keys[i]) else 'wrong'
            except ValueError:
                st = 'invalid'
        out.append({'id': i, 'category': q['category'], 'difficulty': q['difficulty'], 'status': st})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('predictions')
    ap.add_argument('--tasks', default=str(TASKS))
    ap.add_argument('--details', action='store_true')
    a = ap.parse_args()
    rows = score([json.loads(l) for l in Path(a.predictions).read_text().splitlines() if l.strip()], a.tasks)
    c = Counter(r['status'] for r in rows)
    print(f'correct {c["correct"]}/{len(rows)}; wrong {c["wrong"]}, invalid {c["invalid"]}, missing {c["missing"]}')
    for field in ('category', 'difficulty'):
        g = {}
        for r in rows:
            g.setdefault(r[field], []).append(r['status'] == 'correct')
        print(f'by {field}: ' + ', '.join(f'{k} {sum(v)}/{len(v)}' for k, v in sorted(g.items())))
    if a.details:
        for r in rows:
            print(f'{r["id"]} {r["status"]}')


if __name__ == '__main__':
    main()
