"""Contexts for the comparison with the author's new version: the 14 public VRB items our drafter was not trained on and did not choose settings on (../drafter_ft/split.py,
"test"), each with B2's own Phase 3 reply cut at 30% and 65% of its length. Token ids go to private/ctx.json; prints ids and lengths only."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = [t for t in json.loads((HERE.parent / 'drafter_ft/private/texts.json').read_text()) if t['split'] == 'test' and t['run'] == 'B2']
assert len(T) == 14 and all(t['item'].startswith('VRB-P') for t in T)
out = []
for t in sorted(T, key=lambda t: t['item']):
    n, p = len(t['ids']), t['prompt']
    for f in (0.30, 0.65):
        k = p + int((n - p) * f)
        out.append({'class': 'short' if k < 16384 else 'medium' if k < 65536 else 'long', 'item': t['item'], 'pos': k, 'ids': t['ids'][:k], 'prompt': p, 'left': n - k})
(HERE / 'private').mkdir(exist_ok=True)
(HERE / 'private').chmod(0o700)
(HERE / 'private/ctx.json').write_text(json.dumps(out))
for c in ('short', 'medium', 'long'):
    print(c, [(x['item'][-3:], x['pos'], x['left']) for x in out if x['class'] == c])
print(len(out), 'contexts,', sum(x['pos'] for x in out), 'tokens to read')
