"""Added after seeing the results (report only): does the new version's body end its thinking less readily?   ../gpu.sh vrb100/posthoc_think_end.py <id of </think>>
Data of ../kd_run.py: the 64 best next tokens at every position of B2's replies to 14 public items, read by the official FP8, B2-opt and the new version (each of the
last two started twice), all with the checkpoint's BF16 output head. For every position inside the thinking part: probability of </think>, over the full
vocabulary and as the sampler draws it (top-k 20, top-p 0.95). The sum over positions = how many times the model would have ended its thinking along this same text.
Prints ids, counts and numbers only."""
import json
import sys
from pathlib import Path

import numpy as np

END = int(sys.argv[1])
D = Path('/w/private/kd')
T = [t for t in json.loads(Path('/ft/private/texts.json').read_text()) if t['split'] == 'test' and t['run'] == 'B2']
RUNS = ('fp8', 'opt1', 'opt2', 'new1', 'new2')
S = {r: {} for r in RUNS}
for t in T:
    ids = np.asarray(t['ids'])
    e = np.flatnonzero(ids[t['prompt']:] == END)
    stop = t['prompt'] + int(e[0]) if len(e) else len(ids)                         # index of </think> in the text (row stop - 1 predicts it)
    for r in RUNS:
        top, val, lse = (np.load(D / r / f'{t["tag"]}.{k}.npy', mmap_mode='r')[t['prompt'] - 1:stop] for k in ('top', 'val', 'lse'))
        hit = top == END
        some = hit.any(-1)
        full = np.where(some, np.exp((val * hit).sum(-1) - lse), 0.0)
        v = val[:, :20] - val[:, :1]
        p = np.exp(v) / np.exp(v).sum(-1, keepdims=True)
        p = np.where(p.cumsum(-1) - p < 0.95, p, 0)
        p /= p.sum(-1, keepdims=True)
        samp = (p * hit[:, :20]).sum(-1)
        S[r][t['item']] = (float(full.sum()), float(samp.sum()), float(samp[:-1].sum()) if len(e) else float(samp.sum()), int(hit[:, :20].any(-1).sum()), float(samp[-1]) if len(e) else None)
print('item   ended | sum of the sampled probability of ending before the real end: ' + '  '.join(RUNS))
for t in T:
    print(f"  {t['item']}  {'yes' if S['fp8'][t['item']][4] is not None else 'no '} | " + '  '.join(f'{S[r][t["item"]][2]:.3f}' for r in RUNS) + '   at the real end: ' + '  '.join('-' if S[r][t['item']][4] is None else f'{S[r][t["item"]][4]:.2f}' for r in RUNS))
for k, name in ((0, 'sum of p over the full vocabulary'), (1, 'sum of p as sampled'), (2, 'sum of p as sampled, before the real end'), (3, 'positions with </think> among the 20 best')):
    print(f'{name}: ' + '  '.join(f'{r} {sum(v[k] for v in S[r].values()):.3f}' for r in RUNS))
