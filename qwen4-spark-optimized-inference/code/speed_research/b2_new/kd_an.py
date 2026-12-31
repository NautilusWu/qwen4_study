"""How far apart are the next-token distributions?   gpu.sh kd_an.py <reference> <name> [<name> ...]
KL(reference || name) in nats over the reference's 64 best tokens (their full-vocabulary probabilities; a token missing from the other's 64 best counts with that
list's last value), total variation of what the sampler draws from (top-k 20, top-p 0.95), same best token. Positions: the reply only. Unit: item."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

D, dev = Path('/w/private/kd'), 'cuda'


def load(name, tag, a):
    f = lambda k: np.load(D / name / f'{tag}.{k}.npy', mmap_mode='r')
    return (torch.from_numpy(np.array(f('top')[a:])).long().to(dev), torch.from_numpy(np.array(f('val')[a:])).to(dev), torch.from_numpy(np.array(f('lse')[a:])).to(dev))


def sampled(v):
    p = torch.softmax(v[:, :20], -1)
    p = torch.where((p.cumsum(-1) - p) < 0.95, p, torch.zeros_like(p))
    return p / p.sum(-1, keepdim=True)


def pair(r, x):
    out = torch.zeros(4, dtype=torch.float64)
    n = len(r[0])
    for s in range(0, n, 8192):
        (ri, rv, rl), (xi, xv, xl) = ([t[s:s + 8192] for t in z] for z in (r, x))
        lp, lq = rv - rl[:, None], xv - xl[:, None]
        hit = ri[:, :, None] == xi[:, None, :]
        q = torch.where(hit.any(-1), (hit * lq[:, None, :]).sum(-1), lq[:, -1:])
        kl = (lp.exp() * (lp - q)).sum(-1)
        a, b = sampled(rv), sampled(xv)
        h20 = hit[:, :20, :20]
        tv = 1 - torch.minimum(a, (h20 * b[:, None, :]).sum(-1)).sum(-1)
        out += torch.stack([kl.double().sum(), tv.double().sum(), (ri[:, 0] == xi[:, 0]).double().sum(), torch.tensor(float(len(ri)), device=dev, dtype=torch.float64)]).cpu()
    return out


if __name__ == '__main__':
    ref, names = sys.argv[1], sys.argv[2:]
    T = [t for t in json.loads(Path('/ft/private/texts.json').read_text()) if t['split'] == 'test' and t['run'] == 'B2' and (D / ref / f'{t["tag"]}.ids.npy').exists()]
    R = {}
    for t in T:
        a = t['prompt'] - 1
        r = load(ref, t['tag'], a)
        for m in names:
            R.setdefault(m, {})[t['item']] = pair(r, load(m, t['tag'], a)).tolist()
    for m in names:
        S = [sum(v[k] for v in R[m].values()) for k in range(4)]
        print(f'{ref} -> {m:10s} positions {S[3]:.0f}: KL {S[0] / S[3]:.5f}  TV sampled {S[1] / S[3]:.5f}  same best token {S[2] / S[3]:.5f}')
    if len(names) > 1 and len(T) > 1:
        base = names[0]
        for m in names[1:]:
            d = [R[m][i][0] / R[m][i][3] - R[base][i][0] / R[base][i][3] for i in R[m]]
            mu = sum(d) / len(d); se = (sum((x - mu) ** 2 for x in d) / (len(d) - 1) / len(d)) ** .5
            print(f'  KL to {ref}: {m} minus {base}, mean over {len(d)} items {mu:+.5f} (95% {mu - 2.16 * se:+.5f} to {mu + 2.16 * se:+.5f})')
    out = Path('/w/results/kd') / f'an_{ref}.json'
    out.write_text(json.dumps(R)); out.chmod(0o644)
