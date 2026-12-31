"""What the output heads themselves change (added after the main results, report only). Runs inside the author's image with the author's recipe installed (head_check_run.py).
Hidden states: verification steps of real decoding with B2 (../../b2_opt/private: public items, 4K-200K tokens). Reference: the checkpoint's BF16 head, summed in fp32.
  new compact   the author's head as one request uses it: rank-1024 3-bit screen, the 512 best tokens scored exactly
  new full      the author's head for other requests: full 3-bit screen, the 256 best scored exactly
  B2 INT8       the head B2 and B2-opt sample from
  BF16          a plain BF16 head (what the official FP8 engine does)
Sampled distribution: temperature 1, top-k 20, top-p 0.95. Prints counts and numbers only.
cap: rows the sampler reads; ctx, det: all rows (no record of which were read, so withdrawn drafts are in there).  `unread`: only cap's rows the sampler does not read."""
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from vllm import campaign_w8_gemv as w8
from vllm import vp_weights as V

CK = Path('/models/Qwen4-35B-A3B-NVFP4')
idx = json.loads((CK / 'model.safetensors.index.json').read_text())['weight_map']
key = next(k for k in idx if k.endswith('lm_head.weight'))
with safe_open(str(CK / idx[key]), 'pt') as f:
    W = f.get_tensor(key).cuda()
Wf = W.float()
s = Wf.abs().amax(dim=1).clamp_min(1e-12) / 127.0                             # B2's INT8 head: campaign_vp_w8.convert_target
q8, s8 = torch.clamp(torch.round(Wf / s[:, None]), -128, 127).to(torch.int8).contiguous(), s.to(torch.bfloat16).float().contiguous()
D = V.Dense()
name = next(n for n, fmt in D.formats.items() if fmt == 'int3')
H = V.HeadMethod(V._layer('int3', V.G, W.shape[0], W.shape[1], D.file.layer(name), W.device), W, D.low_head(W))
assert H.low is not None and (V.TOPK, V.LOW_K) == (256, 512)


def sampled(ids, v):
    """20 best of (ids, logits) -> token ids and the probabilities the sampler draws from"""
    v, o = v.float().sort(dim=-1, descending=True, stable=True)
    ids, p = ids.gather(-1, o)[:, :20], torch.softmax(v[:, :20], -1)
    p = torch.where((p.cumsum(-1) - p) < 0.95, p, torch.zeros_like(p))
    return ids, p / p.sum(-1, keepdim=True)


def full(z):
    v, i = z.float().topk(64, dim=-1)
    return i, v


UNREAD = sys.argv[1:] == ['unread']
NAMES = ('new compact', 'new full', 'B2 INT8', 'BF16')
out = {}
with torch.inference_mode():
    for path, tag in (('/cap/dev_run', 'cap'), ('/cap/dev_run1', 'ctx'), ('/cap/dev_run1', 'det'))[:1 if UNREAD else 3]:
        m = json.loads(Path(f'{path}/{tag}.json').read_text())
        X = torch.from_file(f'{path}/{tag}.bin', dtype=torch.uint8, size=m['rows'] * 4096).view(torch.bfloat16).view(-1, 2048)
        T, p = {n: torch.zeros(5, dtype=torch.float64, device='cuda') for n in NAMES}, 0
        worst = {n: torch.zeros((), device='cuda') for n in NAMES}
        for k in m['steps']:
            x = X[p:p + k].cuda()
            read = torch.tensor(m['read'][p:p + k], device='cuda').bool() if 'read' in m else torch.ones(k, dtype=torch.bool, device='cuda')
            p += k
            read = ~read if UNREAD else read
            z = x.float() @ Wf.T
            top = z.topk(20, dim=-1).indices
            ri, rp = sampled(*full(z))
            V.COMPACT.want = True
            H.scores(x)
            got = {'new compact': (V.COMPACT.ids.long(), V.COMPACT.vals)}
            V.COMPACT.want = False
            got['new full'] = full(H.scores(x))
            got['B2 INT8'] = full(w8.w8_linear(x, q8, s8))
            got['BF16'] = full(torch.nn.functional.linear(x, W))
            for n, (i, v) in got.items():
                miss = ~(top[:, :, None] == i[:, None, :]).any(-1)
                xi, xp = sampled(i, v)
                tv = 1 - torch.minimum(rp, ((ri[:, :, None] == xi[:, None, :]) * xp[:, None, :]).sum(-1)).sum(-1)
                lost = (rp * ~(ri[:, :, None] == i[:, None, :]).any(-1)).sum(-1)      # probability of tokens the head never offers
                T[n] += torch.stack([read.sum().double(), (miss.any(-1) & read).sum().double(), lost[read].double().sum(), tv[read].double().sum(),
                                     ((ri[:, 0] == xi[:, 0]) & read).sum().double()])
                worst[n] = torch.maximum(worst[n], torch.where(read, tv, 0).max())
        for n in NAMES:
            r, a, b, c, d = T[n].tolist()
            out[f'{tag} {n}'] = {'rows': int(r), 'rows_missing_a_top20_token': int(a), 'probability_lost': b / r, 'tv_sampled': c / r, 'tv_worst_row': float(worst[n]), 'same_best': d / r}
            print(f'{tag} {n:12s} rows {r:.0f}: a top-20 token missing in {a:.0f} rows, probability lost {b / r:.2e}, TV sampled {c / r:.5f} (worst row {float(worst[n]):.3f}), '
                  f'same best token {d / r:.5f}', flush=True)
f = Path('/w/results/head_check_unread.json' if UNREAD else '/w/results/head_check.json')
f.write_text(json.dumps(out, indent=1)); f.chmod(0o644)
